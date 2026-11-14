#include "openfhe.h"

#include <chrono>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <unordered_map>
#include <vector>

using namespace lbcrypto;

namespace {
using Clock = std::chrono::steady_clock;

double Seconds(Clock::time_point start, Clock::time_point end) {
    return std::chrono::duration<double>(end - start).count();
}

std::vector<int64_t> Head(const Plaintext& plaintext, std::size_t length) {
    plaintext->SetLength(length);
    auto values = plaintext->GetPackedValue();
    values.resize(length);
    return values;
}

void Require(bool condition, const std::string& message) {
    if (!condition)
        throw std::runtime_error(message);
}
}  // namespace

int main() {
    try {
        constexpr uint32_t parties = 3;
        constexpr uint32_t threshold = 2;
        constexpr uint64_t plaintextModulus = 1032193;

        CCParams<CryptoContextBFVRNS> parameters;
        parameters.SetPlaintextModulus(plaintextModulus);
        parameters.SetBatchSize(16);
        parameters.SetMultiplicativeDepth(0);
        parameters.SetSecurityLevel(HEStd_128_classic);
        parameters.SetMultipartyMode(NOISE_FLOODING_MULTIPARTY);

        CryptoContext<DCRTPoly> context = GenCryptoContext(parameters);
        context->Enable(PKE);
        context->Enable(KEYSWITCH);
        context->Enable(LEVELEDSHE);
        context->Enable(MULTIPARTY);

        const auto keygenStart = Clock::now();
        auto party1 = context->KeyGen();
        Require(party1.good(), "party 1 key generation failed");
        auto party1BackupShares = context->ShareKeys(party1.secretKey, parties, threshold, 1, "shamir");

        auto party2 = context->MultipartyKeyGen(party1.publicKey);
        Require(party2.good(), "party 2 key generation failed");
        auto party2BackupShares = context->ShareKeys(party2.secretKey, parties, threshold, 2, "shamir");

        auto party3 = context->MultipartyKeyGen(party2.publicKey);
        Require(party3.good(), "party 3 key generation failed");
        auto party3BackupShares = context->ShareKeys(party3.secretKey, parties, threshold, 3, "shamir");
        const auto keygenEnd = Clock::now();

        Require(party1BackupShares.size() == threshold, "party 1 backup share count mismatch");
        Require(party1BackupShares.count(1) == 0, "dealer retained its own backup share");
        Require(party1BackupShares.count(2) == 1 && party1BackupShares.count(3) == 1,
                "party 1 backup shares were not addressed to parties 2 and 3");
        Require(party2BackupShares.size() == threshold && party3BackupShares.size() == threshold,
                "backup share count mismatch");

        // Prove fail-closed recovery: one live party cannot reconstruct a dropped contribution.
        auto insufficient = party1BackupShares;
        insufficient.erase(insufficient.begin());
        PrivateKey<DCRTPoly> mustFail = std::make_shared<PrivateKeyImpl<DCRTPoly>>(context);
        bool insufficientRejected = false;
        try {
            context->RecoverSharedKey(mustFail, insufficient, parties, threshold, "shamir");
        }
        catch (const std::exception&) {
            insufficientRejected = true;
        }
        Require(insufficientRejected, "fewer-than-threshold backup shares were accepted");

        const std::vector<std::vector<int64_t>> inputs = {
            {1, 2, 3, 4},
            {4, 5, 6, 7},
            {-2, 1, 8, 3},
        };
        const std::vector<int64_t> expected = {3, 8, 17, 14};

        const auto encryptionStart = Clock::now();
        std::vector<Ciphertext<DCRTPoly>> ciphertexts;
        ciphertexts.reserve(inputs.size());
        for (const auto& input : inputs) {
            auto plaintext = context->MakePackedPlaintext(input);
            ciphertexts.push_back(context->Encrypt(party3.publicKey, plaintext));
        }
        const auto encryptionEnd = Clock::now();

        const auto aggregationStart = Clock::now();
        auto aggregate = context->EvalAdd(context->EvalAdd(ciphertexts[0], ciphertexts[1]), ciphertexts[2]);
        const auto aggregationEnd = Clock::now();

        // A single original key contribution must not decrypt a joint-key ciphertext.
        auto singlePartial = context->MultipartyDecryptLead({aggregate}, party1.secretKey);
        std::vector<Ciphertext<DCRTPoly>> singleVector{singlePartial.at(0)};
        Plaintext singleResult;
        bool singleDecrypted = false;
        try {
            context->MultipartyDecryptFusion(singleVector, &singleResult);
            singleDecrypted = (Head(singleResult, expected.size()) == expected);
        }
        catch (const std::exception&) {
            singleDecrypted = false;
        }
        Require(!singleDecrypted, "one key contribution unexpectedly decrypted the joint ciphertext");

        // Party 1 is absent. Parties 2 and 3 hold exactly the two Shamir backup
        // shares needed to recover party 1's joint-key contribution.
        const auto recoveryStart = Clock::now();
        PrivateKey<DCRTPoly> recoveredParty1 = std::make_shared<PrivateKeyImpl<DCRTPoly>>(context);
        context->RecoverSharedKey(recoveredParty1, party1BackupShares, parties, threshold, "shamir");
        const auto recoveryEnd = Clock::now();

        const auto decryptionStart = Clock::now();
        auto partial1 = context->MultipartyDecryptLead({aggregate}, recoveredParty1);
        auto partial2 = context->MultipartyDecryptMain({aggregate}, party2.secretKey);
        auto partial3 = context->MultipartyDecryptMain({aggregate}, party3.secretKey);
        std::vector<Ciphertext<DCRTPoly>> partials{
            partial1.at(0), partial2.at(0), partial3.at(0)};
        Plaintext recovered;
        context->MultipartyDecryptFusion(partials, &recovered);
        const auto decryptionEnd = Clock::now();

        const auto recoveredValues = Head(recovered, expected.size());
        Require(recoveredValues == expected, "2-of-3 abort recovery produced an incorrect plaintext");

        std::cout << std::fixed << std::setprecision(6);
        std::cout << "BFV_ABORT_PARTIES=" << parties << '\n';
        std::cout << "BFV_ABORT_THRESHOLD=" << threshold << '\n';
        std::cout << "BFV_SECURITY_LEVEL=HEStd_128_classic\n";
        std::cout << "BFV_MULTIPARTY_MODE=NOISE_FLOODING_MULTIPARTY\n";
        std::cout << "BFV_RING_DIMENSION=" << context->GetRingDimension() << '\n';
        std::cout << "BFV_PLAINTEXT_MODULUS=" << context->GetCryptoParameters()->GetPlaintextModulus() << '\n';
        std::cout << "BFV_KEYGEN_AND_BACKUP_SHARING_SECONDS=" << Seconds(keygenStart, keygenEnd) << '\n';
        std::cout << "BFV_ENCRYPTION_SECONDS=" << Seconds(encryptionStart, encryptionEnd) << '\n';
        std::cout << "BFV_AGGREGATION_SECONDS=" << Seconds(aggregationStart, aggregationEnd) << '\n';
        std::cout << "BFV_DROPPED_SHARE_RECOVERY_SECONDS=" << Seconds(recoveryStart, recoveryEnd) << '\n';
        std::cout << "BFV_PARTIAL_AND_FUSION_SECONDS=" << Seconds(decryptionStart, decryptionEnd) << '\n';
        std::cout << "BFV_BELOW_THRESHOLD_RECOVERY=REJECTED\n";
        std::cout << "BFV_SINGLE_CONTRIBUTION_DECRYPTS=NO\n";
        std::cout << "BFV_2_OF_3_ABORT_ROUNDTRIP=PASS\n";
        return 0;
    }
    catch (const std::exception& error) {
        std::cerr << "BFV_2_OF_3_ABORT_ROUNDTRIP=FAIL\n";
        std::cerr << error.what() << '\n';
        return 1;
    }
}
