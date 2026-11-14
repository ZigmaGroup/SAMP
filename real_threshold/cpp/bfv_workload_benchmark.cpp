#include "openfhe.h"
#include "scheme/bfvrns/bfvrns-ser.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

using namespace lbcrypto;

namespace {
using Clock = std::chrono::steady_clock;

double Seconds(Clock::time_point start, Clock::time_point end) {
    return std::chrono::duration<double>(end - start).count();
}

void Require(bool condition, const std::string& message) {
    if (!condition)
        throw std::runtime_error(message);
}

std::size_t BinarySize(const Ciphertext<DCRTPoly>& ciphertext) {
    std::stringstream stream;
    Serial::Serialize(ciphertext, stream, SerType::BINARY);
    return stream.str().size();
}

uint64_t ParsePositive(const char* text, const char* name) {
    const std::string value(text);
    std::size_t consumed = 0;
    const auto parsed = std::stoull(value, &consumed);
    if (consumed != value.size() || parsed == 0)
        throw std::invalid_argument(std::string(name) + " must be a positive integer");
    return parsed;
}
}  // namespace

int main(int argc, char** argv) {
    try {
        uint64_t elements = 44'426;
        uint64_t logicalClients = 8;
        for (int i = 1; i < argc; ++i) {
            const std::string option(argv[i]);
            if (option == "--elements" && i + 1 < argc)
                elements = ParsePositive(argv[++i], "elements");
            else if (option == "--logical-clients" && i + 1 < argc)
                logicalClients = ParsePositive(argv[++i], "logical clients");
            else
                throw std::invalid_argument("unknown or incomplete argument: " + option);
        }

        constexpr uint32_t parties = 3;
        constexpr uint32_t threshold = 2;
        constexpr uint64_t plaintextModulus = 1032193;
        constexpr uint32_t batchSize = 8192;

        CCParams<CryptoContextBFVRNS> parameters;
        parameters.SetPlaintextModulus(plaintextModulus);
        parameters.SetBatchSize(batchSize);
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
        auto party1BackupShares = context->ShareKeys(party1.secretKey, parties, threshold, 1, "shamir");
        auto party2 = context->MultipartyKeyGen(party1.publicKey);
        auto party2BackupShares = context->ShareKeys(party2.secretKey, parties, threshold, 2, "shamir");
        auto party3 = context->MultipartyKeyGen(party2.publicKey);
        auto party3BackupShares = context->ShareKeys(party3.secretKey, parties, threshold, 3, "shamir");
        const auto keygenEnd = Clock::now();
        Require(party1.good() && party2.good() && party3.good(), "multiparty key generation failed");
        Require(party1BackupShares.size() == threshold && party2BackupShares.size() == threshold &&
                    party3BackupShares.size() == threshold,
                "backup sharing failed");

        auto insufficient = party1BackupShares;
        insufficient.erase(insufficient.begin());
        PrivateKey<DCRTPoly> mustFail = std::make_shared<PrivateKeyImpl<DCRTPoly>>(context);
        bool belowThresholdRejected = false;
        try {
            context->RecoverSharedKey(mustFail, insufficient, parties, threshold, "shamir");
        }
        catch (const std::exception&) {
            belowThresholdRejected = true;
        }
        Require(belowThresholdRejected, "below-threshold BFV recovery was accepted");

        const uint64_t chunks = (elements + batchSize - 1) / batchSize;
        std::vector<std::vector<Ciphertext<DCRTPoly>>> encrypted(logicalClients);
        std::vector<double> encryptionSeconds(logicalClients);
        std::vector<std::size_t> chunkLengths;
        chunkLengths.reserve(chunks);
        for (uint64_t chunk = 0; chunk < chunks; ++chunk)
            chunkLengths.push_back(static_cast<std::size_t>(std::min<uint64_t>(batchSize, elements - chunk * batchSize)));

        const auto encryptionTotalStart = Clock::now();
        for (uint64_t client = 0; client < logicalClients; ++client) {
            const auto clientStart = Clock::now();
            encrypted[client].reserve(chunks);
            for (uint64_t chunk = 0; chunk < chunks; ++chunk) {
                std::vector<int64_t> values(chunkLengths[chunk], static_cast<int64_t>(client + 1));
                encrypted[client].push_back(
                    context->Encrypt(party3.publicKey, context->MakePackedPlaintext(values)));
            }
            encryptionSeconds[client] = Seconds(clientStart, Clock::now());
        }
        const auto encryptionTotalEnd = Clock::now();

        std::size_t ciphertextBytesPerClient = 0;
        for (const auto& ciphertext : encrypted.front())
            ciphertextBytesPerClient += BinarySize(ciphertext);

        const auto aggregationStart = Clock::now();
        std::vector<Ciphertext<DCRTPoly>> aggregates;
        aggregates.reserve(chunks);
        for (uint64_t chunk = 0; chunk < chunks; ++chunk) {
            auto aggregate = encrypted[0][chunk];
            for (uint64_t client = 1; client < logicalClients; ++client)
                aggregate = context->EvalAdd(aggregate, encrypted[client][chunk]);
            aggregates.push_back(aggregate);
        }
        const auto aggregationEnd = Clock::now();

        // One original contribution cannot decrypt a joint-key ciphertext.
        auto singlePartial = context->MultipartyDecryptLead({aggregates.front()}, party1.secretKey);
        Plaintext singleResult;
        std::vector<Ciphertext<DCRTPoly>> singleVector{singlePartial.front()};
        bool singleDecrypted = false;
        try {
            context->MultipartyDecryptFusion(singleVector, &singleResult);
            singleResult->SetLength(1);
            singleDecrypted = singleResult->GetPackedValue().front() ==
                              static_cast<int64_t>(logicalClients * (logicalClients + 1) / 2);
        }
        catch (const std::exception&) {
            singleDecrypted = false;
        }
        Require(!singleDecrypted, "one BFV contribution decrypted the joint ciphertext");

        const auto recoveryStart = Clock::now();
        PrivateKey<DCRTPoly> recoveredParty1 = std::make_shared<PrivateKeyImpl<DCRTPoly>>(context);
        context->RecoverSharedKey(recoveredParty1, party1BackupShares, parties, threshold, "shamir");
        const auto recoveryEnd = Clock::now();

        std::vector<std::vector<Ciphertext<DCRTPoly>>> partials(3);
        for (auto& partyPartials : partials)
            partyPartials.reserve(chunks);
        std::vector<double> partialSeconds(3);

        auto started = Clock::now();
        for (const auto& aggregate : aggregates)
            partials[0].push_back(context->MultipartyDecryptLead({aggregate}, recoveredParty1).front());
        partialSeconds[0] = Seconds(started, Clock::now());

        started = Clock::now();
        for (const auto& aggregate : aggregates)
            partials[1].push_back(context->MultipartyDecryptMain({aggregate}, party2.secretKey).front());
        partialSeconds[1] = Seconds(started, Clock::now());

        started = Clock::now();
        for (const auto& aggregate : aggregates)
            partials[2].push_back(context->MultipartyDecryptMain({aggregate}, party3.secretKey).front());
        partialSeconds[2] = Seconds(started, Clock::now());

        const int64_t expected = static_cast<int64_t>(logicalClients * (logicalClients + 1) / 2);
        const auto fusionStart = Clock::now();
        for (uint64_t chunk = 0; chunk < chunks; ++chunk) {
            std::vector<Ciphertext<DCRTPoly>> chunkPartials{
                partials[0][chunk], partials[1][chunk], partials[2][chunk]};
            Plaintext recovered;
            context->MultipartyDecryptFusion(chunkPartials, &recovered);
            recovered->SetLength(chunkLengths[chunk]);
            const auto values = recovered->GetPackedValue();
            Require(values.size() == chunkLengths[chunk], "BFV recovered chunk length mismatch");
            Require(std::all_of(values.begin(), values.end(), [expected](int64_t value) { return value == expected; }),
                    "BFV workload aggregate mismatch");
        }
        const auto fusionEnd = Clock::now();

        const double maxClientEncryption = *std::max_element(encryptionSeconds.begin(), encryptionSeconds.end());
        const double maxPartial = *std::max_element(partialSeconds.begin(), partialSeconds.end());
        const double criticalRound = maxClientEncryption + Seconds(aggregationStart, aggregationEnd) +
                                     Seconds(recoveryStart, recoveryEnd) + maxPartial +
                                     Seconds(fusionStart, fusionEnd);

        std::cout << std::fixed << std::setprecision(6);
        std::cout << "BFV_WORKLOAD_ELEMENTS=" << elements << '\n';
        std::cout << "BFV_WORKLOAD_LOGICAL_CLIENTS=" << logicalClients << '\n';
        std::cout << "BFV_WORKLOAD_CHUNKS_PER_CLIENT=" << chunks << '\n';
        std::cout << "BFV_WORKLOAD_BATCH_SIZE=" << batchSize << '\n';
        std::cout << "BFV_WORKLOAD_CIPHERTEXT_BYTES_PER_CLIENT=" << ciphertextBytesPerClient << '\n';
        std::cout << "BFV_WORKLOAD_RING_DIMENSION=" << context->GetRingDimension() << '\n';
        std::cout << "BFV_WORKLOAD_SECURITY_LEVEL=HEStd_128_classic\n";
        std::cout << "BFV_WORKLOAD_KEYGEN_AND_SHARING_SECONDS=" << Seconds(keygenStart, keygenEnd) << '\n';
        std::cout << "BFV_WORKLOAD_ENCRYPT_TOTAL_SERIAL_SECONDS=" << Seconds(encryptionTotalStart, encryptionTotalEnd) << '\n';
        std::cout << "BFV_WORKLOAD_ENCRYPT_MAX_CLIENT_SECONDS=" << maxClientEncryption << '\n';
        std::cout << "BFV_WORKLOAD_AGGREGATION_SECONDS=" << Seconds(aggregationStart, aggregationEnd) << '\n';
        std::cout << "BFV_WORKLOAD_DROPPED_SHARE_RECOVERY_SECONDS=" << Seconds(recoveryStart, recoveryEnd) << '\n';
        std::cout << "BFV_WORKLOAD_PARTIAL_MAX_PARTY_SECONDS=" << maxPartial << '\n';
        std::cout << "BFV_WORKLOAD_FUSION_SECONDS=" << Seconds(fusionStart, fusionEnd) << '\n';
        std::cout << "BFV_WORKLOAD_CRITICAL_PATH_CRYPTO_SECONDS=" << criticalRound << '\n';
        std::cout << "BFV_WORKLOAD_BELOW_THRESHOLD_RECOVERY=REJECTED\n";
        std::cout << "BFV_WORKLOAD_SINGLE_CONTRIBUTION_DECRYPTS=NO\n";
        std::cout << "BFV_WORKLOAD_2_OF_3_ABORT_ROUNDTRIP=PASS\n";
        return 0;
    }
    catch (const std::exception& error) {
        std::cerr << "BFV_WORKLOAD_2_OF_3_ABORT_ROUNDTRIP=FAIL\n";
        std::cerr << error.what() << '\n';
        return 1;
    }
}
