"""Component smoke test for OpenFHE multiparty BFV decryption."""

from __future__ import annotations

import time

from openfhe import (
    CCParamsBFVRNS,
    GenCryptoContext,
    LEVELEDSHE,
    MULTIPARTY,
    NOISE_FLOODING_MULTIPARTY,
    PKE,
)


def main() -> None:
    parameters = CCParamsBFVRNS()
    parameters.SetPlaintextModulus(1032193)
    parameters.SetBatchSize(16)
    parameters.SetMultiplicativeDepth(0)
    parameters.SetMultipartyMode(NOISE_FLOODING_MULTIPARTY)

    context = GenCryptoContext(parameters)
    context.Enable(PKE)
    context.Enable(LEVELEDSHE)
    context.Enable(MULTIPARTY)

    started = time.perf_counter()
    party1 = context.KeyGen()
    party2 = context.MultipartyKeyGen(party1.publicKey)
    party3 = context.MultipartyKeyGen(party2.publicKey)
    keygen_seconds = time.perf_counter() - started
    if not all(k.good() for k in (party1, party2, party3)):
        raise AssertionError("OpenFHE multiparty key generation failed")

    values = ([1, 2, 3], [4, 5, 6], [-2, 1, 8])
    plaintexts = [context.MakePackedPlaintext(list(v)) for v in values]
    ciphertexts = [context.Encrypt(party3.publicKey, p) for p in plaintexts]
    aggregate = context.EvalAdd(context.EvalAdd(ciphertexts[0], ciphertexts[1]), ciphertexts[2])

    expected = [sum(v[i] for v in values) for i in range(3)]
    partials = [
        context.MultipartyDecryptLead([aggregate], party1.secretKey)[0],
        context.MultipartyDecryptMain([aggregate], party2.secretKey)[0],
        context.MultipartyDecryptMain([aggregate], party3.secretKey)[0],
    ]
    fused = context.MultipartyDecryptFusion(partials)
    fused.SetLength(len(expected))
    recovered = list(fused.GetPackedValue())[: len(expected)]
    if recovered != expected:
        raise AssertionError(f"BFV fusion mismatch: expected={expected}, got={recovered}")

    single = context.Decrypt(party1.secretKey, aggregate)
    single.SetLength(len(expected))
    single_value = list(single.GetPackedValue())[: len(expected)]
    if single_value == expected:
        raise AssertionError("one BFV key share unexpectedly decrypted the joint ciphertext")

    print(f"BFV_KEYGEN_SECONDS={keygen_seconds:.6f}")
    print(f"BFV_RING_DIMENSION={context.GetRingDimension()}")
    print(f"BFV_PLAINTEXT_MODULUS={context.GetPlaintextModulus()}")
    print("BFV_SINGLE_SHARE_DECRYPTS=NO")
    print("BFV_MULTIPARTY_ROUNDTRIP=PASS")


if __name__ == "__main__":
    main()