"""t-of-n BFV decryption with Lagrange-scaled Shamir key shares.

Uses the real OpenFHE BFV scheme (NOISE_FLOODING_MULTIPARTY) and the
``samp_bfv_shamir`` extension. Skipped when the extension is not built
(``real_threshold/cpp/build_shamir.sh``).
"""

from __future__ import annotations

import itertools
from functools import lru_cache

import pytest

openfhe = pytest.importorskip("openfhe")

from real_threshold import bfv_shamir  # noqa: E402
from real_threshold.protocol import ProtocolViolation  # noqa: E402

try:
    bfv_shamir.extension()
except bfv_shamir.ExtensionUnavailable as error:  # pragma: no cover - build-dependent
    pytest.skip(str(error), allow_module_level=True)

BATCH = 8
MESSAGES = ([5, -7, 11, 0, 3, -2, 9, 1], [1, 2, 3, 4, -5, -6, 7, 8], [-9, 0, 4, 4, 2, 2, -1, 6])


def context(parties):
    parameters = openfhe.CCParamsBFVRNS()
    parameters.SetPlaintextModulus(1032193)
    parameters.SetBatchSize(BATCH)
    parameters.SetMultiplicativeDepth(0)
    parameters.SetSecurityLevel(openfhe.HEStd_128_classic)
    parameters.SetMultipartyMode(openfhe.NOISE_FLOODING_MULTIPARTY)
    parameters.SetThresholdNumOfParties(parties)
    cc = openfhe.GenCryptoContext(parameters)
    for feature in (openfhe.PKE, openfhe.LEVELEDSHE, openfhe.MULTIPARTY):
        cc.Enable(feature)
    return cc


def serialize(key):
    return bytes(openfhe.Serialize(key, openfhe.BINARY))


def deserialize(data):
    return openfhe.DeserializePrivateKeyString(data, openfhe.BINARY)


@lru_cache(maxsize=None)
def deployment(n, t):
    """Additive n-of-n DKG as in the prototype, then Shamir resharing."""

    cc = context(n)
    pairs = [cc.KeyGen()]
    for _ in range(n - 1):
        pairs.append(cc.MultipartyKeyGen(pairs[-1].publicKey))
    points = [bfv_shamir.holder_point(index) for index in range(n)]
    outgoing = [bfv_shamir.share_key(serialize(pair.secretKey), points, t) for pair in pairs]
    shares = {
        point: bfv_shamir.add_keys([outgoing[sender][point] for sender in range(n)])
        for point in points
    }
    ciphertext = cc.Encrypt(pairs[-1].publicKey, cc.MakePackedPlaintext(MESSAGES[0]))
    for message in MESSAGES[1:]:
        ciphertext = cc.EvalAdd(
            ciphertext, cc.Encrypt(pairs[-1].publicKey, cc.MakePackedPlaintext(message))
        )
    expected = [sum(column) for column in zip(*MESSAGES)]
    return cc, shares, ciphertext, expected


def threshold_decrypt(cc, shares, ciphertext, decryption_set, scale_for=None):
    """Lead for the smallest member of S, Main for the rest, then Fusion."""

    scale_for = list(decryption_set if scale_for is None else scale_for)
    partials = []
    for position, point in enumerate(sorted(decryption_set)):
        key = deserialize(bfv_shamir.lagrange_scale(shares[point], point, scale_for))
        if position == 0:
            partials.append(cc.MultipartyDecryptLead([ciphertext], key)[0])
        else:
            partials.append(cc.MultipartyDecryptMain([ciphertext], key)[0])
    plaintext = cc.MultipartyDecryptFusion(partials)
    plaintext.SetLength(BATCH)
    return list(plaintext.GetPackedValue()[:BATCH])


@pytest.mark.parametrize("n, t", [(3, 2), (4, 2), (5, 2), (5, 3), (4, 4), (3, 1)])
def test_every_decryption_set_of_size_at_least_t_decrypts(n, t):
    cc, shares, ciphertext, expected = deployment(n, t)
    points = sorted(shares)
    for size in range(t, n + 1):
        for decryption_set in itertools.combinations(points, size):
            assert threshold_decrypt(cc, shares, ciphertext, decryption_set) == expected, (
                decryption_set
            )


def test_minority_threshold_is_supported():
    # ShareKeys requires t > n/2; the module's own sharing does not.
    cc, shares, ciphertext, expected = deployment(5, 2)
    assert threshold_decrypt(cc, shares, ciphertext, (2, 5)) == expected


def test_fewer_than_t_shares_do_not_decrypt():
    cc, shares, ciphertext, expected = deployment(5, 3)
    for decryption_set in itertools.combinations(sorted(shares), 2):
        assert threshold_decrypt(cc, shares, ciphertext, decryption_set) != expected


def test_partials_scaled_for_another_set_do_not_decrypt():
    cc, shares, ciphertext, expected = deployment(4, 2)
    # Members {1, 2} each scaled with the coefficients of S' = {1, 2, 3}.
    assert threshold_decrypt(cc, shares, ciphertext, (1, 2), scale_for=(1, 2, 3)) != expected
    # Unscaled shares (lambda = 1) do not decrypt either.
    partials = []
    for position, point in enumerate((1, 2)):
        key = deserialize(shares[point])
        method = cc.MultipartyDecryptLead if position == 0 else cc.MultipartyDecryptMain
        partials.append(method([ciphertext], key)[0])
    plaintext = cc.MultipartyDecryptFusion(partials)
    plaintext.SetLength(BATCH)
    assert list(plaintext.GetPackedValue()[:BATCH]) != expected


def test_single_key_round_trip_and_share_independence():
    cc = context(2)
    pair = cc.KeyGen()
    secret = serialize(pair.secretKey)
    shares = bfv_shamir.share_key(secret, [1, 2, 3, 4, 5], 3)
    assert set(shares) == {1, 2, 3, 4, 5}
    assert all(share != secret for share in shares.values())
    ciphertext = cc.Encrypt(pair.publicKey, cc.MakePackedPlaintext(MESSAGES[1]))
    for decryption_set in ((1, 2, 3), (2, 4, 5), (1, 3, 4, 5)):
        recovered = bfv_shamir.add_keys(
            bfv_shamir.lagrange_scale(shares[point], point, decryption_set)
            for point in decryption_set
        )
        plaintext = cc.Decrypt(ciphertext, deserialize(recovered))
        plaintext.SetLength(BATCH)
        assert list(plaintext.GetPackedValue()[:BATCH]) == MESSAGES[1]
    # Two fresh sharings of the same key use independent randomness.
    again = bfv_shamir.share_key(secret, [1, 2, 3, 4, 5], 3)
    assert again[1] != shares[1]


def test_lagrange_coefficients_match_the_formula():
    cc, shares, _, _ = deployment(4, 2)
    key = shares[1]
    for point, decryption_set in ((1, (1, 3)), (3, (1, 3)), (2, (1, 2, 4))):
        expected = []
        for q in bfv_shamir.moduli(key):
            value = 1
            for other in decryption_set:
                if other != point:
                    value = value * other * pow(other - point, -1, q) % q
            expected.append(value)
        assert bfv_shamir.lagrange_coefficients(key, point, decryption_set) == expected
    # Over S the coefficients interpolate the constant term: sum lambda_j = 1.
    for q_index, q in enumerate(bfv_shamir.moduli(key)):
        total = sum(
            bfv_shamir.lagrange_coefficients(key, point, (1, 2, 4))[q_index]
            for point in (1, 2, 4)
        )
        assert total % q == 1


@pytest.mark.parametrize(
    "call, message",
    [
        (lambda key: bfv_shamir.share_key(key, [0, 1, 2], 2), "point 0"),
        (lambda key: bfv_shamir.share_key(key, [1, 1, 2], 2), "duplicate"),
        (lambda key: bfv_shamir.share_key(key, [1, 2, 3], 0), "threshold"),
        (lambda key: bfv_shamir.share_key(key, [1, 2, 3], 4), "threshold"),
        (lambda key: bfv_shamir.share_key(key, [1, 2**62], 2), "below every RNS modulus"),
        (lambda key: bfv_shamir.lagrange_scale(key, 4, [1, 2, 3]), "not a member"),
        (lambda key: bfv_shamir.lagrange_scale(key, 1, [1, 1]), "duplicate"),
        (lambda key: bfv_shamir.add_keys([]), "at least one"),
        (lambda key: bfv_shamir.add_keys([key, b"garbage"]), "deserialize"),
    ],
)
def test_invalid_inputs_are_rejected(call, message):
    cc = context(2)
    key = serialize(cc.KeyGen().secretKey)
    with pytest.raises(ProtocolViolation, match=message):
        call(key)


def test_keys_from_different_contexts_cannot_be_added():
    first = serialize(context(2).KeyGen().secretKey)
    other_parameters = openfhe.CCParamsBFVRNS()
    other_parameters.SetPlaintextModulus(65537)
    other_parameters.SetMultiplicativeDepth(0)
    other_parameters.SetMultipartyMode(openfhe.NOISE_FLOODING_MULTIPARTY)
    other = openfhe.GenCryptoContext(other_parameters)
    other.Enable(openfhe.PKE)
    second = serialize(other.KeyGen().secretKey)
    with pytest.raises(ProtocolViolation, match="different crypto contexts|different RNS moduli"):
        bfv_shamir.add_keys([first, second])
