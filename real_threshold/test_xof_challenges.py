"""XOF counter-mode challenge expansion with rejection sampling."""

from __future__ import annotations

import hashlib
from collections import Counter

import pytest

from real_threshold.protocol import (
    XOF_CHALLENGE_DOMAIN,
    ProtocolViolation,
    challenge_vectors,
    xof_challenge_vector,
    xof_challenge_vector_numpy,
    xof_challenge_vectors,
)
from real_threshold.state_machine import (
    P1_VERIFICATION_MODULUS,
    P2_VERIFICATION_MODULUS,
)

SEED = hashlib.sha256(b"xof-test-seed").digest()


def reference(seed, projection, dimension, modulus):
    """Word-by-word reference of the specification."""

    domain = XOF_CHALLENGE_DOMAIN.encode("ascii")
    parts = (
        seed,
        projection.to_bytes(8, "big"),
        dimension.to_bytes(8, "big"),
        modulus.to_bytes((modulus.bit_length() + 7) // 8, "big"),
    )
    message = len(domain).to_bytes(2, "big") + domain
    for part in parts:
        message += len(part).to_bytes(8, "big") + part
    bits = (modulus - 1).bit_length()
    width = (bits + 7) // 8
    stream = hashlib.shake_256(message).digest(width * (4 * dimension + 64))
    values = []
    offset = 0
    while len(values) < dimension:
        word = int.from_bytes(stream[offset : offset + width], "little") & ((1 << bits) - 1)
        offset += width
        if word < modulus:
            values.append(word)
    return values


@pytest.mark.parametrize(
    "modulus",
    [2, 3, 5, 251, 257, 65521, 2**24 + 43, P1_VERIFICATION_MODULUS, 2**61 - 1,
     2**127 - 1, P2_VERIFICATION_MODULUS],
)
def test_matches_word_by_word_reference(modulus):
    for projection in (0, 1, 8):
        assert xof_challenge_vector(SEED, projection, 300, modulus) == reference(
            SEED, projection, 300, modulus
        )


def test_domain_tag_is_new():
    assert XOF_CHALLENGE_DOMAIN == "SAMP-XOF-CHALLENGE-V1"


def test_rejection_sampling_keeps_values_below_modulus_and_is_uniform():
    # q = 5 needs 3 bits: words 5, 6, 7 must be rejected, not reduced mod q.
    values = xof_challenge_vector(SEED, 0, 50_000, 5)
    assert set(values) == {0, 1, 2, 3, 4}
    counts = Counter(values)
    expected = len(values) / 5
    chi_square = sum((counts[v] - expected) ** 2 / expected for v in range(5))
    assert chi_square < 20.0  # df = 4; p < 0.001 at 18.47
    # A modular reduction of 3-bit words would bias 0, 1, 2 to 2/8 vs 1/8.
    assert max(counts.values()) / min(counts.values()) < 1.1


def test_rejection_is_applied_for_p2_field():
    bits = (P2_VERIFICATION_MODULUS - 1).bit_length()
    values = xof_challenge_vector(SEED, 0, 2_000, P2_VERIFICATION_MODULUS)
    assert all(0 <= v < P2_VERIFICATION_MODULUS for v in values)
    # About 9.4% of 255-bit words exceed r, so the reference must have skipped some.
    assert bits == 255


def test_streams_are_separated_by_projection_seed_dimension_and_modulus():
    base = xof_challenge_vector(SEED, 0, 64, P1_VERIFICATION_MODULUS)
    assert base != xof_challenge_vector(SEED, 1, 64, P1_VERIFICATION_MODULUS)
    assert base != xof_challenge_vector(bytes(32), 0, 64, P1_VERIFICATION_MODULUS)
    assert base != xof_challenge_vector(SEED, 0, 65, P1_VERIFICATION_MODULUS)[:64]
    assert base != xof_challenge_vector(SEED, 0, 64, 2**61 - 1)
    vectors = xof_challenge_vectors(SEED, 3, 64, P1_VERIFICATION_MODULUS)
    assert vectors[0] == base and len({tuple(v) for v in vectors}) == 3


def test_differs_from_legacy_hash_to_field_challenges():
    assert xof_challenge_vectors(SEED, 2, 16, P1_VERIFICATION_MODULUS) != challenge_vectors(
        SEED, 2, 16, P1_VERIFICATION_MODULUS
    )


def test_edge_cases():
    assert xof_challenge_vector(SEED, 0, 0, P1_VERIFICATION_MODULUS) == []
    with pytest.raises(ProtocolViolation):
        xof_challenge_vector(SEED[:31], 0, 4, P1_VERIFICATION_MODULUS)
    with pytest.raises(ProtocolViolation):
        xof_challenge_vector(SEED, 0, 4, 1)


NUMPY_MODULI = [
    2, 3, 5, 251, 257, 65521, 2**24 + 43, 2**31 - 1, 2**40 - 87, 2**61 - 1,
    2**64 - 59, 2**64,
]


@pytest.mark.parametrize("modulus", NUMPY_MODULI)
@pytest.mark.parametrize("dimension", [0, 1, 300, 5_000])
def test_numpy_path_matches_python_reference_element_by_element(modulus, dimension):
    np = pytest.importorskip("numpy")
    for projection in (0, 3):
        fast = xof_challenge_vector_numpy(SEED, projection, dimension, modulus)
        reference_values = xof_challenge_vector(SEED, projection, dimension, modulus)
        assert isinstance(fast, np.ndarray) and fast.dtype == np.uint64
        assert fast.shape == (dimension,)
        assert [int(value) for value in fast] == reference_values


def test_numpy_path_matches_at_full_p1_dimension():
    np = pytest.importorskip("numpy")
    seed = hashlib.sha256(b"full-dimension").digest()
    fast = xof_challenge_vector_numpy(seed, 8, 472_756, P1_VERIFICATION_MODULUS)
    expected = np.array(
        xof_challenge_vector(seed, 8, 472_756, P1_VERIFICATION_MODULUS), dtype=np.uint64
    )
    assert np.array_equal(fast, expected)


def test_numpy_path_refuses_moduli_above_64_bits():
    pytest.importorskip("numpy")
    with pytest.raises(ProtocolViolation, match="<= 2\\^64"):
        xof_challenge_vector_numpy(SEED, 0, 4, P2_VERIFICATION_MODULUS)
    with pytest.raises(ProtocolViolation):
        xof_challenge_vector_numpy(SEED[:31], 0, 4, P1_VERIFICATION_MODULUS)
