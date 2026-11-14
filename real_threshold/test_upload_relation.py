from __future__ import annotations

import hashlib
from dataclasses import replace

import pytest

from real_threshold.upload_relation import (
    RelationViolation,
    ScalarUploadParameters,
    ScalarUploadStatement,
    ScalarUploadWitness,
    canonical_committed_message,
    verify_scalar_upload_relation,
)


def unsafe_test_commit(message: bytes, randomness: bytes) -> bytes:
    return hashlib.sha256(b"UNSAFE-TEST-COMMIT" + randomness + message).digest()


def unsafe_test_encrypt(
    backend_id: str, public_key_digest: bytes, plaintext: int, randomness: bytes
) -> bytes:
    payload = (
        backend_id.encode("ascii")
        + public_key_digest
        + plaintext.to_bytes(32, "big")
        + randomness
    )
    return hashlib.sha256(b"UNSAFE-TEST-ENCRYPT" + payload).digest()


def make_case(backend_id="SAMP-Paillier", value=-11):
    parameters = ScalarUploadParameters(
        backend_id=backend_id,
        signed_bits=16,
        roster_capacity=256,
        threshold=3,
        projections=5,
        verification_modulus=(1 << 31) - 1,
        plaintext_modulus=(1 << 40) - 87,
    )
    statement = ScalarUploadStatement(
        setup_epoch_id=b"e" * 32,
        round_id=7,
        client_id=b"client-4",
        commitment_manifest_digest=b"m" * 32,
        public_key_digest=b"k" * 32,
        encoding_parameters_digest=parameters.digest,
        commitment=b"pending",
        ciphertext=b"pending",
    )
    offsets = (3, 5, 7, 11, 13)
    witness = ScalarUploadWitness(
        value=value,
        offsets=offsets,
        polynomials=tuple(
            (offset, 17 + index, 29 + index)
            for index, offset in enumerate(offsets)
        ),
        commitment_randomness=b"commitment-randomness",
        encryption_randomness=b"encryption-randomness",
    )
    message = canonical_committed_message(statement, witness, parameters)
    if backend_id == "SAMP-Paillier":
        encoded = value + (1 << 15) - 1
    else:
        encoded = value % parameters.plaintext_modulus
    statement = replace(
        statement,
        commitment=unsafe_test_commit(message, witness.commitment_randomness),
        ciphertext=unsafe_test_encrypt(
            backend_id,
            statement.public_key_digest,
            encoded,
            witness.encryption_randomness,
        ),
    )
    return parameters, statement, witness


@pytest.mark.parametrize(
    ("backend_id", "value", "expected"),
    [
        ("SAMP-Paillier", -11, (1 << 15) - 1 - 11),
        ("SAMP-BFV", -11, (1 << 40) - 87 - 11),
    ],
)
def test_honest_scalar_upload_relation_accepts(backend_id, value, expected):
    parameters, statement, witness = make_case(backend_id, value)
    result = verify_scalar_upload_relation(
        statement, witness, parameters, unsafe_test_commit, unsafe_test_encrypt
    )
    assert result.encoded_plaintext == expected
    assert len(result.committed_message_digest) == 32


def test_rejects_out_of_range_value_before_ciphertext_check():
    parameters, statement, witness = make_case()
    witness = replace(witness, value=1 << 15)
    with pytest.raises(RelationViolation, match="canonical signed range"):
        verify_scalar_upload_relation(
            statement, witness, parameters, unsafe_test_commit, unsafe_test_encrypt
        )


def test_rejects_polynomial_with_wrong_constant():
    parameters, statement, witness = make_case()
    polynomials = list(witness.polynomials)
    polynomials[2] = (999, *polynomials[2][1:])
    witness = replace(witness, polynomials=tuple(polynomials))
    with pytest.raises(RelationViolation, match="constant does not equal"):
        verify_scalar_upload_relation(
            statement, witness, parameters, unsafe_test_commit, unsafe_test_encrypt
        )


def test_rejects_noncanonical_polynomial_coefficient():
    parameters, statement, witness = make_case()
    polynomials = list(witness.polynomials)
    polynomials[0] = (witness.offsets[0], parameters.verification_modulus, 1)
    witness = replace(witness, polynomials=tuple(polynomials))
    with pytest.raises(RelationViolation, match="noncanonical coefficient"):
        verify_scalar_upload_relation(
            statement, witness, parameters, unsafe_test_commit, unsafe_test_encrypt
        )


def test_rejects_commitment_replayed_under_another_identity():
    parameters, statement, witness = make_case()
    statement = replace(statement, client_id=b"client-5")
    with pytest.raises(RelationViolation, match="commitment does not bind"):
        verify_scalar_upload_relation(
            statement, witness, parameters, unsafe_test_commit, unsafe_test_encrypt
        )


def test_rejects_ciphertext_for_another_plaintext():
    parameters, statement, witness = make_case()
    wrong_ciphertext = unsafe_test_encrypt(
        parameters.backend_id,
        statement.public_key_digest,
        witness.value + (1 << 15),
        witness.encryption_randomness,
    )
    statement = replace(statement, ciphertext=wrong_ciphertext)
    with pytest.raises(RelationViolation, match="does not encrypt"):
        verify_scalar_upload_relation(
            statement, witness, parameters, unsafe_test_commit, unsafe_test_encrypt
        )


def test_rejects_different_encoding_parameters():
    parameters, statement, witness = make_case()
    statement = replace(statement, encoding_parameters_digest=b"x" * 32)
    with pytest.raises(RelationViolation, match="parameter digest mismatch"):
        verify_scalar_upload_relation(
            statement, witness, parameters, unsafe_test_commit, unsafe_test_encrypt
        )


def test_rejects_bfv_modulus_that_cannot_hold_aggregate_range():
    parameters, statement, witness = make_case("SAMP-BFV")
    parameters = replace(parameters, plaintext_modulus=65537)
    with pytest.raises(RelationViolation, match="does not fit BFV"):
        verify_scalar_upload_relation(
            statement, witness, parameters, unsafe_test_commit, unsafe_test_encrypt
        )
