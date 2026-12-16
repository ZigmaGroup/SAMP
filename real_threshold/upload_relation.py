"""Typed scalar predicate for the SAMP upload-consistency relation.

The checker validates public-input and witness semantics and delegates
commitment and encryption equations to injected callables. Cryptographic
proofs are supplied through a separate joint backend interface.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Callable, Literal

from real_threshold.state_machine import (
    P1_PROJECTIONS,
    beaconless_challenge_space_suffices,
)


BackendId = Literal["SAMP-Paillier", "SAMP-BFV"]
CommitmentEquation = Callable[[bytes, bytes], bytes]
EncryptionEquation = Callable[[BackendId, bytes, int, bytes], bytes]


class RelationViolation(ValueError):
    """Raised when a scalar upload statement and witness are inconsistent."""


def _length_prefix(value: bytes) -> bytes:
    return len(value).to_bytes(8, "big") + value


def _unsigned(value: int) -> bytes:
    if value < 0:
        raise RelationViolation("expected a nonnegative integer")
    width = max(1, (value.bit_length() + 7) // 8)
    return _length_prefix(value.to_bytes(width, "big"))


def _signed(value: int) -> bytes:
    sign = b"\x01" if value < 0 else b"\x00"
    return sign + _unsigned(abs(value))


def _digest(domain: bytes, payload: bytes) -> bytes:
    h = hashlib.sha256()
    h.update(_length_prefix(domain))
    h.update(_length_prefix(payload))
    return h.digest()


def _require_digest(name: str, value: bytes) -> None:
    if not isinstance(value, bytes) or len(value) != 32:
        raise RelationViolation(f"{name} must be exactly 32 bytes")


def _require_nonempty_bytes(name: str, value: bytes) -> None:
    if not isinstance(value, bytes) or not value:
        raise RelationViolation(f"{name} must be nonempty bytes")


@dataclass(frozen=True)
class ScalarUploadParameters:
    """Public parameters needed by the scalar relation model.

    ``projections`` defaults to the P1 profile (s = 9) and, as in
    ``EpochParameters``, must satisfy ``verification_modulus^s > 2^255``.
    It is keyword-only so that the default can sit between required fields.
    """

    backend_id: BackendId
    signed_bits: int
    roster_capacity: int
    threshold: int
    projections: int = field(default=P1_PROJECTIONS, kw_only=True)
    verification_modulus: int
    plaintext_modulus: int

    def validate(self) -> None:
        if self.backend_id not in ("SAMP-Paillier", "SAMP-BFV"):
            raise RelationViolation("unsupported backend identifier")
        if self.signed_bits < 2:
            raise RelationViolation("signed_bits must be at least 2")
        if self.roster_capacity < 1:
            raise RelationViolation("roster_capacity must be positive")
        if not 1 <= self.threshold <= self.roster_capacity:
            raise RelationViolation("threshold must be in [1, roster_capacity]")
        if self.projections < 1:
            raise RelationViolation("projections must be positive")
        if self.verification_modulus <= 2:
            raise RelationViolation("verification_modulus must exceed 2")
        if self.plaintext_modulus <= 2:
            raise RelationViolation("plaintext_modulus must exceed 2")
        if not beaconless_challenge_space_suffices(
            self.verification_modulus, self.projections
        ):
            raise RelationViolation(
                "beaconless challenges require "
                "projections * log2(verification_modulus) > 255"
            )

        delta = (1 << (self.signed_bits - 1)) - 1
        if 2 * self.roster_capacity * delta >= self.verification_modulus:
            raise RelationViolation("aggregate signed range does not fit verification field")
        if self.backend_id == "SAMP-BFV" and (
            2 * self.roster_capacity * delta >= self.plaintext_modulus
        ):
            raise RelationViolation("aggregate signed range does not fit BFV plaintext modulus")

    @property
    def digest(self) -> bytes:
        self.validate()
        payload = b"".join(
            (
                _length_prefix(self.backend_id.encode("ascii")),
                _unsigned(self.signed_bits),
                _unsigned(self.roster_capacity),
                _unsigned(self.threshold),
                _unsigned(self.projections),
                _unsigned(self.verification_modulus),
                _unsigned(self.plaintext_modulus),
            )
        )
        return _digest(b"SAMP-SCALAR-UPLOAD-PARAMETERS-V1", payload)


@dataclass(frozen=True)
class ScalarUploadStatement:
    setup_epoch_id: bytes
    round_id: int
    client_id: bytes
    commitment_manifest_digest: bytes
    public_key_digest: bytes
    encoding_parameters_digest: bytes
    commitment: bytes
    ciphertext: bytes


@dataclass(frozen=True)
class ScalarUploadWitness:
    value: int
    offsets: tuple[int, ...]
    polynomials: tuple[tuple[int, ...], ...]
    commitment_randomness: bytes
    encryption_randomness: bytes


@dataclass(frozen=True)
class ScalarUploadCheck:
    encoded_plaintext: int
    committed_message_digest: bytes


def canonical_committed_message(
    statement: ScalarUploadStatement,
    witness: ScalarUploadWitness,
    parameters: ScalarUploadParameters,
) -> bytes:
    """Serialize the tuple represented by paper notation ``D_i``."""

    _require_digest("setup_epoch_id", statement.setup_epoch_id)
    if not 0 <= statement.round_id < (1 << 64):
        raise RelationViolation("round_id must be a canonical uint64")
    _require_nonempty_bytes("client_id", statement.client_id)

    if len(witness.offsets) != parameters.projections:
        raise RelationViolation("offset count does not match projections")
    if len(witness.polynomials) != parameters.projections:
        raise RelationViolation("polynomial count does not match projections")

    fields = [
        _length_prefix(b"SAMP-SCALAR-COMMITTED-MESSAGE-V1"),
        _length_prefix(statement.setup_epoch_id),
        statement.round_id.to_bytes(8, "big"),
        _length_prefix(statement.client_id),
        _signed(witness.value),
    ]
    for projection, (offset, coefficients) in enumerate(
        zip(witness.offsets, witness.polynomials)
    ):
        if not 0 <= offset < parameters.verification_modulus:
            raise RelationViolation(f"offset {projection} is not a canonical field element")
        if len(coefficients) != parameters.threshold:
            raise RelationViolation(
                f"polynomial {projection} must have exactly threshold coefficients"
            )
        for coefficient in coefficients:
            if not 0 <= coefficient < parameters.verification_modulus:
                raise RelationViolation(
                    f"polynomial {projection} contains a noncanonical coefficient"
                )
        if coefficients[0] != offset:
            raise RelationViolation(
                f"polynomial {projection} constant does not equal its offset"
            )
        fields.append(_unsigned(offset))
        fields.append(_unsigned(len(coefficients)))
        fields.extend(_unsigned(coefficient) for coefficient in coefficients)
    return b"".join(fields)


def encode_scalar(value: int, parameters: ScalarUploadParameters) -> int:
    """Return the canonical scalar encryption-domain representative."""

    delta = (1 << (parameters.signed_bits - 1)) - 1
    if not -delta <= value <= delta:
        raise RelationViolation("value is outside the canonical signed range")

    if parameters.backend_id == "SAMP-Paillier":
        encoded = value + delta
    elif parameters.backend_id == "SAMP-BFV":
        encoded = value % parameters.plaintext_modulus
    else:  # guarded by parameters.validate(), retained for local readability
        raise RelationViolation("unsupported backend identifier")

    if not 0 <= encoded < parameters.plaintext_modulus:
        raise RelationViolation("encoded plaintext is outside the plaintext modulus")
    return encoded


def verify_scalar_upload_relation(
    statement: ScalarUploadStatement,
    witness: ScalarUploadWitness,
    parameters: ScalarUploadParameters,
    commitment_equation: CommitmentEquation,
    encryption_equation: EncryptionEquation,
) -> ScalarUploadCheck:
    """Check one scalar instance of the upload relation.

    The injected callables evaluate the commitment and encryption equations
    used by the scalar relation.
    """

    parameters.validate()
    _require_digest("commitment_manifest_digest", statement.commitment_manifest_digest)
    _require_digest("public_key_digest", statement.public_key_digest)
    _require_digest("encoding_parameters_digest", statement.encoding_parameters_digest)
    _require_nonempty_bytes("commitment", statement.commitment)
    _require_nonempty_bytes("ciphertext", statement.ciphertext)
    _require_nonempty_bytes("commitment_randomness", witness.commitment_randomness)
    _require_nonempty_bytes("encryption_randomness", witness.encryption_randomness)

    if statement.encoding_parameters_digest != parameters.digest:
        raise RelationViolation("encoding parameter digest mismatch")

    encoded_plaintext = encode_scalar(witness.value, parameters)
    committed_message = canonical_committed_message(statement, witness, parameters)
    expected_commitment = commitment_equation(
        committed_message, witness.commitment_randomness
    )
    if expected_commitment != statement.commitment:
        raise RelationViolation("commitment does not bind the supplied witness")

    expected_ciphertext = encryption_equation(
        parameters.backend_id,
        statement.public_key_digest,
        encoded_plaintext,
        witness.encryption_randomness,
    )
    if expected_ciphertext != statement.ciphertext:
        raise RelationViolation("ciphertext does not encrypt the committed value")

    return ScalarUploadCheck(
        encoded_plaintext=encoded_plaintext,
        committed_message_digest=_digest(
            b"SAMP-SCALAR-COMMITTED-MESSAGE-DIGEST-V1", committed_message
        ),
    )
