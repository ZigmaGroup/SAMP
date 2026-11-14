"""Abstract SAMP round state machine.

This module enforces transcript order, identity-set equality, digest binding,
public range checks, aborts, and fresh-round retries. Cryptographic signature,
proof, and final projection checks are delegated to ``StateMachineBackend``.
Bulletin-board, beacon, DKG, threshold-decryption, and joint-proof services
are external backend dependencies.
"""

from __future__ import annotations

import secrets
import unicodedata
from dataclasses import dataclass, field
from enum import Enum
from types import MappingProxyType
from typing import Callable, Mapping, Protocol, Sequence

from real_threshold.protocol import ProtocolViolation, domain_hash


ZERO_DIGEST = bytes(32)


class Stage(str, Enum):
    EPOCH_SETUP = "epoch-setup"
    READINESS_OPEN = "readiness-open"
    ROSTER_FIXED = "roster-fixed"
    COMMITMENTS_FIXED = "commitments-fixed"
    UPLOADS_FIXED = "uploads-fixed"
    DECRYPTION_AUTHORIZED = "decryption-authorized"
    AGGREGATE_OFFSETS_FIXED = "aggregate-offsets-fixed"
    CANDIDATE_FIXED = "candidate-fixed"
    BEACON_FIXED = "beacon-fixed"
    TAGS_FIXED = "tags-fixed"
    ACCEPTED = "accepted"
    ABORTED = "aborted"


def _frame(value: bytes) -> bytes:
    return len(value).to_bytes(8, "big") + value


def _text(value: str) -> bytes:
    if (
        not isinstance(value, str)
        or not value
        or unicodedata.normalize("NFC", value) != value
    ):
        raise ProtocolViolation("text fields must be nonempty canonical UTF-8")
    return _frame(value.encode("utf-8"))


def _u64(value: int) -> bytes:
    if (
        not isinstance(value, int)
        or isinstance(value, bool)
        or not 0 <= value < (1 << 64)
    ):
        raise ProtocolViolation("integer must be a canonical uint64")
    return value.to_bytes(8, "big")


def _integer(value: int) -> bytes:
    if not isinstance(value, int) or isinstance(value, bool):
        raise ProtocolViolation("integer fields must use the integer type")
    sign = b"\x01" if value < 0 else b"\x00"
    magnitude = abs(value)
    width = max(1, (magnitude.bit_length() + 7) // 8)
    return sign + _frame(magnitude.to_bytes(width, "big"))


def _bytes(value: bytes, name: str, *, digest: bool = False) -> bytes:
    if not isinstance(value, bytes) or not value:
        raise ProtocolViolation(f"{name} must be nonempty bytes")
    if digest and len(value) != 32:
        raise ProtocolViolation(f"{name} must be exactly 32 bytes")
    return _frame(value)


def _sequence(values: Sequence[bytes]) -> bytes:
    return _u64(len(values)) + b"".join(_frame(value) for value in values)


def _record_digest(domain: str, payload: bytes) -> bytes:
    return domain_hash(domain, payload)


@dataclass(frozen=True)
class EpochParameters:
    protocol_version: str
    setup_epoch_id: bytes
    server_id: str
    beacon_id: str
    registered_clients: tuple[str, ...]
    key_holders: tuple[str, ...]
    threshold: int
    roster_capacity: int
    update_dimension: int
    signed_bits: int
    projections: int
    verification_modulus: int
    backend_id: str
    public_key_digest: bytes
    encoding_parameters_digest: bytes
    proof_parameters_digest: bytes

    def validate(self) -> None:
        _text(self.protocol_version)
        _bytes(self.setup_epoch_id, "setup_epoch_id", digest=True)
        _text(self.server_id)
        _text(self.beacon_id)
        _text(self.backend_id)
        _bytes(self.public_key_digest, "public_key_digest", digest=True)
        _bytes(
            self.encoding_parameters_digest,
            "encoding_parameters_digest",
            digest=True,
        )
        _bytes(self.proof_parameters_digest, "proof_parameters_digest", digest=True)
        if not self.registered_clients:
            raise ProtocolViolation("an epoch requires registered clients")
        if len(set(self.registered_clients)) != len(self.registered_clients):
            raise ProtocolViolation("registered client identities must be unique")
        if len(set(self.key_holders)) != len(self.key_holders):
            raise ProtocolViolation("key-holder identities must be unique")
        if not set(self.key_holders).issubset(self.registered_clients):
            raise ProtocolViolation("key holders must be registered clients")
        if not 1 <= self.threshold <= len(self.key_holders):
            raise ProtocolViolation("threshold must fit the key-holder set")
        if not self.threshold <= self.roster_capacity <= len(self.registered_clients):
            raise ProtocolViolation("roster capacity must fit registered clients")
        if self.update_dimension < 1 or self.signed_bits < 2 or self.projections < 1:
            raise ProtocolViolation("dimension, signed bits, and projections must be positive")
        if self.verification_modulus <= 2:
            raise ProtocolViolation("verification modulus must exceed two")
        delta = (1 << (self.signed_bits - 1)) - 1
        if 2 * self.roster_capacity * delta >= self.verification_modulus:
            raise ProtocolViolation("aggregate range does not fit verification modulus")

    @property
    def payload(self) -> bytes:
        self.validate()
        return b"".join(
            (
                _text(self.protocol_version),
                _bytes(self.setup_epoch_id, "setup_epoch_id", digest=True),
                _text(self.server_id),
                _text(self.beacon_id),
                _sequence([_text(item) for item in self.registered_clients]),
                _sequence([_text(item) for item in self.key_holders]),
                _u64(self.threshold),
                _u64(self.roster_capacity),
                _u64(self.update_dimension),
                _u64(self.signed_bits),
                _u64(self.projections),
                _integer(self.verification_modulus),
                _text(self.backend_id),
                _bytes(self.public_key_digest, "public_key_digest", digest=True),
                _bytes(
                    self.encoding_parameters_digest,
                    "encoding_parameters_digest",
                    digest=True,
                ),
                _bytes(
                    self.proof_parameters_digest,
                    "proof_parameters_digest",
                    digest=True,
                ),
            )
        )

    @property
    def digest(self) -> bytes:
        return _record_digest("SAMP-EPOCH-PARAMETERS-V1", self.payload)


class ContextRecord(Protocol):
    setup_epoch_id: bytes
    round_id: int

    @property
    def payload(self) -> bytes: ...


@dataclass(frozen=True)
class ReadinessRecord:
    setup_epoch_id: bytes
    round_id: int
    client_id: str
    ready: bool
    signature: bytes

    @property
    def payload(self) -> bytes:
        return b"".join(
            (
                _bytes(self.setup_epoch_id, "setup_epoch_id", digest=True),
                _u64(self.round_id),
                _text(self.client_id),
                b"\x01" if self.ready else b"\x00",
            )
        )


@dataclass(frozen=True)
class CommitmentRecord:
    setup_epoch_id: bytes
    round_id: int
    client_id: str
    commitment: bytes
    signature: bytes

    @property
    def payload(self) -> bytes:
        return b"".join(
            (
                _bytes(self.setup_epoch_id, "setup_epoch_id", digest=True),
                _u64(self.round_id),
                _text(self.client_id),
                _bytes(self.commitment, "commitment"),
            )
        )

    @property
    def commitment_digest(self) -> bytes:
        return domain_hash("SAMP-COMMITMENT-V1", self.commitment)


@dataclass(frozen=True)
class UploadRecord:
    setup_epoch_id: bytes
    round_id: int
    client_id: str
    commitment_manifest_digest: bytes
    commitment_digest: bytes
    ciphertext: bytes
    private_offset_bundle_digest: bytes
    proof: bytes
    signature: bytes

    @property
    def payload(self) -> bytes:
        return b"".join(
            (
                _bytes(self.setup_epoch_id, "setup_epoch_id", digest=True),
                _u64(self.round_id),
                _text(self.client_id),
                _bytes(
                    self.commitment_manifest_digest,
                    "commitment_manifest_digest",
                    digest=True,
                ),
                _bytes(self.commitment_digest, "commitment_digest", digest=True),
                _bytes(self.ciphertext, "ciphertext"),
                _bytes(
                    self.private_offset_bundle_digest,
                    "private_offset_bundle_digest",
                    digest=True,
                ),
                _bytes(self.proof, "upload proof"),
            )
        )


@dataclass(frozen=True)
class OffsetRecord:
    setup_epoch_id: bytes
    round_id: int
    client_id: str
    authorization_digest: bytes
    offsets: tuple[int, ...]
    proof: bytes
    signature: bytes

    @property
    def payload(self) -> bytes:
        return b"".join(
            (
                _bytes(self.setup_epoch_id, "setup_epoch_id", digest=True),
                _u64(self.round_id),
                _text(self.client_id),
                _bytes(self.authorization_digest, "authorization_digest", digest=True),
                _sequence([_integer(value) for value in self.offsets]),
                _bytes(self.proof, "offset proof"),
            )
        )


@dataclass(frozen=True)
class PartialDecryptionRecord:
    setup_epoch_id: bytes
    round_id: int
    key_holder_id: str
    authorization_digest: bytes
    partial_decryption: bytes
    validity_proof: bytes
    signature: bytes

    @property
    def payload(self) -> bytes:
        return b"".join(
            (
                _bytes(self.setup_epoch_id, "setup_epoch_id", digest=True),
                _u64(self.round_id),
                _text(self.key_holder_id),
                _bytes(self.authorization_digest, "authorization_digest", digest=True),
                _bytes(self.partial_decryption, "partial decryption"),
                _bytes(self.validity_proof, "partial-decryption validity proof"),
            )
        )


@dataclass(frozen=True)
class CandidateRecord:
    setup_epoch_id: bytes
    round_id: int
    signer_id: str
    authorization_digest: bytes
    decryption_share_ids: tuple[str, ...]
    candidate: tuple[int, ...]
    signature: bytes

    @property
    def payload(self) -> bytes:
        return b"".join(
            (
                _bytes(self.setup_epoch_id, "setup_epoch_id", digest=True),
                _u64(self.round_id),
                _text(self.signer_id),
                _bytes(self.authorization_digest, "authorization_digest", digest=True),
                _sequence([_text(item) for item in self.decryption_share_ids]),
                _sequence([_integer(value) for value in self.candidate]),
            )
        )


@dataclass(frozen=True)
class BeaconRecord:
    setup_epoch_id: bytes
    round_id: int
    signer_id: str
    candidate_digest: bytes
    output: bytes
    signature: bytes

    @property
    def payload(self) -> bytes:
        return b"".join(
            (
                _bytes(self.setup_epoch_id, "setup_epoch_id", digest=True),
                _u64(self.round_id),
                _text(self.signer_id),
                _bytes(self.candidate_digest, "candidate_digest", digest=True),
                _bytes(self.output, "beacon output"),
            )
        )


@dataclass(frozen=True)
class TagRecord:
    setup_epoch_id: bytes
    round_id: int
    client_id: str
    candidate_digest: bytes
    beacon_digest: bytes
    tags: tuple[int, ...]
    proof: bytes
    signature: bytes

    @property
    def payload(self) -> bytes:
        return b"".join(
            (
                _bytes(self.setup_epoch_id, "setup_epoch_id", digest=True),
                _u64(self.round_id),
                _text(self.client_id),
                _bytes(self.candidate_digest, "candidate_digest", digest=True),
                _bytes(self.beacon_digest, "beacon_digest", digest=True),
                _sequence([_integer(value) for value in self.tags]),
                _bytes(self.proof, "tag proof"),
            )
        )


class StateMachineBackend(Protocol):
    """Abstract verification boundary; no implementation is supplied here."""

    def verify_signature(
        self, signer_id: str, domain: str, payload: bytes, signature: bytes
    ) -> bool: ...

    def verify_upload(
        self, record: UploadRecord, commitment: CommitmentRecord
    ) -> bool: ...

    def verify_offset(
        self, record: OffsetRecord, commitments: Sequence[CommitmentRecord]
    ) -> bool: ...

    def verify_partial_decryption(
        self, record: PartialDecryptionRecord, aggregate_ciphertext: bytes
    ) -> bool: ...

    def verify_tag(
        self,
        record: TagRecord,
        commitment: CommitmentRecord,
        candidate: CandidateRecord,
        beacon: BeaconRecord,
    ) -> bool: ...

    def verify_final(
        self,
        candidate: CandidateRecord,
        beacon: BeaconRecord,
        offsets: Sequence[OffsetRecord],
        tags: Sequence[TagRecord],
    ) -> bool: ...


@dataclass(frozen=True)
class StageSnapshot:
    stage: Stage
    previous_digest: bytes
    payload_digest: bytes
    digest: bytes


@dataclass
class SampRoundStateMachine:
    parameters: EpochParameters
    round_id: int
    backend: StateMachineBackend
    require_stage_certificates: bool = False
    stage: Stage = field(init=False)
    history: list[StageSnapshot] = field(init=False, default_factory=list)
    readiness: Mapping[str, ReadinessRecord] = field(init=False, default_factory=dict)
    roster: tuple[str, ...] = field(init=False, default=())
    commitments: Mapping[str, CommitmentRecord] = field(init=False, default_factory=dict)
    uploads: Mapping[str, UploadRecord] = field(init=False, default_factory=dict)
    aggregate_ciphertext: bytes | None = field(init=False, default=None)
    authorization_digest: bytes | None = field(init=False, default=None)
    partial_decryptions: Mapping[str, PartialDecryptionRecord] = field(
        init=False, default_factory=dict
    )
    offsets: Mapping[str, OffsetRecord] = field(init=False, default_factory=dict)
    candidate: CandidateRecord | None = field(init=False, default=None)
    beacon: BeaconRecord | None = field(init=False, default=None)
    tags: Mapping[str, TagRecord] = field(init=False, default_factory=dict)
    abort_reason: str | None = field(init=False, default=None)
    _stage_certificates: dict[Stage, bytes] = field(
        init=False, default_factory=dict, repr=False
    )

    def __post_init__(self) -> None:
        self.parameters.validate()
        _u64(self.round_id)
        self.stage = Stage.EPOCH_SETUP
        self._append(Stage.EPOCH_SETUP, self.parameters.payload)

    @property
    def head(self) -> bytes:
        return self.history[-1].digest

    @property
    def stage_certificates(self) -> Mapping[Stage, bytes]:
        return MappingProxyType(dict(self._stage_certificates))

    @property
    def commitment_manifest_digest(self) -> bytes:
        return self._snapshot(Stage.COMMITMENTS_FIXED).digest

    @property
    def candidate_digest(self) -> bytes:
        return self._snapshot(Stage.CANDIDATE_FIXED).digest

    @property
    def beacon_digest(self) -> bytes:
        return self._snapshot(Stage.BEACON_FIXED).digest

    def _snapshot(self, stage: Stage) -> StageSnapshot:
        for item in self.history:
            if item.stage == stage:
                return item
        raise ProtocolViolation(f"stage has not been fixed: {stage.value}")

    def _append(self, stage: Stage, payload: bytes) -> None:
        previous = self.history[-1].digest if self.history else ZERO_DIGEST
        payload_digest = domain_hash("SAMP-STAGE-PAYLOAD-V1", payload)
        digest = domain_hash(
            "SAMP-STAGE-SNAPSHOT-V1",
            self.parameters.setup_epoch_id,
            _u64(self.round_id),
            stage.value.encode("ascii"),
            previous,
            payload_digest,
        )
        self.history.append(StageSnapshot(stage, previous, payload_digest, digest))
        self.stage = stage

    def _require_stage(self, expected: Stage) -> None:
        if self.stage != expected:
            raise ProtocolViolation(
                f"expected stage {expected.value}, found {self.stage.value}"
            )
        if self.require_stage_certificates and expected not in self._stage_certificates:
            raise ProtocolViolation(
                f"stage lacks a quorum certificate: {expected.value}"
            )

    def certify_current_stage(self, certificate_digest: bytes) -> None:
        _bytes(certificate_digest, "stage certificate digest", digest=True)
        existing = self._stage_certificates.get(self.stage)
        if existing is not None and existing != certificate_digest:
            raise ProtocolViolation("stage already has a different certificate")
        self._stage_certificates[self.stage] = certificate_digest

    def _context(self, record: ContextRecord) -> None:
        if record.setup_epoch_id != self.parameters.setup_epoch_id:
            raise ProtocolViolation("record setup epoch mismatch")
        if record.round_id != self.round_id:
            raise ProtocolViolation("record round mismatch")

    def _signature(
        self, signer_id: str, domain: str, payload: bytes, signature: bytes
    ) -> None:
        if not self.backend.verify_signature(signer_id, domain, payload, signature):
            raise ProtocolViolation(f"invalid {domain} signature from {signer_id}")

    def open_readiness(self) -> None:
        self._require_stage(Stage.EPOCH_SETUP)
        self._append(Stage.READINESS_OPEN, b"SAMP-READINESS-OPEN-V1")

    def post_readiness(self, record: ReadinessRecord) -> None:
        self._require_stage(Stage.READINESS_OPEN)
        self._context(record)
        if record.client_id not in self.parameters.registered_clients:
            raise ProtocolViolation("readiness identity is not registered")
        self._signature(
            record.client_id, "SAMP-READINESS-V1", record.payload, record.signature
        )
        self.readiness[record.client_id] = record

    def fix_roster(self, ordered_client_ids: Sequence[str]) -> None:
        self._require_stage(Stage.READINESS_OPEN)
        roster = tuple(ordered_client_ids)
        if len(set(roster)) != len(roster):
            raise ProtocolViolation("roster identities must be unique")
        if not self.parameters.threshold <= len(roster) <= self.parameters.roster_capacity:
            raise ProtocolViolation("roster size is outside epoch bounds")
        for client_id in roster:
            record = self.readiness.get(client_id)
            if record is None or not record.ready:
                raise ProtocolViolation(f"client is not ready: {client_id}")
        readiness_digests = [
            _record_digest("SAMP-READINESS-RECORD-V1", self.readiness[item].payload)
            for item in roster
        ]
        self.roster = roster
        self.readiness = MappingProxyType(dict(self.readiness))
        self._append(
            Stage.ROSTER_FIXED,
            _sequence([_text(item) for item in roster]) + _sequence(readiness_digests),
        )

    def fix_commitments(self, records: Sequence[CommitmentRecord]) -> None:
        self._require_stage(Stage.ROSTER_FIXED)
        by_id = self._exact_roster(records)
        for client_id, record in by_id.items():
            self._signature(
                client_id, "SAMP-COMMITMENT-RECORD-V1", record.payload, record.signature
            )
        self.commitments = MappingProxyType(dict(by_id))
        ordered = [
            _record_digest("SAMP-COMMITMENT-RECORD-V1", by_id[item].payload)
            for item in self.roster
        ]
        self._append(Stage.COMMITMENTS_FIXED, _sequence(ordered))

    def fix_uploads(
        self,
        records: Sequence[UploadRecord],
        proposed_aggregate: bytes,
        aggregate: Callable[[Sequence[bytes]], bytes],
    ) -> None:
        self._require_stage(Stage.COMMITMENTS_FIXED)
        _bytes(proposed_aggregate, "aggregate ciphertext")
        by_id = self._exact_roster(records)
        for client_id, record in by_id.items():
            commitment = self.commitments[client_id]
            if record.commitment_manifest_digest != self.commitment_manifest_digest:
                raise ProtocolViolation("upload commitment-manifest digest mismatch")
            if record.commitment_digest != commitment.commitment_digest:
                raise ProtocolViolation("upload commitment digest mismatch")
            self._signature(
                client_id, "SAMP-UPLOAD-RECORD-V1", record.payload, record.signature
            )
            if not self.backend.verify_upload(record, commitment):
                raise ProtocolViolation(f"invalid upload proof from {client_id}")
        recomputed = aggregate([by_id[item].ciphertext for item in self.roster])
        if not secrets.compare_digest(recomputed, proposed_aggregate):
            raise ProtocolViolation("aggregate is not the exact roster ciphertext sum")
        self.uploads = MappingProxyType(dict(by_id))
        self.aggregate_ciphertext = proposed_aggregate
        ordered = [
            _record_digest("SAMP-UPLOAD-RECORD-V1", by_id[item].payload)
            for item in self.roster
        ]
        self._append(
            Stage.UPLOADS_FIXED,
            _sequence(ordered) + _frame(proposed_aggregate),
        )

    @property
    def expected_authorization_digest(self) -> bytes:
        self._require_stage(Stage.UPLOADS_FIXED)
        if self.aggregate_ciphertext is None:
            raise ProtocolViolation("aggregate ciphertext is unavailable")
        return domain_hash(
            "SAMP-AUTHORIZED-CIPHERTEXT-V1",
            self.head,
            self.aggregate_ciphertext,
        )

    def authorize_decryption(
        self, records: Sequence[PartialDecryptionRecord]
    ) -> bytes:
        self._require_stage(Stage.UPLOADS_FIXED)
        if self.aggregate_ciphertext is None:
            raise ProtocolViolation("aggregate ciphertext is unavailable")
        authorization = self.expected_authorization_digest
        by_id: dict[str, PartialDecryptionRecord] = {}
        for record in records:
            self._context(record)
            if record.key_holder_id in by_id:
                raise ProtocolViolation("duplicate partial-decryption identity")
            if record.key_holder_id not in self.parameters.key_holders:
                raise ProtocolViolation("unknown partial-decryption identity")
            if record.authorization_digest != authorization:
                raise ProtocolViolation("partial decryption authorization mismatch")
            self._signature(
                record.key_holder_id,
                "SAMP-PARTIAL-DECRYPTION-V1",
                record.payload,
                record.signature,
            )
            if not self.backend.verify_partial_decryption(
                record, self.aggregate_ciphertext
            ):
                raise ProtocolViolation(
                    f"invalid partial decryption from {record.key_holder_id}"
                )
            by_id[record.key_holder_id] = record
        if len(by_id) < self.parameters.threshold:
            raise ProtocolViolation("fewer than threshold partial decryptions")
        self.authorization_digest = authorization
        self.partial_decryptions = MappingProxyType(dict(by_id))
        ordered = [
            _record_digest("SAMP-PARTIAL-DECRYPTION-V1", by_id[item].payload)
            for item in sorted(by_id)
        ]
        self._append(
            Stage.DECRYPTION_AUTHORIZED,
            _sequence(ordered) + _frame(authorization),
        )
        return authorization

    def fix_aggregate_offsets(self, records: Sequence[OffsetRecord]) -> None:
        self._require_stage(Stage.DECRYPTION_AUTHORIZED)
        if self.authorization_digest is None:
            raise ProtocolViolation("authorized ciphertext digest is unavailable")
        by_id = self._unique_records(records)
        if len(by_id) < self.parameters.threshold:
            raise ProtocolViolation("fewer than threshold aggregate-offset records")
        if not set(by_id).issubset(self.roster):
            raise ProtocolViolation("aggregate-offset identity is outside the roster")
        commitments = [self.commitments[item] for item in self.roster]
        for client_id, record in by_id.items():
            if record.authorization_digest != self.authorization_digest:
                raise ProtocolViolation("aggregate-offset authorization mismatch")
            if len(record.offsets) != self.parameters.projections:
                raise ProtocolViolation("aggregate-offset projection count mismatch")
            if any(
                not isinstance(value, int)
                or isinstance(value, bool)
                or value < 0
                or value >= self.parameters.verification_modulus
                for value in record.offsets
            ):
                raise ProtocolViolation("noncanonical aggregate-offset field element")
            self._signature(
                client_id, "SAMP-OFFSET-RECORD-V1", record.payload, record.signature
            )
            if not self.backend.verify_offset(record, commitments):
                raise ProtocolViolation(f"invalid aggregate-offset proof from {client_id}")
        self.offsets = MappingProxyType(dict(by_id))
        ordered = [
            _record_digest("SAMP-OFFSET-RECORD-V1", by_id[item].payload)
            for item in sorted(by_id)
        ]
        self._append(Stage.AGGREGATE_OFFSETS_FIXED, _sequence(ordered))

    def fix_candidate(self, record: CandidateRecord) -> None:
        self._require_stage(Stage.AGGREGATE_OFFSETS_FIXED)
        self._context(record)
        if record.signer_id != self.parameters.server_id:
            raise ProtocolViolation("candidate signer is not the registered server")
        if record.authorization_digest != self.authorization_digest:
            raise ProtocolViolation("candidate authorization digest mismatch")
        if len(set(record.decryption_share_ids)) != len(record.decryption_share_ids):
            raise ProtocolViolation("decryption-share identities must be unique")
        if len(record.decryption_share_ids) < self.parameters.threshold:
            raise ProtocolViolation("candidate has fewer than threshold decryption shares")
        if not set(record.decryption_share_ids).issubset(self.partial_decryptions):
            raise ProtocolViolation("candidate uses an unaccepted decryption share")
        if len(record.candidate) != self.parameters.update_dimension:
            raise ProtocolViolation("candidate dimension mismatch")
        delta = (1 << (self.parameters.signed_bits - 1)) - 1
        bound = len(self.roster) * delta
        if any(
            not isinstance(value, int)
            or isinstance(value, bool)
            or value < -bound
            or value > bound
            for value in record.candidate
        ):
            raise ProtocolViolation("candidate is outside the public aggregate range")
        self._signature(
            record.signer_id, "SAMP-CANDIDATE-RECORD-V1", record.payload, record.signature
        )
        self.candidate = record
        self._append(
            Stage.CANDIDATE_FIXED,
            _record_digest("SAMP-CANDIDATE-RECORD-V1", record.payload),
        )

    def fix_beacon(self, record: BeaconRecord) -> None:
        self._require_stage(Stage.CANDIDATE_FIXED)
        self._context(record)
        if record.signer_id != self.parameters.beacon_id:
            raise ProtocolViolation("beacon signer is not the configured beacon")
        if record.candidate_digest != self.candidate_digest:
            raise ProtocolViolation("beacon is not bound to the fixed candidate")
        self._signature(
            record.signer_id, "SAMP-BEACON-RECORD-V1", record.payload, record.signature
        )
        self.beacon = record
        self._append(
            Stage.BEACON_FIXED,
            _record_digest("SAMP-BEACON-RECORD-V1", record.payload),
        )

    def fix_tags(self, records: Sequence[TagRecord]) -> None:
        self._require_stage(Stage.BEACON_FIXED)
        if self.candidate is None or self.beacon is None:
            raise ProtocolViolation("candidate or beacon is unavailable")
        by_id = self._exact_roster(records)
        for client_id, record in by_id.items():
            if record.candidate_digest != self.candidate_digest:
                raise ProtocolViolation("tag candidate digest mismatch")
            if record.beacon_digest != self.beacon_digest:
                raise ProtocolViolation("tag beacon digest mismatch")
            if len(record.tags) != self.parameters.projections:
                raise ProtocolViolation("tag projection count mismatch")
            if any(
                not isinstance(value, int)
                or isinstance(value, bool)
                or value < 0
                or value >= self.parameters.verification_modulus
                for value in record.tags
            ):
                raise ProtocolViolation("noncanonical tag field element")
            self._signature(
                client_id, "SAMP-TAG-RECORD-V1", record.payload, record.signature
            )
            if not self.backend.verify_tag(
                record,
                self.commitments[client_id],
                self.candidate,
                self.beacon,
            ):
                raise ProtocolViolation(f"invalid tag proof from {client_id}")
        self.tags = MappingProxyType(dict(by_id))
        ordered = [
            _record_digest("SAMP-TAG-RECORD-V1", by_id[item].payload)
            for item in self.roster
        ]
        self._append(Stage.TAGS_FIXED, _sequence(ordered))

    def accept(self) -> None:
        self._require_stage(Stage.TAGS_FIXED)
        if self.candidate is None or self.beacon is None:
            raise ProtocolViolation("candidate or beacon is unavailable")
        offsets = [self.offsets[item] for item in sorted(self.offsets)]
        tags = [self.tags[item] for item in self.roster]
        if not self.backend.verify_final(self.candidate, self.beacon, offsets, tags):
            raise ProtocolViolation("final projection verification failed")
        self._append(Stage.ACCEPTED, self.head)

    def abort(self, reason_code: str) -> None:
        if self.stage in (Stage.ACCEPTED, Stage.ABORTED):
            raise ProtocolViolation("terminal rounds cannot transition to aborted")
        if not reason_code or not reason_code.isascii():
            raise ProtocolViolation("abort reason must be a nonempty public ASCII code")
        self.abort_reason = reason_code
        self._append(Stage.ABORTED, _text(reason_code))

    def retry(self, new_round_id: int) -> "SampRoundStateMachine":
        self._require_stage(Stage.ABORTED)
        if new_round_id == self.round_id:
            raise ProtocolViolation("retry requires a fresh round identifier")
        return SampRoundStateMachine(
            self.parameters,
            new_round_id,
            self.backend,
            require_stage_certificates=self.require_stage_certificates,
        )

    def _unique_records(self, records: Sequence[ContextRecord]) -> dict[str, object]:
        by_id: dict[str, object] = {}
        for record in records:
            self._context(record)
            client_id = getattr(record, "client_id", None)
            if not isinstance(client_id, str):
                raise ProtocolViolation("client record lacks an identity")
            if client_id in by_id:
                raise ProtocolViolation(f"duplicate record for {client_id}")
            by_id[client_id] = record
        return by_id

    def _exact_roster(self, records: Sequence[ContextRecord]) -> dict[str, object]:
        by_id = self._unique_records(records)
        if set(by_id) != set(self.roster):
            raise ProtocolViolation("record identity set does not equal the fixed roster")
        return by_id
