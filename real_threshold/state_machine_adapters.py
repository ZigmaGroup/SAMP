"""Adapters for the abstract SAMP round state machine.

Ed25519 authenticates records and the single-process QuorumBoard certifies
stages. Unavailable cryptographic proof and final-consistency checks reject.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping, Sequence

from real_threshold.protocol import (
    ProtocolViolation,
    QuorumBoard,
    QuorumCertificate,
    Signature,
    Witness,
    verify_signature,
)
from real_threshold.state_machine import (
    BeaconRecord,
    BlindingShareRecord,
    CandidateRecord,
    CommitmentRecord,
    OffsetRecord,
    PartialDecryptionRecord,
    SampRoundStateMachine,
    Stage,
    TagRecord,
    UploadRecord,
)


class UnavailableConsistencyBackend:
    """Fail-closed placeholder for cryptographic checks not implemented here."""

    def verify_upload(
        self, record: UploadRecord, commitment: CommitmentRecord
    ) -> bool:
        return False

    def verify_offset(
        self, record: OffsetRecord, commitments: Sequence[CommitmentRecord]
    ) -> bool:
        return False

    def verify_partial_decryption(
        self, record: PartialDecryptionRecord, aggregate_ciphertext: bytes
    ) -> bool:
        return False

    def verify_tag(
        self,
        record: TagRecord,
        commitment: CommitmentRecord,
        candidate: CandidateRecord,
        beacon: BeaconRecord,
    ) -> bool:
        return False

    def verify_final(
        self,
        candidate: CandidateRecord,
        beacon: BeaconRecord,
        offsets: Sequence[OffsetRecord],
        tags: Sequence[TagRecord],
    ) -> bool:
        return False

    def verify_blinding_share(
        self, record: BlindingShareRecord, commitments: Sequence[CommitmentRecord]
    ) -> bool:
        return False

    def verify_fallback(
        self,
        candidate: CandidateRecord,
        commitments: Sequence[CommitmentRecord],
        openings: Sequence[BlindingShareRecord],
    ) -> bool:
        return False


class Ed25519StateMachineBackend:
    """Verify record signatures and delegate all proof-system decisions.

    The default ``UnavailableConsistencyBackend`` rejects every proof and
    final verification result.
    """

    def __init__(
        self,
        public_keys: Mapping[str, bytes],
        consistency_backend: object | None = None,
    ) -> None:
        self.public_keys = dict(public_keys)
        self.consistency_backend = (
            consistency_backend
            if consistency_backend is not None
            else UnavailableConsistencyBackend()
        )

    def verify_signature(
        self, signer_id: str, domain: str, payload: bytes, signature: bytes
    ) -> bool:
        try:
            verify_signature(
                self.public_keys,
                domain,
                payload,
                Signature(signer_id, signature),
            )
        except (ProtocolViolation, TypeError, ValueError):
            return False
        return True

    def verify_upload(
        self, record: UploadRecord, commitment: CommitmentRecord
    ) -> bool:
        return bool(self.consistency_backend.verify_upload(record, commitment))

    def verify_offset(
        self, record: OffsetRecord, commitments: Sequence[CommitmentRecord]
    ) -> bool:
        return bool(self.consistency_backend.verify_offset(record, commitments))

    def verify_partial_decryption(
        self, record: PartialDecryptionRecord, aggregate_ciphertext: bytes
    ) -> bool:
        return bool(
            self.consistency_backend.verify_partial_decryption(
                record, aggregate_ciphertext
            )
        )

    def verify_tag(
        self,
        record: TagRecord,
        commitment: CommitmentRecord,
        candidate: CandidateRecord,
        beacon: BeaconRecord,
    ) -> bool:
        return bool(
            self.consistency_backend.verify_tag(
                record, commitment, candidate, beacon
            )
        )

    def verify_final(
        self,
        candidate: CandidateRecord,
        beacon: BeaconRecord,
        offsets: Sequence[OffsetRecord],
        tags: Sequence[TagRecord],
    ) -> bool:
        return bool(
            self.consistency_backend.verify_final(candidate, beacon, offsets, tags)
        )

    def verify_blinding_share(
        self, record: BlindingShareRecord, commitments: Sequence[CommitmentRecord]
    ) -> bool:
        return bool(
            self.consistency_backend.verify_blinding_share(record, commitments)
        )

    def verify_fallback(
        self,
        candidate: CandidateRecord,
        commitments: Sequence[CommitmentRecord],
        openings: Sequence[BlindingShareRecord],
    ) -> bool:
        return bool(
            self.consistency_backend.verify_fallback(candidate, commitments, openings)
        )


@dataclass
class QuorumStageCertifier:
    """Certify state snapshots using the existing in-process quorum board."""

    board: QuorumBoard
    witnesses: Sequence[Witness]
    certificates: dict[tuple[int, Stage], QuorumCertificate] = field(
        default_factory=dict
    )

    def certify_current(
        self, machine: SampRoundStateMachine
    ) -> QuorumCertificate:
        snapshot = machine.history[-1]
        slot = (machine.round_id, snapshot.stage)
        existing = self.certificates.get(slot)
        if existing is not None:
            if not isinstance(existing.entry.payload, dict):
                raise ProtocolViolation("stored stage certificate has invalid payload")
            expected = existing.entry.payload.get("snapshot_digest")
            if expected != snapshot.digest.hex():
                raise ProtocolViolation("stage already certifies another snapshot")
            machine.certify_current_stage(existing.entry.digest)
            return existing

        entry = self.board.proposal(
            machine.round_id,
            f"state:{snapshot.stage.value}",
            {
                "protocol_version": machine.parameters.protocol_version,
                "setup_epoch_id": machine.parameters.setup_epoch_id.hex(),
                "stage": snapshot.stage.value,
                "snapshot_digest": snapshot.digest.hex(),
            },
        )
        certificate = self.board.certify(entry, self.witnesses)
        machine.certify_current_stage(certificate.entry.digest)
        self.certificates[slot] = certificate
        return certificate

    def certificates_for(
        self, machine: SampRoundStateMachine
    ) -> tuple[QuorumCertificate, ...]:
        result = []
        for snapshot in machine.history:
            try:
                result.append(
                    self.certificates[(machine.round_id, snapshot.stage)]
                )
            except KeyError as exc:
                raise ProtocolViolation(
                    f"missing full certificate for {snapshot.stage.value}"
                ) from exc
        return tuple(result)

    def restore_certificates(
        self,
        machine: SampRoundStateMachine,
        certificates: Sequence[QuorumCertificate],
        board_anchor: bytes,
    ) -> None:
        """Verify and restore one round's complete stage-certificate chain."""

        if not isinstance(board_anchor, bytes) or len(board_anchor) != 32:
            raise ProtocolViolation("board anchor must be exactly 32 bytes")
        if len(certificates) != len(machine.history):
            raise ProtocolViolation("certificate count does not match stage history")
        if len(machine.stage_certificates) != len(machine.history):
            raise ProtocolViolation("stored state lacks a certificate for every stage")
        if self.board.head not in (bytes(32), board_anchor):
            raise ProtocolViolation(
                "quorum board head conflicts with checkpoint anchor"
            )

        restored: dict[tuple[int, Stage], QuorumCertificate] = {}
        previous = board_anchor
        for snapshot, certificate in zip(machine.history, certificates):
            expected_payload = {
                "protocol_version": machine.parameters.protocol_version,
                "setup_epoch_id": machine.parameters.setup_epoch_id.hex(),
                "stage": snapshot.stage.value,
                "snapshot_digest": snapshot.digest.hex(),
            }
            entry = certificate.entry
            if entry.round_id != machine.round_id:
                raise ProtocolViolation("stage certificate round mismatch")
            if entry.stage != f"state:{snapshot.stage.value}":
                raise ProtocolViolation("stage certificate label mismatch")
            if entry.previous_digest != previous:
                raise ProtocolViolation("stage certificate chain is broken")
            if entry.payload != expected_payload:
                raise ProtocolViolation("stage certificate snapshot binding mismatch")
            if machine.stage_certificates[snapshot.stage] != entry.digest:
                raise ProtocolViolation("state stores a different certificate digest")
            self.board.verify(certificate)
            slot = (machine.round_id, snapshot.stage)
            if slot in restored:
                raise ProtocolViolation("duplicate stage certificate")
            restored[slot] = certificate
            previous = entry.digest

        self.certificates.update(restored)
        self.board.head = previous
