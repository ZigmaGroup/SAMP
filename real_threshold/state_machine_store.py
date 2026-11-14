"""Crash-safe persistence for public SAMP round-state snapshots.

Envelope hashes detect accidental corruption. Authenticity and rollback
detection depend on verified certificates and externally trusted state and
board anchors under the trusted-host execution model.
"""

from __future__ import annotations

import hashlib
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from real_threshold.protocol import (
    ProtocolViolation,
    QuorumCertificate,
    canonical_json,
)
from real_threshold.state_machine import SampRoundStateMachine, StateMachineBackend
from real_threshold.state_machine_wire import (
    machine_from_wire,
    machine_to_wire,
    stage_certificate_from_wire,
    stage_certificate_to_wire,
    strict_loads,
)


STORE_SCHEMA = "samp-round-state-store-v1"
CHECKPOINT_SCHEMA = "samp-round-runtime-checkpoint-v1"


@dataclass(frozen=True)
class RoundCheckpoint:
    machine: SampRoundStateMachine
    board_anchor: bytes
    stage_certificates: tuple[QuorumCertificate, ...]


class StateMachineStore:
    """Atomically save and strictly restore one public round state."""

    def __init__(self, path: str | os.PathLike[str]) -> None:
        self.path = Path(path)

    def save(self, machine: SampRoundStateMachine) -> None:
        state = machine_to_wire(machine)
        state_bytes = canonical_json(state)
        envelope = {
            "schema": STORE_SCHEMA,
            "state_sha256": hashlib.sha256(state_bytes).hexdigest(),
            "state": state,
        }
        self._atomic_write(canonical_json(envelope) + b"\n")

    def save_checkpoint(
        self,
        machine: SampRoundStateMachine,
        board_anchor: bytes,
        stage_certificates: Sequence[QuorumCertificate],
    ) -> None:
        if not isinstance(board_anchor, bytes) or len(board_anchor) != 32:
            raise ProtocolViolation("board anchor must be exactly 32 bytes")
        checkpoint = {
            "state": machine_to_wire(machine),
            "board_anchor": board_anchor.hex(),
            "stage_certificates": [
                stage_certificate_to_wire(certificate)
                for certificate in stage_certificates
            ],
        }
        checkpoint_bytes = canonical_json(checkpoint)
        envelope = {
            "schema": CHECKPOINT_SCHEMA,
            "checkpoint_sha256": hashlib.sha256(checkpoint_bytes).hexdigest(),
            "checkpoint": checkpoint,
        }
        self._atomic_write(canonical_json(envelope) + b"\n")

    def _atomic_write(self, payload: bytes) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)

        temporary_name: str | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="wb",
                dir=self.path.parent,
                prefix=f".{self.path.name}.",
                suffix=".tmp",
                delete=False,
            ) as handle:
                temporary_name = handle.name
                try:
                    os.chmod(temporary_name, 0o600)
                except OSError:
                    pass
                handle.write(payload)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary_name, self.path)
            temporary_name = None
        finally:
            if temporary_name is not None:
                try:
                    Path(temporary_name).unlink()
                except FileNotFoundError:
                    pass

    def load(
        self,
        backend: StateMachineBackend,
        *,
        expected_head: bytes | None = None,
    ) -> SampRoundStateMachine:
        try:
            payload = self.path.read_bytes()
        except OSError as exc:
            raise ProtocolViolation(f"cannot read round-state store: {exc}") from exc
        envelope = strict_loads(payload)
        item = self._envelope(envelope)
        state_bytes = canonical_json(item["state"])
        expected_hash = hashlib.sha256(state_bytes).hexdigest()
        if item["state_sha256"] != expected_hash:
            raise ProtocolViolation("round-state envelope hash mismatch")
        return machine_from_wire(
            item["state"], backend, expected_head=expected_head
        )

    def load_checkpoint(
        self,
        backend: StateMachineBackend,
        *,
        expected_head: bytes | None = None,
        expected_board_anchor: bytes | None = None,
    ) -> RoundCheckpoint:
        try:
            payload = self.path.read_bytes()
        except OSError as exc:
            raise ProtocolViolation(f"cannot read round checkpoint: {exc}") from exc
        envelope = self._checkpoint_envelope(strict_loads(payload))
        checkpoint = envelope["checkpoint"]
        checkpoint_bytes = canonical_json(checkpoint)
        expected_hash = hashlib.sha256(checkpoint_bytes).hexdigest()
        if envelope["checkpoint_sha256"] != expected_hash:
            raise ProtocolViolation("round-checkpoint envelope hash mismatch")
        if not isinstance(checkpoint, dict) or set(checkpoint) != {
            "state",
            "board_anchor",
            "stage_certificates",
        }:
            raise ProtocolViolation("round-checkpoint fields mismatch")
        board_anchor = self._digest(
            checkpoint["board_anchor"], "checkpoint board anchor"
        )
        if expected_board_anchor is not None:
            if (
                not isinstance(expected_board_anchor, bytes)
                or len(expected_board_anchor) != 32
            ):
                raise ProtocolViolation(
                    "expected_board_anchor must be exactly 32 bytes"
                )
            if board_anchor != expected_board_anchor:
                raise ProtocolViolation(
                    "restored checkpoint does not match trusted board anchor"
                )
        encoded_certificates = checkpoint["stage_certificates"]
        if not isinstance(encoded_certificates, list):
            raise ProtocolViolation("stage certificates must be a JSON array")
        certificates = tuple(
            stage_certificate_from_wire(value) for value in encoded_certificates
        )
        machine = machine_from_wire(
            checkpoint["state"], backend, expected_head=expected_head
        )
        return RoundCheckpoint(machine, board_anchor, certificates)

    @staticmethod
    def _envelope(value: Any) -> dict[str, Any]:
        if not isinstance(value, dict):
            raise ProtocolViolation("round-state store must be a JSON object")
        fields = {"schema", "state_sha256", "state"}
        if set(value) != fields:
            raise ProtocolViolation("round-state store fields mismatch")
        if value["schema"] != STORE_SCHEMA:
            raise ProtocolViolation("unsupported round-state store schema")
        digest = value["state_sha256"]
        if (
            not isinstance(digest, str)
            or len(digest) != 64
            or digest != digest.lower()
            or any(character not in "0123456789abcdef" for character in digest)
        ):
            raise ProtocolViolation("invalid round-state store hash")
        if not isinstance(value["state"], dict):
            raise ProtocolViolation("round-state store state must be an object")
        return value

    @staticmethod
    def _checkpoint_envelope(value: Any) -> dict[str, Any]:
        if not isinstance(value, dict) or set(value) != {
            "schema",
            "checkpoint_sha256",
            "checkpoint",
        }:
            raise ProtocolViolation("round-checkpoint store fields mismatch")
        if value["schema"] != CHECKPOINT_SCHEMA:
            raise ProtocolViolation("unsupported round-checkpoint schema")
        StateMachineStore._hash(value["checkpoint_sha256"], "checkpoint hash")
        if not isinstance(value["checkpoint"], dict):
            raise ProtocolViolation("round checkpoint must be a JSON object")
        return value

    @staticmethod
    def _hash(value: Any, name: str) -> str:
        if (
            not isinstance(value, str)
            or len(value) != 64
            or value != value.lower()
            or any(character not in "0123456789abcdef" for character in value)
        ):
            raise ProtocolViolation(f"invalid {name}")
        return value

    @staticmethod
    def _digest(value: Any, name: str) -> bytes:
        StateMachineStore._hash(value, name)
        return bytes.fromhex(value)
