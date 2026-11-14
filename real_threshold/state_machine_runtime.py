"""Durable execution wrapper for the abstract SAMP round state machine.

The wrapper certifies each fixed stage and checkpoints public state together
with the full quorum-certificate chain. It uses an in-process quorum board
under the trusted-host model and delegates joint proofs to backend adapters.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, TypeVar

from real_threshold.protocol import ProtocolViolation
from real_threshold.state_machine import SampRoundStateMachine, StateMachineBackend
from real_threshold.state_machine_adapters import QuorumStageCertifier
from real_threshold.state_machine_store import StateMachineStore


ResultT = TypeVar("ResultT")


@dataclass
class DurableRoundRuntime:
    """Run one round with stage certification and atomic public-state saves.

    An operation-level validation failure reloads the last checkpoint.  A
    certification or persistence failure poisons the runtime because the board
    and file may no longer have one known common head.  The caller must stop
    that process and recover from a trusted checkpoint instead of continuing.
    """

    machine: SampRoundStateMachine
    certifier: QuorumStageCertifier
    store: StateMachineStore
    _board_anchor: bytes = field(repr=False)
    _poisoned: bool = field(init=False, default=False, repr=False)

    @classmethod
    def create(
        cls,
        machine: SampRoundStateMachine,
        certifier: QuorumStageCertifier,
        store: StateMachineStore,
    ) -> "DurableRoundRuntime":
        if not machine.require_stage_certificates:
            raise ProtocolViolation("durable runtime requires stage certificates")
        if machine.stage_certificates:
            raise ProtocolViolation("new durable runtime requires an uncertified state")
        board_anchor = certifier.board.head
        certifier.certify_current(machine)
        runtime = cls(machine, certifier, store, board_anchor)
        runtime._save()
        return runtime

    @classmethod
    def restore(
        cls,
        backend: StateMachineBackend,
        certifier: QuorumStageCertifier,
        store: StateMachineStore,
        *,
        expected_head: bytes | None = None,
        expected_board_anchor: bytes | None = None,
    ) -> "DurableRoundRuntime":
        checkpoint = store.load_checkpoint(
            backend,
            expected_head=expected_head,
            expected_board_anchor=expected_board_anchor,
        )
        machine = checkpoint.machine
        if not machine.require_stage_certificates:
            raise ProtocolViolation("stored round does not require stage certificates")
        certifier.restore_certificates(
            machine,
            checkpoint.stage_certificates,
            checkpoint.board_anchor,
        )
        return cls(machine, certifier, store, checkpoint.board_anchor)

    @property
    def poisoned(self) -> bool:
        return self._poisoned

    def apply(
        self, operation: Callable[[SampRoundStateMachine], ResultT]
    ) -> ResultT:
        """Apply one operation, certify a new stage, and save one checkpoint."""

        if self._poisoned:
            raise ProtocolViolation("runtime is poisoned and must be restarted")
        original_head = self.machine.head
        try:
            result = operation(self.machine)
        except Exception:
            checkpoint = self.store.load_checkpoint(
                self.machine.backend,
                expected_head=original_head,
                expected_board_anchor=self._board_anchor,
            )
            self.machine = checkpoint.machine
            raise

        try:
            if self.machine.head != original_head:
                self.certifier.certify_current(self.machine)
            self._save()
        except Exception:
            self._poisoned = True
            raise
        return result

    def abort(self, reason_code: str) -> None:
        self.apply(lambda machine: machine.abort(reason_code))

    def retry(
        self, new_round_id: int, new_store: StateMachineStore
    ) -> "DurableRoundRuntime":
        """Start a fresh round without overwriting the aborted-round record."""

        if self._poisoned:
            raise ProtocolViolation("runtime is poisoned and must be restarted")
        if new_store.path.resolve() == self.store.path.resolve():
            raise ProtocolViolation("retry requires a separate round-state store")
        new_machine = self.machine.retry(new_round_id)
        return DurableRoundRuntime.create(new_machine, self.certifier, new_store)

    def _save(self) -> None:
        self.store.save_checkpoint(
            self.machine,
            self._board_anchor,
            self.certifier.certificates_for(self.machine),
        )
