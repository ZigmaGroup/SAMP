from __future__ import annotations

import json

import pytest

from real_threshold.protocol import Identity, ProtocolViolation, QuorumBoard, Witness
from real_threshold.state_machine import (
    CommitmentRecord,
    ReadinessRecord,
    SampRoundStateMachine,
    Stage,
    UploadRecord,
)
from real_threshold.state_machine_adapters import (
    Ed25519StateMachineBackend,
    QuorumStageCertifier,
)
from real_threshold.state_machine_store import StateMachineStore
from real_threshold.state_machine_wire import (
    dumps_machine,
    loads_machine,
    machine_from_wire,
    machine_to_wire,
    record_from_wire,
    record_to_wire,
    strict_loads,
)
from real_threshold.test_state_machine import (
    TestBackend,
    build_until,
    new_machine,
    parameters,
)


def test_record_wire_round_trip_is_exact_and_typed():
    record = ReadinessRecord(b"e" * 32, 7, "p0", True, b"signature")
    encoded = record_to_wire(record)

    assert record_from_wire(encoded, ReadinessRecord) == record
    with pytest.raises(ProtocolViolation, match="expected CommitmentRecord"):
        record_from_wire(encoded, CommitmentRecord)


def test_strict_json_rejects_duplicate_and_unknown_fields():
    with pytest.raises(ProtocolViolation, match="duplicate JSON field"):
        strict_loads('{"schema":"one","schema":"two"}')

    machine = new_machine()
    encoded = machine_to_wire(machine)
    encoded["unexpected"] = 1
    with pytest.raises(ProtocolViolation, match="fields mismatch"):
        machine_from_wire(encoded, machine.backend)


def test_machine_wire_round_trip_preserves_public_state():
    machine = new_machine()
    build_until(machine, Stage.TAGS_FIXED)

    restored = loads_machine(
        dumps_machine(machine), machine.backend, expected_head=machine.head
    )

    assert restored.stage is Stage.TAGS_FIXED
    assert dumps_machine(restored) == dumps_machine(machine)
    restored.accept()
    assert restored.stage is Stage.ACCEPTED


def test_machine_wire_rejects_state_that_no_longer_matches_snapshot():
    machine = new_machine()
    build_until(machine, Stage.TAGS_FIXED)
    encoded = machine_to_wire(machine)
    encoded["tags"][0]["tags"][0] += 1

    with pytest.raises(ProtocolViolation, match="snapshot payload digest is invalid"):
        machine_from_wire(encoded, machine.backend)


def test_store_round_trip_detects_corruption_and_rollback(tmp_path):
    machine = new_machine()
    build_until(machine, Stage.TAGS_FIXED)
    store = StateMachineStore(tmp_path / "round-state.json")
    store.save(machine)

    restored = store.load(machine.backend, expected_head=machine.head)
    assert restored.head == machine.head
    with pytest.raises(ProtocolViolation, match="trusted head"):
        store.load(machine.backend, expected_head=b"x" * 32)

    envelope = json.loads(store.path.read_text(encoding="utf-8"))
    envelope["state"]["round_id"] = 8
    store.path.write_text(json.dumps(envelope), encoding="utf-8")
    with pytest.raises(ProtocolViolation, match="envelope hash mismatch"):
        store.load(machine.backend)


def test_ed25519_adapter_verifies_signatures_but_proofs_fail_closed():
    identity = Identity("p0")
    backend = Ed25519StateMachineBackend({"p0": identity.public_key_bytes})
    commitment = CommitmentRecord(b"e" * 32, 7, "p0", b"commitment", b"")
    signature = identity.sign("SAMP-COMMITMENT-RECORD-V1", commitment.payload)

    assert backend.verify_signature(
        "p0",
        "SAMP-COMMITMENT-RECORD-V1",
        commitment.payload,
        signature.value,
    )
    assert not backend.verify_signature(
        "p0", "SAMP-COMMITMENT-RECORD-V1", commitment.payload, b"bad"
    )

    upload = UploadRecord(
        b"e" * 32,
        7,
        "p0",
        b"m" * 32,
        commitment.commitment_digest,
        b"ciphertext",
        b"o" * 32,
        b"proof",
        b"signature",
    )
    assert not backend.verify_upload(upload, commitment)


def test_quorum_certifier_gates_transitions_and_binds_snapshot():
    identities = [Identity(f"w{index}") for index in range(4)]
    board = QuorumBoard(
        {identity.name: identity.public_key_bytes for identity in identities},
        max_faulty_witnesses=1,
    )
    certifier = QuorumStageCertifier(
        board, [Witness(identity) for identity in identities]
    )
    machine = SampRoundStateMachine(
        parameters(), 7, TestBackend(), require_stage_certificates=True
    )

    with pytest.raises(ProtocolViolation, match="lacks a quorum certificate"):
        machine.open_readiness()
    setup_qc = certifier.certify_current(machine)
    assert machine.stage_certificates[Stage.EPOCH_SETUP] == setup_qc.entry.digest

    machine.open_readiness()
    with pytest.raises(ProtocolViolation, match="lacks a quorum certificate"):
        machine.post_readiness(ReadinessRecord(b"e" * 32, 7, "p0", True, b"bad"))
    readiness_qc = certifier.certify_current(machine)
    assert readiness_qc.entry.payload["snapshot_digest"] == machine.head.hex()

    restored = loads_machine(
        dumps_machine(machine), machine.backend, expected_head=machine.head
    )
    assert restored.stage_certificates == machine.stage_certificates
