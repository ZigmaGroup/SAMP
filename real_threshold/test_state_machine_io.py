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


def test_machine_wire_rejects_a_substituted_challenge_seed():
    machine = new_machine()
    build_until(machine, Stage.BEACON_FIXED)
    encoded = machine_to_wire(machine)
    encoded["beacon"]["output"] = "00" * 32

    with pytest.raises(ProtocolViolation, match="random-oracle derivation"):
        machine_from_wire(encoded, machine.backend)


def test_machine_wire_rejects_a_beacon_identity_parameter():
    machine = new_machine()
    encoded = machine_to_wire(machine)
    encoded["parameters"]["beacon_id"] = "beacon"

    with pytest.raises(ProtocolViolation, match="fields mismatch"):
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
        b"x" * 32,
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


def test_wire_round_trip_preserves_subset_round_on_fast_path():
    from real_threshold.test_state_machine import FULL_ROSTER

    machine = new_machine()
    build_until(
        machine,
        Stage.TAGS_FIXED,
        roster=FULL_ROSTER,
        committed=("p0", "p1", "p2", "p3"),
        contributors=("p0", "p2", "p3"),
    )
    restored = loads_machine(
        dumps_machine(machine), machine.backend, expected_head=machine.head
    )
    assert restored.roster == FULL_ROSTER
    assert restored.contributors == ("p0", "p2", "p3")
    assert dumps_machine(restored) == dumps_machine(machine)
    restored.accept()
    assert restored.stage is Stage.ACCEPTED


def test_wire_round_trip_preserves_fallback_path():
    from real_threshold.test_state_machine import FULL_ROSTER

    machine = new_machine()
    build_until(
        machine,
        Stage.FALLBACK_OPENINGS_FIXED,
        roster=FULL_ROSTER,
        contributors=("p0", "p1", "p3"),
        fallback=True,
    )
    restored = loads_machine(
        dumps_machine(machine), machine.backend, expected_head=machine.head
    )
    assert restored.stage is Stage.FALLBACK_OPENINGS_FIXED
    assert set(restored.fallback_openings) == {"p0", "p1"}
    restored.accept()
    assert restored.stage is Stage.ACCEPTED
    assert dumps_machine(
        loads_machine(dumps_machine(restored), restored.backend)
    ) == dumps_machine(restored)


def test_wire_rejects_contributor_set_below_n_min():
    from real_threshold.test_state_machine import FULL_ROSTER

    machine = new_machine()
    build_until(machine, Stage.UPLOADS_FIXED, roster=FULL_ROSTER)
    encoded = machine_to_wire(machine)
    encoded["uploads"] = encoded["uploads"][:2]
    with pytest.raises(ProtocolViolation, match="smaller than n_min"):
        machine_from_wire(encoded, machine.backend)


def test_wire_rejects_dropping_an_upload_after_the_snapshot():
    """Removing a contributor from stored state breaks the stage digest."""

    from real_threshold.test_state_machine import FULL_ROSTER

    machine = new_machine()
    build_until(machine, Stage.UPLOADS_FIXED, roster=FULL_ROSTER)
    encoded = machine_to_wire(machine)
    encoded["uploads"] = encoded["uploads"][:3]  # still >= n_min
    with pytest.raises(ProtocolViolation, match="snapshot payload digest is invalid"):
        machine_from_wire(encoded, machine.backend)


def test_wire_rejects_tampered_fallback_opening():
    machine = new_machine()
    build_until(machine, Stage.FALLBACK_OPENINGS_FIXED, fallback=True)
    encoded = machine_to_wire(machine)
    encoded["fallback_openings"][0]["opening_share"] = "00"
    with pytest.raises(ProtocolViolation, match="snapshot payload digest is invalid"):
        machine_from_wire(encoded, machine.backend)


def test_wire_rejects_history_mixing_both_acceptance_paths():
    machine = new_machine()
    build_until(machine, Stage.TAGS_FIXED)
    # Forge a digest-consistent history that takes both paths after the beacon.
    machine._append(Stage.FALLBACK_OPENINGS_FIXED, b"forged")
    encoded = machine_to_wire(machine)
    with pytest.raises(ProtocolViolation, match="not a valid stage prefix"):
        machine_from_wire(encoded, machine.backend)


def test_ed25519_adapter_fallback_checks_fail_closed():
    from real_threshold.state_machine import BlindingShareRecord, CandidateRecord

    backend = Ed25519StateMachineBackend({})
    opening = BlindingShareRecord(b"e" * 32, 7, "p0", b"a" * 32, b"w", b"p", b"s")
    candidate = CandidateRecord(b"e" * 32, 7, "server", b"a" * 32, ("p0",), (0,), b"s")
    assert not backend.verify_blinding_share(opening, [])
    assert not backend.verify_fallback(candidate, [], [opening])


@pytest.mark.parametrize(
    "schema",
    [
        "samp-round-state-v3",
        "samp-round-state-v4",
        "samp-round-state-v5",
        "samp-round-state-v6",
    ],
)
def test_machine_wire_rejects_states_from_older_schemas(schema):
    # v3/v4: old challenge function; v5: authorization without the decryption
    # set; v6: a single decryption set, no re-fixes.
    machine = new_machine()
    encoded = machine_to_wire(machine)
    assert encoded["schema"] == "samp-round-state-v7"
    encoded["schema"] = schema
    with pytest.raises(ProtocolViolation, match="unsupported round-state schema"):
        machine_from_wire(encoded, machine.backend)


def test_wire_round_trip_keeps_the_decryption_set_and_rejects_tampering():
    from real_threshold.test_state_machine import FULL_ROSTER, _fix_uploads

    machine = new_machine()
    build_until(machine, Stage.COMMITMENTS_FIXED, roster=FULL_ROSTER)
    _fix_uploads(machine, ("p0", "p1", "p2"), decryption_set=("p0", "p2"))
    encoded = machine_to_wire(machine)
    assert encoded["decryption_sets"] == [["p0", "p2"]]
    restored = machine_from_wire(json.loads(json.dumps(encoded)), machine.backend)
    assert restored.decryption_set == ("p0", "p2")
    assert restored.expected_authorization_digest == machine.expected_authorization_digest

    for tampered, message in (
        ([["p0", "p1"]], "snapshot payload digest is invalid"),
        ([["p2", "p0"]], "key-holder order"),
        ([], "do not match stage history"),
        ([["p0"]], "smaller than the threshold"),
    ):
        forged = json.loads(json.dumps(encoded))
        forged["decryption_sets"] = tampered
        with pytest.raises(ProtocolViolation, match=message):
            machine_from_wire(forged, machine.backend)


def test_wire_rejects_partials_that_are_not_exactly_the_decryption_set():
    from real_threshold.test_state_machine import FULL_ROSTER, _fix_uploads, _partials

    machine = new_machine()
    build_until(machine, Stage.COMMITMENTS_FIXED, roster=FULL_ROSTER)
    _fix_uploads(machine, ("p0", "p1", "p2"), decryption_set=None)  # S = all holders
    machine.authorize_decryption(_partials(machine, ("p0", "p1", "p2")))
    encoded = machine_to_wire(machine)
    assert encoded["decryption_sets"] == [["p0", "p1", "p2"]]
    machine_from_wire(json.loads(json.dumps(encoded)), machine.backend)
    forged = json.loads(json.dumps(encoded))
    forged["partial_decryptions"] = forged["partial_decryptions"][:2]  # still >= t
    with pytest.raises(ProtocolViolation, match="exactly the fixed decryption set"):
        machine_from_wire(forged, machine.backend)


@pytest.mark.parametrize(
    "stop",
    [
        Stage.DECRYPTION_SET_REFIXED_1,
        Stage.DECRYPTION_SET_REFIXED_2,
        Stage.DECRYPTION_AUTHORIZED,
        Stage.ACCEPTED,
    ],
)
def test_wire_round_trip_keeps_refixed_decryption_sets(stop):
    machine = new_machine()
    build_until(machine, stop, refixes=(("p1", "p2"), ("p0", "p2")))
    encoded = machine_to_wire(machine)
    expected = [["p0", "p1"], ["p1", "p2"], ["p0", "p2"]]
    if stop is Stage.DECRYPTION_SET_REFIXED_1:
        expected = expected[:2]
    assert encoded["decryption_sets"] == expected
    restored = machine_from_wire(
        json.loads(json.dumps(encoded)), machine.backend, expected_head=machine.head
    )
    assert restored.decryption_sets == machine.decryption_sets
    assert list(restored.decryption_set) == expected[-1]
    if stop in (Stage.DECRYPTION_SET_REFIXED_1, Stage.DECRYPTION_SET_REFIXED_2):
        assert restored.expected_authorization_digest == machine.expected_authorization_digest
        restored.authorize_decryption(_partials_for(restored, tuple(expected[-1])))


def _partials_for(machine, holders):
    from real_threshold.test_state_machine import _partials

    return _partials(machine, holders)


def test_wire_rejects_tampered_refixed_decryption_sets():
    machine = new_machine()
    build_until(machine, Stage.DECRYPTION_SET_REFIXED_1, refixes=(("p1", "p2"),))
    encoded = machine_to_wire(machine)
    machine_from_wire(json.loads(json.dumps(encoded)), machine.backend)
    for tampered, message in (
        ([["p0", "p1"]], "do not match stage history"),
        ([["p0", "p1"], ["p1", "p2"], ["p0", "p2"]], "do not match stage history"),
        ([["p0", "p1"], ["p0", "p2"]], "snapshot payload digest is invalid"),
        ([["p0", "p2"], ["p1", "p2"]], "snapshot payload digest is invalid"),
        ([["p1", "p2"], ["p1", "p2"]], "fixed twice"),
    ):
        forged = json.loads(json.dumps(encoded))
        forged["decryption_sets"] = tampered
        with pytest.raises(ProtocolViolation, match=message):
            machine_from_wire(forged, machine.backend)


def test_wire_rejects_a_refix_stage_out_of_order():
    machine = new_machine()
    build_until(machine, Stage.DECRYPTION_SET_REFIXED_1, refixes=(("p1", "p2"),))
    encoded = machine_to_wire(machine)
    forged = json.loads(json.dumps(encoded))
    forged["history"][-1]["stage"] = Stage.DECRYPTION_SET_REFIXED_2.value
    forged["stage"] = Stage.DECRYPTION_SET_REFIXED_2.value
    with pytest.raises(ProtocolViolation, match="valid stage prefix"):
        machine_from_wire(forged, machine.backend)
