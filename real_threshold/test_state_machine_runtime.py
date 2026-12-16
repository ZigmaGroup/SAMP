from __future__ import annotations

import hashlib
import json
from dataclasses import replace

import pytest

from real_threshold.protocol import (
    Identity,
    ProtocolViolation,
    QuorumBoard,
    Witness,
    canonical_json,
)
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
from real_threshold.state_machine_runtime import DurableRoundRuntime
from real_threshold.state_machine_store import StateMachineStore
from real_threshold.test_state_machine import mask_key, parameters


def make_certifier(witness_identities):
    board = QuorumBoard(
        {
            identity.name: identity.public_key_bytes
            for identity in witness_identities
        },
        max_faulty_witnesses=1,
    )
    return QuorumStageCertifier(
        board, [Witness(identity) for identity in witness_identities]
    )


def sign_record(record, identity, domain):
    return replace(record, signature=identity.sign(domain, record.payload).value)


def make_runtime(tmp_path):
    client_identities = {name: Identity(name) for name in ("p0", "p1", "p2")}
    witness_identities = [Identity(f"w{index}") for index in range(4)]
    backend = Ed25519StateMachineBackend(
        {
            name: identity.public_key_bytes
            for name, identity in client_identities.items()
        }
    )
    machine = SampRoundStateMachine(
        parameters(),
        7,
        backend,
        require_stage_certificates=True,
    )
    store = StateMachineStore(tmp_path / "round-state.json")
    runtime = DurableRoundRuntime.create(
        machine, make_certifier(witness_identities), store
    )
    return runtime, store, client_identities, witness_identities


def advance_to_commitments(runtime, identities):
    epoch = runtime.machine.parameters.setup_epoch_id
    roster = tuple(identities)
    runtime.apply(lambda machine: machine.open_readiness())
    for client_id in roster:
        unsigned = ReadinessRecord(epoch, 7, client_id, True, b"")
        record = sign_record(
            unsigned, identities[client_id], "SAMP-READINESS-V1"
        )
        runtime.apply(lambda machine, value=record: machine.post_readiness(value))
    runtime.apply(lambda machine: machine.fix_roster(roster))

    commitments = []
    for client_id in roster:
        unsigned = CommitmentRecord(
            epoch, 7, client_id, f"commit-{client_id}".encode(), b""
        )
        commitments.append(
            sign_record(
                unsigned,
                identities[client_id],
                "SAMP-COMMITMENT-RECORD-V1",
            )
        )
    runtime.apply(lambda machine: machine.fix_commitments(commitments))


def make_uploads(runtime, identities):
    uploads = []
    for index, client_id in enumerate(runtime.machine.roster, start=1):
        commitment = runtime.machine.commitments[client_id]
        unsigned = UploadRecord(
            runtime.machine.parameters.setup_epoch_id,
            runtime.machine.round_id,
            client_id,
            runtime.machine.commitment_manifest_digest,
            commitment.commitment_digest,
            index.to_bytes(8, "big"),
            hashlib.sha256(f"offset-{client_id}".encode()).digest(),
            mask_key(client_id),
            b"joint-proof-unavailable",
            b"",
        )
        uploads.append(
            sign_record(unsigned, identities[client_id], "SAMP-UPLOAD-RECORD-V2")
        )
    return uploads


def aggregate(values):
    total = sum(int.from_bytes(value, "big") for value in values)
    return total.to_bytes(8, "big")


def rewrite_checkpoint(store, mutate):
    envelope = json.loads(store.path.read_text(encoding="utf-8"))
    mutate(envelope["checkpoint"])
    envelope["checkpoint_sha256"] = hashlib.sha256(
        canonical_json(envelope["checkpoint"])
    ).hexdigest()
    store.path.write_bytes(canonical_json(envelope) + b"\n")


def test_runtime_restores_certified_head_and_continues(tmp_path):
    runtime, store, identities, witness_identities = make_runtime(tmp_path)
    runtime.apply(lambda machine: machine.open_readiness())
    for client_id, identity in identities.items():
        unsigned = ReadinessRecord(b"e" * 32, 7, client_id, True, b"")
        record = sign_record(unsigned, identity, "SAMP-READINESS-V1")
        runtime.apply(lambda machine, value=record: machine.post_readiness(value))
    runtime.apply(lambda machine: machine.fix_roster(tuple(identities)))
    trusted_head = runtime.machine.head

    restored = DurableRoundRuntime.restore(
        runtime.machine.backend,
        make_certifier(witness_identities),
        store,
        expected_head=trusted_head,
    )
    assert restored.machine.stage is Stage.ROSTER_FIXED
    assert restored.certifier.board.head == restored.machine.stage_certificates[
        Stage.ROSTER_FIXED
    ]

    commitments = []
    for client_id, identity in identities.items():
        unsigned = CommitmentRecord(
            b"e" * 32, 7, client_id, f"commit-{client_id}".encode(), b""
        )
        commitments.append(
            sign_record(unsigned, identity, "SAMP-COMMITMENT-RECORD-V1")
        )
    restored.apply(lambda machine: machine.fix_commitments(commitments))
    assert restored.machine.stage is Stage.COMMITMENTS_FIXED


def test_restore_rejects_tampered_stage_certificate_signature(tmp_path):
    runtime, store, _, witness_identities = make_runtime(tmp_path)
    runtime.apply(lambda machine: machine.open_readiness())
    trusted_head = runtime.machine.head

    rewrite_checkpoint(
        store,
        lambda checkpoint: checkpoint["stage_certificates"][-1][
            "endorsements"
        ][0].__setitem__("value", "00" * 64),
    )

    with pytest.raises(ProtocolViolation, match="invalid signature"):
        DurableRoundRuntime.restore(
            runtime.machine.backend,
            make_certifier(witness_identities),
            store,
            expected_head=trusted_head,
        )


def test_restore_rejects_insufficient_qc_and_broken_chain(tmp_path):
    runtime, store, _, witness_identities = make_runtime(tmp_path)
    runtime.apply(lambda machine: machine.open_readiness())
    trusted_head = runtime.machine.head
    original = store.path.read_bytes()

    rewrite_checkpoint(
        store,
        lambda checkpoint: checkpoint["stage_certificates"][-1].__setitem__(
            "endorsements",
            checkpoint["stage_certificates"][-1]["endorsements"][:1],
        ),
    )
    with pytest.raises(ProtocolViolation, match="insufficient witness quorum"):
        DurableRoundRuntime.restore(
            runtime.machine.backend,
            make_certifier(witness_identities),
            store,
            expected_head=trusted_head,
        )

    store.path.write_bytes(original)
    rewrite_checkpoint(
        store,
        lambda checkpoint: checkpoint["stage_certificates"][-1][
            "entry"
        ].__setitem__("previous_digest", "11" * 32),
    )
    with pytest.raises(ProtocolViolation, match="certificate chain is broken"):
        DurableRoundRuntime.restore(
            runtime.machine.backend,
            make_certifier(witness_identities),
            store,
            expected_head=trusted_head,
        )


def test_restore_rejects_snapshot_rebinding_and_conflicting_board(tmp_path):
    runtime, store, _, witness_identities = make_runtime(tmp_path)
    runtime.apply(lambda machine: machine.open_readiness())
    trusted_head = runtime.machine.head
    original = store.path.read_bytes()

    rewrite_checkpoint(
        store,
        lambda checkpoint: checkpoint["stage_certificates"][-1]["entry"][
            "payload"
        ].__setitem__("snapshot_digest", "22" * 32),
    )
    with pytest.raises(ProtocolViolation, match="snapshot binding mismatch"):
        DurableRoundRuntime.restore(
            runtime.machine.backend,
            make_certifier(witness_identities),
            store,
            expected_head=trusted_head,
        )

    store.path.write_bytes(original)
    conflicting = make_certifier(witness_identities)
    conflicting.board.head = b"x" * 32
    with pytest.raises(ProtocolViolation, match="conflicts with checkpoint anchor"):
        DurableRoundRuntime.restore(
            runtime.machine.backend,
            conflicting,
            store,
            expected_head=trusted_head,
        )


def test_restore_checks_external_board_anchor(tmp_path):
    runtime, store, _, witness_identities = make_runtime(tmp_path)

    with pytest.raises(ProtocolViolation, match="trusted board anchor"):
        DurableRoundRuntime.restore(
            runtime.machine.backend,
            make_certifier(witness_identities),
            store,
            expected_head=runtime.machine.head,
            expected_board_anchor=b"x" * 32,
        )


def test_runtime_rolls_back_cross_round_replay(tmp_path):
    runtime, store, identities, _ = make_runtime(tmp_path)
    runtime.apply(lambda machine: machine.open_readiness())
    unsigned = ReadinessRecord(b"e" * 32, 6, "p0", True, b"")
    replay = sign_record(unsigned, identities["p0"], "SAMP-READINESS-V1")

    with pytest.raises(ProtocolViolation, match="round mismatch"):
        runtime.apply(lambda machine: machine.post_readiness(replay))

    assert runtime.machine.readiness == {}
    assert store.load_checkpoint(runtime.machine.backend).machine.readiness == {}
    assert not runtime.poisoned


def test_runtime_stops_after_certificate_failure(tmp_path):
    runtime, _, _, _ = make_runtime(tmp_path)
    runtime.certifier.witnesses = ()

    with pytest.raises(ProtocolViolation, match="insufficient witness quorum"):
        runtime.apply(lambda machine: machine.open_readiness())

    assert runtime.poisoned
    with pytest.raises(ProtocolViolation, match="poisoned"):
        runtime.apply(lambda machine: None)


def test_upload_set_below_n_min_aborts_without_shrinking_roster(tmp_path):
    # The roster has exactly n_min = 3 clients, so one missing upload leaves
    # fewer than n_min contributors and the round must abort.
    runtime, store, identities, _ = make_runtime(tmp_path)
    advance_to_commitments(runtime, identities)
    uploads = make_uploads(runtime, identities)

    with pytest.raises(ProtocolViolation, match="fewer than n_min uploads"):
        runtime.apply(
            lambda machine: machine.fix_uploads(
                uploads[:-1],
                aggregate([record.ciphertext for record in uploads[:-1]]),
                aggregate,
                decryption_set=("p0", "p1"),
            )
        )

    assert runtime.machine.stage is Stage.COMMITMENTS_FIXED
    assert runtime.machine.roster == ("p0", "p1", "p2")
    runtime.abort("MISSING_ROSTERED_UPLOAD")
    assert runtime.machine.stage is Stage.ABORTED

    aborted_board_head = runtime.certifier.board.head
    retry_store = StateMachineStore(tmp_path / "round-8-state.json")
    retry = runtime.retry(8, retry_store)
    assert retry.machine.round_id == 8
    assert retry.machine.stage is Stage.EPOCH_SETUP
    assert retry.machine.roster == ()
    assert retry.machine.commitments == {}
    assert store.load_checkpoint(runtime.machine.backend).machine.stage is Stage.ABORTED

    restored_retry = DurableRoundRuntime.restore(
        retry.machine.backend,
        make_certifier([witness.identity for witness in retry.certifier.witnesses]),
        retry_store,
        expected_head=retry.machine.head,
        expected_board_anchor=aborted_board_head,
    )
    assert restored_retry.machine.round_id == 8


def test_unavailable_joint_proof_backend_fails_closed_and_aborts(tmp_path):
    runtime, store, identities, _ = make_runtime(tmp_path)
    advance_to_commitments(runtime, identities)
    uploads = make_uploads(runtime, identities)

    with pytest.raises(ProtocolViolation, match="invalid upload proof"):
        runtime.apply(
            lambda machine: machine.fix_uploads(
                uploads,
                aggregate([record.ciphertext for record in uploads]),
                aggregate,
                decryption_set=("p0", "p1"),
            )
        )

    assert runtime.machine.stage is Stage.COMMITMENTS_FIXED
    runtime.abort("JOINT_PROOF_BACKEND_UNAVAILABLE")
    restored = store.load_checkpoint(
        runtime.machine.backend, expected_head=runtime.machine.head
    ).machine
    assert restored.stage is Stage.ABORTED
    assert restored.abort_reason == "JOINT_PROOF_BACKEND_UNAVAILABLE"


def test_durable_runtime_certifies_and_restores_committed_subset(tmp_path):
    identities = {name: Identity(name) for name in ("p0", "p1", "p2", "p3")}
    witness_identities = [Identity(f"w{index}") for index in range(4)]
    backend = Ed25519StateMachineBackend(
        {name: identity.public_key_bytes for name, identity in identities.items()}
    )
    machine = SampRoundStateMachine(
        parameters(), 7, backend, require_stage_certificates=True
    )
    store = StateMachineStore(tmp_path / "round-state.json")
    runtime = DurableRoundRuntime.create(
        machine, make_certifier(witness_identities), store
    )
    epoch = runtime.machine.parameters.setup_epoch_id
    runtime.apply(lambda m: m.open_readiness())
    for client_id, identity in identities.items():
        record = sign_record(
            ReadinessRecord(epoch, 7, client_id, True, b""),
            identity,
            "SAMP-READINESS-V1",
        )
        runtime.apply(lambda m, value=record: m.post_readiness(value))
    runtime.apply(lambda m: m.fix_roster(tuple(identities)))

    # p3 drops after roster fixation, before committing.
    commitments = [
        sign_record(
            CommitmentRecord(epoch, 7, client_id, f"commit-{client_id}".encode(), b""),
            identities[client_id],
            "SAMP-COMMITMENT-RECORD-V1",
        )
        for client_id in ("p0", "p1", "p2")
    ]
    runtime.apply(lambda m: m.fix_commitments(commitments))
    assert runtime.machine.committed == ("p0", "p1", "p2")

    restored = DurableRoundRuntime.restore(
        backend,
        make_certifier(witness_identities),
        store,
        expected_head=runtime.machine.head,
    )
    assert restored.machine.roster == ("p0", "p1", "p2", "p3")
    assert restored.machine.committed == ("p0", "p1", "p2")
    assert restored.machine.stage is Stage.COMMITMENTS_FIXED
