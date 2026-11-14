from __future__ import annotations

import hashlib
from dataclasses import replace

import pytest

from real_threshold.protocol import ProtocolViolation
from real_threshold.state_machine import (
    BeaconRecord,
    CandidateRecord,
    CommitmentRecord,
    EpochParameters,
    OffsetRecord,
    PartialDecryptionRecord,
    ReadinessRecord,
    SampRoundStateMachine,
    Stage,
    TagRecord,
    UploadRecord,
)


class TestBackend:
    def verify_signature(self, signer_id, domain, payload, signature):
        expected = hashlib.sha256(
            b"UNSAFE-TEST-SIGNATURE" + signer_id.encode() + domain.encode() + payload
        ).digest()
        return signature == expected

    def verify_upload(self, record, commitment):
        return record.proof == b"valid-upload-proof"

    def verify_offset(self, record, commitments):
        return record.proof == b"valid-offset-proof"

    def verify_partial_decryption(self, record, aggregate_ciphertext):
        return record.validity_proof == b"valid-share-proof"

    def verify_tag(self, record, commitment, candidate, beacon):
        return record.proof == b"valid-tag-proof"

    def verify_final(self, candidate, beacon, offsets, tags):
        return all(record.tags[0] != 99 for record in tags)


def sign(record, signer_id, domain, backend):
    signature = hashlib.sha256(
        b"UNSAFE-TEST-SIGNATURE"
        + signer_id.encode()
        + domain.encode()
        + record.payload
    ).digest()
    return replace(record, signature=signature)


def parameters():
    return EpochParameters(
        protocol_version="samp-state-v1",
        setup_epoch_id=b"e" * 32,
        server_id="server",
        beacon_id="beacon",
        registered_clients=("p0", "p1", "p2", "p3"),
        key_holders=("p0", "p1", "p2"),
        threshold=2,
        roster_capacity=4,
        update_dimension=3,
        signed_bits=8,
        projections=2,
        verification_modulus=(1 << 31) - 1,
        backend_id="SAMP-BFV",
        public_key_digest=b"k" * 32,
        encoding_parameters_digest=b"n" * 32,
        proof_parameters_digest=b"z" * 32,
    )


def int_bytes(value):
    return value.to_bytes(8, "big")


def aggregate_ciphertexts(values):
    return int_bytes(sum(int.from_bytes(value, "big") for value in values))


def signed(record, signer_id, domain, backend):
    return sign(record, signer_id, domain, backend)


def build_until(machine, stop):
    backend = machine.backend
    epoch = machine.parameters.setup_epoch_id
    roster = ("p0", "p1", "p2")

    machine.open_readiness()
    for client_id in roster:
        record = ReadinessRecord(epoch, machine.round_id, client_id, True, b"")
        machine.post_readiness(
            signed(record, client_id, "SAMP-READINESS-V1", backend)
        )
    if stop == Stage.READINESS_OPEN:
        return
    machine.fix_roster(roster)
    if stop == Stage.ROSTER_FIXED:
        return

    commitments = []
    for client_id in roster:
        record = CommitmentRecord(
            epoch, machine.round_id, client_id, f"commit-{client_id}".encode(), b""
        )
        commitments.append(
            signed(record, client_id, "SAMP-COMMITMENT-RECORD-V1", backend)
        )
    machine.fix_commitments(commitments)
    if stop == Stage.COMMITMENTS_FIXED:
        return

    uploads = []
    for index, client_id in enumerate(roster, start=1):
        commitment = machine.commitments[client_id]
        record = UploadRecord(
            epoch,
            machine.round_id,
            client_id,
            machine.commitment_manifest_digest,
            commitment.commitment_digest,
            int_bytes(index),
            hashlib.sha256(f"offset-{client_id}".encode()).digest(),
            b"valid-upload-proof",
            b"",
        )
        uploads.append(signed(record, client_id, "SAMP-UPLOAD-RECORD-V1", backend))
    machine.fix_uploads(uploads, int_bytes(6), aggregate_ciphertexts)
    if stop == Stage.UPLOADS_FIXED:
        return

    authorization = machine.expected_authorization_digest
    partials = []
    for client_id in ("p0", "p1"):
        record = PartialDecryptionRecord(
            epoch,
            machine.round_id,
            client_id,
            authorization,
            f"share-{client_id}".encode(),
            b"valid-share-proof",
            b"",
        )
        partials.append(
            signed(
                record,
                client_id,
                "SAMP-PARTIAL-DECRYPTION-V1",
                backend,
            )
        )
    authorization = machine.authorize_decryption(partials)
    if stop == Stage.DECRYPTION_AUTHORIZED:
        return

    offsets = []
    for index, client_id in enumerate(("p0", "p1")):
        record = OffsetRecord(
            epoch,
            machine.round_id,
            client_id,
            authorization,
            (7 + index, 11 + index),
            b"valid-offset-proof",
            b"",
        )
        offsets.append(signed(record, client_id, "SAMP-OFFSET-RECORD-V1", backend))
    machine.fix_aggregate_offsets(offsets)
    if stop == Stage.AGGREGATE_OFFSETS_FIXED:
        return

    candidate = CandidateRecord(
        epoch,
        machine.round_id,
        "server",
        authorization,
        ("p0", "p1"),
        (3, -2, 9),
        b"",
    )
    candidate = signed(candidate, "server", "SAMP-CANDIDATE-RECORD-V1", backend)
    machine.fix_candidate(candidate)
    if stop == Stage.CANDIDATE_FIXED:
        return

    beacon = BeaconRecord(
        epoch,
        machine.round_id,
        "beacon",
        machine.candidate_digest,
        b"public-beacon-output",
        b"",
    )
    beacon = signed(beacon, "beacon", "SAMP-BEACON-RECORD-V1", backend)
    machine.fix_beacon(beacon)
    if stop == Stage.BEACON_FIXED:
        return

    tags = []
    for index, client_id in enumerate(roster):
        record = TagRecord(
            epoch,
            machine.round_id,
            client_id,
            machine.candidate_digest,
            machine.beacon_digest,
            (17 + index, 23 + index),
            b"valid-tag-proof",
            b"",
        )
        tags.append(signed(record, client_id, "SAMP-TAG-RECORD-V1", backend))
    machine.fix_tags(tags)
    if stop == Stage.TAGS_FIXED:
        return
    machine.accept()


def new_machine():
    return SampRoundStateMachine(parameters(), 7, TestBackend())


def test_honest_round_reaches_accepted_with_one_digest_chain():
    machine = new_machine()
    build_until(machine, Stage.ACCEPTED)
    assert machine.stage == Stage.ACCEPTED
    assert [snapshot.stage for snapshot in machine.history] == [
        Stage.EPOCH_SETUP,
        Stage.READINESS_OPEN,
        Stage.ROSTER_FIXED,
        Stage.COMMITMENTS_FIXED,
        Stage.UPLOADS_FIXED,
        Stage.DECRYPTION_AUTHORIZED,
        Stage.AGGREGATE_OFFSETS_FIXED,
        Stage.CANDIDATE_FIXED,
        Stage.BEACON_FIXED,
        Stage.TAGS_FIXED,
        Stage.ACCEPTED,
    ]
    assert all(
        current.previous_digest == previous.digest
        for previous, current in zip(machine.history, machine.history[1:])
    )


def test_roster_requires_ready_unique_registered_clients():
    machine = new_machine()
    machine.open_readiness()
    record = ReadinessRecord(parameters().setup_epoch_id, 7, "p0", True, b"")
    machine.post_readiness(signed(record, "p0", "SAMP-READINESS-V1", machine.backend))
    with pytest.raises(ProtocolViolation, match="identities must be unique"):
        machine.fix_roster(("p0", "p0"))
    with pytest.raises(ProtocolViolation, match="not ready"):
        machine.fix_roster(("p0", "p1"))


def test_commitment_identity_set_must_equal_roster():
    machine = new_machine()
    build_until(machine, Stage.ROSTER_FIXED)
    record = CommitmentRecord(parameters().setup_epoch_id, 7, "p0", b"c0", b"")
    record = signed(record, "p0", "SAMP-COMMITMENT-RECORD-V1", machine.backend)
    with pytest.raises(ProtocolViolation, match="does not equal"):
        machine.fix_commitments((record,))


def test_commitment_manifest_rejects_duplicate_and_extra_identities():
    machine = new_machine()
    build_until(machine, Stage.ROSTER_FIXED)
    records = []
    for client_id in machine.roster:
        record = CommitmentRecord(
            parameters().setup_epoch_id,
            7,
            client_id,
            f"commit-{client_id}".encode(),
            b"",
        )
        records.append(
            signed(record, client_id, "SAMP-COMMITMENT-RECORD-V1", machine.backend)
        )
    with pytest.raises(ProtocolViolation, match="duplicate record"):
        machine.fix_commitments((*records, records[0]))

    extra = CommitmentRecord(
        parameters().setup_epoch_id, 7, "p3", b"commit-p3", b""
    )
    extra = signed(extra, "p3", "SAMP-COMMITMENT-RECORD-V1", machine.backend)
    with pytest.raises(ProtocolViolation, match="does not equal"):
        machine.fix_commitments((*records, extra))


def test_upload_rejects_wrong_manifest_binding():
    machine = new_machine()
    build_until(machine, Stage.COMMITMENTS_FIXED)
    records = []
    for index, client_id in enumerate(machine.roster, start=1):
        commitment = machine.commitments[client_id]
        record = UploadRecord(
            parameters().setup_epoch_id,
            7,
            client_id,
            b"x" * 32,
            commitment.commitment_digest,
            int_bytes(index),
            b"o" * 32,
            b"valid-upload-proof",
            b"",
        )
        records.append(signed(record, client_id, "SAMP-UPLOAD-RECORD-V1", machine.backend))
    with pytest.raises(ProtocolViolation, match="manifest digest mismatch"):
        machine.fix_uploads(records, int_bytes(6), aggregate_ciphertexts)


def test_upload_rejects_aggregate_substitution():
    machine = new_machine()
    build_until(machine, Stage.COMMITMENTS_FIXED)
    records = []
    for index, client_id in enumerate(machine.roster, start=1):
        commitment = machine.commitments[client_id]
        record = UploadRecord(
            parameters().setup_epoch_id,
            7,
            client_id,
            machine.commitment_manifest_digest,
            commitment.commitment_digest,
            int_bytes(index),
            b"o" * 32,
            b"valid-upload-proof",
            b"",
        )
        records.append(signed(record, client_id, "SAMP-UPLOAD-RECORD-V1", machine.backend))
    with pytest.raises(ProtocolViolation, match="exact roster ciphertext sum"):
        machine.fix_uploads(records, int_bytes(7), aggregate_ciphertexts)


def test_offsets_require_threshold_and_authorized_digest():
    machine = new_machine()
    build_until(machine, Stage.DECRYPTION_AUTHORIZED)
    record = OffsetRecord(
        parameters().setup_epoch_id,
        7,
        "p0",
        machine.authorization_digest,
        (1, 2),
        b"valid-offset-proof",
        b"",
    )
    record = signed(record, "p0", "SAMP-OFFSET-RECORD-V1", machine.backend)
    with pytest.raises(ProtocolViolation, match="fewer than threshold"):
        machine.fix_aggregate_offsets((record,))


def test_partial_decryptions_require_threshold_and_exact_authorization():
    machine = new_machine()
    build_until(machine, Stage.UPLOADS_FIXED)
    authorization = machine.expected_authorization_digest
    records = []
    for client_id in ("p0", "p1"):
        record = PartialDecryptionRecord(
            parameters().setup_epoch_id,
            7,
            client_id,
            authorization,
            f"share-{client_id}".encode(),
            b"valid-share-proof",
            b"",
        )
        records.append(
            signed(
                record,
                client_id,
                "SAMP-PARTIAL-DECRYPTION-V1",
                machine.backend,
            )
        )
    with pytest.raises(ProtocolViolation, match="fewer than threshold"):
        machine.authorize_decryption(records[:1])
    wrong = replace(records[1], authorization_digest=b"x" * 32)
    wrong = signed(
        wrong,
        wrong.key_holder_id,
        "SAMP-PARTIAL-DECRYPTION-V1",
        machine.backend,
    )
    with pytest.raises(ProtocolViolation, match="authorization mismatch"):
        machine.authorize_decryption((records[0], wrong))


def test_candidate_cannot_precede_offset_manifest():
    machine = new_machine()
    build_until(machine, Stage.DECRYPTION_AUTHORIZED)
    record = CandidateRecord(
        parameters().setup_epoch_id,
        7,
        "server",
        machine.authorization_digest,
        ("p0", "p1"),
        (0, 0, 0),
        b"",
    )
    with pytest.raises(ProtocolViolation, match="expected stage"):
        machine.fix_candidate(record)


def test_beacon_must_bind_fixed_candidate():
    machine = new_machine()
    build_until(machine, Stage.CANDIDATE_FIXED)
    record = BeaconRecord(
        parameters().setup_epoch_id,
        7,
        "beacon",
        b"x" * 32,
        b"output",
        b"",
    )
    record = signed(record, "beacon", "SAMP-BEACON-RECORD-V1", machine.backend)
    with pytest.raises(ProtocolViolation, match="not bound"):
        machine.fix_beacon(record)


def test_fixed_candidate_cannot_be_replaced():
    machine = new_machine()
    build_until(machine, Stage.CANDIDATE_FIXED)
    replacement = replace(machine.candidate, candidate=(4, -2, 9), signature=b"")
    replacement = signed(
        replacement, "server", "SAMP-CANDIDATE-RECORD-V1", machine.backend
    )
    with pytest.raises(ProtocolViolation, match="expected stage"):
        machine.fix_candidate(replacement)


def test_tags_require_exact_roster():
    machine = new_machine()
    build_until(machine, Stage.BEACON_FIXED)
    records = []
    for client_id in ("p0", "p1"):
        record = TagRecord(
            parameters().setup_epoch_id,
            7,
            client_id,
            machine.candidate_digest,
            machine.beacon_digest,
            (1, 2),
            b"valid-tag-proof",
            b"",
        )
        records.append(signed(record, client_id, "SAMP-TAG-RECORD-V1", machine.backend))
    with pytest.raises(ProtocolViolation, match="does not equal"):
        machine.fix_tags(records)


def test_tags_reject_duplicate_and_cross_round_records():
    machine = new_machine()
    build_until(machine, Stage.BEACON_FIXED)
    records = []
    for client_id in machine.roster:
        record = TagRecord(
            parameters().setup_epoch_id,
            7,
            client_id,
            machine.candidate_digest,
            machine.beacon_digest,
            (1, 2),
            b"valid-tag-proof",
            b"",
        )
        records.append(
            signed(record, client_id, "SAMP-TAG-RECORD-V1", machine.backend)
        )
    with pytest.raises(ProtocolViolation, match="duplicate record"):
        machine.fix_tags((*records, records[0]))

    replay = replace(records[0], round_id=6, signature=b"")
    replay = signed(replay, "p0", "SAMP-TAG-RECORD-V1", machine.backend)
    with pytest.raises(ProtocolViolation, match="round mismatch"):
        machine.fix_tags((replay, *records[1:]))


def test_abort_is_terminal_and_retry_has_fresh_round_without_artifacts():
    machine = new_machine()
    machine.open_readiness()
    machine.abort("MISSING-READINESS")
    assert machine.stage == Stage.ABORTED
    with pytest.raises(ProtocolViolation, match="expected stage"):
        machine.open_readiness()
    with pytest.raises(ProtocolViolation, match="fresh round"):
        machine.retry(7)
    retry = machine.retry(8)
    assert retry.stage == Stage.EPOCH_SETUP
    assert retry.round_id == 8
    assert not retry.readiness and not retry.roster and not retry.commitments


def test_membership_change_requires_new_epoch_parameters():
    original = parameters()
    changed = replace(original, registered_clients=original.registered_clients + ("p4",))
    assert changed.digest != original.digest


def test_fixed_manifests_are_read_only():
    machine = new_machine()
    build_until(machine, Stage.TAGS_FIXED)
    with pytest.raises(TypeError):
        machine.commitments["p0"] = machine.commitments["p1"]
    with pytest.raises(TypeError):
        machine.uploads["p0"] = machine.uploads["p1"]
    with pytest.raises(TypeError):
        machine.offsets["p0"] = machine.offsets["p1"]
    with pytest.raises(TypeError):
        machine.tags["p0"] = machine.tags["p1"]
