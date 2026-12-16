from __future__ import annotations

import hashlib
from dataclasses import replace

import pytest
from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat

from real_threshold.protocol import ProtocolViolation
from real_threshold.state_machine import (
    BLS12_381_SCALAR_FIELD,
    CHALLENGE_SEED_DOMAIN,
    EPOCH_PARAMETERS_DOMAIN,
    _record_digest,
    P1_PROJECTIONS,
    P1_VERIFICATION_MODULUS,
    P2_PROJECTIONS,
    P2_VERIFICATION_MODULUS,
    BeaconRecord,
    BlindingShareRecord,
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
    derive_challenge_seed,
    round_challenges,
)

PROJECTIONS = P1_PROJECTIONS
MERSENNE_31 = P1_VERIFICATION_MODULUS
BLS12_381_R = BLS12_381_SCALAR_FIELD


def mask_key(client_id):
    """Deterministic valid X25519 public key for control-flow tests."""

    private = X25519PrivateKey.from_private_bytes(
        hashlib.sha256(b"UNSAFE-TEST-MASK-KEY" + client_id.encode()).digest()
    )
    return private.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw)


def field_vector(start):
    """One canonical field element per projection."""

    return tuple(start + 4 * index for index in range(PROJECTIONS))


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

    def verify_blinding_share(self, record, commitments):
        return record.proof == b"valid-opening-proof"

    def verify_fallback(self, candidate, commitments, openings):
        # Record what the state machine hands to the fallback check.
        self.fallback_commitment_ids = tuple(item.client_id for item in commitments)
        return True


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
        registered_clients=("p0", "p1", "p2", "p3"),
        key_holders=("p0", "p1", "p2"),
        threshold=2,
        roster_capacity=4,
        min_honest=2,
        update_dimension=3,
        signed_bits=8,
        projections=PROJECTIONS,
        verification_modulus=MERSENNE_31,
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


def build_until(
    machine,
    stop,
    *,
    roster=("p0", "p1", "p2"),
    committed=None,
    contributors=None,
    fallback=False,
    mask_keys=None,
    refixes=(),
):
    """Drive one round; ``committed``/``contributors`` model dropouts.

    ``refixes`` re-fixes S after ``UPLOADS_FIXED`` (a member of S dropped);
    partials and the candidate then come from the last S.
    """

    backend = machine.backend
    epoch = machine.parameters.setup_epoch_id
    committed = tuple(roster if committed is None else committed)
    contributors = tuple(committed if contributors is None else contributors)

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
    for client_id in committed:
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
        if client_id not in contributors:
            continue
        commitment = machine.commitments[client_id]
        record = UploadRecord(
            epoch,
            machine.round_id,
            client_id,
            machine.commitment_manifest_digest,
            commitment.commitment_digest,
            int_bytes(index),
            hashlib.sha256(f"offset-{client_id}".encode()).digest(),
            (mask_keys or {}).get(client_id, mask_key(client_id)),
            b"valid-upload-proof",
            b"",
        )
        uploads.append(signed(record, client_id, "SAMP-UPLOAD-RECORD-V2", backend))
    machine.fix_uploads(
        uploads,
        aggregate_ciphertexts([record.ciphertext for record in uploads]),
        aggregate_ciphertexts,
        decryption_set=("p0", "p1"),
    )
    if stop == Stage.UPLOADS_FIXED:
        return
    for decryption_set in refixes:
        machine.refix_decryption_set(decryption_set)
        if stop == machine.stage:
            return

    authorization = machine.expected_authorization_digest
    partials = []
    for client_id in machine.decryption_set:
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
            field_vector(7 + index),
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
        tuple(machine.decryption_set),
        (3, -2, 9),
        b"",
    )
    candidate = signed(candidate, "server", "SAMP-CANDIDATE-RECORD-V1", backend)
    machine.fix_candidate(candidate)
    if stop == Stage.CANDIDATE_FIXED:
        return

    machine.fix_beacon()
    if stop == Stage.BEACON_FIXED:
        return

    if fallback:
        machine.fix_fallback_openings(make_openings(machine, ("p0", "p1")))
        if stop == Stage.FALLBACK_OPENINGS_FIXED:
            return
        machine.accept()
        return

    tags = []
    for client_id, values in honest_tag_values(machine, contributors).items():
        record = TagRecord(
            epoch,
            machine.round_id,
            client_id,
            machine.candidate_digest,
            machine.beacon_digest,
            values,
            b"valid-tag-proof",
            b"",
        )
        tags.append(signed(record, client_id, "SAMP-TAG-RECORD-V1", backend))
    machine.fix_tags(tags)
    if stop == Stage.TAGS_FIXED:
        return
    machine.accept()


def honest_tag_values(machine, contributors, candidate=None):
    """Tag vectors whose sums satisfy every projection equation for x*.

    The first contributors get fixed pseudo-random tags; the last one closes
    sum_i pi_{i,h} = <r_h, [x*]_q> + beta_h, as the masked tags of honest
    clients do once their masks cancel.
    """

    modulus = machine.parameters.verification_modulus
    projections = machine.parameters.projections
    vector = machine.candidate.candidate if candidate is None else candidate
    reduced = [value % modulus for value in vector]
    betas = machine.aggregate_offsets()
    targets = [
        (sum(r * x for r, x in zip(challenge, reduced)) + beta) % modulus
        for challenge, beta in zip(
            round_challenges(machine.parameters, machine.beacon), betas
        )
    ]
    values = {}
    for index, client_id in enumerate(contributors[:-1]):
        values[client_id] = field_vector(17 + index)
    values[contributors[-1]] = tuple(
        (target - sum(item[h] for item in values.values())) % modulus
        for h, target in enumerate(targets)
    )
    return {client_id: values[client_id] for client_id in contributors}


def make_openings(machine, holders, *, authorization=None, proof=b"valid-opening-proof"):
    records = []
    for client_id in holders:
        record = BlindingShareRecord(
            machine.parameters.setup_epoch_id,
            machine.round_id,
            client_id,
            machine.authorization_digest if authorization is None else authorization,
            f"omega-share-{client_id}".encode(),
            proof,
            b"",
        )
        records.append(
            signed(record, client_id, "SAMP-BLINDING-SHARE-RECORD-V1", machine.backend)
        )
    return records


def new_machine():
    return SampRoundStateMachine(parameters(), 7, TestBackend())


FULL_ROSTER = ("p0", "p1", "p2", "p3")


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
        machine.fix_roster(("p0", "p1", "p2"))


def test_parameters_require_min_honest_at_least_two():
    with pytest.raises(ProtocolViolation, match="h_min"):
        replace(parameters(), min_honest=1).validate()
    with pytest.raises(ProtocolViolation, match="h_min"):
        replace(parameters(), min_honest=True).validate()
    assert parameters().n_min == 3  # t - 1 + h_min = 2 - 1 + 2


def test_parameters_reject_n_min_above_roster_capacity():
    with pytest.raises(ProtocolViolation, match="exceeds roster capacity"):
        replace(parameters(), min_honest=4).validate()


def test_min_honest_is_bound_into_epoch_digest():
    assert replace(parameters(), min_honest=3).digest != parameters().digest


def test_roster_below_n_min_is_rejected():
    machine = new_machine()
    machine.open_readiness()
    for client_id in ("p0", "p1"):
        record = ReadinessRecord(parameters().setup_epoch_id, 7, client_id, True, b"")
        machine.post_readiness(
            signed(record, client_id, "SAMP-READINESS-V1", machine.backend)
        )
    # Two clients satisfy the old t-only bound but not n_min = 3.
    with pytest.raises(ProtocolViolation, match="n_min"):
        machine.fix_roster(("p0", "p1"))


def test_committed_set_must_reach_n_min():
    machine = new_machine()
    build_until(machine, Stage.ROSTER_FIXED)
    record = CommitmentRecord(parameters().setup_epoch_id, 7, "p0", b"c0", b"")
    record = signed(record, "p0", "SAMP-COMMITMENT-RECORD-V1", machine.backend)
    with pytest.raises(ProtocolViolation, match="fewer than n_min commitments"):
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
    with pytest.raises(ProtocolViolation, match="outside the fixed roster"):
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
            mask_key(client_id),
            b"valid-upload-proof",
            b"",
        )
        records.append(signed(record, client_id, "SAMP-UPLOAD-RECORD-V2", machine.backend))
    with pytest.raises(ProtocolViolation, match="manifest digest mismatch"):
        machine.fix_uploads(records, int_bytes(6), aggregate_ciphertexts, decryption_set=("p0", "p1"))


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
            mask_key(client_id),
            b"valid-upload-proof",
            b"",
        )
        records.append(signed(record, client_id, "SAMP-UPLOAD-RECORD-V2", machine.backend))
    with pytest.raises(ProtocolViolation, match="exact contributor-set ciphertext sum"):
        machine.fix_uploads(records, int_bytes(7), aggregate_ciphertexts, decryption_set=("p0", "p1"))


def test_offsets_require_threshold_and_authorized_digest():
    machine = new_machine()
    build_until(machine, Stage.DECRYPTION_AUTHORIZED)
    record = OffsetRecord(
        parameters().setup_epoch_id,
        7,
        "p0",
        machine.authorization_digest,
        field_vector(1),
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


def test_challenge_seed_is_recomputable_from_candidate_snapshot():
    machine = new_machine()
    build_until(machine, Stage.BEACON_FIXED)
    epoch = parameters().setup_epoch_id
    expected = BeaconRecord.derive(epoch, 7, machine.candidate_digest)

    assert machine.beacon == expected
    assert machine.beacon.output == derive_challenge_seed(
        epoch, 7, machine.candidate_digest
    )
    assert CHALLENGE_SEED_DOMAIN == "SAMP-RO-CHALLENGE-SEED-V1"
    # Any change to the candidate snapshot, round, or epoch changes the seed.
    assert derive_challenge_seed(epoch, 7, b"x" * 32) != expected.output
    assert derive_challenge_seed(epoch, 8, machine.candidate_digest) != expected.output
    assert derive_challenge_seed(b"f" * 32, 7, machine.candidate_digest) != expected.output

    challenges = round_challenges(machine.parameters, machine.beacon)
    assert len(challenges) == PROJECTIONS
    assert all(len(vector) == parameters().update_dimension for vector in challenges)
    assert all(0 <= value < MERSENNE_31 for vector in challenges for value in vector)
    assert challenges == round_challenges(machine.parameters, expected)


def test_challenge_seed_is_identical_for_independent_verifiers():
    first, second = new_machine(), new_machine()
    build_until(first, Stage.BEACON_FIXED)
    build_until(second, Stage.BEACON_FIXED)
    assert first.beacon == second.beacon
    assert first.beacon_digest == second.beacon_digest


def test_beacon_cannot_precede_candidate_or_be_refixed():
    machine = new_machine()
    build_until(machine, Stage.AGGREGATE_OFFSETS_FIXED)
    with pytest.raises(ProtocolViolation, match="expected stage"):
        machine.fix_beacon()

    machine = new_machine()
    build_until(machine, Stage.BEACON_FIXED)
    with pytest.raises(ProtocolViolation, match="expected stage"):
        machine.fix_beacon()


@pytest.mark.parametrize(
    "projections, modulus",
    [
        (5, MERSENNE_31),  # 5 * 30.99 = 155 bits: the old beacon setting
        (8, MERSENNE_31),  # 248 bits
        (1, BLS12_381_R),  # log2 r = 254.86 bits
        (1, 1 << 255),  # exactly 2^255 is not enough
    ],
)
def test_parameters_reject_insufficient_beaconless_challenge_space(projections, modulus):
    with pytest.raises(ProtocolViolation, match="projections \\* log2"):
        replace(
            parameters(), projections=projections, verification_modulus=modulus
        ).validate()


@pytest.mark.parametrize(
    "projections, modulus",
    [
        (9, MERSENNE_31),  # 278.99 bits: the prototype default
        (1, (1 << 255) + 1),
        (2, BLS12_381_R),
        (1 << 63, MERSENNE_31),  # no large power is computed
    ],
)
def test_parameters_accept_sufficient_beaconless_challenge_space(projections, modulus):
    replace(parameters(), projections=projections, verification_modulus=modulus).validate()


def test_challenge_profiles_p1_and_p2():
    assert (P1_VERIFICATION_MODULUS, P1_PROJECTIONS) == ((1 << 31) - 1, 9)
    assert (P2_VERIFICATION_MODULUS, P2_PROJECTIONS) == (BLS12_381_R, 2)
    assert BLS12_381_R.bit_length() == 255
    for modulus, projections in (
        (P1_VERIFICATION_MODULUS, P1_PROJECTIONS),
        (P2_VERIFICATION_MODULUS, P2_PROJECTIONS),
    ):
        replace(
            parameters(), projections=projections, verification_modulus=modulus
        ).validate()
    with pytest.raises(ProtocolViolation, match="projections \\* log2"):
        replace(
            parameters(),
            projections=P2_PROJECTIONS - 1,
            verification_modulus=P2_VERIFICATION_MODULUS,
        ).validate()


def test_beacon_identity_is_no_longer_an_epoch_parameter():
    assert not hasattr(parameters(), "beacon_id")


def test_fixed_candidate_cannot_be_replaced():
    machine = new_machine()
    build_until(machine, Stage.CANDIDATE_FIXED)
    replacement = replace(machine.candidate, candidate=(4, -2, 9), signature=b"")
    replacement = signed(
        replacement, "server", "SAMP-CANDIDATE-RECORD-V1", machine.backend
    )
    with pytest.raises(ProtocolViolation, match="expected stage"):
        machine.fix_candidate(replacement)


def test_tags_require_exact_contributor_set():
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
            field_vector(1),
            b"valid-tag-proof",
            b"",
        )
        records.append(signed(record, client_id, "SAMP-TAG-RECORD-V1", machine.backend))
    with pytest.raises(ProtocolViolation, match="does not equal the contributor set"):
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
            field_vector(1),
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


# --- Dropout tolerance after participant selection ------------------------


def _upload_records(machine, client_ids):
    records = []
    for index, client_id in enumerate(machine.roster, start=1):
        if client_id not in client_ids:
            continue
        commitment = machine.commitments[client_id]
        record = UploadRecord(
            machine.parameters.setup_epoch_id,
            machine.round_id,
            client_id,
            machine.commitment_manifest_digest,
            commitment.commitment_digest,
            int_bytes(index),
            hashlib.sha256(f"offset-{client_id}".encode()).digest(),
            mask_key(client_id),
            b"valid-upload-proof",
            b"",
        )
        records.append(
            signed(record, client_id, "SAMP-UPLOAD-RECORD-V2", machine.backend)
        )
    return records


def _fix_uploads(machine, client_ids, decryption_set=("p0", "p1")):
    records = _upload_records(machine, client_ids)
    kwargs = {} if decryption_set is None else {"decryption_set": decryption_set}
    machine.fix_uploads(
        records,
        aggregate_ciphertexts([record.ciphertext for record in records]),
        aggregate_ciphertexts,
        **kwargs,
    )


def test_dropout_before_commitment_shrinks_committed_set():
    machine = new_machine()
    build_until(
        machine, Stage.ACCEPTED, roster=FULL_ROSTER, committed=("p0", "p1", "p2")
    )
    assert machine.stage == Stage.ACCEPTED
    assert machine.roster == FULL_ROSTER
    assert machine.committed == ("p0", "p1", "p2")
    assert machine.contributors == ("p0", "p1", "p2")


def test_dropout_during_upload_accepts_n_min_contributors():
    machine = new_machine()
    build_until(
        machine,
        Stage.ACCEPTED,
        roster=FULL_ROSTER,
        contributors=("p0", "p2", "p3"),
    )
    assert machine.stage == Stage.ACCEPTED
    assert machine.committed == FULL_ROSTER
    assert machine.contributors == ("p0", "p2", "p3")
    assert set(machine.tags) == {"p0", "p2", "p3"}


def test_contributor_set_below_n_min_is_rejected():
    machine = new_machine()
    build_until(machine, Stage.COMMITMENTS_FIXED, roster=FULL_ROSTER)
    with pytest.raises(ProtocolViolation, match="fewer than n_min uploads"):
        _fix_uploads(machine, ("p0", "p1"))
    assert machine.stage == Stage.COMMITMENTS_FIXED


def test_upload_from_uncommitted_client_is_rejected():
    machine = new_machine()
    build_until(
        machine,
        Stage.COMMITMENTS_FIXED,
        roster=FULL_ROSTER,
        committed=("p0", "p1", "p2"),
    )
    records = _upload_records(machine, ("p0", "p1", "p2"))
    # p3 is rostered but never committed; forge an upload bound to p0's slot.
    stray = replace(records[0], client_id="p3", signature=b"")
    stray = signed(stray, "p3", "SAMP-UPLOAD-RECORD-V2", machine.backend)
    with pytest.raises(ProtocolViolation, match="outside the committed set"):
        machine.fix_uploads(
            (*records, stray),
            aggregate_ciphertexts([r.ciphertext for r in (*records, stray)]),
            aggregate_ciphertexts,
            decryption_set=("p0", "p1"),
        )


def test_aggregate_must_cover_exactly_the_contributor_set():
    machine = new_machine()
    build_until(machine, Stage.COMMITMENTS_FIXED, roster=FULL_ROSTER)
    records = _upload_records(machine, ("p0", "p1", "p2"))
    # Sum over a different set (here: including p3's ciphertext 4) is rejected.
    with pytest.raises(ProtocolViolation, match="exact contributor-set ciphertext sum"):
        machine.fix_uploads(records, int_bytes(1 + 2 + 3 + 4), aggregate_ciphertexts, decryption_set=("p0", "p1"))


def test_second_contributor_set_in_same_round_is_rejected():
    """Same-round subset subtraction: only one M_e (one sum) per round."""

    machine = new_machine()
    build_until(machine, Stage.COMMITMENTS_FIXED, roster=FULL_ROSTER)
    _fix_uploads(machine, ("p0", "p1", "p2"))
    with pytest.raises(ProtocolViolation, match="expected stage"):
        _fix_uploads(machine, ("p0", "p1", "p3"))
    assert machine.contributors == ("p0", "p1", "p2")


def test_decryption_shares_for_another_subset_are_rejected():
    """A share authorized for M_e' cannot be used for the fixed M_e."""

    first = new_machine()
    build_until(first, Stage.COMMITMENTS_FIXED, roster=FULL_ROSTER)
    _fix_uploads(first, ("p0", "p1", "p2"))
    other = new_machine()
    build_until(other, Stage.COMMITMENTS_FIXED, roster=FULL_ROSTER)
    _fix_uploads(other, ("p0", "p1", "p3"))
    assert first.expected_authorization_digest != other.expected_authorization_digest

    records = []
    for client_id in ("p0", "p1"):
        record = PartialDecryptionRecord(
            parameters().setup_epoch_id,
            7,
            client_id,
            other.expected_authorization_digest,
            f"share-{client_id}".encode(),
            b"valid-share-proof",
            b"",
        )
        records.append(
            signed(record, client_id, "SAMP-PARTIAL-DECRYPTION-V1", first.backend)
        )
    with pytest.raises(ProtocolViolation, match="authorization mismatch"):
        first.authorize_decryption(records)


def test_candidate_range_uses_contributor_count():
    machine = new_machine()
    build_until(
        machine,
        Stage.AGGREGATE_OFFSETS_FIXED,
        roster=FULL_ROSTER,
        contributors=("p0", "p1", "p2"),
    )
    delta = (1 << (parameters().signed_bits - 1)) - 1
    too_large = CandidateRecord(
        parameters().setup_epoch_id,
        7,
        "server",
        machine.authorization_digest,
        ("p0", "p1"),
        (3 * delta + 1, 0, 0),  # fits 4 contributors, not the 3 in M_e
        b"",
    )
    too_large = signed(too_large, "server", "SAMP-CANDIDATE-RECORD-V1", machine.backend)
    with pytest.raises(ProtocolViolation, match="outside the public aggregate range"):
        machine.fix_candidate(too_large)


def test_tags_from_dropped_client_are_rejected():
    machine = new_machine()
    build_until(
        machine,
        Stage.BEACON_FIXED,
        roster=FULL_ROSTER,
        contributors=("p0", "p1", "p2"),
    )
    records = []
    for client_id in FULL_ROSTER:
        record = TagRecord(
            parameters().setup_epoch_id,
            7,
            client_id,
            machine.candidate_digest,
            machine.beacon_digest,
            field_vector(1),
            b"valid-tag-proof",
            b"",
        )
        records.append(signed(record, client_id, "SAMP-TAG-RECORD-V1", machine.backend))
    with pytest.raises(ProtocolViolation, match="does not equal the contributor set"):
        machine.fix_tags(records)


def test_fallback_path_accepts_with_threshold_openings():
    machine = new_machine()
    build_until(
        machine,
        Stage.ACCEPTED,
        roster=FULL_ROSTER,
        contributors=("p0", "p2", "p3"),
        fallback=True,
    )
    assert machine.stage == Stage.ACCEPTED
    stages = [snapshot.stage for snapshot in machine.history]
    assert stages[-3:] == [
        Stage.BEACON_FIXED,
        Stage.FALLBACK_OPENINGS_FIXED,
        Stage.ACCEPTED,
    ]
    assert Stage.TAGS_FIXED not in stages
    assert not machine.tags
    # The fallback check runs over exactly the contributor commitments.
    assert machine.backend.fallback_commitment_ids == ("p0", "p2", "p3")


def test_fallback_requires_threshold_openings():
    machine = new_machine()
    build_until(machine, Stage.BEACON_FIXED, roster=FULL_ROSTER)
    with pytest.raises(ProtocolViolation, match="fewer than threshold fallback"):
        machine.fix_fallback_openings(make_openings(machine, ("p0",)))


def test_fallback_openings_must_bind_authorized_sum():
    machine = new_machine()
    build_until(machine, Stage.BEACON_FIXED, roster=FULL_ROSTER)
    with pytest.raises(ProtocolViolation, match="fallback opening authorization mismatch"):
        machine.fix_fallback_openings(
            make_openings(machine, ("p0", "p1"), authorization=b"x" * 32)
        )


def test_fallback_rejects_invalid_opening_proof_and_outsiders():
    machine = new_machine()
    build_until(machine, Stage.BEACON_FIXED)
    with pytest.raises(ProtocolViolation, match="invalid fallback opening share"):
        machine.fix_fallback_openings(
            make_openings(machine, ("p0", "p1"), proof=b"bad")
        )
    with pytest.raises(ProtocolViolation, match="outside the roster"):
        machine.fix_fallback_openings(make_openings(machine, ("p0", "p3")))


def test_fallback_cannot_follow_tags_and_tags_cannot_follow_fallback():
    fast = new_machine()
    build_until(fast, Stage.TAGS_FIXED)
    with pytest.raises(ProtocolViolation, match="expected stage"):
        fast.fix_fallback_openings(make_openings(fast, ("p0", "p1")))

    slow = new_machine()
    build_until(slow, Stage.FALLBACK_OPENINGS_FIXED, fallback=True)
    with pytest.raises(ProtocolViolation, match="expected stage"):
        slow.fix_tags(())


def test_failed_fallback_check_blocks_acceptance():
    class RejectingFallback(TestBackend):
        def verify_fallback(self, candidate, commitments, openings):
            return False

    machine = SampRoundStateMachine(parameters(), 7, RejectingFallback())
    build_until(machine, Stage.FALLBACK_OPENINGS_FIXED, fallback=True)
    with pytest.raises(ProtocolViolation, match="fallback commitment verification failed"):
        machine.accept()
    assert machine.stage == Stage.FALLBACK_OPENINGS_FIXED


def test_accept_requires_a_completed_path():
    machine = new_machine()
    build_until(machine, Stage.BEACON_FIXED)
    with pytest.raises(ProtocolViolation, match="expected stage"):
        machine.accept()


def test_epoch_parameter_digest_domain_separates_challenge_functions():
    # V3 epochs used per-coordinate HashToField; V4 epochs use XOF expansion.
    assert EPOCH_PARAMETERS_DOMAIN == "SAMP-EPOCH-PARAMETERS-V4"
    epoch = parameters()
    assert epoch.digest == _record_digest("SAMP-EPOCH-PARAMETERS-V4", epoch.payload)
    assert epoch.digest != _record_digest("SAMP-EPOCH-PARAMETERS-V3", epoch.payload)


# --- Decryption set S: fixed before any share release ----------------------


def _partials(machine, holders, authorization=None):
    authorization = authorization or machine.expected_authorization_digest
    return [
        signed(
            PartialDecryptionRecord(
                machine.parameters.setup_epoch_id,
                machine.round_id,
                holder,
                authorization,
                f"share-{holder}".encode(),
                b"valid-share-proof",
                b"",
            ),
            holder,
            "SAMP-PARTIAL-DECRYPTION-V1",
            machine.backend,
        )
        for holder in holders
    ]


def _machine_with_set(decryption_set):
    machine = new_machine()
    build_until(machine, Stage.COMMITMENTS_FIXED, roster=FULL_ROSTER)
    _fix_uploads(machine, ("p0", "p1", "p2"), decryption_set=decryption_set)
    return machine


def test_default_decryption_set_is_every_key_holder():
    # The BFV prototype's case: S = all key holders (t = n behaviour).
    machine = _machine_with_set(None)
    assert machine.decryption_set == ("p0", "p1", "p2")
    with pytest.raises(ProtocolViolation, match="exactly the fixed decryption set"):
        machine.authorize_decryption(_partials(machine, ("p0", "p1")))
    assert machine.stage is Stage.UPLOADS_FIXED
    machine.authorize_decryption(_partials(machine, ("p0", "p1", "p2")))
    assert machine.stage is Stage.DECRYPTION_AUTHORIZED


def test_decryption_set_is_bound_into_the_authorization_digest():
    first = _machine_with_set(("p0", "p1"))
    second = _machine_with_set(("p0", "p2"))
    # Same uploads, same aggregate: only S differs.
    assert first.aggregate_ciphertext == second.aggregate_ciphertext
    assert first.expected_authorization_digest != second.expected_authorization_digest
    # A share released for S = {p0, p1} cannot serve S' = {p0, p2}.
    released = _partials(first, ("p0",))
    with pytest.raises(ProtocolViolation, match="authorization mismatch"):
        second.authorize_decryption([*released, *_partials(second, ("p2",))])


def test_partial_from_a_key_holder_outside_s_is_rejected():
    machine = _machine_with_set(("p0", "p1"))
    with pytest.raises(ProtocolViolation, match="outside the fixed decryption set"):
        machine.authorize_decryption(_partials(machine, ("p0", "p1", "p2")))
    with pytest.raises(ProtocolViolation, match="outside the fixed decryption set"):
        machine.authorize_decryption(_partials(machine, ("p0", "p2")))
    machine.authorize_decryption(_partials(machine, ("p1", "p0")))


@pytest.mark.parametrize(
    "decryption_set, message",
    [
        (("p0",), "smaller than the threshold"),
        (("p0", "p3"), "not a key holder"),
        (("p0", "p0", "p1"), "duplicate identity"),
        ("p0p1", "sequence of identities"),
    ],
)
def test_invalid_decryption_set_is_rejected_before_uploads_fix(decryption_set, message):
    machine = new_machine()
    build_until(machine, Stage.COMMITMENTS_FIXED, roster=FULL_ROSTER)
    with pytest.raises(ProtocolViolation, match=message):
        _fix_uploads(machine, ("p0", "p1", "p2"), decryption_set=decryption_set)
    assert machine.stage is Stage.COMMITMENTS_FIXED
    assert machine.decryption_set is None


def test_decryption_set_is_canonicalized_to_key_holder_order():
    machine = _machine_with_set(("p2", "p0"))
    assert machine.decryption_set == ("p0", "p2")


# --------------------------------------------------------------------------
# Re-fixing S for the same authorized sum
# --------------------------------------------------------------------------


@pytest.mark.parametrize("fallback", [False, True])
def test_refixed_decryption_set_completes_the_round(fallback):
    machine = new_machine()
    build_until(machine, Stage.UPLOADS_FIXED)
    aggregate, contributors = machine.aggregate_ciphertext, machine.contributors
    first = machine.expected_authorization_digest
    second = machine.refix_decryption_set(("p1", "p2"))
    assert machine.stage is Stage.DECRYPTION_SET_REFIXED_1
    assert machine.decryption_sets == (("p0", "p1"), ("p1", "p2"))
    assert second == machine.expected_authorization_digest != first
    # Same sum: M_e and c are untouched by the re-fix.
    assert machine.aggregate_ciphertext == aggregate and machine.contributors == contributors

    finished = new_machine()
    build_until(finished, Stage.ACCEPTED, refixes=(("p1", "p2"),), fallback=fallback)
    assert finished.stage is Stage.ACCEPTED
    assert finished.authorization_digest == second
    assert set(finished.partial_decryptions) == {"p1", "p2"}
    stages = [item.stage for item in finished.history]
    assert stages[4:7] == [
        Stage.UPLOADS_FIXED,
        Stage.DECRYPTION_SET_REFIXED_1,
        Stage.DECRYPTION_AUTHORIZED,
    ]


def test_partials_for_an_abandoned_set_do_not_count_after_a_refix():
    machine = new_machine()
    build_until(machine, Stage.UPLOADS_FIXED)
    abandoned = machine.expected_authorization_digest
    stale = _partials(machine, ("p0", "p1"))
    machine.refix_decryption_set(("p1", "p2"))
    # p1 is in both sets, but its share for S = {p0, p1} is bound to tau_ct(S).
    mixed = [stale[1]] + _partials(machine, ("p2",))
    with pytest.raises(ProtocolViolation, match="authorization mismatch"):
        machine.authorize_decryption(mixed)
    with pytest.raises(ProtocolViolation, match="outside the fixed decryption set"):
        machine.authorize_decryption(stale)
    assert machine.stage is Stage.DECRYPTION_SET_REFIXED_1
    with pytest.raises(ProtocolViolation, match="authorization mismatch"):
        machine.authorize_decryption(_partials(machine, ("p1", "p2"), abandoned))
    machine.authorize_decryption(_partials(machine, ("p1", "p2")))
    assert machine.stage is Stage.DECRYPTION_AUTHORIZED


def test_refix_refuses_a_set_already_fixed_this_round():
    machine = new_machine()
    build_until(machine, Stage.UPLOADS_FIXED)
    with pytest.raises(ProtocolViolation, match="already fixed in this round"):
        machine.refix_decryption_set(("p1", "p0"))  # canonicalized to S itself
    machine.refix_decryption_set(("p1", "p2"))
    with pytest.raises(ProtocolViolation, match="already fixed in this round"):
        machine.refix_decryption_set(("p0", "p1"))
    assert machine.stage is Stage.DECRYPTION_SET_REFIXED_1


def test_refixes_per_round_are_capped():
    from real_threshold.state_machine import MAX_DECRYPTION_SET_REFIXES

    assert MAX_DECRYPTION_SET_REFIXES == 2
    machine = new_machine()
    build_until(machine, Stage.UPLOADS_FIXED)
    machine.refix_decryption_set(("p1", "p2"))
    machine.refix_decryption_set(("p0", "p2"))
    assert machine.stage is Stage.DECRYPTION_SET_REFIXED_2
    with pytest.raises(ProtocolViolation, match="re-fix limit reached"):
        machine.refix_decryption_set(("p0", "p1", "p2"))
    assert len(machine.decryption_sets) == 3
    machine.authorize_decryption(_partials(machine, ("p0", "p2")))


@pytest.mark.parametrize(
    "decryption_set, message",
    [
        (("p2",), "smaller than the threshold"),
        (("p2", "p3"), "not a key holder"),
        (("p1", "p1"), "duplicate identity"),
    ],
)
def test_invalid_refixed_set_is_rejected_without_a_transition(decryption_set, message):
    machine = new_machine()
    build_until(machine, Stage.UPLOADS_FIXED)
    head = machine.head
    with pytest.raises(ProtocolViolation, match=message):
        machine.refix_decryption_set(decryption_set)
    assert machine.head == head and machine.decryption_sets == (("p0", "p1"),)


@pytest.mark.parametrize(
    "stop", [Stage.COMMITMENTS_FIXED, Stage.DECRYPTION_AUTHORIZED, Stage.ACCEPTED]
)
def test_refix_is_only_allowed_between_uploads_and_authorization(stop):
    """No S before the sum is fixed, and no second release once it is decrypted."""

    machine = new_machine()
    build_until(machine, stop)
    with pytest.raises(ProtocolViolation, match="expected stage"):
        machine.refix_decryption_set(("p1", "p2"))


def test_refix_cannot_change_the_sum():
    """A re-fix takes no aggregate; shares for another sum are refused."""

    machine = new_machine()
    build_until(machine, Stage.UPLOADS_FIXED)
    with pytest.raises(TypeError):
        machine.refix_decryption_set(("p1", "p2"), b"another-aggregate")  # type: ignore[call-arg]
    machine.refix_decryption_set(("p1", "p2"))
    from real_threshold.state_machine import authorization_digest

    other_sum = authorization_digest(machine.head, b"another-aggregate", ("p1", "p2"))
    with pytest.raises(ProtocolViolation, match="authorization mismatch"):
        machine.authorize_decryption(_partials(machine, ("p1", "p2"), other_sum))


def test_refix_requires_a_certified_current_stage():
    plain = new_machine()
    build_until(plain, Stage.UPLOADS_FIXED)
    plain.require_stage_certificates = True
    with pytest.raises(ProtocolViolation, match="lacks a quorum certificate"):
        plain.refix_decryption_set(("p1", "p2"))
    plain.certify_current_stage(b"\x02" * 32)
    plain.refix_decryption_set(("p1", "p2"))
    with pytest.raises(ProtocolViolation, match="lacks a quorum certificate"):
        plain.authorize_decryption(_partials(plain, ("p1", "p2")))
    plain.certify_current_stage(b"\x03" * 32)
    plain.authorize_decryption(_partials(plain, ("p1", "p2")))
