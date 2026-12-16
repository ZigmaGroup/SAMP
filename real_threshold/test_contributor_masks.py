"""Pairwise tag masks over the fixed contributor set M_e (state-machine flow)."""

from __future__ import annotations

from dataclasses import replace

import hashlib

import pytest

from real_threshold.protocol import ProtocolViolation
from real_threshold.state_machine import (
    X25519_FIELD_PRIME,
    X25519_SMALL_ORDER_U,
    SampRoundStateMachine,
    Stage,
    UploadRecord,
    validate_mask_public_key,
)
from real_threshold.state_machine_wire import machine_from_wire, machine_to_wire
from real_threshold.test_state_machine import (
    FULL_ROSTER,
    PROJECTIONS,
    TestBackend,
    aggregate_ciphertexts,
    build_until,
    int_bytes,
    mask_key,
    parameters,
    signed,
)
from real_threshold.verification import (
    ContributorMasker,
    RoundResponseLog,
    contributor_mask_keys,
    projection_tags,
    response_round_key,
)

MODULUS = parameters().verification_modulus
DROPPED = "p1"
CONTRIBUTORS = ("p0", "p2", "p3")


def vector(client_id):
    seed = int(client_id[1:]) + 1
    return [(seed * (slot + 3)) % 41 - 20 for slot in range(parameters().update_dimension)]


def offsets(client_id):
    seed = int(client_id[1:]) + 1
    return tuple((seed * 1_000_003 + 97 * h) % MODULUS for h in range(PROJECTIONS))


def new_masker(client_id, directory):
    return ContributorMasker(
        client_id,
        response_log=RoundResponseLog(directory / f"{client_id}-responses.json"),
    )


def round_at_beacon(directory, contributors=CONTRIBUTORS, *, maskers=None):
    """Four rostered clients; ``p1`` drops after committing (|M_e| = 3)."""

    maskers = maskers or {
        client_id: new_masker(client_id, directory) for client_id in FULL_ROSTER
    }
    machine = SampRoundStateMachine(parameters(), 7, TestBackend())
    build_until(
        machine,
        Stage.BEACON_FIXED,
        roster=FULL_ROSTER,
        contributors=contributors,
        mask_keys={client_id: masker.public_key_bytes for client_id, masker in maskers.items()},
    )
    return machine, maskers


def responses(machine, maskers, members):
    return {
        client_id: maskers[client_id].masked_tags(
            machine, projection_tags(machine, vector(client_id), offsets(client_id))
        )
        for client_id in members
    }


def column_sums(rows):
    return tuple(sum(column) % MODULUS for column in zip(*rows))


def test_masks_over_fixed_contributor_set_cancel_in_the_aggregate(tmp_path):
    machine, maskers = round_at_beacon(tmp_path)
    assert machine.contributors == CONTRIBUTORS
    assert set(contributor_mask_keys(machine)) == set(CONTRIBUTORS)

    masked = responses(machine, maskers, CONTRIBUTORS)
    unmasked = {
        client_id: projection_tags(machine, vector(client_id), offsets(client_id))
        for client_id in CONTRIBUTORS
    }
    assert column_sums(masked.values()) == column_sums(unmasked.values())
    assert all(masked[item] != unmasked[item] for item in CONTRIBUTORS)
    assert all(len(row) == PROJECTIONS for row in masked.values())


def test_dropped_committed_client_is_not_in_the_mask_set(tmp_path):
    machine, maskers = round_at_beacon(tmp_path)
    assert DROPPED in machine.committed and DROPPED not in machine.contributors
    with pytest.raises(ProtocolViolation, match="not in the fixed contributor set"):
        maskers[DROPPED].masked_tags(machine, (0,) * PROJECTIONS)


def test_missing_tag_leaves_masks_uncancelled_so_round_needs_fallback(tmp_path):
    machine, maskers = round_at_beacon(tmp_path)
    masked = responses(machine, maskers, CONTRIBUTORS)
    unmasked = {
        client_id: projection_tags(machine, vector(client_id), offsets(client_id))
        for client_id in CONTRIBUTORS
    }
    partial = [masked[item] for item in CONTRIBUTORS[:-1]]
    expected = [unmasked[item] for item in CONTRIBUTORS[:-1]]
    assert column_sums(partial) != column_sums(expected)


def test_mask_key_must_be_the_one_in_the_fixed_upload(tmp_path):
    machine, _ = round_at_beacon(tmp_path)
    impostor = new_masker("p0", tmp_path / "impostor")
    with pytest.raises(ProtocolViolation, match="does not carry this client's mask key"):
        impostor.masked_tags(machine, (0,) * PROJECTIONS)


def test_mask_key_is_bound_by_the_upload_signature(tmp_path):
    machine, maskers = round_at_beacon(tmp_path)
    record = machine.uploads["p0"]
    swapped = replace(record, mask_public_key=new_masker("x", tmp_path).public_key_bytes)
    assert swapped.payload != record.payload
    assert not machine.backend.verify_signature(
        "p0", "SAMP-UPLOAD-RECORD-V2", swapped.payload, record.signature
    )
    with pytest.raises(ProtocolViolation, match="mask_public_key must be exactly 32 bytes"):
        replace(record, mask_public_key=b"k" * 31).payload


def test_upload_with_substituted_mask_key_is_rejected_at_fixation(tmp_path):
    machine = SampRoundStateMachine(parameters(), 7, TestBackend())
    build_until(machine, Stage.COMMITMENTS_FIXED, roster=FULL_ROSTER)
    probe = SampRoundStateMachine(parameters(), 7, TestBackend())
    build_until(probe, Stage.UPLOADS_FIXED, roster=FULL_ROSTER)
    records = [probe.uploads[item] for item in probe.contributors]
    forged = replace(records[0], mask_public_key=b"z" * 32)
    with pytest.raises(ProtocolViolation, match="invalid SAMP-UPLOAD-RECORD-V2 signature"):
        machine.fix_uploads(
            (forged, *records[1:]),
            probe.aggregate_ciphertext,
            lambda values: probe.aggregate_ciphertext,
            decryption_set=("p0", "p1"),
        )


def test_mask_keys_survive_the_wire_round_trip(tmp_path):
    machine, _ = round_at_beacon(tmp_path)
    restored = machine_from_wire(machine_to_wire(machine), machine.backend)
    assert contributor_mask_keys(restored) == contributor_mask_keys(machine)


def test_masked_tags_only_at_beacon_fixed_and_with_canonical_inputs(tmp_path):
    machine = SampRoundStateMachine(parameters(), 7, TestBackend())
    masker = new_masker("p0", tmp_path / "early")
    build_until(
        machine,
        Stage.CANDIDATE_FIXED,
        roster=FULL_ROSTER,
        contributors=CONTRIBUTORS,
        mask_keys={"p0": masker.public_key_bytes},
    )
    with pytest.raises(ProtocolViolation, match="only at BEACON_FIXED"):
        masker.masked_tags(machine, (0,) * PROJECTIONS)

    machine, maskers = round_at_beacon(tmp_path)
    with pytest.raises(ProtocolViolation, match="one field element per projection"):
        maskers["p0"].masked_tags(machine, (0,) * (PROJECTIONS - 1))
    with pytest.raises(ProtocolViolation, match="one field element per projection"):
        maskers["p0"].masked_tags(machine, (MODULUS,) + (0,) * (PROJECTIONS - 1))


def test_mask_labels_bind_the_round(tmp_path):
    shared = {client_id: new_masker(client_id, tmp_path) for client_id in FULL_ROSTER}
    first, _ = round_at_beacon(tmp_path, maskers=shared)
    second = SampRoundStateMachine(parameters(), 8, TestBackend())
    build_until(
        second,
        Stage.BEACON_FIXED,
        roster=FULL_ROSTER,
        contributors=CONTRIBUTORS,
        mask_keys={client_id: masker.public_key_bytes for client_id, masker in shared.items()},
    )
    zero = (0,) * PROJECTIONS
    assert shared["p0"].masked_tags(first, zero) != shared["p0"].masked_tags(second, zero)


def test_round_response_log_survives_restart_and_allows_one_pair_per_round(tmp_path):
    path = tmp_path / "client" / "p0-responses.json"
    round_7 = response_round_key(b"e" * 32, 7)
    candidate, other, first, second = b"c" * 32, b"d" * 32, b"1" * 32, b"2" * 32
    RoundResponseLog(path).record(round_7, candidate, first)
    assert path.stat().st_mode & 0o777 == 0o600

    restarted = RoundResponseLog(path)
    restarted.record(round_7, candidate, first)  # idempotent retry
    with pytest.raises(ProtocolViolation, match="one candidate and challenge set per round"):
        restarted.record(round_7, other, first)  # second candidate
    with pytest.raises(ProtocolViolation, match="one candidate and challenge set per round"):
        restarted.record(round_7, candidate, second)  # second challenge set
    round_8 = response_round_key(b"e" * 32, 8)
    restarted.record(round_8, other, second)  # a fresh round is unaffected
    assert RoundResponseLog(path).answered(round_7) == (candidate, first)
    assert RoundResponseLog(path).answered(round_8) == (other, second)


def test_round_keys_separate_epochs_rounds_and_the_legacy_flow():
    keys = {
        response_round_key(b"e" * 32, 7),
        response_round_key(b"e" * 32, 8),
        response_round_key(b"f" * 32, 7),
        response_round_key(None, 7),
    }
    assert len(keys) == 4


@pytest.mark.parametrize(
    "content",
    [
        b"not json",
        b'{"schema":"other","rounds":{}}',
        b'{"schema":"samp-round-response-log-v1","rounds":{"AB":{}}}',
        b'{"schema":"samp-round-response-log-v1","rounds":{},"extra":1}',
        b'{"schema":"samp-challenge-response-log-v1","responses":{}}',
    ],
)
def test_round_response_log_rejects_corrupt_state(tmp_path, content):
    path = tmp_path / "log.json"
    path.write_bytes(content)
    with pytest.raises(ProtocolViolation):
        RoundResponseLog(path)


def test_masker_answers_one_candidate_per_round_even_after_restart(tmp_path):
    maskers = {client_id: new_masker(client_id, tmp_path) for client_id in FULL_ROSTER}
    first, _ = round_at_beacon(tmp_path, maskers=maskers)
    maskers["p0"].masked_tags(first, (0,) * PROJECTIONS)
    log = RoundResponseLog(tmp_path / "p0-responses.json")
    assert log.answered(response_round_key(b"e" * 32, 7)) == (
        first.candidate_digest,
        first.beacon_digest,
    )

    # The same round with another contributor set yields another candidate.
    second, _ = round_at_beacon(tmp_path, FULL_ROSTER, maskers=maskers)
    assert second.round_id == first.round_id
    assert second.candidate_digest != first.candidate_digest
    restarted = ContributorMasker(
        "p0",
        maskers["p0"]._private_key,
        response_log=RoundResponseLog(tmp_path / "p0-responses.json"),
    )
    with pytest.raises(ProtocolViolation, match="one candidate and challenge set per round"):
        restarted.masked_tags(second, (0,) * PROJECTIONS)
    # Re-answering the recorded candidate is still allowed.
    assert restarted.masked_tags(first, (0,) * PROJECTIONS) == maskers["p0"].masked_tags(
        first, (0,) * PROJECTIONS
    )

def _encode(u):
    return u.to_bytes(32, "little")


SMALL_ORDER_KEYS = [_encode(u) for u in sorted(X25519_SMALL_ORDER_U)]
NONCANONICAL_KEYS = [
    *(_encode(u + X25519_FIELD_PRIME) for u in sorted(X25519_SMALL_ORDER_U) if u < 19),
    _encode(X25519_FIELD_PRIME),
    _encode((1 << 255) - 1),
    *(_encode(u | (1 << 255)) for u in sorted(X25519_SMALL_ORDER_U)),
    _encode(int.from_bytes(mask_key("p0"), "little") | (1 << 255)),
]


@pytest.mark.parametrize("key", SMALL_ORDER_KEYS)
def test_small_order_mask_keys_are_rejected(key):
    with pytest.raises(ProtocolViolation, match="small order"):
        validate_mask_public_key(key)


@pytest.mark.parametrize("key", NONCANONICAL_KEYS)
def test_noncanonical_mask_keys_are_rejected(key):
    with pytest.raises(ProtocolViolation, match="not a canonical X25519 encoding"):
        validate_mask_public_key(key)


def test_valid_mask_keys_pass(tmp_path):
    validate_mask_public_key(mask_key("p0"))
    validate_mask_public_key(new_masker("p0", tmp_path).public_key_bytes)
    with pytest.raises(ProtocolViolation, match="32 bytes"):
        validate_mask_public_key(mask_key("p0")[:31])


def signed_uploads(machine, keys):
    records = []
    for index, client_id in enumerate(machine.roster, start=1):
        if client_id not in keys:
            continue
        record = UploadRecord(
            machine.parameters.setup_epoch_id,
            machine.round_id,
            client_id,
            machine.commitment_manifest_digest,
            machine.commitments[client_id].commitment_digest,
            int_bytes(index),
            hashlib.sha256(f"offset-{client_id}".encode()).digest(),
            keys[client_id],
            b"valid-upload-proof",
            b"",
        )
        records.append(signed(record, client_id, "SAMP-UPLOAD-RECORD-V2", machine.backend))
    return records


@pytest.mark.parametrize("bad_key", [SMALL_ORDER_KEYS[2], NONCANONICAL_KEYS[-1]])
def test_upload_with_invalid_mask_key_is_rejected_like_an_invalid_proof(bad_key):
    machine = SampRoundStateMachine(parameters(), 7, TestBackend())
    build_until(machine, Stage.COMMITMENTS_FIXED, roster=FULL_ROSTER)
    keys = {client_id: mask_key(client_id) for client_id in FULL_ROSTER}
    keys["p1"] = bad_key
    uploads = signed_uploads(machine, keys)
    with pytest.raises(ProtocolViolation, match="invalid mask public key from p1"):
        machine.fix_uploads(
            uploads,
            aggregate_ciphertexts([item.ciphertext for item in uploads]),
            aggregate_ciphertexts,
            decryption_set=("p0", "p1"),
        )
    assert machine.stage is Stage.COMMITMENTS_FIXED

    # As with an invalid proof, the server excludes the client and retries.
    del keys["p1"]
    honest = signed_uploads(machine, keys)
    machine.fix_uploads(
        honest,
        aggregate_ciphertexts([item.ciphertext for item in honest]),
        aggregate_ciphertexts,
        decryption_set=("p0", "p1"),
    )
    assert machine.contributors == ("p0", "p2", "p3")


def test_duplicate_mask_keys_are_not_excluded_and_only_force_fallback(tmp_path):
    machine = SampRoundStateMachine(parameters(), 7, TestBackend())
    build_until(machine, Stage.COMMITMENTS_FIXED, roster=FULL_ROSTER)
    maskers = {client_id: new_masker(client_id, tmp_path) for client_id in FULL_ROSTER}
    keys = {client_id: masker.public_key_bytes for client_id, masker in maskers.items()}
    keys["p3"] = keys["p0"]  # a malicious p3 copies honest p0's key
    uploads = signed_uploads(machine, keys)
    machine.fix_uploads(
        uploads,
        aggregate_ciphertexts([item.ciphertext for item in uploads]),
        aggregate_ciphertexts,
        decryption_set=("p0", "p1"),
    )
    assert machine.contributors == FULL_ROSTER  # p0 is not pushed out of M_e


def test_restored_state_with_small_order_mask_key_is_rejected(tmp_path):
    machine, _ = round_at_beacon(tmp_path)
    encoded = machine_to_wire(machine)
    encoded["uploads"][0]["mask_public_key"] = "00" * 32
    with pytest.raises(ProtocolViolation, match="small order"):
        machine_from_wire(encoded, machine.backend)
