from __future__ import annotations

import pytest

from real_threshold.protocol import (
    Identity,
    ProtocolViolation,
    QuorumBoard,
    Witness,
    domain_hash,
)
from real_threshold.verification import (
    RoundResponseLog,
    PairwiseMasker,
    bound_challenges,
    verify_aggregate_projection,
)


def masker(identity, directory):
    return PairwiseMasker(
        identity,
        response_log=RoundResponseLog(directory / f"{identity.name}-responses.json"),
    )


def setup(directory):
    identities = [Identity(f"p{i}") for i in range(4)]
    signature_keys = {identity.name: identity.public_key_bytes for identity in identities}
    witnesses = [Witness(identity) for identity in identities]
    board = QuorumBoard(signature_keys, 1)
    maskers = [masker(identity, directory) for identity in identities]
    mask_registrations = {
        masker.identity.name: masker.registration(1) for masker in maskers
    }
    manifest_payload = [
        {
            "client": identity.name,
            "mask_key_digest": mask_registrations[identity.name].digest.hex(),
        }
        for identity in identities
    ]
    manifest = board.proposal(1, "manifest", manifest_payload)
    manifest_qc = board.certify(manifest, witnesses[: board.quorum])
    candidate = board.proposal(1, "candidate", {"aggregate_ciphertext_digest": "ab" * 32})
    candidate_qc = board.certify(candidate, witnesses[: board.quorum])
    return identities, signature_keys, board, manifest_qc, candidate_qc, maskers, mask_registrations


def make_responses(state, vectors, beacon, modulus=2**127 - 1):
    identities, signature_keys, board, manifest_qc, candidate_qc, maskers, registrations = state
    return [
        masker.response(
            board,
            manifest_qc,
            candidate_qc,
            vector,
            beacon,
            2,
            modulus,
            signature_keys,
            registrations,
        )
        for masker, vector in zip(maskers, vectors)
    ]


def test_pairwise_masks_hide_individual_tags_and_cancel_in_aggregate(tmp_path):
    state = setup(tmp_path)
    _, signature_keys, board, manifest_qc, candidate_qc, _, _ = state
    modulus = 2**127 - 1
    beacon = domain_hash("TEST-BEACON", candidate_qc.entry.digest)
    vectors = [[1, 2, 3, 4], [3, -1, 7, 2], [9, 0, -2, 1], [-4, 8, 5, 6]]
    aggregate = [sum(vector[index] for vector in vectors) for index in range(4)]
    responses = make_responses(state, vectors, beacon, modulus)
    challenges, _ = bound_challenges(beacon, 2, 4, modulus)
    raw_first = sum(a * b for a, b in zip(challenges[0], vectors[0])) % modulus
    assert responses[0].tags[0] != raw_first
    verify_aggregate_projection(
        signature_keys, board, manifest_qc, candidate_qc, responses, aggregate, beacon, 2, modulus
    )


def test_modified_aggregate_and_missing_response_fail(tmp_path):
    state = setup(tmp_path)
    _, signature_keys, board, manifest_qc, candidate_qc, _, _ = state
    modulus = 2**127 - 1
    beacon = domain_hash("TEST-BEACON", candidate_qc.entry.digest)
    vectors = [[i + 1, 2 * (i + 1), 3, -1] for i in range(4)]
    aggregate = [sum(vector[index] for vector in vectors) for index in range(4)]
    responses = make_responses(state, vectors, beacon, modulus)
    modified = list(aggregate)
    modified[0] += 1
    with pytest.raises(ProtocolViolation, match="aggregate projection"):
        verify_aggregate_projection(
            signature_keys, board, manifest_qc, candidate_qc, responses, modified, beacon, 2, modulus
        )
    with pytest.raises(ProtocolViolation, match="exactly match"):
        verify_aggregate_projection(
            signature_keys, board, manifest_qc, candidate_qc, responses[:-1], aggregate, beacon, 2, modulus
        )


def test_server_cannot_substitute_mask_key_or_issue_second_challenge(tmp_path):
    state = setup(tmp_path)
    identities, signature_keys, board, manifest_qc, candidate_qc, maskers, registrations = state
    modulus = 2**127 - 1
    beacon = domain_hash("TEST-BEACON", candidate_qc.entry.digest)
    forged = dict(registrations)
    attacker_key = masker(Identity("attacker"), tmp_path).public_key_bytes
    original = registrations["p1"]
    forged["p1"] = type(original)(1, "p1", attacker_key, original.signature)
    with pytest.raises(ProtocolViolation, match="not bound by the manifest"):
        maskers[0].response(
            board,
            manifest_qc,
            candidate_qc,
            [1, 2],
            beacon,
            2,
            modulus,
            signature_keys,
            forged,
        )

    maskers[0].response(
        board,
        manifest_qc,
        candidate_qc,
        [1, 2],
        beacon,
        2,
        modulus,
        signature_keys,
        registrations,
    )
    second_beacon = domain_hash("SECOND-BEACON", candidate_qc.entry.digest)
    with pytest.raises(ProtocolViolation, match="one candidate and challenge set per round"):
        maskers[0].response(
            board,
            manifest_qc,
            candidate_qc,
            [1, 2],
            second_beacon,
            2,
            modulus,
            signature_keys,
            registrations,
        )


def test_second_challenge_set_is_refused_after_client_restart(tmp_path):
    state = setup(tmp_path)
    identities, signature_keys, board, manifest_qc, candidate_qc, maskers, registrations = state
    modulus = 2**127 - 1
    beacon = domain_hash("TEST-BEACON", candidate_qc.entry.digest)
    maskers[0].response(
        board, manifest_qc, candidate_qc, [1, 2], beacon, 2, modulus,
        signature_keys, registrations,
    )
    # Same client identity, key, and durable log after a process restart.
    restarted = PairwiseMasker(
        identities[0],
        maskers[0]._private_key,
        response_log=RoundResponseLog(tmp_path / "p0-responses.json"),
    )
    restarted.registration(1)
    second_beacon = domain_hash("SECOND-BEACON", candidate_qc.entry.digest)
    with pytest.raises(ProtocolViolation, match="one candidate and challenge set per round"):
        restarted.response(
            board, manifest_qc, candidate_qc, [1, 2], second_beacon, 2, modulus,
            signature_keys, registrations,
        )


def test_ephemeral_mask_key_cannot_be_registered_for_two_rounds(tmp_path):
    first = masker(Identity("p0"), tmp_path)
    first.registration(1)
    with pytest.raises(ProtocolViolation, match="reused across rounds"):
        first.registration(2)


def test_integrated_plaintext_candidate_binds_the_verified_vector(tmp_path):
    identities = [Identity(f"p{i}") for i in range(4)]
    signature_keys = {identity.name: identity.public_key_bytes for identity in identities}
    witnesses = [Witness(identity) for identity in identities]
    board = QuorumBoard(signature_keys, 1)
    maskers = [masker(identity, tmp_path) for identity in identities]
    registrations = {
        masker.identity.name: masker.registration(7) for masker in maskers
    }
    manifest = board.proposal(
        7,
        "verification-manifest",
        {
            "source_manifest_digest": "11" * 32,
            "authorized_ciphertext_entry_digest": "22" * 32,
            "clients": [
                {
                    "client": identity.name,
                    "mask_key_digest": registrations[identity.name].digest.hex(),
                }
                for identity in identities
            ],
        },
    )
    manifest_qc = board.certify(manifest, witnesses[: board.quorum])
    vectors = [[i + 1, 2 * i, -i, 5] for i in range(4)]
    aggregate = [sum(vector[index] for vector in vectors) for index in range(4)]
    candidate = board.proposal(
        7,
        "plaintext-candidate",
        {
            "source_manifest_digest": "11" * 32,
            "authorized_ciphertext_entry_digest": "22" * 32,
            "encoded_vector": aggregate,
        },
    )
    candidate_qc = board.certify(candidate, witnesses[: board.quorum])
    beacon = domain_hash("TEST-BEACON", candidate_qc.entry.digest)
    responses = [
        masker.response(
            board,
            manifest_qc,
            candidate_qc,
            vector,
            beacon,
            2,
            2**127 - 1,
            signature_keys,
            registrations,
        )
        for masker, vector in zip(maskers, vectors)
    ]
    verify_aggregate_projection(
        signature_keys,
        board,
        manifest_qc,
        candidate_qc,
        responses,
        aggregate,
        beacon,
        2,
        2**127 - 1,
    )
    modified = list(aggregate)
    modified[0] += 1
    with pytest.raises(ProtocolViolation, match="certified plaintext candidate"):
        verify_aggregate_projection(
            signature_keys,
            board,
            manifest_qc,
            candidate_qc,
            responses,
            modified,
            beacon,
            2,
            2**127 - 1,
        )
