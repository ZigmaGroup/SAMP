from __future__ import annotations

import pytest

from real_threshold.protocol import (
    AggregateReleaseGate,
    BeaconContributor,
    Identity,
    ProtocolViolation,
    QuorumBoard,
    Witness,
    beacon_context,
    challenge_vectors,
    derive_beacon,
    make_submission,
)


def int_bytes(value: int) -> bytes:
    return value.to_bytes(16, "big", signed=True)


def add_ciphertexts(values: list[bytes]) -> bytes:
    return int_bytes(sum(int.from_bytes(v, "big", signed=True) for v in values))


def make_protocol_fixture(n: int = 7, f: int = 2):
    identities = [Identity(f"p{i}") for i in range(n)]
    public_keys = {i.name: i.public_key_bytes for i in identities}
    witnesses = [Witness(i) for i in identities]
    board = QuorumBoard(public_keys, f)
    return identities, public_keys, witnesses, board


def certified_manifest(identities, witnesses, board):
    submissions = [make_submission(1, identity, int_bytes(i + 1)) for i, identity in enumerate(identities)]
    payload = [
        {"client": item.client_id, "submission_digest": item.digest.hex()}
        for item in sorted(submissions, key=lambda item: item.client_id)
    ]
    entry = board.proposal(1, "manifest", payload)
    qc = board.certify(entry, witnesses[: board.quorum])
    return submissions, qc


def test_honest_release_gate_accepts_unique_manifest_sum():
    identities, public_keys, witnesses, board = make_protocol_fixture()
    submissions, manifest = certified_manifest(identities, witnesses, board)
    proposed = add_ciphertexts([item.ciphertext for item in submissions])
    authorization = AggregateReleaseGate(public_keys, board).authorize(
        manifest, submissions, proposed, add_ciphertexts
    )
    assert len(authorization) == 32


def test_target_ciphertext_substitution_is_rejected_before_share_release():
    identities, public_keys, witnesses, board = make_protocol_fixture()
    submissions, manifest = certified_manifest(identities, witnesses, board)
    with pytest.raises(ProtocolViolation, match="not the manifest homomorphic sum"):
        AggregateReleaseGate(public_keys, board).authorize(
            manifest, submissions, submissions[0].ciphertext, add_ciphertexts
        )


def test_real_aggregate_modification_is_rejected_before_share_release():
    identities, public_keys, witnesses, board = make_protocol_fixture()
    submissions, manifest = certified_manifest(identities, witnesses, board)
    honest = int.from_bytes(add_ciphertexts([s.ciphertext for s in submissions]), "big", signed=True)
    with pytest.raises(ProtocolViolation, match="not the manifest homomorphic sum"):
        AggregateReleaseGate(public_keys, board).authorize(
            manifest, submissions, int_bytes(honest + 1), add_ciphertexts
        )


def test_intersecting_quorums_prevent_two_conflicting_manifest_certificates():
    identities, _, witnesses, board_a = make_protocol_fixture()
    public_keys = {i.name: i.public_key_bytes for i in identities}
    board_b = QuorumBoard(public_keys, 2)
    first = board_a.proposal(1, "manifest", [{"view": "A"}])
    board_a.certify(first, witnesses[: board_a.quorum])
    second = board_b.proposal(1, "manifest", [{"view": "B"}])
    with pytest.raises(ProtocolViolation, match="refuses equivocation"):
        board_b.certify(second, witnesses[1 : 1 + board_b.quorum])


def test_candidate_bound_commit_reveal_beacon_and_postcommit_challenges():
    identities, public_keys, witnesses, board = make_protocol_fixture()
    submissions, _ = certified_manifest(identities, witnesses, board)
    contributors = [BeaconContributor(identity) for identity in identities]
    context = beacon_context(1, board.head)
    commitments = [contributor.commit(context) for contributor in contributors]

    candidate = board.proposal(1, "candidate", {"plaintext_digest": "11" * 32})
    candidate_qc = board.certify(candidate, witnesses[: board.quorum])
    reveals = [contributor.reveal(context, candidate_qc, board) for contributor in contributors]
    beacon = derive_beacon(
        public_keys,
        board,
        context,
        candidate_qc,
        commitments,
        reveals,
        [submission.client_id for submission in submissions],
    )
    vectors = challenge_vectors(beacon, projections=2, dimension=4, modulus=2**127 - 1)
    assert len(vectors) == 2
    assert all(len(vector) == 4 for vector in vectors)
    fixed_delta = [7, -11, 0, 0]
    assert any(
        sum(a * b for a, b in zip(vector, fixed_delta)) % (2**127 - 1) != 0
        for vector in vectors
    )


def test_beacon_rejects_missing_reveal_and_wrong_opening():
    identities, public_keys, witnesses, board = make_protocol_fixture()
    contributors = [BeaconContributor(identity) for identity in identities]
    context = beacon_context(2, board.head)
    commitments = [contributor.commit(context) for contributor in contributors]
    candidate = board.proposal(2, "candidate", {"plaintext_digest": "22" * 32})
    candidate_qc = board.certify(candidate, witnesses[: board.quorum])
    reveals = [contributor.reveal(context, candidate_qc, board) for contributor in contributors]
    with pytest.raises(ProtocolViolation, match="every retained client"):
        derive_beacon(
            public_keys,
            board,
            context,
            candidate_qc,
            commitments,
            reveals[:-1],
            [identity.name for identity in identities],
        )
