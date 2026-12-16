"""Protocol-level attack regression with ideal additive-ciphertext semantics.

The harness exercises signed-manifest release gates and masked projection
verification. Trial seeds control client vectors and challenge inputs; each
run creates fresh signing and masking keys.

The projection count is P1's s = 9 (the state machine's profile). The old
five-projection run is kept as ``--legacy-s5``, only to reproduce the
recorded ``evidence/protocol_regression_12seeds.json``.
"""

from __future__ import annotations

import argparse
import json
import random
import subprocess
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence

from real_threshold.protocol import (
    AggregateReleaseGate,
    Identity,
    ProtocolViolation,
    QuorumBoard,
    Witness,
    canonical_json,
    challenge_vectors,
    domain_hash,
    make_submission,
)
from real_threshold.state_machine import P1_PROJECTIONS, P1_VERIFICATION_MODULUS
from real_threshold.verification import (
    RoundResponseLog,
    PairwiseMasker,
    verify_aggregate_projection,
)


MODULUS = P1_VERIFICATION_MODULUS
PROJECTIONS = P1_PROJECTIONS  # s = 9
LEGACY_PROJECTIONS = 5  # --legacy-s5: the recorded pre-state-machine run
CLIENTS = 8
DIMENSION = 16
FAULTY_WITNESSES = 2
DEFAULT_SEEDS = tuple(range(42000, 42012))


def encode_vector(vector: Sequence[int]) -> bytes:
    return canonical_json([int(value) for value in vector])


def decode_vector(payload: bytes) -> list[int]:
    value = json.loads(payload.decode("ascii"))
    if not isinstance(value, list) or not value:
        raise ValueError("encoded ciphertext must contain a non-empty vector")
    return [int(item) for item in value]


def add_ciphertexts(ciphertexts: Sequence[bytes]) -> bytes:
    vectors = [decode_vector(item) for item in ciphertexts]
    dimension = len(vectors[0])
    if any(len(vector) != dimension for vector in vectors):
        raise ValueError("ciphertext dimensions differ")
    return encode_vector(
        [sum(vector[index] for vector in vectors) for index in range(dimension)]
    )


def add_vectors(left: Sequence[int], right: Sequence[int]) -> list[int]:
    if len(left) != len(right):
        raise ValueError("vector dimensions differ")
    return [int(a) + int(b) for a, b in zip(left, right)]


def nullspace_vector(matrix: Sequence[Sequence[int]], modulus: int) -> list[int]:
    """Return a nonzero vector orthogonal to every row over Z_modulus."""

    rows = [[int(value) % modulus for value in row] for row in matrix]
    if not rows or not rows[0]:
        raise ValueError("matrix must be non-empty")
    width = len(rows[0])
    if any(len(row) != width for row in rows):
        raise ValueError("matrix is ragged")

    pivot_columns: list[int] = []
    pivot_row = 0
    for column in range(width):
        pivot = next(
            (row for row in range(pivot_row, len(rows)) if rows[row][column]),
            None,
        )
        if pivot is None:
            continue
        rows[pivot_row], rows[pivot] = rows[pivot], rows[pivot_row]
        inverse = pow(rows[pivot_row][column], -1, modulus)
        rows[pivot_row] = [(value * inverse) % modulus for value in rows[pivot_row]]
        for row in range(len(rows)):
            if row == pivot_row:
                continue
            factor = rows[row][column]
            if factor:
                rows[row] = [
                    (value - factor * pivot_value) % modulus
                    for value, pivot_value in zip(rows[row], rows[pivot_row])
                ]
        pivot_columns.append(column)
        pivot_row += 1
        if pivot_row == len(rows):
            break

    free_columns = [column for column in range(width) if column not in pivot_columns]
    if not free_columns:
        raise ValueError("challenge matrix has no nonzero nullspace")
    vector = [0] * width
    vector[free_columns[0]] = 1
    for row, column in reversed(list(enumerate(pivot_columns))):
        vector[column] = -sum(
            rows[row][index] * vector[index]
            for index in range(width)
            if index != column
        ) % modulus
    if not any(vector):
        raise AssertionError("constructed nullspace vector is zero")
    if any(
        sum(coefficient * value for coefficient, value in zip(row, vector)) % modulus
        for row in matrix
    ):
        raise AssertionError("constructed vector is not orthogonal")
    return [value if value <= modulus // 2 else value - modulus for value in vector]


def release_fixture(vectors: Sequence[Sequence[int]], round_id: int):
    identities = [Identity(f"p{index}") for index in range(len(vectors))]
    public_keys = {identity.name: identity.public_key_bytes for identity in identities}
    witnesses = [Witness(identity) for identity in identities]
    board = QuorumBoard(public_keys, FAULTY_WITNESSES)
    submissions = [
        make_submission(round_id, identity, encode_vector(vector))
        for identity, vector in zip(identities, vectors)
    ]
    payload = [
        {"client": item.client_id, "submission_digest": item.digest.hex()}
        for item in sorted(submissions, key=lambda item: item.client_id)
    ]
    manifest = board.proposal(round_id, "manifest", payload)
    manifest_qc = board.certify(manifest, witnesses[: board.quorum])
    return public_keys, board, submissions, manifest_qc


def verification_fixture(
    vectors: Sequence[Sequence[int]],
    candidate: Sequence[int],
    round_id: int,
    log_dir: Path,
):
    identities = [Identity(f"p{index}") for index in range(len(vectors))]
    public_keys = {identity.name: identity.public_key_bytes for identity in identities}
    witnesses = [Witness(identity) for identity in identities]
    board = QuorumBoard(public_keys, FAULTY_WITNESSES)
    maskers = [
        PairwiseMasker(
            identity,
            response_log=RoundResponseLog(
                log_dir / f"round-{round_id}" / f"{identity.name}-responses.json"
            ),
        )
        for identity in identities
    ]
    registrations = {
        masker.identity.name: masker.registration(round_id) for masker in maskers
    }
    manifest_payload = [
        {
            "client": identity.name,
            "mask_key_digest": registrations[identity.name].digest.hex(),
        }
        for identity in identities
    ]
    manifest = board.proposal(round_id, "manifest", manifest_payload)
    manifest_qc = board.certify(manifest, witnesses[: board.quorum])
    candidate_payload = {
        "plaintext_digest": domain_hash(
            "SAMP-REGRESSION-CANDIDATE", encode_vector(candidate)
        ).hex()
    }
    candidate_entry = board.proposal(round_id, "candidate", candidate_payload)
    candidate_qc = board.certify(candidate_entry, witnesses[: board.quorum])
    return (
        public_keys,
        board,
        manifest_qc,
        candidate_qc,
        maskers,
        registrations,
    )


def projection_accepts(state, vectors, candidate, beacon, projections: int) -> bool:
    public_keys, board, manifest_qc, candidate_qc, maskers, registrations = state
    responses = [
        masker.response(
            board,
            manifest_qc,
            candidate_qc,
            vector,
            beacon,
            projections,
            MODULUS,
            public_keys,
            registrations,
        )
        for masker, vector in zip(maskers, vectors)
    ]
    try:
        verify_aggregate_projection(
            public_keys,
            board,
            manifest_qc,
            candidate_qc,
            responses,
            candidate,
            beacon,
            projections,
            MODULUS,
        )
    except ProtocolViolation:
        return False
    return True


def run_trial(
    seed: int, log_dir: Path, projections: int = PROJECTIONS
) -> dict[str, object]:
    generator = random.Random(seed)
    vectors = [
        [generator.randint(-50, 50) for _ in range(DIMENSION)]
        for _ in range(CLIENTS)
    ]
    aggregate = [sum(vector[index] for vector in vectors) for index in range(DIMENSION)]
    public_keys, board, submissions, manifest = release_fixture(vectors, seed)
    gate = AggregateReleaseGate(public_keys, board)

    target_blocked = False
    try:
        gate.authorize(
            manifest, submissions, submissions[0].ciphertext, add_ciphertexts
        )
    except ProtocolViolation:
        target_blocked = True

    modified = list(aggregate)
    modified[0] += 1
    aggregate_plus_one_blocked = False
    try:
        gate.authorize(manifest, submissions, encode_vector(modified), add_ciphertexts)
    except ProtocolViolation:
        aggregate_plus_one_blocked = True

    seed_bytes = seed.to_bytes(8, "big", signed=False)
    legacy_beacon = domain_hash("SAMP-REGRESSION-LEGACY-PUBLIC", seed_bytes)
    legacy_challenges = challenge_vectors(
        legacy_beacon, projections, DIMENSION, MODULUS
    )
    delta = nullspace_vector(legacy_challenges, MODULUS)
    forged = add_vectors(aggregate, delta)
    legacy_state = verification_fixture(vectors, forged, seed + 100000, log_dir)
    legacy_accepts = projection_accepts(
        legacy_state, vectors, forged, legacy_beacon, projections
    )

    hardened_state = verification_fixture(vectors, forged, seed + 200000, log_dir)
    candidate_digest = hardened_state[3].entry.digest
    postcommit_beacon = domain_hash(
        "SAMP-REGRESSION-POSTCOMMIT", seed_bytes, candidate_digest
    )
    hardened_rejects = not projection_accepts(
        hardened_state, vectors, forged, postcommit_beacon, projections
    )

    honest_state = verification_fixture(vectors, aggregate, seed + 300000, log_dir)
    honest_digest = honest_state[3].entry.digest
    honest_beacon = domain_hash(
        "SAMP-REGRESSION-POSTCOMMIT", seed_bytes, honest_digest
    )
    honest_accepts = projection_accepts(
        honest_state, vectors, aggregate, honest_beacon, projections
    )

    result = {
        "seed": seed,
        "legacy_target_ciphertext_recovers_target": (
            decode_vector(submissions[0].ciphertext) == vectors[0]
        ),
        "hardened_target_ciphertext_blocked_before_shares": target_blocked,
        "hardened_aggregate_plus_one_blocked_before_shares": aggregate_plus_one_blocked,
        "legacy_public_challenge_orthogonal_forgery_accepts": legacy_accepts,
        "hardened_postcommit_challenge_rejects_same_delta": hardened_rejects,
        "hardened_honest_transcript_accepts": honest_accepts,
        "orthogonal_delta": delta,
    }
    result["passed"] = all(
        value for key, value in result.items() if key not in {"seed", "orthogonal_delta", "passed"}
    )
    return result


def git_commit() -> str:
    return subprocess.check_output(
        ["git", "rev-parse", "HEAD"], text=True
    ).strip()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="default: evidence/protocol_regression_12seeds_s9.json "
        "(with --legacy-s5: evidence/protocol_regression_12seeds.json)",
    )
    parser.add_argument("--seeds", type=int, nargs="*", default=list(DEFAULT_SEEDS))
    parser.add_argument(
        "--legacy-s5",
        action="store_true",
        help="five projections, only to reproduce the recorded pre-state-machine run",
    )
    args = parser.parse_args()
    if len(args.seeds) != 12 or len(set(args.seeds)) != 12:
        parser.error("the paper regression requires exactly 12 distinct seeds")
    projections = LEGACY_PROJECTIONS if args.legacy_s5 else PROJECTIONS
    if args.output is None:
        args.output = Path(
            "real_threshold/evidence/protocol_regression_12seeds.json"
            if args.legacy_s5
            else "real_threshold/evidence/protocol_regression_12seeds_s9.json"
        )

    # Client challenge-response logs are per-run scratch state.
    with tempfile.TemporaryDirectory(prefix="samp-regression-") as scratch:
        trials = [run_trial(seed, Path(scratch), projections) for seed in args.seeds]
    metric_names = [
        key
        for key in trials[0]
        if key not in {"seed", "orthogonal_delta", "passed"}
    ]
    counts = {
        metric: {
            "successes": sum(bool(trial[metric]) for trial in trials),
            "trials": 12,
        }
        for metric in metric_names
    }
    document = {
        "schema_version": 1,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_commit": git_commit(),
        "command": "python -m real_threshold.run_protocol_regression"
        + (" --legacy-s5" if args.legacy_s5 else ""),
        "boundary": (
            "functional protocol regression with ideal additive-ciphertext semantics"
        ),
        "parameters": {
            "clients": CLIENTS,
            "dimension": DIMENSION,
            "verification_modulus": MODULUS,
            "projections": projections,
            "profile": "legacy_s5" if args.legacy_s5 else "P1",
            "seeds": args.seeds,
        },
        "counts": counts,
        "all_trials_passed": all(bool(trial["passed"]) for trial in trials),
        "trials": trials,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(document, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({"output": str(args.output), "counts": counts}, indent=2))
    return 0 if document["all_trials_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
