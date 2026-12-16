"""Build a hash-bound summary of repeated hardened-BFV smoke runs."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import statistics
import subprocess
from typing import Any


METRICS = (
    "roster_seconds",
    "client_encryption_seconds",
    "homomorphic_aggregation_seconds",
    "authorization_qc_seconds",
    "authorized_partial_and_network_seconds",
    "fusion_seconds",
    "verification_manifest_seconds",
    "beacon_commit_seconds",
    "plaintext_candidate_seconds",
    "beacon_reveal_seconds",
    "projection_response_seconds",
    "projection_verify_seconds",
    "integrated_smoke_path_seconds",
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git_commit(root: Path) -> str:
    return subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=root, text=True
    ).strip()


def source_label(summary: Path, repository: Path) -> str:
    """Repository-relative path, else run-directory/file: no host paths."""

    try:
        return str(summary.relative_to(repository))
    except ValueError:
        return f"{summary.parent.name}/{summary.name}"


def summarize(paths: list[Path], repository: Path) -> dict[str, Any]:
    records = []
    sources = []
    for path in paths:
        summary = path / "summary.json" if path.is_dir() else path
        value = json.loads(summary.read_text(encoding="utf-8"))
        if value.get("status") != "PASS":
            raise ValueError(f"run did not pass: {summary}")
        if not value.get("postcommit_projection_verified"):
            raise ValueError(f"post-commit verification missing: {summary}")
        if not value.get("plaintext_candidate_bound_to_board"):
            raise ValueError(f"candidate binding missing: {summary}")
        if not value.get("roster_fixed_before_honest_encryption"):
            raise ValueError(f"pre-encryption roster missing: {summary}")
        records.append(value)
        sources.append({"path": source_label(summary.resolve(), repository.resolve()),
                        "sha256": sha256(summary)})

    if len(records) < 2:
        raise ValueError("at least two independent runs are required")
    # Projection count and modulus come from the runs, which read them from the
    # protocol configuration; all runs must agree.
    challenge = {(record["postcommit_projections"], record["postcommit_modulus"])
                 for record in records}
    if len(challenge) != 1:
        raise ValueError(f"runs disagree on the post-commit challenge: {challenge}")
    (projections, modulus), = challenge
    aggregates = {}
    for metric in METRICS:
        samples = [float(record[metric]) for record in records]
        aggregates[metric] = {
            "mean": statistics.mean(samples),
            "sample_stdev": statistics.stdev(samples),
            "minimum": min(samples),
            "maximum": max(samples),
            "samples": samples,
        }
    return {
        "schema": "samp-bfv-integrated-smoke-v2",
        "code_commit": git_commit(repository),
        "independent_process_launches": len(records),
        "physical_hosts": 1,
        "key_holder_processes_per_run": 3,
        "client_count": 4,
        "vector_dimension": 10,
        "postcommit_projections": projections,
        "postcommit_modulus": modulus,
        "client_execution_boundary": "in-process benchmark clients",
        "postcommit_masking": (
            "pairwise X25519 masks in the component experiment"
        ),
        "network_boundary": "loopback mutual TLS for BFV key holders",
        "included": [
            "client BFV encryption",
            "pre-encryption board-certified full-cohort roster",
            "homomorphic aggregation",
            "quorum-certified exact-ciphertext authorization",
            "actual OpenFHE partial decryption and loopback transport",
            "fusion",
            "board-bound plaintext candidate",
            "candidate-bound commit/reveal",
            f"{projections} pairwise-masked projection responses",
            "aggregate projection verification",
        ],
        "excluded": [
            "FL local training",
            "WAN transport",
            "multi-host fault domains",
            "serialization outside the measured Python calls",
        ],
        "source_summaries": sources,
        "aggregates": aggregates,
        "all_runs_passed_release_attacks": all(
            record["singleton_manifest_released_shares"] == 0
            and record["target_substitution_released_shares"] == 0
            and record["homomorphic_modification_released_shares"] == 0
            for record in records
        ),
        "all_runs_passed_postcommit_verification": True,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("paths", nargs="+", type=Path)
    parser.add_argument("--repository", type=Path, default=Path.cwd())
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = summarize(args.paths, args.repository.resolve())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
