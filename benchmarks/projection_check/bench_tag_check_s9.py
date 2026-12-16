"""Client aggregate tag check at s = 9, including challenge generation.

Times what one client does on the fast path of the beaconless state machine
after BEACON_FIXED, at CIFAR-100 scale (d = 472,756) under profile P1
(q_v = 2^31 - 1, s = 9):

1. derive the random-oracle seed from the candidate snapshot digest;
2. for each h < s, expand r_h with SHAKE256 counter mode and rejection
   sampling, as ``round_challenges`` does (``xof_challenge_vector_numpy``
   with the numpy backend, the reference ``xof_challenge_vector`` otherwise);
3. reduce the signed aggregate x* into Z_q and compute <r_h, x*> mod q;
4. reconstruct the aggregate offset beta_h from t Shamir shares;
5. sum the n masked tags for h (pairwise masks cancel) and compare.

All five steps are inside the timer. Setup (aggregate, offsets, masked tags)
is outside it; tags are built with an independent reference inner product,
and a tampered aggregate is checked to fail before timing starts.

Needs only ``cryptography`` (already required by ``real_threshold``); numpy
is used for the inner product when installed (``--backend auto``).

Run from the repository root:
    python benchmarks/projection_check/bench_tag_check_s9.py --runs 20 \
        --output benchmarks/projection_check/evidence/tag_check_s9_<host>.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import operator
import os
import platform
import random
import statistics
import subprocess
import sys
import time
from importlib import metadata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from real_threshold.protocol import (  # noqa: E402
    xof_challenge_vector,
    xof_challenge_vector_numpy,
)
from real_threshold.state_machine import (  # noqa: E402
    P1_PROJECTIONS,
    P1_VERIFICATION_MODULUS,
    beaconless_challenge_space_suffices,
    derive_challenge_seed,
)

try:
    import numpy as np
except ImportError:  # pragma: no cover - depends on the environment
    np = None

DIMENSION = 472_756  # CIFAR-100 ResNet-32 update dimension
CHUNK = 1 << 16  # uint64 partial sums of products < 2^47 stay below 2^63


def cpu_model() -> str:
    commands = (
        ["sysctl", "-n", "machdep.cpu.brand_string"],
        ["sh", "-c", "grep -m1 'model name' /proc/cpuinfo | cut -d: -f2"],
    )
    for command in commands:
        try:
            value = subprocess.check_output(
                command, text=True, stderr=subprocess.DEVNULL
            ).strip()
        except (OSError, subprocess.CalledProcessError):
            continue
        if value:
            return value
    return platform.processor() or "unknown"


def version(package: str) -> str | None:
    try:
        return metadata.version(package)
    except metadata.PackageNotFoundError:
        return None


def lagrange_at_zero(shares: list[tuple[int, int]], modulus: int) -> int:
    total = 0
    for i, (x_i, y_i) in enumerate(shares):
        numerator, denominator = 1, 1
        for j, (x_j, _) in enumerate(shares):
            if i != j:
                numerator = numerator * (-x_j) % modulus
                denominator = denominator * (x_i - x_j) % modulus
        total = (total + y_i * numerator * pow(denominator, -1, modulus)) % modulus
    return total


def shamir_shares(secret: int, threshold: int, count: int, modulus: int, rng) -> list[tuple[int, int]]:
    coefficients = [secret] + [rng.randrange(modulus) for _ in range(threshold - 1)]
    return [
        (x, sum(c * pow(x, k, modulus) for k, c in enumerate(coefficients)) % modulus)
        for x in range(1, count + 1)
    ]


def python_inner(challenge: list[int], aggregate: list[int], modulus: int) -> int:
    reduced = [value % modulus for value in aggregate]
    return sum(map(operator.mul, challenge, reduced)) % modulus


def numpy_inner(challenge, aggregate, modulus: int) -> int:
    reduced = np.mod(aggregate, modulus).astype(np.uint64)
    r = challenge
    pad = (-len(r)) % CHUNK
    if pad:
        r = np.concatenate((r, np.zeros(pad, dtype=np.uint64)))
        reduced = np.concatenate((reduced, np.zeros(pad, dtype=np.uint64)))
    r = r.reshape(-1, CHUNK)
    low = (reduced & np.uint64(0xFFFF)).reshape(-1, CHUNK)
    high = (reduced >> np.uint64(16)).reshape(-1, CHUNK)
    low_sum = int((r * low).sum(axis=1, dtype=np.uint64).astype(object).sum())
    high_sum = int((r * high).sum(axis=1, dtype=np.uint64).astype(object).sum())
    return ((high_sum << 16) + low_sum) % modulus


def make_case(args, rng):
    q = args.modulus
    bound = args.clients * ((1 << (args.signed_bits - 1)) - 1)
    aggregate = [rng.randint(-bound, bound) for _ in range(args.dimension)]
    candidate_digest = hashlib.sha256(b"bench-candidate" + args.seed.to_bytes(8, "big")).digest()
    epoch = hashlib.sha256(b"bench-epoch").digest()
    seed = derive_challenge_seed(epoch, args.round_id, candidate_digest)

    offsets, offset_shares, tags = [], [], []
    for h in range(args.projections):
        challenge = xof_challenge_vector(seed, h, args.dimension, q)
        inner = python_inner(challenge, aggregate, q)  # independent reference
        beta = rng.randrange(q)
        masked = [rng.randrange(q) for _ in range(args.clients - 1)]
        masked.append((inner + beta - sum(masked)) % q)
        offsets.append(beta)
        offset_shares.append(
            shamir_shares(beta, args.threshold, args.clients, q, rng)[: args.threshold]
        )
        tags.append(masked)
    return epoch, candidate_digest, aggregate, offset_shares, tags


def tag_check(args, epoch, candidate_digest, aggregate, offset_shares, tags, inner, expand) -> dict[str, float]:
    q = args.modulus
    started = time.perf_counter()
    seed = derive_challenge_seed(epoch, args.round_id, candidate_digest)
    challenge_seconds = 0.0
    inner_seconds = 0.0
    for h in range(args.projections):
        t0 = time.perf_counter()
        challenge = expand(seed, h, args.dimension, q)
        t1 = time.perf_counter()
        value = inner(challenge, aggregate, q)
        t2 = time.perf_counter()
        beta = lagrange_at_zero(offset_shares[h], q)
        if sum(tags[h]) % q != (value + beta) % q:
            raise AssertionError(f"projection {h} rejected an honest aggregate")
        challenge_seconds += t1 - t0
        inner_seconds += t2 - t1
    total = time.perf_counter() - started
    return {
        "total_ms": 1000.0 * total,
        "challenge_generation_ms": 1000.0 * challenge_seconds,
        "inner_product_ms": 1000.0 * inner_seconds,
        "other_ms": 1000.0 * (total - challenge_seconds - inner_seconds),
    }


def summarize(values: list[float]) -> dict[str, float]:
    return {
        "mean": statistics.mean(values),
        "std": statistics.stdev(values) if len(values) > 1 else 0.0,
        "min": min(values),
        "max": max(values),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs", type=int, default=20)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--dimension", type=int, default=DIMENSION)
    parser.add_argument("--projections", type=int, default=P1_PROJECTIONS)
    parser.add_argument("--modulus", type=int, default=P1_VERIFICATION_MODULUS)
    parser.add_argument("--clients", type=int, default=8)
    parser.add_argument("--threshold", type=int, default=3)
    parser.add_argument("--signed-bits", type=int, default=16)
    parser.add_argument("--round-id", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--backend", choices=("auto", "numpy", "python"), default="auto")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    if args.runs < 2:
        parser.error("--runs must be at least 2 to report a standard deviation")
    if not beaconless_challenge_space_suffices(args.modulus, args.projections):
        parser.error("parameters violate q_v^s > 2^255")
    backend = args.backend
    if backend == "auto":
        backend = "numpy" if np is not None else "python"
    if backend == "numpy" and np is None:
        parser.error("numpy is not installed")

    rng = random.Random(args.seed)
    print(f"setup: d={args.dimension} s={args.projections} n={args.clients} t={args.threshold}", flush=True)
    epoch, candidate, aggregate, offset_shares, tags = make_case(args, rng)

    inner, expand, data = python_inner, xof_challenge_vector, aggregate
    if backend == "numpy":
        inner, expand = numpy_inner, xof_challenge_vector_numpy
        data = np.asarray(aggregate, dtype=np.int64)
        probe_seed = os.urandom(32)
        probe = xof_challenge_vector(probe_seed, 0, args.dimension, args.modulus)
        fast = xof_challenge_vector_numpy(probe_seed, 0, args.dimension, args.modulus)
        if [int(value) for value in fast] != probe:
            raise AssertionError("numpy and Python challenge vectors disagree")
        if numpy_inner(fast, data, args.modulus) != python_inner(probe, aggregate, args.modulus):
            raise AssertionError("numpy and Python inner products disagree")

    tampered = list(aggregate)
    tampered[rng.randrange(args.dimension)] += 1
    tampered_data = np.asarray(tampered, dtype=np.int64) if backend == "numpy" else tampered
    try:
        tag_check(args, epoch, candidate, tampered_data, offset_shares, tags, inner, expand)
    except AssertionError:
        pass
    else:
        raise AssertionError("a tampered aggregate was accepted")
    del tampered, tampered_data

    for _ in range(args.warmup):
        tag_check(args, epoch, candidate, data, offset_shares, tags, inner, expand)
    runs = []
    for index in range(args.runs):
        result = tag_check(args, epoch, candidate, data, offset_shares, tags, inner, expand)
        runs.append(result)
        print(
            f"run {index + 1}/{args.runs}: total {result['total_ms']:.1f} ms "
            f"(challenges {result['challenge_generation_ms']:.1f} ms)",
            flush=True,
        )

    summary = {key: summarize([run[key] for run in runs]) for key in runs[0]}
    report = {
        "benchmark": "client aggregate tag check, beaconless state machine, XOF challenges",
        "timer_includes": [
            "random-oracle seed derivation",
            "XOF challenge expansion for all s projections",
            "reduction of x* into Z_q and inner products",
            "Shamir reconstruction of each aggregate offset from t shares",
            "sum of n masked tags and comparison",
        ],
        "parameters": {
            "dimension": args.dimension,
            "projections": args.projections,
            "verification_modulus": args.modulus,
            "clients": args.clients,
            "threshold": args.threshold,
            "signed_bits": args.signed_bits,
            "seed": args.seed,
            "warmup_runs": args.warmup,
            "measured_runs": args.runs,
            "backend": backend,
            "challenge_function": "xof_challenge_vector_numpy" if backend == "numpy" else "xof_challenge_vector",
        },
        "environment": {
            "cpu": cpu_model(),
            "logical_cpus": os.cpu_count(),
            "platform": platform.platform(),
            "python": platform.python_version(),
            "numpy": version("numpy"),
            "cryptography": version("cryptography"),
        },
        "summary_ms": summary,
        "runs_ms": runs,
    }
    total = summary["total_ms"]
    print(
        f"s={args.projections}: {total['mean']:.1f} ± {total['std']:.1f} ms "
        f"(n={args.runs}, sample std; challenges "
        f"{summary['challenge_generation_ms']['mean']:.1f} ms, inner products "
        f"{summary['inner_product_ms']['mean']:.1f} ms) on {report['environment']['cpu']}"
    )
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
