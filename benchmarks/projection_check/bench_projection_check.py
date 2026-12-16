"""Client-side projection-check latency for s = 1, 5, 9 projections.

LEGACY: both paths are kept only to reproduce historical numbers; no FL
script uses either check any more.

Path A reproduces the former verifier timer of ``paper_scalability.py`` (the
source of the paper's "at most 8.4 ms" figure). That packed check is unsound
(adding a multiple of q_v to a packed sum passes it, see
``test_packed_tag_forgery.py``) and was removed from the FL simulation, which
now uses ``encryption.samp_verify``: per projection, relay and reconstruct
the aggregate offset beta from t Shamir shares, expand r_h with ``PRG_vector``
over the L packed Paillier sums, and check <r_h, sum> + beta against the
aggregate tag. ``paper_scalability.py`` then ran one projection; s = 5 and
s = 9 repeat the per-projection work with r_h = PRG_vector(alpha, h, L).

Path B is the state-machine flow over the unpacked aggregate x* (dimension d)
with the legacy per-coordinate challenges (``challenge_vectors``, HashToField
of the random-oracle seed), then the same inner-product check. Since commit
40f9607 ``round_challenges`` uses XOF expansion instead; see
``bench_tag_check_s9.py`` for the current flow.

Run from the repository root:
    python benchmarks/projection_check/bench_projection_check.py
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import random
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from encryption import samp_utils  # noqa: E402
from encryption.authenticated_enc import (  # noqa: E402
    AEDec_message,
    AEnc_message,
    share_associated_data,
)
from encryption.key_agreement import KeyAgreement  # noqa: E402
from encryption.paillier import PaillierCipher  # noqa: E402
from encryption.prg import PRG_vector  # noqa: E402
from encryption.secret_sharing import SShare, SSrecon  # noqa: E402
from real_threshold.protocol import challenge_vectors  # noqa: E402
from real_threshold.state_machine import derive_challenge_seed  # noqa: E402

MODULUS = 2147483647


def cpu_model() -> str:
    try:
        return subprocess.check_output(
            ["sysctl", "-n", "machdep.cpu.brand_string"], text=True
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return platform.processor() or "unknown"


def summarize(seconds: list[float]) -> dict[str, float]:
    ms = [1000.0 * value for value in seconds]
    return {
        "mean_ms": statistics.mean(ms),
        "std_ms": statistics.stdev(ms) if len(ms) > 1 else 0.0,
        "min_ms": min(ms),
        "max_ms": max(ms),
        "runs": len(ms),
    }


def paper_path_fixture(d: int, n: int, t: int, s_max: int, seed: int):
    """Packed aggregate, tags, and Shamir relays as in paper_scalability."""

    random.seed(seed)
    rng = np.random.default_rng(seed)
    weighted = (rng.normal(0.0, 0.05, size=d) / n).tolist()
    cipher = PaillierCipher()
    cipher.generate_key(n_length=2048)
    args = argparse.Namespace(enc_batch_size=4096, quan_bits=16, quan_alpha=20.0, n_clients=n)
    packed, _, _, batch_size = samp_utils.samp_pack_params(weighted, cipher, args)
    # paper_scalability gives every client the same weighted parameters.
    aggregate_packed = [n * int(value) for value in packed]
    alpha = os.urandom(32)

    agreements = [KeyAgreement() for _ in range(n)]
    publics = [item.get_public_key_bytes() for item in agreements]
    keys = [
        [None if i == j else agreements[i].KAgree(publics[j]) for j in range(n)]
        for i in range(n)
    ]
    projections = []
    for h in range(s_max):
        r_h = PRG_vector(alpha, h, len(packed), MODULUS)
        packed_mod = np.asarray(packed, dtype=object) % MODULUS
        client_tag = int(np.dot(r_h, packed_mod) % MODULUS)
        betas = [random.randint(0, MODULUS - 1) for _ in range(n)]
        aggregate_tag = sum((client_tag + beta) % MODULUS for beta in betas) % MODULUS
        shares = []
        for beta in betas:
            client_shares = SShare(beta, t, n, MODULUS)
            shares.append({index - 1: value for index, value in client_shares})
        beta_bar = [sum(shares[i][j] for i in range(n)) % MODULUS for j in range(n)]
        projections.append((aggregate_tag, beta_bar))
    return {
        "aggregate_packed": aggregate_packed,
        "alpha": alpha,
        "keys": keys,
        "projections": projections,
        "packed_length": len(packed),
        "slots_per_ciphertext": batch_size,
    }


def paper_path_verify(fixture, s: int, t: int, verifier: int = 0) -> float:
    """Verifier timer of paper_scalability.benchmark_once, repeated per projection."""

    keys = fixture["keys"]
    started = time.perf_counter()
    packed_array = np.asarray(fixture["aggregate_packed"], dtype=object) % MODULUS
    for h in range(s):
        aggregate_tag, beta_bar = fixture["projections"][h]
        reconstructed = []
        for sender in range(t):
            if sender == verifier:
                value = beta_bar[sender]
            else:
                aad = share_associated_data("summed-offset-share", 0, sender, verifier)
                relay = AEnc_message(keys[sender][verifier], beta_bar[sender], aad)
                value = AEDec_message(keys[verifier][sender], relay, aad)
            reconstructed.append((sender + 1, value))
        beta = SSrecon(reconstructed, t, MODULUS)
        r_h = PRG_vector(fixture["alpha"], h, len(fixture["aggregate_packed"]), MODULUS)
        expected = (int(np.dot(r_h, packed_array) % MODULUS) + beta) % MODULUS
        if expected != aggregate_tag:
            raise RuntimeError(f"projection {h} failed")
    return time.perf_counter() - started


def state_machine_verify(d: int, s: int, seed: int) -> tuple[float, float]:
    """Return (challenge derivation seconds, total seconds) for one verifier."""

    rng = random.Random(seed)
    aggregate = [rng.randint(-(8 * 32767), 8 * 32767) for _ in range(d)]
    challenge_seed = derive_challenge_seed(b"e" * 32, seed, os.urandom(32))
    started = time.perf_counter()
    challenges = challenge_vectors(challenge_seed, s, d, MODULUS)
    derived = time.perf_counter()
    for challenge in challenges:
        expected = sum(r * x for r, x in zip(challenge, aggregate)) % MODULUS
        if not 0 <= expected < MODULUS:
            raise RuntimeError("noncanonical projection")
    finished = time.perf_counter()
    return derived - started, finished - started


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--d", type=int, default=472_756)
    parser.add_argument("--n", type=int, default=8)
    parser.add_argument("--projections", type=int, nargs="+", default=[1, 5, 9])
    parser.add_argument("--paper-runs", type=int, default=20)
    parser.add_argument("--state-machine-runs", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    t = math.ceil(args.n / 3)

    setup = time.perf_counter()
    fixture = paper_path_fixture(args.d, args.n, t, max(args.projections), args.seed)
    setup_seconds = time.perf_counter() - setup

    paper = {}
    for s in args.projections:
        paper_path_verify(fixture, s, t)  # warm-up
        paper[str(s)] = summarize(
            [paper_path_verify(fixture, s, t) for _ in range(args.paper_runs)]
        )
        print(f"paper path s={s}: {paper[str(s)]['mean_ms']:.2f} ms", file=sys.stderr)

    state_machine = {}
    for s in args.projections:
        if s == 1:
            continue
        runs = [state_machine_verify(args.d, s, args.seed + run) for run in range(args.state_machine_runs)]
        state_machine[str(s)] = {
            "challenge_derivation": summarize([item[0] for item in runs]),
            "total": summarize([item[1] for item in runs]),
        }
        print(
            f"state-machine path s={s}: {state_machine[str(s)]['total']['mean_ms']:.0f} ms",
            file=sys.stderr,
        )

    document = {
        "benchmark": "SAMP client projection check",
        "cpu_model": cpu_model(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "d": args.d,
        "n": args.n,
        "t": t,
        "verification_modulus": MODULUS,
        "paillier_bits": 2048,
        "packed_length_L": fixture["packed_length"],
        "slots_per_ciphertext": fixture["slots_per_ciphertext"],
        "setup_seconds": setup_seconds,
        "paper_path_packed": paper,
        "state_machine_path_unpacked": state_machine,
    }
    text = json.dumps(document, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
