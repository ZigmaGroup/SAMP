"""End-to-end G1 smoke: state machine + three t-of-n BFV key-holder processes.

Three ``bfv_party_service`` processes (mutual TLS 1.3) run chained key
generation and 2-of-3 resharing, then release Lagrange-scaled partial
decryptions only from certified round states. The coordinator runs the state
machine, the quorum board, and six simulated clients (``g1_round``). Four
scenarios, each driven to ACCEPTED and timed:

  (a) no dropout: fast path;
  (b) two committed clients drop before uploading: M_e is a proper subset;
  (c) a contributor drops before its tag: fallback path;
  (d) a member of S is killed before releasing: S' is re-fixed for the same
      sum and the round completes (the killed holder is restarted after the
      scenario, from its persisted Shamir share).

The NIZKs are assumed (``g1_round.PROOFS_ASSUMED``); everything else is real.
Writes ``g1-smoke.json`` into the output directory: per scenario, the round
latency and its phases without any participant's own work, each client's
steps per client (never summed over clients), and each scenario's overhead
over scenario (a) in the same run (see ``TIMING_SCOPE``).

``--dimension`` is the update dimension d; the BFV batch size (slots per
ciphertext) defaults to min(d, 8192), so a model-sized d such as 472,756
(CIFAR-100 ResNet-32) is packed into ceil(d / 8192) ciphertexts per client.
The Pedersen generators for d are derived once, before any round is timed.

Usage: python -m real_threshold.g1_bfv_smoke --output-dir DIR [--runs 3]
       [--dimension D] [--batch-size B]
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import platform
import signal
import ssl
import statistics
import subprocess
import sys
import time
from pathlib import Path

import aiohttp
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.serialization import Encoding, NoEncryption, PrivateFormat
import openfhe

from real_threshold.bfv_frames import OpenFHEBFVBatchAdapter
from real_threshold.bfv_resharing import provision_holders, write_holder_keys
from real_threshold.bfv_service_smoke import launch_service, post_json, wait_ready, write_registry
from real_threshold.decryption_release_log import DecryptionReleaseLog
from real_threshold.g1_round import (
    PROOFS_ASSUMED,
    ROUND_PHASES,
    G1Deployment,
    HolderUnavailable,
    Scenario,
    make_bfv_context,
    make_parameters,
    run_round,
)
from real_threshold.network_protocol_smoke import generate_tls_material
from real_threshold.bls12_381 import input_pedersen, offset_pedersen
from real_threshold.protocol import Identity, Witness
from real_threshold.state_machine import MAX_DECRYPTION_SET_REFIXES

CLIENTS = tuple(f"c{index}" for index in range(6))
HOLDERS = CLIENTS[:3]
THRESHOLD = 2
MIN_HONEST = 2
WITNESSES = 4
MAX_FAULTY_WITNESSES = 1
MAX_BATCH_SIZE = 8192  # slots of the ring-8192 context used for model-sized runs
# Configuration parameters for detecting a dropout; never part of a measured
# latency or overhead (no measured step waits on either of them).
TAG_DEADLINE_SECONDS_WAITED = 0.0
HOLDER_RESPONSE_TIMEOUT_SECONDS = 300
DROPOUT_DETECTION = {
    "tag_deadline_seconds_waited": TAG_DEADLINE_SECONDS_WAITED,
    "holder_response_timeout_seconds": HOLDER_RESPONSE_TIMEOUT_SECONDS,
    "c-tag-dropout-fallback": (
        "the harness withholds c3's tag; the coordinator proceeds to the fallback "
        "as soon as the remaining tags are in, so no tag deadline elapses. In a "
        "deployment the fallback starts when the tag deadline expires: add the "
        "deadline to the round latency as a configuration parameter"
    ),
    "d-decryption-set-member-drops-refix": (
        "the harness SIGKILLs holder c1 (holder_kill_seconds, outside every phase) "
        "before the release request; the TLS connection is refused at once "
        "(aiohttp ClientConnectionError -> HolderUnavailable), so the holder "
        "response timeout is never reached. rounds[*].release_attempts[*].seconds "
        "times each attempt. A holder that hangs instead would be detected only "
        "after the response timeout, a configuration parameter"
    ),
}


def source_state() -> dict:
    root = Path(__file__).resolve().parent.parent
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, check=True
        ).stdout.strip()
        dirty = bool(
            subprocess.run(
                ["git", "status", "--porcelain", "--untracked-files=no"],
                cwd=root, capture_output=True, text=True, check=True,
            ).stdout.strip()
        )
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None, "dirty": None}
    return {"commit": commit, "dirty": dirty}


SCENARIO_A = "a-no-dropout-fast-path"


def scenarios(run: int) -> list[Scenario]:
    base = 100 * (run + 1)
    return [
        Scenario(SCENARIO_A, base + 1),
        Scenario("b-upload-dropout-proper-subset", base + 2, upload_dropouts=("c4", "c5")),
        Scenario("c-tag-dropout-fallback", base + 3, tag_dropouts=("c3",)),
        Scenario("d-decryption-set-member-drops-refix", base + 4, holder_dropouts=("c1",)),
    ]


async def exercise(args: argparse.Namespace) -> dict:
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=False)
    for name in ("logs", "state", "rounds"):
        (out / name).mkdir()
    os.chmod(out / "state", 0o700)

    keys = {name: Ed25519PrivateKey.generate() for name in (*CLIENTS, "server")}
    identities = {name: Identity(name, key) for name, key in keys.items()}
    witnesses = [Witness(Identity(f"w{index}")) for index in range(WITNESSES)]
    client_registry = out / "client-registry.json"
    witness_registry = out / "witness-registry.json"
    write_registry(client_registry, [identities[name] for name in CLIENTS])
    write_registry(witness_registry, [witness.identity for witness in witnesses])
    holder_registry, holder_keys = write_holder_keys(out / "holder-keys", HOLDERS)
    signing_files = {}
    for name in HOLDERS:
        path = out / "holder-keys" / f"{name}.ed25519"
        path.write_bytes(keys[name].private_bytes(Encoding.Raw, PrivateFormat.Raw, NoEncryption()))
        os.chmod(path, 0o600)
        signing_files[name] = path
    tls_files = generate_tls_material(out, list(HOLDERS))
    urls = {name: f"https://127.0.0.1:{args.base_port + index}" for index, name in enumerate(HOLDERS)}

    processes: dict[str, object] = {}
    logs = []

    def start(name: str) -> None:
        index = HOLDERS.index(name)
        process, log = launch_service(
            out, tls_files, name, index, args.base_port + index, client_registry,
            witness_registry, holder_registry, holder_keys[name],
            ("--signing-key-file", str(signing_files[name])),
        )
        processes[name] = process
        logs.append(log)

    for name in HOLDERS:
        start(name)
    try:
        tls = ssl.create_default_context(ssl.Purpose.SERVER_AUTH, cafile=tls_files["ca"])
        tls.load_cert_chain(tls_files["client_cert"], tls_files["client_key"])
        tls.minimum_version = ssl.TLSVersion.TLSv1_3
        async with aiohttp.ClientSession(
            timeout=aiohttp.ClientTimeout(total=HOLDER_RESPONSE_TIMEOUT_SECONDS), connector=aiohttp.TCPConnector(ssl=tls)
        ) as session:
            health = await wait_ready(session, list(urls.values()))
            pids = {item["pid"] for item in health}
            if len(pids) != len(HOLDERS) or os.getpid() in pids:
                raise AssertionError("key holders are not separate OS processes")

            async def post_url(url, path, payload):
                return await post_json(session, url + path, payload)

            context = make_bfv_context(args.batch_size, len(HOLDERS))
            context_bytes = bytes(openfhe.Serialize(context, openfhe.BINARY))
            joined, setup_timings = await provision_holders(
                post_url, [urls[name] for name in HOLDERS], context_bytes
            )
            leftover = list((out / "state").glob("*/private-key.bin"))
            if leftover or len(list((out / "state").glob("*/shamir-share.bin"))) != len(HOLDERS):
                raise AssertionError("resharing must leave exactly one Shamir share per holder")
            public_key = openfhe.DeserializePublicKeyString(joined, openfhe.BINARY)

            async def post(holder, path, payload):
                try:
                    return await post_json(session, urls[holder] + path, payload)
                except (aiohttp.ClientConnectionError, ConnectionError) as error:
                    raise HolderUnavailable(holder) from error

            async def drop(holders):
                for name in holders:
                    processes[name].send_signal(signal.SIGKILL)
                    processes[name].wait(timeout=30)

            parameters = make_parameters(
                CLIENTS, HOLDERS, threshold=THRESHOLD, min_honest=MIN_HONEST,
                dimension=args.dimension,
                joint_public_key_digest=hashlib.sha256(joined).digest(),
                setup_epoch_id=os.urandom(32),
            )
            deployment = G1Deployment(
                parameters, OpenFHEBFVBatchAdapter(context), public_key, args.batch_size,
                identities, witnesses, MAX_FAULTY_WITNESSES, out / "rounds", post,
            )
            # Derive the d + 1 input generators (and the offset generators)
            # before timing: they are epoch setup, cached for every round.
            started = time.perf_counter()
            input_pedersen(parameters.update_dimension)
            offset_pedersen(parameters.projections, parameters.threshold)
            pedersen_seconds = time.perf_counter() - started
            results = []
            for run in range(args.runs):
                for scenario in scenarios(run):
                    started = time.perf_counter()
                    result = await run_round(deployment, scenario, drop_holders=drop)
                    result["wall_seconds"] = time.perf_counter() - started
                    result["run"] = run
                    results.append(result)
                    for name in scenario.holder_dropouts:
                        # Restart the killed holder from its persisted share.
                        start(name)
                        await wait_ready(session, [urls[name]])
                    print(
                        f"run {run} {scenario.name}: {result['path']} "
                        f"M_e={len(result['contributors'])} S={result['decryption_sets']} "
                        f"round {result['timings']['round_latency_seconds']:.2f}s "
                        f"end-to-end {result['timings']['end_to_end_round_seconds']:.2f}s "
                        f"wall {result['wall_seconds']:.2f}s",
                        file=sys.stderr,
                    )
            # Each holder's durable record: at most one release per (round, S).
            release_counts = {}
            for name in HOLDERS:
                log = DecryptionReleaseLog(out / "state" / name / "release-log.json")
                release_counts[name] = {
                    scenario.round_id: log.releases(scenario.round_id)
                    for run in range(args.runs)
                    for scenario in scenarios(run)
                }
    finally:
        for process in processes.values():
            if process.poll() is None:
                process.terminate()
        for process in processes.values():
            try:
                process.wait(timeout=10)
            except Exception:
                process.kill()
        for log in logs:
            log.close()

    summary, overhead = summarize(results)
    try:
        ring_dimension = int(context.GetRingDimension())
    except Exception:  # pragma: no cover - binding-dependent
        ring_dimension = None
    return {
        "status": "PASS",
        "configuration": {
            "clients": len(CLIENTS),
            "key_holders": len(HOLDERS),
            "threshold": THRESHOLD,
            "min_honest": MIN_HONEST,
            "n_min": THRESHOLD - 1 + MIN_HONEST,
            "update_dimension": args.dimension,
            "bfv_batch_size": args.batch_size,
            "bfv_ciphertexts_per_client": -(-args.dimension // args.batch_size),
            "verification_profile": "P1",
            "projections": parameters.projections,
            "verification_modulus": parameters.verification_modulus,
            "max_decryption_set_refixes": MAX_DECRYPTION_SET_REFIXES,
            "witnesses": WITNESSES,
            "max_faulty_witnesses": MAX_FAULTY_WITNESSES,
            "bfv_ring_dimension": ring_dimension,
            "bfv_plaintext_modulus": 1032193,
            "holder_transport": "separate processes, mutual TLS 1.3",
            "clients_transport": "in-process (simulated clients)",
            "dropout_detection": DROPOUT_DETECTION,
        },
        "proofs_assumed": list(PROOFS_ASSUMED),
        "real_components": [
            "OpenFHE BFV encryption, homomorphic sum over M_e, t-of-n threshold decryption "
            "(n-of-n keygen + Shamir resharing, lambda_j^S-scaled lead/main partials)",
            "Ed25519 record signatures and quorum stage certificates",
            "split Pedersen commitments over BLS12-381, AES-GCM sealed share bundles",
            "aggregate offsets, pairwise-masked tags, projection check (fast path)",
            "fallback check prod D^x_i = Com(x*; W)",
            "holder release log: one sum per round, one release per (round, S)",
        ],
        "setup_seconds": setup_timings,
        "pedersen_generator_seconds": pedersen_seconds,
        "scenarios": summary,
        "overhead_vs_a": overhead,
        "timing_scope": TIMING_SCOPE,
        "holder_releases_per_round": release_counts,
        "rounds": results,
        "source": source_state(),
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "machine": platform.machine(),
            "openfhe_python": getattr(openfhe, "__version__", None),
        },
    }


TIMING_SCOPE = (
    "round_latency_seconds: sum of the round phases (ROUND_PHASES in g1_round), "
    "without any participant's own work; client setup, upload record and tag "
    "times are per client (client_seconds, over all runs and clients), and roster "
    "members' offset sums and fallback openings are per member (member_seconds); "
    "none of them is added into the round latency. end_to_end_round_seconds: "
    "the per-round latency used in the paper, round_latency_seconds + the "
    "slowest contributor's encryption + the slowest client tag + the slowest "
    "member offset sum + (fallback path) the slowest fallback opening; maxima, "
    "never sums; the fallback check itself is in verification_and_accept. "
    "Client commitments and share sealing are not in it: they are pure Python "
    "here and would dominate at real dimensions; the paper's commitment cost is "
    "the arkworks client_commit benchmark, and share sealing is reported per "
    "client (client_seconds.share_sealing_seconds). Waiting to detect a dropout "
    "is not measured: see configuration.dropout_detection. overhead_vs_a: per "
    "run, the "
    "scenario's value minus scenario (a)'s value in the same run. wall_seconds "
    "is the unadjusted coordinator wall time, with the six clients run one after "
    "another."
)


def _spread(values: list[float]) -> dict:
    return {
        "median": statistics.median(values),
        "min": min(values),
        "max": max(values),
        "count": len(values),
    }


def _per_participant(items: list[dict], key: str) -> dict:
    """Per-step spread over every run and participant (never summed)."""

    steps: dict[str, list[float]] = {}
    for item in items:
        for timings in item[key].values():
            for step, value in timings.items():
                steps.setdefault(step, []).append(value)
    return {step: _spread(values) for step, values in sorted(steps.items())}


def summarize(results: list[dict]) -> tuple[dict, dict]:
    by_scenario: dict[str, list[dict]] = {}
    for result in results:
        by_scenario.setdefault(result["scenario"], []).append(result)
    summary = {}
    for name, items in by_scenario.items():
        walls = [item["wall_seconds"] for item in items]
        phases = {
            phase: statistics.median(item["timings"][phase] for item in items)
            for phase in (*ROUND_PHASES, "round_latency_seconds")
        }
        summary[name] = {
            "runs": len(items),
            "path": items[0]["path"],
            "contributors": len(items[0]["contributors"]),
            "decryption_sets": items[0]["decryption_sets"],
            "partial_decryptions_released": items[0]["partial_decryptions_released"],
            "round_latency_seconds": _spread(
                [item["timings"]["round_latency_seconds"] for item in items]
            ),
            "end_to_end_round_seconds": _spread(
                [item["timings"]["end_to_end_round_seconds"] for item in items]
            ),
            "phase_seconds_median": phases,
            "client_seconds": _per_participant(items, "client_timings"),
            "member_seconds": _per_participant(items, "member_timings"),
            "wall_seconds_median": statistics.median(walls),
            "wall_seconds_min": min(walls),
            "wall_seconds_max": max(walls),
        }
    baseline = {item["run"]: item for item in by_scenario.get(SCENARIO_A, [])}
    overhead = {}
    for name, items in by_scenario.items():
        if name == SCENARIO_A:
            continue
        paired = [(item, baseline[item["run"]]) for item in items if item["run"] in baseline]
        if not paired:
            continue
        overhead[name] = {
            **{
                key: _spread([
                    item["timings"][key] - base["timings"][key] for item, base in paired
                ])
                for key in ("round_latency_seconds", "end_to_end_round_seconds")
            },
            "phase_seconds_median": {
                phase: statistics.median(
                    item["timings"][phase] - base["timings"][phase] for item, base in paired
                )
                for phase in ROUND_PHASES
            },
        }
    return summary, overhead


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--base-port", type=int, default=42400)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--dimension", type=int, default=32)
    parser.add_argument(
        "--batch-size", type=int, default=None,
        help=f"BFV slots per ciphertext (default: min(dimension, {MAX_BATCH_SIZE}))",
    )
    args = parser.parse_args()
    if args.runs < 1 or args.dimension < 1:
        parser.error("--runs and --dimension must be positive")
    if args.batch_size is None:
        args.batch_size = min(args.dimension, MAX_BATCH_SIZE)
    if not 1 <= args.batch_size <= MAX_BATCH_SIZE:
        parser.error(f"--batch-size must be in [1, {MAX_BATCH_SIZE}]")
    report = asyncio.run(exercise(args))
    (args.output_dir / "g1-smoke.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    printable = {
        key: report[key]
        for key in ("status", "configuration", "scenarios", "overhead_vs_a", "setup_seconds")
    }
    print(json.dumps(printable, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
