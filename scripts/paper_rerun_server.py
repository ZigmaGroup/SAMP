"""Re-measure every paper number that the current code changes, on one server.

Covers Fig. 2 (CIFAR-100 trajectories and the alpha sensitivity), Fig. 3 and
Tab. 5 (50-round FL runs), Fig. 4 (SAMP-Paillier scalability), the attack
table and Sec. 7.3 accountability costs, the s = 9 client tag check, the
BLS12-381 MSM, one client's input commitment (arkworks) at the three real
model dimensions, the G1 end-to-end smoke at those dimensions (four
scenarios, five runs each), and the Sec. 6.4 threshold components (the
four-client MNIST BFV bridge round and the 3072-bit Paillier DKG). See
docs/SERVER_ENVIRONMENT.md for the server environment.

Jobs run one at a time (no timing contention), are resumable (a job with
success.json is skipped), and record their command, interpreter, exit code,
elapsed time, and output hashes. The runner refuses a dirty work tree.

  python scripts/paper_rerun_server.py --output-root ~/samp-rerun \\
      --dataset-dir ~/data --training-python ../.venv-training/bin/python \\
      --real-python ../.venv-real/bin/python --cargo ~/.cargo/bin/cargo \\
      [--bridge-python PATH] \\
      [--stage all|fig3,fig4,...] [--only REGEX] [--dry-run] [--check-env]
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paper_rerun_20260923 as base  # noqa: E402  (runner helpers, main.py command)
sys.path.insert(0, str(base.REPOSITORY))
from real_threshold.state_machine import P1_PROJECTIONS  # noqa: E402  (stdlib-only module)

REPOSITORY = base.REPOSITORY
MSM_DIR = REPOSITORY / "benchmarks" / "msm_bls12_381"
MSM_BINARY = MSM_DIR / "target" / "release" / "samp-msm-bls12-381"
COMMIT_BINARY = MSM_DIR / "target" / "release" / "client_commit"

# Pinned for every job and written to environment.json and each attempt record.
# Four BLAS/OpenMP threads match sequential.py's torch.set_num_threads(4); the
# crypto paths are single-threaded (Paillier in Python; TenSEAL builds a
# cpu_count() pool but its single-ciphertext BFVVector ops never dispatch to it).
THREAD_ENVIRONMENT = {
    "OMP_NUM_THREADS": "4", "MKL_NUM_THREADS": "4", "OPENBLAS_NUM_THREADS": "4",
    "NUMEXPR_NUM_THREADS": "4", "VECLIB_MAXIMUM_THREADS": "4",
}
JOB_ENVIRONMENT = {
    "PYTHONHASHSEED": "42", "TORCH_DISABLE_TELEMETRY": "1",
    "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1", **THREAD_ENVIRONMENT,
}

# Real model dimensions (real_threshold/evidence/workload_manifest.json).
MODEL_DIMENSIONS = {"mnist": 44_426, "cifar10": 274_063, "cifar100": 472_756}

TRAINING_IMPORTS = ("torch", "torchvision", "tenseal", "gmpy2", "numpy", "pandas",
                    "sklearn", "cryptography")
BRIDGE_IMPORTS = ("torch", "torchvision", "tenseal", "numpy", "openfhe", "aiohttp",
                  "cryptography")
REAL_IMPORTS = ("openfhe", "aiohttp", "cryptography", "gmpy2",
                "tno.mpc.protocols.distributed_keygen")

Validator = Callable[[Path], dict]


@dataclass(frozen=True)
class Job:
    stage: str
    name: str
    interpreter: str  # "training", "real", "bridge", "cargo", or "binary"
    arguments: Callable[[Path], list[str]]
    validate: Validator
    environment: dict = field(default_factory=dict)
    stdout_file: str | None = None  # relative to the job directory
    cwd: Path = REPOSITORY


# ---------------------------------------------------------------- validators


def validate_samp_training(epochs: int) -> Validator:
    """base.validate_main plus: SAMP rows log s = 9 and a verification time."""

    check_main = base.validate_main(epochs)

    def check(job_dir: Path) -> dict:
        result = check_main(job_dir)
        import csv

        path = job_dir / result["phase_csv"]
        with path.open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        if {row["projections"] for row in rows} != {"9"}:
            raise AssertionError(f"{path}: expected s = 9 projections in every row")
        if not all(row["verification_seconds"] for row in rows):
            raise AssertionError(f"{path}: missing verification_seconds")
        if not all(row["client_tag_max_seconds"] for row in rows):
            raise AssertionError(f"{path}: missing client_tag_max_seconds")
        if not all(row["member_offset_sum_max_seconds"] for row in rows):
            raise AssertionError(f"{path}: missing member_offset_sum_max_seconds")
        result["projections"] = 9
        return result

    return check


def validate_g1(runs: int) -> Validator:
    def check(job_dir: Path) -> dict:
        report = json.loads((job_dir / "run-output" / "g1-smoke.json").read_text("utf-8"))
        if report["status"] != "PASS":
            raise AssertionError("G1 smoke did not pass")
        counts = {name: item["runs"] for name, item in report["scenarios"].items()}
        if len(counts) != 4 or set(counts.values()) != {runs}:
            raise AssertionError(f"expected four scenarios x {runs} runs, got {counts}")
        if not all(item["stage"] == "accepted" for item in report["rounds"]):
            raise AssertionError("a G1 round did not reach ACCEPTED")
        if len(report["overhead_vs_a"]) != 3:
            raise AssertionError("expected the overhead of scenarios (b)-(d) over (a)")
        detection = report["configuration"]["dropout_detection"]
        failed_attempts = [
            attempt["seconds"]
            for item in report["rounds"]
            for attempt in item["release_attempts"]
            if attempt["unavailable"]
        ]
        return {
            "update_dimension": report["configuration"]["update_dimension"],
            "round_latency_seconds_median": {
                name: item["round_latency_seconds"]["median"]
                for name, item in report["scenarios"].items()
            },
            "end_to_end_round_seconds_median": {
                name: item["end_to_end_round_seconds"]["median"]
                for name, item in report["scenarios"].items()
            },
            "tag_deadline_seconds_waited": detection["tag_deadline_seconds_waited"],
            "holder_response_timeout_seconds": detection["holder_response_timeout_seconds"],
            "failed_release_attempt_seconds_max": max(failed_attempts, default=0.0),
            "overhead_vs_a_seconds_median": {
                name: item["end_to_end_round_seconds"]["median"]
                for name, item in report["overhead_vs_a"].items()
            },
        }

    return check


def validate_regression(job_dir: Path) -> dict:
    """Sec. 7.3 regression at P1: s = 9, every check 12/12."""

    value = json.loads((job_dir / "result.json").read_text("utf-8"))
    if value["parameters"]["projections"] != P1_PROJECTIONS:
        raise AssertionError(f"protocol regression did not run at s = {P1_PROJECTIONS}")
    if not value["all_trials_passed"]:
        raise AssertionError("a protocol regression trial failed")
    return {
        "projections": P1_PROJECTIONS,
        "counts": {name: item["successes"] for name, item in value["counts"].items()},
    }


def validate_msm(job_dir: Path) -> dict:
    value = json.loads((job_dir / "result.json").read_text("utf-8"))
    return {"keys": sorted(value)[:12]}


# ---------------------------------------------------------------- job groups


def training_command(job_dir: Path, dataset_dir: Path, dataset: str, scheme: str,
                     epochs: int, alpha: float) -> list[str]:
    # base.main_command starts with sys.executable; the runner substitutes
    # the training interpreter.
    return base.main_command(job_dir, dataset_dir, dataset, scheme, epochs, alpha, True)[1:]


def fig3_jobs(dataset_dir: Path) -> list[Job]:
    """50-round runs: Fig. 3, Tab. 5, Fig. 2(a), and the abstract's ratios."""

    jobs = []
    for dataset, alpha in (("MNIST", 5.0), ("CIFAR10", 20.0), ("CIFAR100", 20.0)):
        for scheme in ("fedavg", "batchcrypt", "pefedavg", "samp_paillier", "samp_bfv"):
            # Both SAMP paths run the s = 9 check in sequential.py.
            validate = (
                validate_samp_training(50) if scheme.startswith("samp_")
                else base.validate_main(50)
            )
            jobs.append(Job(
                "fig3", f"{dataset.lower()}_{scheme}_seed42", "training",
                lambda job_dir, d=dataset, s=scheme, a=alpha: training_command(
                    job_dir, dataset_dir, d, s, 50, a),
                validate,
            ))
    return jobs


def sensitivity_jobs(dataset_dir: Path) -> list[Job]:
    """Fig. 2(b): SAMP-BFV on CIFAR-100, 25 rounds, alpha in {1, 2.5, 5, 20}."""

    return [
        Job(
            "sensitivity", f"cifar100_samp_bfv_alpha_{str(alpha).replace('.', '_')}_seed42",
            "training",
            lambda job_dir, a=alpha: training_command(
                job_dir, dataset_dir, "CIFAR100", "samp_bfv", 25, a),
            validate_samp_training(25),
        )
        for alpha in (1.0, 2.5, 5.0, 20.0)
    ]


def validate_fig4(job_dir: Path) -> dict:
    """Fig. 4 at Fig. 3's Verification scope: tag + member offset sum + check."""

    rows = json.loads((job_dir / "result.json").read_text("utf-8"))[0]["runs"]
    if len(rows) != 6 or {row["projections"] for row in rows} != {9}:
        raise AssertionError("expected 6 runs at s = 9")
    for row in rows:
        expected = row["client_tag_max_ms"] + row["member_offset_sum_max_ms"] + row["verification_ms"]
        if abs(row["verification_segment_ms"] - expected) > 1e-6:
            raise AssertionError("verification_segment_ms is not tag + offset sum + check")
    return {"json": "result.json", "runs": len(rows)}


def fig4_jobs() -> list[Job]:
    """Fig. 4: n = 4..256, t = ceil(n/3), 1 warm-up + 5 measured runs."""

    jobs = []
    for model, alpha in (("mnist", 5.0), ("cifar10", 20.0)):
        for clients in (4, 8, 16, 32, 64, 128, 256):
            workers = 1 if clients <= 64 else 30
            jobs.append(Job(
                "fig4", f"{model}_n{clients}", "training",
                lambda job_dir, m=model, a=alpha, n=clients, w=workers: [
                    "paper_scalability.py", "--n", str(n), "--runs", "6",
                    "--quan-bits", "16", "--quan-alpha", str(a), "--seed", "42",
                    "--model", m, "--workers", str(w),
                    "--output", str(job_dir / "result.json"),
                ],
                validate_fig4,
            ))
    jobs.append(Job(
        "fig4", "cifar100_n8", "training",
        lambda job_dir: [
            "paper_scalability.py", "--n", "8", "--runs", "6", "--quan-bits", "16",
            "--quan-alpha", "20", "--seed", "42", "--model", "cifar100", "--workers", "1",
            "--output", str(job_dir / "result.json"),
        ],
        validate_fig4,
    ))
    return jobs


def attack_jobs() -> list[Job]:
    """Attack table (supplement) and Sec. 7.3 detection rates and receipt costs."""

    jobs = [
        Job(
            "attacks", name, "training",
            lambda job_dir, m=model, n=clients, t=trials, a=alpha: [
                "attack_experiments.py", "--n", str(n), "--trials", str(t),
                "--quan-bits", "16", "--quan-alpha", str(a), "--model", m, "--seed", "42",
                "--output", str(job_dir / "result.json"),
            ],
            base.validate_json("result.json", "summary"),
        )
        for name, model, clients, trials, alpha in (
            ("mnist_n8", "mnist", 8, 5, 5.0),
            ("cifar10_n8", "cifar10", 8, 5, 20.0),
            ("mnist_n64", "mnist", 64, 2, 5.0),
        )
    ]
    jobs.append(Job(
        "attacks", "protocol_regression_12seeds", "real",
        lambda job_dir: [
            "-m", "real_threshold.run_protocol_regression",
            "--output", str(job_dir / "result.json"),
        ],
        validate_regression,
    ))
    return jobs


def tag_jobs() -> list[Job]:
    """Client tag check at d = 472,756, P1 (s = 9, q_v = 2^31 - 1), n = 8, t = 3."""

    return [
        Job(
            "tag_s9", f"tag_check_s9_{backend}", "training",
            lambda job_dir, b=backend: [
                "benchmarks/projection_check/bench_tag_check_s9.py", "--runs", "20",
                "--warmup", "2", "--backend", b, "--output", str(job_dir / "result.json"),
            ],
            base.validate_json("result.json"),
        )
        for backend in ("numpy", "python")
    ]


def msm_jobs(threads: list[int]) -> list[Job]:
    """MSM in BLS12-381 G1 at d = 472,756 (Sec. 5.6 and Tab. 2)."""

    jobs = [Job(
        "msm", "build", "cargo", lambda job_dir: ["build", "--release", "--locked"],
        base.validate_exit_only, cwd=MSM_DIR,
    )]
    for scalars in ("full", "aggregate"):
        for count in threads:
            reps, warmup = (20, 5) if count > 1 else (10, 3)
            jobs.append(Job(
                "msm", f"d472756_{scalars}_t{count}", "binary",
                lambda job_dir, s=scalars, r=reps, w=warmup: [
                    str(MSM_BINARY), "--scalars", s, "--reps", str(r), "--warmup", str(w),
                ],
                validate_msm,
                environment={"RAYON_NUM_THREADS": str(count)},
                stdout_file="result.json",
            ))
    return jobs


def validate_commit(job_dir: Path) -> dict:
    value = json.loads((job_dir / "result.json").read_text("utf-8"))
    return {
        "d": value["d"],
        "threads": value["rayon_threads"],
        "commit_mean_seconds": value["mean_seconds"],
        "generator_seconds": value["generator_seconds"],
    }


def validate_commit_crosscheck(job_dir: Path) -> dict:
    value = json.loads((job_dir / "result.json").read_text("utf-8"))
    if not value["all_match"]:
        raise AssertionError("arkworks commitment disagrees with the Python prototype")
    return {"dimensions": [item["d"] for item in value["checks"]]}


def commit_jobs(threads: list[int]) -> list[Job]:
    """One client's input commitment D^x_i (arkworks), x_i in the input range.

    The paper's commitment cost; the pure-Python prototype's end-to-end time
    is not a performance number. Generator derivation is reported separately
    as one-time setup (``generator_seconds``).
    """

    jobs = [
        Job("commit", "build", "cargo", lambda job_dir: ["build", "--release", "--locked"],
            base.validate_exit_only, cwd=MSM_DIR),
        Job("commit", "crosscheck_python_prototype", "real",
            lambda job_dir: [
                "benchmarks/msm_bls12_381/check_client_commit.py",
                "--binary", str(COMMIT_BINARY), "--output", str(job_dir / "result.json"),
            ],
            validate_commit_crosscheck),
    ]
    for model, dimension in MODEL_DIMENSIONS.items():
        for count in threads:
            reps, warmup = (20, 5) if count > 1 else (10, 3)
            jobs.append(Job(
                "commit", f"{model}_d{dimension}_t{count}", "binary",
                lambda job_dir, d=dimension, r=reps, w=warmup: [
                    str(COMMIT_BINARY), "--d", str(d), "--bits", "16",
                    "--reps", str(r), "--warmup", str(w),
                ],
                validate_commit,
                environment={"RAYON_NUM_THREADS": str(count)},
                stdout_file="result.json",
            ))
    return jobs


def g1_jobs(runs: int) -> list[Job]:
    """G1 smoke at the real model dimensions: scenarios (a)-(d), `runs` each."""

    jobs = []
    for index, (model, dimension) in enumerate(MODEL_DIMENSIONS.items()):
        jobs.append(Job(
            "g1", f"g1_{model}_d{dimension}_runs{runs}", "real",
            lambda job_dir, d=dimension, port=44400 + 10 * index: [
                "-m", "real_threshold.g1_bfv_smoke", "--runs", str(runs),
                "--dimension", str(d), "--base-port", str(port),
                "--output-dir", str(job_dir / "run-output"),
            ],
            validate_g1(runs),
        ))
    return jobs


BRIDGE_LOG = re.compile(
    r"\[Epoch 0\] real BFV threshold path: (?P<path>[0-9.]+)s "
    r"\(client encryption max: (?P<encrypt>[0-9.]+)s, "
    r"certified aggregation/partial/fusion: (?P<service>[0-9.]+)s\)"
)
UPLINK_LOG = re.compile(
    r"\[Epoch 0\] real BFV ciphertext uplink: (?P<bytes>[0-9]+) bytes; "
    r"released parties: (?P<released>\S+)"
)


def validate_bridge(job_dir: Path) -> dict:
    """Sec. 6.4 BFV bridge: one round, three released partials."""

    logs = list((job_dir / "logs").glob("MNIST_*.log"))
    if len(logs) != 1:
        raise AssertionError(f"expected one bridge log, found {logs}")
    text = logs[0].read_text("utf-8", errors="replace")
    path, uplink = BRIDGE_LOG.search(text), UPLINK_LOG.search(text)
    if path is None or uplink is None:
        raise AssertionError("bridge log lacks the real BFV threshold path lines")
    return {
        "log": logs[0].name,
        "real_bfv_threshold_path_seconds": float(path["path"]),
        "client_encryption_max_seconds": float(path["encrypt"]),
        "certified_aggregation_partial_fusion_seconds": float(path["service"]),
        "ciphertext_uplink_bytes": int(uplink["bytes"]),
        "released_parties": uplink["released"],
    }


def validate_paillier_dkg(job_dir: Path) -> dict:
    """Sec. 6.4 Paillier: 4-party DKG, 3-of-4 decryption with player 1 dropped."""

    value = json.loads((job_dir / "run-output" / "summary.json").read_text("utf-8"))
    if value["distributed_decryption"] != "PASS" or value["full_private_key_present"]:
        raise AssertionError("Paillier distributed decryption did not pass")
    return {
        "modulus_bits": value["modulus_bits"][0],
        "dkg_seconds_max": max(value["dkg_seconds_by_party"]),
        "critical_path_round_seconds": value["critical_path_round_seconds"],
        "canonical_ciphertext_bytes_per_client": value["canonical_ciphertext_bytes_per_client"],
        "online_subset": value["online_subset"],
    }


def threshold_jobs(dataset_dir: Path) -> list[Job]:
    """Sec. 6.4: the four-client MNIST BFV bridge round and the Paillier DKG."""

    def bridge(job_dir: Path) -> list[str]:
        return [
            "main.py", "--dataset", "MNIST", "--n_clients", "4", "--epochs", "1",
            "--batch-size", "64", "--seed", "42",
            "--enc", "True", "--algorithm", "bfv", "--use_threshold", "True",
            "--threshold", "3", "--real_threshold_services", "True",
            "--quan_bits", "16", "--quan_alpha", "5", "--isBatch", "True",
            "--cipher_count", "True", "--cuda", "False",
            "--dataset_dir", str(dataset_dir), "--data_dir", str(job_dir / "crypto"),
            "--log_dir", str(job_dir / "logs"),
            "--real_threshold_run_dir", str(job_dir / "runtime"),
            "--real_threshold_base_port", "44500",
        ]

    return [
        Job("threshold", "bfv_bridge_mnist_n4", "bridge", bridge, validate_bridge),
        Job(
            "threshold", "paillier_dkg_3072_n4_drop1", "real",
            lambda job_dir: [
                "real_threshold/run_paillier_multiprocess.py", "--parties", "4",
                "--corruption-threshold", "1", "--key-length", "3072",
                "--base-port", "44600", "--drop-player-id", "1",
                "--output-dir", str(job_dir / "run-output"),
            ],
            validate_paillier_dkg,
        ),
    ]


STAGES = ("tag_s9", "msm", "commit", "attacks", "g1", "threshold", "fig4", "sensitivity",
          "fig3")


def plan(args) -> list[Job]:
    groups = {
        "tag_s9": tag_jobs,
        "msm": lambda: msm_jobs(args.msm_threads),
        "commit": lambda: commit_jobs(args.msm_threads),
        "attacks": attack_jobs,
        "g1": lambda: g1_jobs(args.g1_runs),
        "threshold": lambda: threshold_jobs(args.dataset_dir),
        "fig4": fig4_jobs,
        "sensitivity": lambda: sensitivity_jobs(args.dataset_dir),
        "fig3": lambda: fig3_jobs(args.dataset_dir),
    }
    stages = STAGES if args.stage == "all" else tuple(args.stage.split(","))
    unknown = set(stages) - set(STAGES)
    if unknown:
        raise SystemExit(f"unknown stage(s): {sorted(unknown)}; choose from {STAGES}")
    jobs = [job for stage in stages for job in groups[stage]()]
    if args.only:
        pattern = re.compile(args.only)
        jobs = [job for job in jobs if pattern.search(f"{job.stage}/{job.name}")]
    return jobs


# ---------------------------------------------------------------- execution


def command_for(job: Job, job_dir: Path, args) -> list[str]:
    tail = job.arguments(job_dir)
    if job.interpreter == "training":
        return [str(args.training_python), *tail]
    if job.interpreter == "real":
        return [str(args.real_python), *tail]
    if job.interpreter == "bridge":
        return [str(args.bridge_python), *tail]
    if job.interpreter == "cargo":
        return [str(args.cargo), *tail]
    return tail


def run_job(job: Job, args) -> None:
    job_dir = args.output_root / job.stage / job.name
    job_dir.mkdir(parents=True, exist_ok=True)
    if (job_dir / "success.json").exists():
        print(f"SKIP {job.stage}/{job.name}", flush=True)
        return
    command = command_for(job, job_dir, args)
    environment = os.environ.copy()
    environment.update(JOB_ENVIRONMENT)
    environment.update(job.environment)
    attempt = 1
    while (job_dir / f"attempt-{attempt}.json").exists():
        attempt += 1
    metadata = {
        "stage": job.stage, "job": job.name, "attempt": attempt,
        "started_at_utc": base.utc_now(), "code_commit": base.git("rev-parse", "HEAD"),
        "command": command, "cwd": str(job.cwd), "environment_overrides": job.environment,
        "pinned_environment": {name: environment[name] for name in JOB_ENVIRONMENT},
        "load_average_at_start": list(os.getloadavg()),
    }
    base.write_json(job_dir / f"attempt-{attempt}.json", metadata)
    print(f"START {job.stage}/{job.name}: {shlex.join(command)}", flush=True)
    started = time.perf_counter()
    with (job_dir / "console.log").open("a", encoding="utf-8") as log:
        log.write(f"\n===== attempt {attempt} started {metadata['started_at_utc']} =====\n")
        log.write(json.dumps(command) + "\n")
        log.flush()
        stdout = (job_dir / job.stdout_file).open("wb") if job.stdout_file else log
        try:
            completed = subprocess.run(
                command, cwd=job.cwd, env=environment, stdout=stdout,
                stderr=log if job.stdout_file else subprocess.STDOUT, check=False,
            )
        finally:
            if job.stdout_file:
                stdout.close()
    metadata.update({
        "finished_at_utc": base.utc_now(),
        "elapsed_seconds": time.perf_counter() - started,
        "load_average_at_finish": list(os.getloadavg()),
        "return_code": completed.returncode,
    })
    base.write_json(job_dir / f"attempt-{attempt}.json", metadata)
    if completed.returncode != 0:
        base.write_json(job_dir / "failure.json", metadata)
        raise RuntimeError(f"job failed: {job.stage}/{job.name} (see {job_dir}/console.log)")
    success = dict(metadata, validation=job.validate(job_dir),
                   output_sha256=base.output_hashes(job_dir))
    base.write_json(job_dir / "success.json", success)
    (job_dir / "failure.json").unlink(missing_ok=True)
    print(f"DONE {job.stage}/{job.name} {metadata['elapsed_seconds']:.1f}s", flush=True)


def probe(python: Path, modules: tuple[str, ...], extra: str = "") -> dict:
    code = (
        "import importlib, json, sys\n"
        "out = {'python': sys.version.split()[0], 'missing': []}\n"
        f"for name in {list(modules)!r}:\n"
        "    try:\n"
        "        importlib.import_module(name)\n"
        "    except Exception as error:\n"
        "        out['missing'].append(f'{name}: {error}')\n"
        + extra
        + "print(json.dumps(out))\n"
    )
    try:
        completed = subprocess.run(
            [str(python), "-c", code], cwd=REPOSITORY, capture_output=True, text=True,
            env=dict(os.environ, PYTHONPATH=str(REPOSITORY)), check=False,
        )
        return json.loads(completed.stdout.strip().splitlines()[-1])
    except (OSError, ValueError, IndexError):
        return {"python": None, "missing": [f"cannot run {python}"]}


SHAMIR_PROBE = (
    "try:\n"
    "    from real_threshold import bfv_shamir\n"
    "    bfv_shamir.extension()\n"
    "except Exception as error:\n"
    "    out['missing'].append(f'samp_bfv_shamir extension: {error}')\n"
)


def check_environment(args, jobs: list[Job]) -> dict:
    needed = {job.interpreter for job in jobs}
    report: dict = {}
    if "training" in needed:
        report["training"] = probe(args.training_python, TRAINING_IMPORTS)
    if "real" in needed:
        report["real"] = probe(args.real_python, REAL_IMPORTS, SHAMIR_PROBE)
    if "bridge" in needed:
        report["bridge"] = probe(args.bridge_python, BRIDGE_IMPORTS, SHAMIR_PROBE)
    if "cargo" in needed:
        version = base.command_output([str(args.cargo), "--version"])
        report["cargo"] = {"version": version,
                           "missing": [] if version else [f"cannot run {args.cargo}"]}
    if any(job.stage in ("fig3", "sensitivity") or job.interpreter == "bridge" for job in jobs):
        missing = [] if args.dataset_dir.is_dir() else [f"no dataset dir {args.dataset_dir}"]
        report["datasets"] = {"dir": str(args.dataset_dir), "missing": missing}
    return report


def record_environment(args, environment: dict) -> None:
    path = args.output_root / "environment.json"
    value = {
        "recorded_at_utc": base.utc_now(),
        "code_commit": base.git("rev-parse", "HEAD"),
        "git_status": base.git("status", "--porcelain"),
        "interpreters": {"training": str(args.training_python),
                         "real": str(args.real_python), "bridge": str(args.bridge_python),
                         "cargo": str(args.cargo)},
        "probe": environment,
        "lscpu": base.command_output(["lscpu"]),
        "free": base.command_output(["free", "-g"]),
        "nvidia_smi": base.command_output(["nvidia-smi", "-L"]),
        "rustc": base.command_output([str(Path(args.cargo).with_name("rustc")), "--version"]),
        "dataset_directory": str(args.dataset_dir),
        "msm_threads": args.msm_threads,
        "pinned_job_environment": JOB_ENVIRONMENT,
        "load_average": list(os.getloadavg()),
        "nproc": os.cpu_count(),
    }
    base.write_json(path, value)
    for name in ("training", "real", "bridge"):
        python = getattr(args, f"{name}_python")
        freeze = base.command_output([str(python), "-m", "pip", "freeze"])
        (args.output_root / f"pip-freeze-{name}.txt").write_text((freeze or "") + "\n", "utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--training-python", type=Path,
                        default=REPOSITORY.parent / ".venv-training" / "bin" / "python")
    parser.add_argument("--real-python", type=Path,
                        default=REPOSITORY.parent / ".venv-real" / "bin" / "python")
    parser.add_argument("--bridge-python", type=Path, default=None,
                        help="interpreter for the Sec. 6.4 BFV bridge: torch, tenseal, "
                        "openfhe, aiohttp and the samp_bfv_shamir extension "
                        "(default: --real-python)")
    parser.add_argument("--cargo", default="cargo")
    parser.add_argument("--stage", default="all",
                        help=f"'all' or a comma-separated subset of {', '.join(STAGES)}")
    parser.add_argument("--only", help="regex on 'stage/job' to run a subset")
    parser.add_argument("--g1-runs", type=int, default=5)
    parser.add_argument("--msm-threads", type=lambda s: [int(x) for x in s.split(",")],
                        default=[1, 8])
    parser.add_argument("--dry-run", action="store_true", help="print the plan and exit")
    parser.add_argument("--check-env", action="store_true",
                        help="check the interpreters and tools the plan needs, then exit")
    args = parser.parse_args()
    args.dataset_dir = args.dataset_dir.resolve()
    args.output_root = args.output_root.resolve()
    # abspath, not resolve: a venv's python is a symlink to the base interpreter.
    args.training_python = Path(os.path.abspath(args.training_python))
    args.real_python = Path(os.path.abspath(args.real_python))
    args.bridge_python = (
        args.real_python if args.bridge_python is None
        else Path(os.path.abspath(args.bridge_python))
    )
    if os.sep in args.cargo:
        args.cargo = os.path.abspath(os.path.expanduser(args.cargo))

    jobs = plan(args)
    if args.dry_run:
        for job in jobs:
            job_dir = args.output_root / job.stage / job.name
            prefix = " ".join(f"{k}={v}" for k, v in job.environment.items())
            redirect = f" > {job_dir / job.stdout_file}" if job.stdout_file else ""
            where = "" if job.cwd == REPOSITORY else f"(cd {job.cwd}) "
            print(f"{job.stage}/{job.name}: {where}{prefix + ' ' if prefix else ''}"
                  f"{shlex.join(command_for(job, job_dir, args))}{redirect}")
        print(f"{len(jobs)} jobs")
        return 0

    environment = check_environment(args, jobs)
    problems = [f"{name}: {item}" for name, entry in environment.items()
                for item in entry.get("missing", [])]
    if args.check_env:
        print(json.dumps(environment, indent=2))
        print("environment OK" if not problems else f"{len(problems)} problem(s)")
        return 0 if not problems else 1
    if problems:
        raise SystemExit("environment check failed:\n  " + "\n  ".join(problems))
    if base.git("status", "--porcelain", "--untracked-files=no"):
        raise SystemExit("refusing to run from a dirty work tree")
    args.output_root.mkdir(parents=True, exist_ok=True)
    record_environment(args, environment)
    base.write_json(args.output_root / "plan.json", {
        "generated_at_utc": base.utc_now(), "code_commit": base.git("rev-parse", "HEAD"),
        "stage": args.stage, "only": args.only,
        "jobs": [{"stage": job.stage, "name": job.name} for job in jobs],
    })
    for index, job in enumerate(jobs, 1):
        base.write_json(args.output_root / "progress.json", {
            "updated_at_utc": base.utc_now(), "current": index, "total": len(jobs),
            "stage": job.stage, "job": job.name,
        })
        run_job(job, args)
    base.write_json(args.output_root / "complete.json", {
        "completed_at_utc": base.utc_now(), "code_commit": base.git("rev-parse", "HEAD"),
        "jobs": len(jobs),
    })
    print(f"ALL DONE ({len(jobs)} jobs)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
