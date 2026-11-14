"""Reproduce every empirical result used by the SAMP manuscript.

The runner is resumable, executes one job at a time to avoid timing
contention, records the exact command and environment, and keeps smoke-test
outputs separate from paper measurements.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
from typing import Callable


REPOSITORY = Path(__file__).resolve().parents[1]
EXPECTED_BASE_COMMIT = "607511cfaca9ca288b592fa0b046924dfd3afbce"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def git(*args: str) -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPOSITORY), *args], text=True
    ).strip()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def output_hashes(directory: Path) -> dict[str, str]:
    ignored = {"checkpoints", "crypto", "runtime", "state", "__pycache__"}
    result: dict[str, str] = {}
    for path in sorted(directory.rglob("*")):
        if not path.is_file() or ignored.intersection(path.relative_to(directory).parts):
            continue
        if path.name in {"success.json", "failure.json"}:
            continue
        result[str(path.relative_to(directory))] = sha256(path)
    return result


def package_versions() -> dict[str, str | None]:
    names = (
        "torch", "torchvision", "tenseal", "gmpy2", "numpy", "pandas",
        "scikit-learn", "cryptography", "openfhe", "aiohttp",
        "tno.mpc.protocols.distributed_keygen",
    )
    values: dict[str, str | None] = {}
    for name in names:
        try:
            values[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            values[name] = None
    return values


def command_output(command: list[str]) -> str | None:
    try:
        return subprocess.check_output(command, text=True, stderr=subprocess.STDOUT).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def record_environment(root: Path, dataset_dir: Path, real_deps: Path) -> None:
    path = root / "environment.json"
    if path.exists():
        return
    archive = dataset_dir / "cifar-100-python.tar.gz"
    value = {
        "recorded_at_utc": utc_now(),
        "repository": str(REPOSITORY),
        "code_commit": git("rev-parse", "HEAD"),
        "base_commit": EXPECTED_BASE_COMMIT,
        "git_status": git("status", "--porcelain"),
        "python": sys.version,
        "platform": platform.platform(),
        "packages": package_versions(),
        "lscpu": command_output(["lscpu"]),
        "nvidia_smi": command_output(["nvidia-smi", "-q"]),
        "dataset_directory": str(dataset_dir.resolve()),
        "cifar100_archive_sha256": sha256(archive) if archive.exists() else None,
        "real_dependency_directory": str(real_deps.resolve()),
        "measurement_note": (
            "Single-host jobs run sequentially on CPU. The host is shared, so OS-level "
            "background load is not controlled. Local training and cryptographic-path "
            "timers are recorded separately."
        ),
    }
    write_json(path, value)
    freeze = command_output([sys.executable, "-m", "pip", "freeze"])
    (root / "pip-freeze.txt").write_text((freeze or "") + "\n", encoding="utf-8")


Validator = Callable[[Path], dict[str, object]]


@dataclass(frozen=True)
class Job:
    stage: str
    name: str
    command: Callable[[Path], list[str]]
    validate: Validator
    real_dependencies: bool = False


def validate_exit_only(_: Path) -> dict[str, object]:
    return {"process_exit": "zero"}


def validate_json(relative: str, required_key: str | None = None) -> Validator:
    def check(job_dir: Path) -> dict[str, object]:
        path = job_dir / relative
        value = json.loads(path.read_text(encoding="utf-8"))
        if required_key is not None and required_key not in value:
            raise AssertionError(f"{path} lacks {required_key}")
        return {"json": relative, "top_level_type": type(value).__name__}

    return check


def validate_main(expected_epochs: int) -> Validator:
    def check(job_dir: Path) -> dict[str, object]:
        paths = list((job_dir / "logs").glob("*_phase_timing.csv"))
        if len(paths) != 1:
            raise AssertionError(f"expected one phase CSV, found {paths}")
        with paths[0].open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        epochs = [int(row["epoch"]) for row in rows]
        if epochs != list(range(expected_epochs)):
            raise AssertionError(f"incomplete epoch sequence: {epochs[:3]} ... {epochs[-3:]}")
        for field in ("seed", "split", "batch_size", "learning_rate", "device"):
            if not all(row.get(field, "") for row in rows):
                raise AssertionError(f"missing recorded field {field}")
        return {
            "phase_csv": str(paths[0].relative_to(job_dir)),
            "rows": len(rows),
            "final_accuracy_percent": float(rows[-1]["accuracy"]),
            "final_loss": float(rows[-1]["loss"]),
            "run_id": rows[-1]["run_id"],
        }

    return check


def run_job(job: Job, output_root: Path, real_deps: Path) -> None:
    job_dir = output_root / job.stage / job.name
    job_dir.mkdir(parents=True, exist_ok=True)
    if (job_dir / "success.json").exists():
        print(f"SKIP {job.stage}/{job.name}", flush=True)
        return

    command = job.command(job_dir)
    environment = os.environ.copy()
    environment["PYTHONHASHSEED"] = "42"
    environment["OMP_NUM_THREADS"] = "4"
    environment["MKL_NUM_THREADS"] = "4"
    environment["TORCH_DISABLE_TELEMETRY"] = "1"
    if job.real_dependencies:
        prior = environment.get("PYTHONPATH", "")
        environment["PYTHONPATH"] = str(real_deps) + (os.pathsep + prior if prior else "")

    attempt = 1
    while (job_dir / f"attempt-{attempt}.json").exists():
        attempt += 1
    started = utc_now()
    metadata = {
        "stage": job.stage,
        "job": job.name,
        "attempt": attempt,
        "started_at_utc": started,
        "code_commit": git("rev-parse", "HEAD"),
        "command": command,
        "cwd": str(REPOSITORY),
        "real_dependencies": job.real_dependencies,
    }
    write_json(job_dir / f"attempt-{attempt}.json", metadata)
    print(f"START {job.stage}/{job.name}", flush=True)
    before = time.perf_counter()
    with (job_dir / "console.log").open("a", encoding="utf-8") as log:
        log.write(f"\n===== attempt {attempt} started {started} =====\n")
        log.write(json.dumps(command) + "\n")
        log.flush()
        completed = subprocess.run(
            command,
            cwd=REPOSITORY,
            env=environment,
            stdout=log,
            stderr=subprocess.STDOUT,
            check=False,
        )
    elapsed = time.perf_counter() - before
    metadata.update(
        {
            "finished_at_utc": utc_now(),
            "elapsed_seconds": elapsed,
            "return_code": completed.returncode,
        }
    )
    write_json(job_dir / f"attempt-{attempt}.json", metadata)
    if completed.returncode != 0:
        write_json(job_dir / "failure.json", metadata)
        raise RuntimeError(f"job failed: {job.stage}/{job.name}")
    validation = job.validate(job_dir)
    success = dict(metadata)
    success["validation"] = validation
    success["output_sha256"] = output_hashes(job_dir)
    write_json(job_dir / "success.json", success)
    (job_dir / "failure.json").unlink(missing_ok=True)
    print(f"DONE {job.stage}/{job.name} {elapsed:.1f}s", flush=True)


def main_command(
    job_dir: Path,
    dataset_dir: Path,
    dataset: str,
    scheme: str,
    epochs: int,
    alpha: float,
    checkpoints: bool,
) -> list[str]:
    command = [
        sys.executable,
        "main.py",
        "--dataset", dataset,
        "--n_clients", "8",
        "--epochs", str(epochs),
        "--batch-size", "64",
        "--lr", "0.001",
        "--weighted", "False",
        "--split", "iid",
        "--seed", "42",
        "--isBatch", "True",
        "--cipher_count", "True",
        "--enc_batch_size", "4096",
        "--quan_bits", "16",
        "--quan_alpha", str(alpha),
        "--cuda", "False",
        "--sequential_clients", "True",
        "--sequential_client_threads", "4",
        "--dataset_dir", str(dataset_dir),
        "--log_dir", str(job_dir / "logs"),
        "--data_dir", str(job_dir / "crypto"),
    ]
    settings = {
        "fedavg": ("False", "ckks", "False"),
        "batchcrypt": ("True", "paillier", "False"),
        "pefedavg": ("True", "ckks", "False"),
        "samp_paillier": ("True", "paillier", "True"),
        "samp_bfv": ("True", "bfv", "True"),
    }
    encrypted, algorithm, threshold = settings[scheme]
    command += ["--enc", encrypted, "--algorithm", algorithm, "--use_threshold", threshold]
    if threshold == "True":
        command += ["--threshold", "3"]
    if checkpoints:
        checkpoint_dir = job_dir / "checkpoints"
        command += ["--checkpoint_dir", str(checkpoint_dir)]
        if (checkpoint_dir / "server.pt").exists():
            command += ["--resume", "auto"]
    return command


def training_jobs(dataset_dir: Path, smoke: bool = False) -> list[Job]:
    schemes = ("fedavg", "batchcrypt", "pefedavg", "samp_paillier", "samp_bfv")
    datasets = (("MNIST", 5.0),) if smoke else (
        ("MNIST", 5.0), ("CIFAR10", 20.0), ("CIFAR100", 20.0)
    )
    epochs = 1 if smoke else 50
    stage = "smoke" if smoke else "main_training"
    result: list[Job] = []
    for dataset, alpha in datasets:
        for scheme in schemes:
            name = f"{dataset.lower()}_{scheme}_seed42"
            result.append(
                Job(
                    stage,
                    name,
                    lambda job_dir, d=dataset, s=scheme, a=alpha: main_command(
                        job_dir, dataset_dir, d, s, epochs, a, not smoke
                    ),
                    validate_main(epochs),
                )
            )
    return result


def sensitivity_jobs(dataset_dir: Path) -> list[Job]:
    jobs = []
    for alpha in (1.0, 2.5, 5.0, 20.0):
        jobs.append(
            Job(
                "cifar100_alpha",
                f"alpha_{str(alpha).replace('.', '_')}_seed42",
                lambda job_dir, a=alpha: main_command(
                    job_dir, dataset_dir, "CIFAR100", "samp_bfv", 25, a, True
                ),
                validate_main(25),
            )
        )
    return jobs


def scalability_jobs() -> list[Job]:
    jobs = []
    for model, alpha in (("mnist", 5.0), ("cifar10", 20.0)):
        for clients in (4, 8, 16, 32, 64, 128, 256):
            workers = 1 if clients <= 64 else 30
            name = f"{model}_n{clients}"
            jobs.append(
                Job(
                    "scalability",
                    name,
                    lambda job_dir, m=model, a=alpha, n=clients, w=workers: [
                        sys.executable, "paper_scalability.py",
                        "--n", str(n), "--runs", "6", "--quan-bits", "16",
                        "--quan-alpha", str(a), "--seed", "42", "--model", m,
                        "--workers", str(w), "--output", str(job_dir / "result.json"),
                    ],
                    validate_json("result.json"),
                )
            )
    jobs.append(
        Job(
            "scalability",
            "cifar100_n8_direct_verification",
            lambda job_dir: [
                sys.executable, "paper_scalability.py", "--n", "8", "--runs", "6",
                "--quan-bits", "16", "--quan-alpha", "20", "--seed", "42",
                "--model", "cifar100", "--workers", "1",
                "--output", str(job_dir / "result.json"),
            ],
            validate_json("result.json"),
        )
    )
    return jobs


def attack_jobs() -> list[Job]:
    configurations = (
        ("mnist_n8", "mnist", 8, 5, 5.0),
        ("cifar10_n8", "cifar10", 8, 5, 20.0),
        ("mnist_n64", "mnist", 64, 2, 5.0),
    )
    jobs = []
    for name, model, clients, trials, alpha in configurations:
        jobs.append(
            Job(
                "attacks",
                name,
                lambda job_dir, m=model, n=clients, t=trials, a=alpha: [
                    sys.executable, "attack_experiments.py", "--n", str(n),
                    "--trials", str(t), "--quan-bits", "16", "--quan-alpha", str(a),
                    "--model", m, "--seed", "42", "--output", str(job_dir / "result.json"),
                ],
                validate_json("result.json", "summary"),
            )
        )
    jobs.append(
        Job(
            "attacks",
            "protocol_regression_12seeds",
            lambda job_dir: [
                sys.executable, "-m", "real_threshold.run_protocol_regression",
                "--output", str(job_dir / "result.json"),
            ],
            validate_json("result.json", "all_trials_passed"),
        )
    )
    return jobs


def real_threshold_jobs(dataset_dir: Path) -> list[Job]:
    jobs = [
        Job(
            "real_threshold",
            "fast_tests",
            lambda job_dir: [
                sys.executable, "-m", "pytest", "-q",
                "real_threshold/test_bfv_service_support.py",
                "real_threshold/test_protocol.py",
                "real_threshold/test_tno_paillier_threshold.py",
                "real_threshold/test_verification.py",
            ],
            validate_exit_only,
            True,
        ),
        Job(
            "real_threshold",
            "paillier_3072_n4_drop1",
            lambda job_dir: [
                sys.executable, "real_threshold/run_paillier_multiprocess.py",
                "--parties", "4", "--corruption-threshold", "1", "--key-length", "3072",
                "--base-port", "43200", "--drop-player-id", "1",
                "--output-dir", str(job_dir / "run-output"),
            ],
            validate_json("run-output/summary.json"),
            True,
        ),
    ]
    for index in range(5):
        jobs.append(
            Job(
                "real_threshold",
                f"bfv_integrated_smoke_{index + 1}",
                lambda job_dir, i=index: [
                    sys.executable, "-m", "real_threshold.bfv_service_smoke",
                    "--base-port", str(43300 + 10 * i),
                    "--output-dir", str(job_dir / "run-output"),
                ],
                validate_json("run-output/summary.json"),
                True,
            )
        )
    smoke_paths = [
        str(Path("real_threshold") / f"bfv_integrated_smoke_{index + 1}" / "run-output")
        for index in range(5)
    ]
    jobs.append(
        Job(
            "real_threshold",
            "bfv_integrated_summary",
            lambda job_dir: [
                sys.executable, "-m", "real_threshold.summarize_hardened_bfv_runs",
                *(str(job_dir.parent / path.split("/", 1)[1]) for path in smoke_paths),
                "--repository", str(REPOSITORY),
                "--output", str(job_dir / "result.json"),
            ],
            validate_json("result.json"),
            True,
        )
    )
    jobs.append(
        Job(
            "real_threshold",
            "legacy_bfv_bridge_mnist_one_round",
            lambda job_dir: [
                sys.executable, "main.py", "--dataset", "MNIST", "--n_clients", "4",
                "--epochs", "1", "--batch-size", "64", "--enc", "True",
                "--algorithm", "bfv", "--use_threshold", "True", "--threshold", "3",
                "--real_threshold_services", "True", "--quan_bits", "16",
                "--quan_alpha", "5", "--isBatch", "True", "--cipher_count", "True",
                "--cuda", "False", "--seed", "42", "--dataset_dir", str(dataset_dir),
                "--data_dir", str(job_dir / "crypto"), "--log_dir", str(job_dir / "logs"),
                "--real_threshold_run_dir", str(job_dir / "runtime"),
                "--real_threshold_base_port", "43400",
            ],
            validate_exit_only,
            True,
        )
    )
    return jobs


def jobs_for_stage(stage: str, dataset_dir: Path) -> list[Job]:
    groups = {
        "smoke": training_jobs(dataset_dir, smoke=True),
        "main": training_jobs(dataset_dir),
        "sensitivity": sensitivity_jobs(dataset_dir),
        "scalability": scalability_jobs(),
        "attacks": attack_jobs(),
        "real": real_threshold_jobs(dataset_dir),
    }
    if stage == "all":
        return sum((groups[name] for name in ("smoke", "main", "sensitivity", "scalability", "attacks", "real")), [])
    return groups[stage]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=("smoke", "main", "sensitivity", "scalability", "attacks", "real", "all"), default="all")
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--real-deps", type=Path, required=True)
    args = parser.parse_args()

    if git("merge-base", "--is-ancestor", EXPECTED_BASE_COMMIT, "HEAD") != "":
        raise AssertionError("base commit check returned unexpected output")
    if git("status", "--porcelain"):
        raise RuntimeError("refusing to run from a dirty repository")
    args.output_root.mkdir(parents=True, exist_ok=True)
    record_environment(args.output_root, args.dataset_dir, args.real_deps)
    jobs = jobs_for_stage(args.stage, args.dataset_dir)
    write_json(
        args.output_root / "plan.json",
        {
            "generated_at_utc": utc_now(),
            "code_commit": git("rev-parse", "HEAD"),
            "stage": args.stage,
            "jobs": [{"stage": job.stage, "name": job.name} for job in jobs],
        },
    )
    for index, job in enumerate(jobs, 1):
        write_json(
            args.output_root / "progress.json",
            {"updated_at_utc": utc_now(), "current": index, "total": len(jobs), "stage": job.stage, "job": job.name},
        )
        run_job(job, args.output_root, args.real_deps)
    write_json(
        args.output_root / "complete.json",
        {"completed_at_utc": utc_now(), "code_commit": git("rev-parse", "HEAD"), "jobs": len(jobs)},
    )
    print(f"ALL DONE ({len(jobs)} jobs)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
