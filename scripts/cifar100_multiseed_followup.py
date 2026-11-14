#!/usr/bin/env python3
"""Run the matched CIFAR-100 FedAvg/SAMP-BFV multi-seed follow-up matrix."""

import argparse
import csv
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path


SCHEMES = {
    "fedavg": ("False", "ckks", "False"),
    "samp_bfv": ("True", "bfv", "True"),
}
CSV_NAMES = {
    "fedavg": "FedAvg_phase_timing.csv",
    "samp_bfv": "T_BFV_phase_timing.csv",
}


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git_commit(repo):
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=repo,
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


def git_is_clean(repo):
    result = subprocess.run(
        ["git", "status", "--porcelain"],
        cwd=repo,
        check=True,
        capture_output=True,
        text=True,
    )
    return not result.stdout.strip()


def build_command(python, repo, run_dir, dataset_dir, scheme, seed, epochs, cuda):
    encrypted, algorithm, threshold = SCHEMES[scheme]
    command = [
        str(python),
        str(repo / "main.py"),
        "--dataset", "CIFAR100",
        "--n_clients", "8",
        "--epochs", str(epochs),
        "--batch-size", "64",
        "--lr", "0.001",
        "--weighted", "False",
        "--split", "iid",
        "--seed", str(seed),
        "--isBatch", "True",
        "--cipher_count", "True",
        "--enc_batch_size", "4096",
        "--quan_bits", "16",
        "--quan_alpha", "20",
        "--quant_diagnostics", "True",
        "--cuda", "True" if cuda else "False",
        "--sequential_clients", "True",
        "--sequential_client_threads", "4",
        "--dataset_dir", str(dataset_dir),
        "--log_dir", str(run_dir / "logs"),
        "--data_dir", str(run_dir / "runtime"),
        "--checkpoint_dir", str(run_dir / "checkpoints"),
        "--resume", "auto",
        "--enc", encrypted,
        "--algorithm", algorithm,
        "--use_threshold", threshold,
    ]
    if threshold == "True":
        command.extend(["--threshold", "3"])
    return command


def validate(run_dir, scheme, seed, epochs):
    csv_path = run_dir / "logs" / CSV_NAMES[scheme]
    with csv_path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != epochs:
        raise ValueError(f"{csv_path} has {len(rows)} rows, expected {epochs}")
    if [int(row["epoch"]) for row in rows] != list(range(epochs)):
        raise ValueError(f"{csv_path} does not contain contiguous epochs 0..{epochs - 1}")
    if {int(row["seed"]) for row in rows} != {seed}:
        raise ValueError(f"{csv_path} contains an unexpected seed")
    if {row["dataset"] for row in rows} != {"CIFAR100"}:
        raise ValueError(f"{csv_path} contains an unexpected dataset")
    return {
        "phase_csv": str(csv_path.resolve()),
        "phase_csv_sha256": sha256(csv_path),
        "rows": len(rows),
        "final_accuracy_percent": float(rows[-1]["accuracy"]),
        "final_loss": float(rows[-1]["loss"]),
    }


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def run_one(args, repo, scheme, seed):
    run_dir = args.output_root / f"{scheme}_seed{seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "logs").mkdir(exist_ok=True)
    (run_dir / "runtime").mkdir(exist_ok=True)
    command = build_command(
        args.python, repo, run_dir, args.dataset_dir, scheme, seed, args.epochs, args.cuda
    )
    if args.dry_run:
        print(json.dumps({"run_dir": str(run_dir), "command": command}, indent=2))
        return

    started = datetime.now(timezone.utc).isoformat()
    begin = time.perf_counter()
    console_path = run_dir / "console.log"
    with console_path.open("a", encoding="utf-8", buffering=1) as console:
        process = subprocess.Popen(
            command,
            cwd=repo,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            env=os.environ.copy(),
        )
        for line in process.stdout:
            print(line, end="", flush=True)
            console.write(line)
        return_code = process.wait()
    metadata = {
        "dataset": "CIFAR100",
        "scheme": scheme,
        "seed": seed,
        "epochs": args.epochs,
        "command": command,
        "code_commit": git_commit(repo),
        "python": sys.version,
        "platform": platform.platform(),
        "cuda_requested": args.cuda,
        "started_at_utc": started,
        "ended_at_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": time.perf_counter() - begin,
        "return_code": return_code,
    }
    write_json(run_dir / "attempt.json", metadata)
    if return_code != 0:
        raise RuntimeError(f"{scheme}/seed{seed} failed; see {console_path}")
    metadata["validation"] = validate(run_dir, scheme, seed, args.epochs)
    write_json(run_dir / "success.json", metadata)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--python", type=Path, default=Path(sys.executable))
    parser.add_argument("--seeds", type=int, nargs="+", default=[7, 17, 42])
    parser.add_argument(
        "--schemes", nargs="+", choices=tuple(SCHEMES), default=list(SCHEMES)
    )
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--cuda", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    repo = Path(__file__).resolve().parents[1]
    args.output_root = args.output_root.resolve()
    args.dataset_dir = args.dataset_dir.resolve()
    args.output_root.mkdir(parents=True, exist_ok=True)
    args.dataset_dir.mkdir(parents=True, exist_ok=True)
    if args.epochs < 1:
        raise ValueError("epochs must be positive")
    if len(set(args.seeds)) != len(args.seeds):
        raise ValueError("seeds must be distinct")
    if not args.dry_run and not git_is_clean(repo):
        raise RuntimeError("refusing to run from a dirty code repository")
    for seed in args.seeds:
        for scheme in args.schemes:
            run_one(args, repo, scheme, seed)


if __name__ == "__main__":
    main()
