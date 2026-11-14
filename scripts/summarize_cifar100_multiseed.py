#!/usr/bin/env python3
"""Validate and summarize completed CIFAR-100 multi-seed follow-up runs."""

import argparse
import csv
import hashlib
import json
import statistics
from pathlib import Path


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


def read_run(root, scheme, seed, epochs):
    run_dir = root / f"{scheme}_seed{seed}"
    success_path = run_dir / "success.json"
    if not success_path.exists():
        raise FileNotFoundError(f"missing completed run: {success_path}")
    success = json.loads(success_path.read_text(encoding="utf-8"))
    csv_path = run_dir / "logs" / CSV_NAMES[scheme]
    with csv_path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != epochs:
        raise ValueError(f"{csv_path} has {len(rows)} rows, expected {epochs}")
    if [int(row["epoch"]) for row in rows] != list(range(epochs)):
        raise ValueError(f"{csv_path} has non-contiguous epochs")
    if {int(row["seed"]) for row in rows} != {seed}:
        raise ValueError(f"{csv_path} has an unexpected seed")
    return {
        "seed": seed,
        "final_accuracy_percent": float(rows[-1]["accuracy"]),
        "final_loss": float(rows[-1]["loss"]),
        "phase_csv": str(csv_path.resolve()),
        "phase_csv_sha256": sha256(csv_path),
        "code_commit": success["code_commit"],
        "device": rows[-1]["device"],
        "clipped_fraction_all_rounds": clipping_fraction(rows),
        "max_abs_over_alpha": max_float(rows, "quant_max_abs_over_alpha"),
        "max_round_quantization_rmse": max_float(rows, "quantization_rmse"),
    }


def clipping_fraction(rows):
    usable = [row for row in rows if row.get("quant_total_values")]
    if not usable:
        return None
    total = sum(int(row["quant_total_values"]) for row in usable)
    clipped = sum(int(row["quant_clipped_values"]) for row in usable)
    return clipped / total if total else 0.0


def max_float(rows, field):
    values = [float(row[field]) for row in rows if row.get(field)]
    return max(values) if values else None


def describe(values):
    return {
        "n": len(values),
        "mean": statistics.fmean(values),
        "sample_std": statistics.stdev(values) if len(values) > 1 else None,
        "min": min(values),
        "max": max(values),
        "values": values,
    }


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[7, 17, 42])
    parser.add_argument("--epochs", type=int, default=50)
    return parser.parse_args()


def main():
    args = parse_args()
    root = args.run_root.resolve()
    runs = {
        scheme: [read_run(root, scheme, seed, args.epochs) for seed in args.seeds]
        for scheme in CSV_NAMES
    }
    output = {
        "dataset": "CIFAR100",
        "epochs": args.epochs,
        "seeds": args.seeds,
        "unit_of_analysis": "independent training seed",
        "inference": (
            f"descriptive statistics across {len(args.seeds)} independent seeds"
        ),
        "methods": {},
        "paired_samp_bfv_minus_fedavg_accuracy_points": None,
        "runs": runs,
    }
    for scheme, scheme_runs in runs.items():
        output["methods"][scheme] = {
            "final_accuracy_percent": describe(
                [run["final_accuracy_percent"] for run in scheme_runs]
            ),
            "final_loss": describe([run["final_loss"] for run in scheme_runs]),
        }
    differences = [
        bfv["final_accuracy_percent"] - fedavg["final_accuracy_percent"]
        for fedavg, bfv in zip(runs["fedavg"], runs["samp_bfv"])
    ]
    output["paired_samp_bfv_minus_fedavg_accuracy_points"] = describe(differences)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(output, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(args.output.resolve())


if __name__ == "__main__":
    main()
