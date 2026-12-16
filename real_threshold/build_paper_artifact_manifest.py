"""Build a machine-readable provenance manifest for every reported experiment."""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import json
import platform
import statistics
import subprocess
from datetime import datetime, timezone
from pathlib import Path


RUNS = (
    ("FedAvg", "FedAvg", "MNIST", "MNIST_FedAvg_20260818_230552", 0, 49),
    ("FedAvg", "FedAvg", "CIFAR-10", "CIFAR10_FedAvg_20260818_231628", 0, 49),
    ("FedAvg", "FedAvg", "CIFAR-100", "CIFAR100_FedAvg_20260821_015929", 0, 49),
    ("BatchCrypt", "BatchCrypt", "MNIST", "MNIST_BatchCrypt_20260818_082143", 0, 49),
    ("BatchCrypt", "BatchCrypt", "CIFAR-10", "CIFAR10_BatchCrypt_20260818_095410", 0, 49),
    ("BatchCrypt", "BatchCrypt", "CIFAR-100", "CIFAR100_BatchCrypt_20260821_063032", 0, 49),
    ("CKKS", "PE-FedAvg", "MNIST", "MNIST_CKKS_20260819_001012", 0, 49),
    ("CKKS", "PE-FedAvg", "CIFAR-10", "CIFAR10_CKKS_20260819_002219", 0, 49),
    ("CKKS", "PE-FedAvg", "CIFAR-100", "CIFAR100_CKKS_20260821_032048", 0, 49),
    ("SAMP", "SAMP sim. (Paillier)", "MNIST", "MNIST_SAMP_20260818_091028", 0, 49),
    ("SAMP", "SAMP sim. (Paillier)", "CIFAR-10", "CIFAR10_SAMP_20260818_131325", 0, 49),
    ("SAMP", "SAMP sim. (Paillier)", "CIFAR-100", "CIFAR100_SAMP_20260821_095448", 0, 49),
    ("T_BFV", "SAMP sim. (BFV)", "MNIST", "MNIST_T-BFV_20260818_081006", 1, 49),
    ("T_BFV", "SAMP sim. (BFV)", "CIFAR-10", "CIFAR10_T-BFV_20260818_190728", 0, 49),
    ("T_BFV", "SAMP sim. (BFV)", "CIFAR-100", "CIFAR100_T-BFV_20260821_045410", 0, 49),
)

SENSITIVITY_RUNS = (
    (1.0, "CIFAR100_T-BFV_20260823_135738"),
    (2.5, "CIFAR100_T-BFV_20260823_144722"),
    (5.0, "CIFAR100_T-BFV_20260823_153406"),
)

LEGACY_ATTACK_FILES = (
    "results/attack_detection_mnist_n8.json",
    "results/attack_detection_cifar10_n8.json",
    "results/attack_detection_mnist_n64.json",
)

SCALABILITY_FILES = (
    "results/paper_scalability.json",
    "results/paper_scalability_cifar10.json",
    "results/paper_scalability_cifar10_n8fix.json",
)

FIGURE_FILES = (
    "fig/cifar100_quantization.pdf",
    "fig/complete_cost.pdf",
    "fig/scalability_lines.pdf",
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def git_commit(path: Path) -> str:
    return subprocess.check_output(
        ["git", "-C", str(path), "rev-parse", "HEAD"], text=True
    ).strip()


def package_version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "not installed in manifest-generation environment"


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def distinct(rows: list[dict[str, str]], field: str) -> list[str]:
    return sorted({row[field] for row in rows})


def numeric_mean(rows: list[dict[str, str]], field: str) -> float | None:
    """Return the arithmetic mean of a populated numeric CSV column."""
    values = [float(row[field]) for row in rows if row.get(field, "") != ""]
    return statistics.fmean(values) if values else None


def run_record(
    root: Path,
    file_stem: str,
    paper_label: str,
    dataset: str,
    run_id: str,
    first_epoch: int,
    last_epoch: int,
) -> dict[str, object]:
    source = Path("log") / f"{file_stem}_phase_timing.csv"
    path = root / source
    execution_log = Path("log") / f"{run_id}.log"
    execution_log_path = root / execution_log
    log_header = execution_log_path.read_text(encoding="utf-8", errors="replace")[:4096]
    if "device cpu" not in log_header:
        raise RuntimeError(f"{run_id}: execution log does not record device cpu")
    rows = [row for row in read_csv(path) if row["run_id"] == run_id]
    expected_epochs = list(range(first_epoch, last_epoch + 1))
    epochs = sorted(int(row["epoch"]) for row in rows)
    if epochs != expected_epochs:
        raise RuntimeError(
            f"{run_id}: expected epochs {first_epoch}--{last_epoch}, got {epochs}"
        )
    final = max(rows, key=lambda row: int(row["epoch"]))
    logged_dataset = distinct(rows, "dataset")
    expected_dataset = dataset.replace("-", "")
    if logged_dataset != [expected_dataset]:
        raise RuntimeError(f"{run_id}: unexpected dataset {logged_dataset}")
    client_encryption = numeric_mean(rows, "client_encrypt_max_seconds") or 0.0
    homomorphic_aggregation = (
        numeric_mean(rows, "server_homomorphic_aggregate_seconds") or 0.0
    )
    decrypt_combine = numeric_mean(rows, "server_decrypt_or_combine_seconds")
    verification = numeric_mean(rows, "verification_seconds")
    return {
        "paper_label": paper_label,
        "dataset": dataset,
        "run_id": run_id,
        "source": str(source),
        "source_sha256": sha256(path),
        "execution_log": str(execution_log),
        "execution_log_sha256": sha256(execution_log_path),
        "rows": len(rows),
        "epochs": [first_epoch, last_epoch],
        "final_accuracy_percent": float(final["accuracy"]),
        "final_loss": float(final["loss"]),
        "derived_paper_metrics": {
            "communication_mb_mean": (
                numeric_mean(rows, "uplink_bytes") or 0.0
            )
            / 1e6,
            "client_encryption_max_seconds_mean": client_encryption,
            "homomorphic_aggregation_seconds_mean": homomorphic_aggregation,
            "aggregation_seconds": client_encryption + homomorphic_aggregation,
            "centralized_decrypt_or_combine_seconds_mean": decrypt_combine,
            "logged_verification_milliseconds_mean": (
                verification * 1000 if verification is not None else None
            ),
            "logged_paper_agg_time_seconds_mean": numeric_mean(
                rows, "paper_agg_time_seconds"
            ),
        },
        "logged_configuration": {
            "n_clients": distinct(rows, "n_clients"),
            "execution_mode": distinct(rows, "execution_mode"),
            "client_threads": distinct(rows, "client_threads"),
            "quantization_bits": distinct(rows, "quan_bits"),
            "quantization_alpha": distinct(rows, "quan_alpha"),
            "logged_device": "cpu",
        },
    }


def json_record(root: Path, relative: str) -> dict[str, object]:
    path = root / relative
    with path.open(encoding="utf-8") as handle:
        parsed = json.load(handle)
    return {
        "source": relative,
        "source_sha256": sha256(path),
        "top_level_type": type(parsed).__name__,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("real_threshold/evidence/paper_artifact_manifest.json"),
    )
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    paper_root = root.parent / "paper-source-tmc" / "IEEE-template"

    adopted = [run_record(root, *record) for record in RUNS]
    sensitivity = [
        run_record(
            root,
            "T_BFV",
            f"SAMP sim. (BFV), alpha={alpha:g}",
            "CIFAR-100",
            run_id,
            0,
            24,
        )
        for alpha, run_id in SENSITIVITY_RUNS
    ]
    alpha20 = next(
        item
        for item in adopted
        if item["run_id"] == "CIFAR100_T-BFV_20260821_045410"
    )
    regression_path = root / "real_threshold/evidence/protocol_regression_12seeds.json"
    regression = json.loads(regression_path.read_text(encoding="utf-8"))
    if not regression.get("all_trials_passed"):
        raise RuntimeError("protocol regression evidence is not all-pass")
    bfv_smoke_path = root / "real_threshold/evidence/bfv_integrated_smoke_v2_12runs.json"
    bfv_smoke = json.loads(bfv_smoke_path.read_text(encoding="utf-8"))
    if not bfv_smoke.get("all_runs_passed_release_attacks") or not bfv_smoke.get(
        "all_runs_passed_postcommit_verification"
    ):
        raise RuntimeError("integrated BFV smoke evidence is not all-pass")

    figures = []
    for relative in FIGURE_FILES:
        path = paper_root / relative
        figures.append(
            {
                "source": str(path.relative_to(root.parent)),
                "source_sha256": sha256(path),
            }
        )

    document = {
        "schema_version": 1,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "code_commit_used_to_generate_manifest": git_commit(root),
        "paper_commit_at_manifest_generation": git_commit(paper_root),
        "scope": (
            "Provenance for reported legacy functional-simulation results and "
            "the seed-controlled protocol regression, and the separately scoped "
            "five-run BFV integration smoke. Raw legacy logs are retained outside "
            "Git and must accompany any artifact release."
        ),
        "selection_rule": (
            "Use the exact run IDs listed below. Incomplete and alternate runs are "
            "excluded; the adopted CIFAR-100 group is the later matched-recipe group "
            "whose quantized paths share the recorded trajectory."
        ),
        "legacy_training_environment": {
            "operating_system": "Ubuntu 24.04 LTS",
            "cpu": "Intel Xeon Gold 6538Y+, 32 cores",
            "gpu_installed": "NVIDIA GeForce RTX 5090",
            "execution_device": "CPU, as emitted by every adopted run log",
            "ram": "62 GB",
            "python_version_at_run_time": "not recorded",
            "pytorch_version_at_run_time": "not recorded",
            "tenseal_version_at_run_time": "not recorded",
            "gmpy2_version_at_run_time": "not recorded",
            "partition": (
                "main.py default --split iid; the legacy logger did not echo the "
                "split flag or persist per-client index hashes"
            ),
            "seed": "main.py default 42; not echoed in legacy phase CSV",
            "network": "not measured; one physical host",
        },
        "current_regression_environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "cryptography": package_version("cryptography"),
            "openfhe": package_version("openfhe"),
            "tno_distributed_keygen": package_version(
                "tno.mpc.protocols.distributed_keygen"
            ),
            "topology": "single-process protocol regression; no network timing",
        },
        "paper_items": {
            "table_functional_simulation_and_cifar100_figure": {
                "runs": adopted,
                "derivations": {
                    "communication_mb": "mean(uplink_bytes) / 1e6",
                    "aggregation_seconds": (
                        "mean(client_encrypt_max_seconds + "
                        "server_homomorphic_aggregate_seconds); this is the "
                        "scope printed in the paper and intentionally excludes "
                        "encoding/proof/serialization columns included by some "
                        "legacy paper_agg_time_seconds rows"
                    ),
                    "accuracy_percent": "accuracy at the final logged epoch",
                    "trajectory": "accuracy and loss in epoch order",
                },
            },
            "cifar100_alpha_sensitivity": {
                "runs": sensitivity,
                "alpha_20_source": {
                    "run_id": alpha20["run_id"],
                    "source": alpha20["source"],
                    "reported_epoch": 24,
                },
            },
            "full_cost_figure_and_supplemental_table": {
                "runs": adopted,
                "boundary": (
                    "client encryption maximum + homomorphic aggregation + recorded "
                    "centralized decrypt/combine + legacy verification microbenchmark"
                ),
                "exceptions": {
                    "PE-FedAvg": "decryption not separately measured; total is a lower bound",
                    "CIFAR-100 T-BFV verification": (
                        "uses the CIFAR-10 n=8 post-warm-up verification mean of 1.10 ms; "
                        "the resulting 2.62 s total is an estimate"
                    ),
                    "MNIST T-BFV": "49 timing rows, epochs 1--49",
                },
            },
            "scalability_figure_and_supplemental_table": {
                "sources": [json_record(root, item) for item in SCALABILITY_FILES],
                "derivation": (
                    "discard run 1 as warm-up; arithmetic mean and sample standard "
                    "deviation over remaining runs; CIFAR-10 n=8 uses n8fix and n=256 "
                    "uses the six-run source"
                ),
                "execution_change": "measured runs with 30 local workers for n >= 128",
            },
            "scripted_attack_table": {
                "legacy_sources": [
                    json_record(root, item) for item in LEGACY_ATTACK_FILES
                ],
                "hardened_source": {
                    "source": str(regression_path.relative_to(root)),
                    "source_sha256": sha256(regression_path),
                    "source_commit": regression["source_commit"],
                    "counts": regression["counts"],
                },
                "boundary": (
                    "observed outcomes of scripted protocol-invariant tests"
                ),
            },
            "single_host_bfv_integrated_smoke": {
                "source": str(bfv_smoke_path.relative_to(root)),
                "source_sha256": sha256(bfv_smoke_path),
                "source_commit": bfv_smoke["code_commit"],
                "independent_process_launches": bfv_smoke[
                    "independent_process_launches"
                ],
                "configuration": {
                    "clients": bfv_smoke["client_count"],
                    "vector_dimension": bfv_smoke["vector_dimension"],
                    "key_holder_processes": bfv_smoke[
                        "key_holder_processes_per_run"
                    ],
                    "projections": bfv_smoke["postcommit_projections"],
                    "verification_modulus": bfv_smoke["postcommit_modulus"],
                },
                "timing": bfv_smoke["aggregates"][
                    "integrated_smoke_path_seconds"
                ],
                "boundary": {
                    "client_execution": bfv_smoke["client_execution_boundary"],
                    "postcommit_masking": bfv_smoke["postcommit_masking"],
                    "network": bfv_smoke["network_boundary"],
                    "included": bfv_smoke["included"],
                    "excluded": bfv_smoke["excluded"],
                },
            },
        },
        "rendered_figures": figures,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")
    print(args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
