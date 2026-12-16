"""Cross-check the arkworks client commitment against the Python prototype.

Runs ``client_commit --vector --d D`` for small D and recomputes, with
``real_threshold.bls12_381``, the same generators (SHA-256 over their
compressed encodings) and the same commitment D^x_i = g_0^omega prod g_l^{x_l}.
Writes a JSON report; exits nonzero on any mismatch.

Usage (from the repository root):
    python benchmarks/msm_bls12_381/check_client_commit.py \
        --binary benchmarks/msm_bls12_381/target/release/client_commit --output OUT.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from real_threshold.bls12_381 import input_pedersen  # noqa: E402

DIMENSIONS = (1, 2, 17, 300)


def check(binary: Path, dimension: int, seed: int) -> dict:
    output = subprocess.run(
        [str(binary), "--vector", "--d", str(dimension), "--seed", str(seed)],
        check=True, capture_output=True, text=True,
        env={"RAYON_NUM_THREADS": "2", "PATH": "/usr/bin:/bin"},
    ).stdout
    vector = json.loads(output)
    parameters = input_pedersen(dimension)
    points = (parameters.blinding_generator, *parameters.generators)
    digest = hashlib.sha256(b"".join(point.encode() for point in points)).hexdigest()
    commitment = parameters.commit(vector["x"], int(vector["omega"])).encode().hex()
    delta = (1 << (vector["bits"] - 1)) - 1
    return {
        "d": dimension,
        "seed": seed,
        "x_in_input_range": all(-delta <= value <= delta for value in vector["x"]),
        "x_has_negative_values": any(value < 0 for value in vector["x"]),
        "generators_match": digest == vector["generators_sha256"],
        "commitment_matches": commitment == vector["commitment"],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    results = [check(args.binary, d, 20261211 + d) for d in DIMENSIONS]
    passed = all(
        item["generators_match"] and item["commitment_matches"] and item["x_in_input_range"]
        for item in results
    ) and any(item["x_has_negative_values"] for item in results)
    report = {"all_match": passed, "checks": results}
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
