"""Launch and validate independent distributed-Paillier party processes."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time


def parse_log(path: Path) -> dict[str, str]:
    parsed: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if "=" in line:
            key, value = line.split("=", 1)
            parsed[key.strip()] = value.strip()
    return parsed


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--parties", type=int, default=3)
    parser.add_argument("--corruption-threshold", type=int, default=1)
    parser.add_argument("--key-length", type=int, required=True)
    parser.add_argument("--base-port", type=int, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--drop-player-id", type=int)
    parser.add_argument("--logical-clients", type=int)
    parser.add_argument("--ciphertexts-per-client", type=int, default=1)
    args = parser.parse_args()
    if args.logical_clients is None:
        args.logical_clients = args.parties

    args.output_dir.mkdir(parents=True, exist_ok=False)
    party_script = Path(__file__).with_name("paillier_party.py")
    processes: list[subprocess.Popen[bytes]] = []
    logs = []
    started = time.perf_counter()
    try:
        for party in range(args.parties):
            log_path = args.output_dir / f"party_{party}.log"
            log_handle = log_path.open("wb")
            logs.append(log_handle)
            command = [
                sys.executable,
                "-m", "real_threshold.paillier_party",
                "--party", str(party),
                "--parties", str(args.parties),
                "--corruption-threshold", str(args.corruption_threshold),
                "--key-length", str(args.key_length),
                "--base-port", str(args.base_port),
                "--logical-clients", str(args.logical_clients),
                "--ciphertexts-per-client", str(args.ciphertexts_per_client),
            ]
            if args.drop_player_id is not None:
                command.extend(["--drop-player-id", str(args.drop_player_id)])
            processes.append(
                subprocess.Popen(
                    command,
                    cwd=party_script.parent.parent,
                    stdout=log_handle,
                    stderr=subprocess.STDOUT,
                )
            )

        exit_codes = [process.wait() for process in processes]
    finally:
        for process in processes:
            if process.poll() is None:
                process.terminate()
        for log_handle in logs:
            log_handle.close()

    elapsed = time.perf_counter() - started
    parsed_logs = [parse_log(args.output_dir / f"party_{party}.log") for party in range(args.parties)]
    if any(code != 0 for code in exit_codes):
        raise RuntimeError(f"party exit codes: {exit_codes}")
    fingerprints = {entry.get("MODULUS_FINGERPRINT") for entry in parsed_logs}
    if len(fingerprints) != 1 or None in fingerprints:
        raise RuntimeError(f"public modulus fingerprints disagree: {fingerprints}")
    if any(entry.get("FULL_PRIVATE_KEY_PRESENT") != "NO" for entry in parsed_logs):
        raise RuntimeError("a party reported a full private key")
    statuses = [entry.get("DISTRIBUTED_DECRYPTION") for entry in parsed_logs]
    if args.drop_player_id is None:
        if any(status != "PASS" for status in statuses):
            raise RuntimeError("distributed decryption did not pass at every party")
    else:
        player_status = {int(entry["PLAYER_ID"]): entry.get("DISTRIBUTED_DECRYPTION") for entry in parsed_logs}
        if player_status.get(args.drop_player_id) != "SKIPPED_DROPPED":
            raise RuntimeError("designated dropped player did not stop before decryption")
        if any(status != "PASS" for player, status in player_status.items() if player != args.drop_player_id):
            raise RuntimeError("an online player failed distributed decryption")

    max_encrypt = max(float(entry["ENCRYPT_SECONDS"]) for entry in parsed_logs)
    max_aggregate = max(float(entry["BROADCAST_AND_AGGREGATE_SECONDS"]) for entry in parsed_logs)
    online_logs = [entry for entry in parsed_logs if entry.get("DISTRIBUTED_DECRYPTION") == "PASS"]
    max_partial = max(float(entry["PARTIAL_DECRYPT_SECONDS"]) for entry in online_logs)
    max_combine = max(float(entry["COMBINE_SECONDS"]) for entry in online_logs)
    summary = {
        "parties": args.parties,
        "corruption_threshold": args.corruption_threshold,
        "reconstruction_threshold": int(parsed_logs[0]["THRESHOLD"]),
        "drop_player_id": args.drop_player_id,
        "online_subset": parsed_logs[0]["ONLINE_SUBSET"],
        "key_length_requested": args.key_length,
        "logical_clients": args.logical_clients,
        "ciphertexts_per_client": args.ciphertexts_per_client,
        "canonical_ciphertext_bytes_per_client": int(parsed_logs[0]["CANONICAL_CIPHERTEXT_BYTES_PER_CLIENT"]),
        "modulus_bits": [int(entry["MODULUS_BITS"]) for entry in parsed_logs],
        "modulus_fingerprint": next(iter(fingerprints)),
        "dkg_seconds_by_party": [float(entry["DKG_SECONDS"]) for entry in parsed_logs],
        "encrypt_seconds_by_party": [float(entry["ENCRYPT_SECONDS"]) for entry in parsed_logs],
        "broadcast_and_aggregate_seconds_by_party": [
            float(entry["BROADCAST_AND_AGGREGATE_SECONDS"]) for entry in parsed_logs
        ],
        "partial_decrypt_seconds_by_online_party": [
            float(entry["PARTIAL_DECRYPT_SECONDS"])
            for entry in parsed_logs
            if entry.get("DISTRIBUTED_DECRYPTION") == "PASS"
        ],
        "combine_seconds_by_online_party": [
            float(entry["COMBINE_SECONDS"])
            for entry in parsed_logs
            if entry.get("DISTRIBUTED_DECRYPTION") == "PASS"
        ],
        "critical_path_round_seconds": max_encrypt + max_aggregate + max_partial + max_combine,
        "wall_seconds_including_dkg_and_startup": elapsed,
        "full_private_key_present": False,
        "distributed_decryption": "PASS",
    }
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
