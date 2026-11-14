"""Paper-scope SAMP scalability benchmark for Table 3.

Measures client encryption plus server homomorphic aggregation separately from
client-side verification.  Key setup, local training, threshold decryption,
fixed waits, and process startup are intentionally outside both timers.

--workers N > 1 parallelises the (sequential) client simulation across
processes.  Each worker performs one client's real pack/encrypt/tag/share
work and reports its own elapsed time, so all reported metrics
(client_encryption_max, aggregation, verification, uplink bytes) have the
same meaning as with --workers 1; only wall-clock time changes.  Per-client
randomness is seeded as f"{seed}:{client_id}" in parallel mode instead of a
single global stream.
"""

import argparse
import json
import math
import os
import pickle
import random
import statistics
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from encryption.authenticated_enc import AEnc_message, AEDec_message
from encryption.key_agreement import KeyAgreement
from encryption.paillier import PaillierCipher, PaillierPublicKey
from encryption.prg import PRG_vector
from encryption.secret_sharing import SShare, SSrecon
from encryption import samp_utils
from models.model import LeNet_mnist, CNN_cifar
from models.resnet50 import resnet50
from client import params_tolist


MODULUS = 2147483647


def pairwise_keys(count):
    agreements = [KeyAgreement() for _ in range(count)]
    public_keys = [agreement.get_public_key_bytes() for agreement in agreements]
    return [
        [None if i == j else agreements[i].KAgree(public_keys[j]) for j in range(count)]
        for i in range(count)
    ]


_WORKER_CTX = {}


def _init_worker(weighted_params, public_keys, paillier_n, alpha, quan_bits, quan_alpha, n_clients):
    cipher = PaillierCipher()
    cipher.set_public_key(PaillierPublicKey(paillier_n))
    _WORKER_CTX.update(
        weighted_params=weighted_params,
        public_keys=public_keys,
        cipher=cipher,
        alpha=alpha,
        args=SimpleNamespace(
            enc_batch_size=4096,
            quan_bits=quan_bits,
            quan_alpha=quan_alpha,
            n_clients=n_clients,
        ),
    )


def _run_client(job):
    """Simulate one client (real pack/encrypt/tag/share work) in a worker.

    Mirrors the sequential client loop in benchmark_once exactly, including
    what is inside vs outside the per-client timer.
    """
    client_id, threshold, seed, private_key_bytes = job
    ctx = _WORKER_CTX
    n_clients = ctx["args"].n_clients
    random.seed(f"{seed}:{client_id}")
    agreement = KeyAgreement.from_private_bytes(private_key_bytes)
    key_row = [
        None if j == client_id else agreement.KAgree(ctx["public_keys"][j])
        for j in range(n_clients)
    ]
    started = time.perf_counter()
    packed, _, _, _ = samp_utils.samp_pack_params(ctx["weighted_params"], ctx["cipher"], ctx["args"])
    encrypted = samp_utils.samp_encrypt_packed(packed, ctx["cipher"])
    beta = random.randint(0, MODULUS - 1)
    tag, _ = samp_utils.compute_tag_packed(packed, ctx["alpha"], 0, beta, MODULUS)
    client_shares = SShare(beta, threshold, n_clients, MODULUS)
    share_map = {index - 1: value for index, value in client_shares}
    relays = {}
    for recipient in range(n_clients):
        if recipient != client_id:
            relays[recipient] = AEnc_message(
                key_row[recipient],
                (client_id, recipient, share_map[recipient]),
            )
    encryption_time = time.perf_counter() - started
    uplink_bytes = len(
        pickle.dumps((encrypted, tag, relays), protocol=pickle.HIGHEST_PROTOCOL)
    )
    return {
        "packed": packed,
        "encrypted": encrypted,
        "tag": tag,
        "share_map": share_map,
        "relays": relays,
        "key_row": key_row,
        "encryption_time": encryption_time,
        "uplink_bytes": uplink_bytes,
    }


def benchmark_once(n_clients, threshold, quan_bits, quan_alpha, seed, model_name="mnist", workers=1):
    random.seed(seed)
    np.random.seed(seed)
    if model_name == "mnist":
        model = LeNet_mnist()
    elif model_name == "cifar10":
        model = CNN_cifar()
    elif model_name == "cifar100":
        model = resnet50(in_channels=3, num_classes=100)
    else:
        raise ValueError(f"unsupported model: {model_name}")
    params, _, _ = params_tolist(model)
    weighted_params = (np.asarray(params, dtype=np.float64) / n_clients).tolist()

    cipher = PaillierCipher()
    cipher.generate_key(n_length=2048)
    n_square = cipher.get_n() ** 2
    alpha = os.urandom(32)

    packed_by_client = []
    ciphertexts = []
    tags = []
    shares = []
    encrypted_shares = []
    encryption_times = []
    uplink_bytes = 0

    class Args:
        enc_batch_size = 4096
        pass

    args = Args()
    args.quan_bits = quan_bits
    args.quan_alpha = quan_alpha
    args.n_clients = n_clients

    if workers > 1:
        agreements = [KeyAgreement() for _ in range(n_clients)]
        public_keys = [agreement.get_public_key_bytes() for agreement in agreements]
        initargs = (
            weighted_params,
            public_keys,
            cipher.get_n(),
            alpha,
            quan_bits,
            quan_alpha,
            n_clients,
        )
        jobs = [
            (client_id, threshold, seed, agreements[client_id].get_private_key_bytes())
            for client_id in range(n_clients)
        ]
        with ProcessPoolExecutor(
            max_workers=workers, initializer=_init_worker, initargs=initargs
        ) as pool:
            results = list(pool.map(_run_client, jobs))
        keys = [result["key_row"] for result in results]
        for result in results:
            packed_by_client.append(result["packed"])
            ciphertexts.append(result["encrypted"])
            tags.append(result["tag"])
            shares.append(result["share_map"])
            encrypted_shares.append(result["relays"])
            encryption_times.append(result["encryption_time"])
            uplink_bytes += result["uplink_bytes"]
    else:
        keys = pairwise_keys(n_clients)

        for client_id in range(n_clients):
            started = time.perf_counter()
            packed, _, _, _ = samp_utils.samp_pack_params(weighted_params, cipher, args)
            encrypted = samp_utils.samp_encrypt_packed(packed, cipher)
            beta = random.randint(0, MODULUS - 1)
            tag, _ = samp_utils.compute_tag_packed(packed, alpha, 0, beta, MODULUS)
            client_shares = SShare(beta, threshold, n_clients, MODULUS)
            share_map = {index - 1: value for index, value in client_shares}
            relays = {}
            for recipient in range(n_clients):
                if recipient != client_id:
                    relays[recipient] = AEnc_message(
                        keys[client_id][recipient],
                        (client_id, recipient, share_map[recipient]),
                    )
            encryption_times.append(time.perf_counter() - started)
            packed_by_client.append(packed)
            ciphertexts.append(encrypted)
            tags.append(tag)
            shares.append(share_map)
            encrypted_shares.append(relays)
            uplink_bytes += len(
                pickle.dumps((encrypted, tag, relays), protocol=pickle.HIGHEST_PROTOCOL)
            )

    aggregation_started = time.perf_counter()
    aggregate_ciphertext = list(ciphertexts[0])
    for client_ciphertext in ciphertexts[1:]:
        for index, value in enumerate(client_ciphertext):
            aggregate_ciphertext[index] = (aggregate_ciphertext[index] * value) % n_square
    aggregate_tag = sum(tags) % MODULUS
    homomorphic_aggregation_seconds = time.perf_counter() - aggregation_started

    aggregate_packed = [
        sum(client_batches[index] for client_batches in packed_by_client)
        for index in range(len(packed_by_client[0]))
    ]

    beta_bar = []
    for recipient in range(n_clients):
        value = shares[recipient][recipient]
        for sender in range(n_clients):
            if sender == recipient:
                continue
            _, _, received = AEDec_message(
                keys[recipient][sender], encrypted_shares[sender][recipient]
            )
            value = (value + received) % MODULUS
        beta_bar.append(value)

    verification_times = []
    for verifier in range(n_clients):
        started = time.perf_counter()
        selected = list(range(threshold))
        reconstructed_shares = []
        for sender in selected:
            if sender == verifier:
                value = beta_bar[sender]
            else:
                relay = AEnc_message(keys[sender][verifier], beta_bar[sender])
                value = AEDec_message(keys[verifier][sender], relay)
            reconstructed_shares.append((sender + 1, value))
        beta = SSrecon(reconstructed_shares, threshold, MODULUS)
        r_e = PRG_vector(alpha, 0, len(aggregate_packed), MODULUS)
        packed_array = np.asarray(aggregate_packed, dtype=object) % MODULUS
        expected = (int(np.dot(r_e, packed_array) % MODULUS) + beta) % MODULUS
        if expected != aggregate_tag:
            raise RuntimeError(
                f"verification failed for n={n_clients}, verifier={verifier}"
            )
        verification_times.append(time.perf_counter() - started)

    encryption_seconds = max(encryption_times)
    enc_agg_seconds = encryption_seconds + homomorphic_aggregation_seconds
    verification_seconds = max(verification_times)
    ratio = 100.0 * verification_seconds / (enc_agg_seconds + verification_seconds)
    return {
        "n": n_clients,
        "t": threshold,
        "model": model_name,
        "enc_agg_ms": 1000.0 * enc_agg_seconds,
        "client_encryption_max_ms": 1000.0 * encryption_seconds,
        "homomorphic_aggregation_ms": 1000.0 * homomorphic_aggregation_seconds,
        "verification_ms": 1000.0 * verification_seconds,
        "ratio_percent": ratio,
        "uplink_mb": uplink_bytes / 1_000_000.0,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, required=True)
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--quan-bits", type=int, default=16)
    parser.add_argument("--quan-alpha", type=float, default=5.0)
    parser.add_argument("--output", default="results/paper_scalability.json")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--model", choices=["mnist", "cifar10", "cifar100"], default="mnist"
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="processes for parallel client simulation; 1 keeps the original sequential path",
    )
    args = parser.parse_args()
    threshold = int(math.ceil(args.n / 3))
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    existing = []
    if output.exists():
        existing = json.loads(output.read_text(encoding="utf-8"))
    existing = [
        row
        for row in existing
        if not (row.get("n") == args.n and row.get("model", "mnist") == args.model)
    ]

    runs = []
    for run_id in range(args.runs):
        result = benchmark_once(
            args.n,
            threshold,
            args.quan_bits,
            args.quan_alpha,
            args.seed + run_id,
            args.model,
            workers=args.workers,
        )
        result["run"] = run_id + 1
        runs.append(result)
        print(json.dumps(result, sort_keys=True), flush=True)

    summary = {
        "n": args.n,
        "t": threshold,
        "model": args.model,
        "runs": runs,
        "enc_agg_ms_mean": statistics.mean(row["enc_agg_ms"] for row in runs),
        "enc_agg_ms_stdev": statistics.pstdev(row["enc_agg_ms"] for row in runs),
        "verification_ms_mean": statistics.mean(row["verification_ms"] for row in runs),
        "verification_ms_stdev": statistics.pstdev(row["verification_ms"] for row in runs),
        "ratio_percent_mean": statistics.mean(row["ratio_percent"] for row in runs),
        "uplink_mb_mean": statistics.mean(row["uplink_mb"] for row in runs),
    }
    existing.append(summary)
    existing.sort(key=lambda row: (row.get("model", "mnist"), row["n"]))
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text(json.dumps(existing, indent=2), encoding="utf-8")
    os.replace(temporary, output)
    print("SUMMARY " + json.dumps(summary, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
