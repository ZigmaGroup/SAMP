"""Paper-scope SAMP scalability benchmark for Table 3.

Measures client encryption plus server homomorphic aggregation separately from
client-side verification.  Key setup, local training, threshold decryption,
fixed waits, and process startup are intentionally outside both timers.

Verification follows the state machine (``encryption.samp_verify``): clients
upload ciphertexts and Shamir shares of 9 offsets, no tag. After the candidate
x* is fixed (unpacked signed aggregate), the challenge seed is derived from
it; each client returns 9 tags over its own x_i (``client_tag_max_ms``), and
each verifier reconstructs the offsets from t summed shares and runs the range
check plus the s = 9 XOF projection check on x* (``verification_ms``, which
includes the seed derivation). Each roster member's sum of the offset shares
addressed to it (opening the n - 1 share envelopes and adding) is timed as
``member_offset_sum_max_ms``. ``verification_segment_ms`` = slowest tag +
slowest member offset sum + slowest verifier: the scope of Fig. 3's
Verification segment.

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

from encryption.authenticated_enc import AEnc_message, AEDec_message, share_associated_data

ROUND_ID = 0  # the benchmark runs one round; it binds challenges and share AAD
from encryption.key_agreement import KeyAgreement
from encryption.paillier import PaillierCipher, PaillierPublicKey
from encryption import samp_utils, samp_verify
from models.model import LeNet_mnist, CNN_cifar
from models.resnet50 import resnet50
from client import params_tolist


MODULUS = samp_verify.MODULUS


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


def _upload(client_id, weighted_params, cipher, args, threshold, n_clients, key_row):
    """One client's upload: pack, encrypt, and relay Shamir shares of 9 offsets."""
    packed, quan_list, slot_bits, batch_size = samp_utils.samp_pack_params(
        weighted_params, cipher, args
    )
    encrypted = samp_utils.samp_encrypt_packed(packed, cipher)
    offsets = samp_verify.new_offsets()
    share_map = samp_verify.share_offsets(offsets, threshold, n_clients)
    relays = {}
    for recipient in range(n_clients):
        if recipient != client_id:
            relays[recipient] = AEnc_message(
                key_row[recipient],
                share_map[recipient],
                share_associated_data("offset-share", ROUND_ID, client_id, recipient),
            )
    return {
        "packed": packed,
        "own_input": samp_utils.samp_client_input(quan_list, args.quan_bits),
        "slot_bits": slot_bits,
        "batch_size": batch_size,
        "encrypted": encrypted,
        "offsets": offsets,
        "share_map": share_map,
        "relays": relays,
    }


def _run_client(job):
    """Simulate one client (real pack/encrypt/offset-share work) in a worker.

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
    result = _upload(
        client_id, ctx["weighted_params"], ctx["cipher"], ctx["args"],
        threshold, n_clients, key_row,
    )
    result["encryption_time"] = time.perf_counter() - started
    result["uplink_bytes"] = len(
        pickle.dumps((result["encrypted"], result["relays"]), protocol=pickle.HIGHEST_PROTOCOL)
    )
    result["key_row"] = key_row
    return result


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

    uploads = []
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
            uploads.append(result)
            encryption_times.append(result["encryption_time"])
            uplink_bytes += result["uplink_bytes"]
    else:
        keys = pairwise_keys(n_clients)

        for client_id in range(n_clients):
            started = time.perf_counter()
            result = _upload(
                client_id, weighted_params, cipher, args, threshold, n_clients, keys[client_id]
            )
            encryption_times.append(time.perf_counter() - started)
            uploads.append(result)
            uplink_bytes += len(
                pickle.dumps((result["encrypted"], result["relays"]), protocol=pickle.HIGHEST_PROTOCOL)
            )

    aggregation_started = time.perf_counter()
    aggregate_ciphertext = list(uploads[0]["encrypted"])
    for upload in uploads[1:]:
        for index, value in enumerate(upload["encrypted"]):
            aggregate_ciphertext[index] = (aggregate_ciphertext[index] * value) % n_square
    homomorphic_aggregation_seconds = time.perf_counter() - aggregation_started

    # Threshold decryption is outside every timer; its plaintext output is the
    # sum of the packed batches, which the combiner unpacks into the candidate.
    aggregate_packed = [
        sum(upload["packed"][index] for upload in uploads)
        for index in range(len(uploads[0]["packed"]))
    ]
    candidate = samp_utils.samp_unpack_signed(
        aggregate_packed,
        uploads[0]["slot_bits"],
        uploads[0]["batch_size"],
        len(uploads[0]["own_input"]),
        quan_bits,
        n_clients,
    )

    # Each holder sums the offset shares addressed to it.
    summed_shares = []
    offset_sum_times = []
    for recipient in range(n_clients):
        started = time.perf_counter()
        received = [uploads[recipient]["share_map"][recipient]]
        for sender in range(n_clients):
            if sender == recipient:
                continue
            values = AEDec_message(
                keys[recipient][sender],
                uploads[sender]["relays"][recipient],
                share_associated_data("offset-share", ROUND_ID, sender, recipient),
            )
            received.append(values)
        summed_shares.append(samp_verify.sum_vectors(received))
        offset_sum_times.append(time.perf_counter() - started)

    # Post-candidate tags: each client answers over its own input.
    challenge = samp_verify.challenge_seed(alpha, ROUND_ID, candidate)
    tags = []
    tag_times = []
    for upload in uploads:
        started = time.perf_counter()
        tags.append(samp_verify.client_tags(upload["own_input"], challenge, upload["offsets"]))
        tag_times.append(time.perf_counter() - started)
    tag_sums = samp_verify.sum_vectors(tags)

    verification_times = []
    for verifier in range(n_clients):
        started = time.perf_counter()
        received = {}
        for sender in range(threshold):
            if sender == verifier:
                received[sender] = summed_shares[sender]
            else:
                aad = share_associated_data("summed-offset-share", ROUND_ID, sender, verifier)
                relay = AEnc_message(keys[sender][verifier], summed_shares[sender], aad)
                received[sender] = AEDec_message(keys[verifier][sender], relay, aad)
        offsets = samp_verify.aggregate_offsets(received, threshold)
        verifier_seed = samp_verify.challenge_seed(alpha, ROUND_ID, candidate)
        try:
            samp_verify.verify_candidate(
                candidate,
                contributor_count=n_clients,
                signed_bits=quan_bits,
                seed=verifier_seed,
                offsets=offsets,
                tag_sums=tag_sums,
            )
        except Exception as error:
            raise RuntimeError(
                f"verification failed for n={n_clients}, verifier={verifier}"
            ) from error
        verification_times.append(time.perf_counter() - started)

    encryption_seconds = max(encryption_times)
    enc_agg_seconds = encryption_seconds + homomorphic_aggregation_seconds
    verification_seconds = max(verification_times)
    ratio = 100.0 * verification_seconds / (enc_agg_seconds + verification_seconds)
    segment_seconds = max(tag_times) + max(offset_sum_times) + verification_seconds
    return {
        "n": n_clients,
        "t": threshold,
        "model": model_name,
        "projections": samp_verify.PROJECTIONS,
        "dimension": len(candidate),
        "enc_agg_ms": 1000.0 * enc_agg_seconds,
        "client_encryption_max_ms": 1000.0 * encryption_seconds,
        "homomorphic_aggregation_ms": 1000.0 * homomorphic_aggregation_seconds,
        "client_tag_max_ms": 1000.0 * max(tag_times),
        "verification_ms": 1000.0 * verification_seconds,
        "member_offset_sum_max_ms": 1000.0 * max(offset_sum_times),
        "verification_segment_ms": 1000.0 * segment_seconds,
        "ratio_percent": ratio,
        "segment_ratio_percent": 100.0 * segment_seconds / (enc_agg_seconds + segment_seconds),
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
        "verification_segment_ms_mean": statistics.mean(
            row["verification_segment_ms"] for row in runs
        ),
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
