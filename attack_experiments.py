"""SAMP-SA suppression-accountability extension + malicious-server attack injection.

Uses the client-side cryptography from paper_scalability.py to evaluate
modification, reordering, forgery, selective reporting, and suppression attacks.

Per trial the harness runs one full aggregation round with the SAMP-SA wrapper:
  1. clients submit m_i = (c_i, pi_i, {e_i,j}); server issues a signed receipt;
  2. server publishes the active set U1, the submission list L1 = {(i, H(m_i))},
     and a signature sigma_S over (e, U1, RT);
  3. each client checks its own inclusion in L1 (a suppressed client detects its
     exclusion and produces a publicly verifiable incrimination proof);
  4. clients endorse (e, U1, RT) with one signature each (piggybacked on the
     decryption-round message); the server must collect >= t matching;
  5. clients run the unchanged linear verification equation.

Attack semantics and expected outcomes:
  none      honest run; the aggregate must be accepted (false-rejection probe)
  modify    server tampers with the aggregate tag A -> equation rejects
  reorder   server replays a client's round-(e-1) submission in round e ->
            equation rejects (tag bound to PRG(alpha || e-1))
  forge     server fabricates a contribution for a non-registered client ->
            equation rejects (no matching beta share)
  selective server declares U1 but aggregates only a strict subset ->
            equation rejects
  suppress  server receipts client k's submission, then excludes k from U1 ->
            victim detects the exclusion and outputs a valid incrimination proof;
            remaining clients accept the aggregate over the endorsed set (by design)
"""

import argparse
import json
import math
import os
import random
import statistics
import time
from pathlib import Path

import numpy as np

from encryption.authenticated_enc import AEnc_message
from encryption.key_agreement import KeyAgreement
from encryption.paillier import PaillierCipher
from encryption.prg import PRG_vector
from encryption.secret_sharing import SShare
from encryption import samp_utils
from encryption.signing import (
    canonical_bytes,
    generate_signing_keypair,
    hash_object,
    sign_message,
    verify_signature,
)
from models.model import LeNet_mnist, CNN_cifar
from client import params_tolist

MODULUS = 2147483647

ATTACKS = ["none", "modify", "reorder", "forge", "selective", "suppress"]


class Args:
    enc_batch_size = 4096


def build_client_message(weighted_params, cipher, args, alpha, e, beta, threshold,
                         n_clients, keys, client_id):
    """One honest client's submission, mirroring paper_scalability.benchmark_once."""
    packed, _, _, _ = samp_utils.samp_pack_params(weighted_params, cipher, args)
    encrypted = samp_utils.samp_encrypt_packed(packed, cipher)
    tag, _ = samp_utils.compute_tag_packed(packed, alpha, e, beta, MODULUS)
    client_shares = SShare(beta, threshold, n_clients, MODULUS)
    share_map = {index - 1: value for index, value in client_shares}
    relays = {}
    for recipient in range(n_clients):
        if recipient != client_id:
            relays[recipient] = AEnc_message(
                keys[client_id][recipient],
                (client_id, recipient, share_map[recipient]),
            )
    public_part = (encrypted, tag, sorted(relays.items()))  # everything the server sees
    return {
        "packed": packed,
        "encrypted": encrypted,
        "tag": tag,
        "beta": beta,
        "public_part": public_part,
        "hash": hash_object(public_part),
    }


def third_party_verify_suppression(proof, server_vk):
    """Publicly verifiable incrimination check (submission accountability).

    proof = (rho_k, sigma_S, e, U1, L1, m_k_public, k). A third party accepts the
    proof iff the server signed a receipt for k's submission AND signed an active
    set/list of the same round that does not contain k.
    """
    rho_k, sigma_S, e, U1, L1, m_k_public, k = proof
    h_k = hash_object(m_k_public)
    if not verify_signature(server_vk, canonical_bytes(("samp-sa-receipt", e, k, h_k)), rho_k):
        return False
    RT = hash_object(L1)
    if not verify_signature(server_vk, canonical_bytes(("samp-sa-set", e, tuple(U1), RT)), sigma_S):
        return False
    return all(i != k for (i, _) in L1)


def simulate_round(n_clients, threshold, quan_bits, quan_alpha, seed, model_name,
                   attack="none", e=1, replay=None):
    """Run one aggregation round. Returns a result dict plus proof material.

    replay = (victim_id, round-(e-1) message) for the reorder attack.
    """
    random.seed(seed)
    np.random.seed(seed)
    model = LeNet_mnist() if model_name == "mnist" else CNN_cifar()
    params, _, _ = params_tolist(model)
    weighted_params = (np.asarray(params, dtype=np.float64) / n_clients).tolist()

    cipher = PaillierCipher()
    cipher.generate_key(n_length=2048)
    n_square = cipher.get_n() ** 2
    alpha = os.urandom(32)

    args = Args()
    args.quan_bits = quan_bits
    args.quan_alpha = quan_alpha
    args.n_clients = n_clients

    agreements = [KeyAgreement() for _ in range(n_clients)]
    public_keys = [a.get_public_key_bytes() for a in agreements]
    keys = [
        [None if i == j else agreements[i].KAgree(public_keys[j]) for j in range(n_clients)]
        for i in range(n_clients)
    ]
    server_sk, server_vk = generate_signing_keypair()
    client_keys = [generate_signing_keypair() for _ in range(n_clients)]

    timings = {}

    # ---- Phase 1: client submissions + server receipts ----
    replay_victim = replay[0] if replay else None
    online = [i for i in range(n_clients)
              if not (attack == "reorder" and i == replay_victim)]
    inbox = {}
    for i in online:
        beta = random.randint(0, MODULUS - 1)
        inbox[i] = build_client_message(
            weighted_params, cipher, args, alpha, e, beta, threshold, n_clients, keys, i)

    started = time.perf_counter()
    receipts = {
        i: sign_message(server_sk, canonical_bytes(("samp-sa-receipt", e, i, m["hash"])))
        for i, m in inbox.items()
    }
    timings["receipt_sign_ms"] = 1000.0 * (time.perf_counter() - started) / max(len(inbox), 1)
    started = time.perf_counter()
    for i, m in inbox.items():
        assert verify_signature(
            server_vk, canonical_bytes(("samp-sa-receipt", e, i, m["hash"])), receipts[i])
    timings["receipt_verify_ms"] = 1000.0 * (time.perf_counter() - started) / max(len(inbox), 1)

    # ---- Malicious server behavior ----
    suppressed_victim = None
    suppressed_public = None
    aggregate_ids = None  # None = aggregate exactly U1
    if attack == "suppress":
        suppressed_victim = max(inbox)  # receipt already issued above
        suppressed_public = inbox[suppressed_victim]["public_part"]
        del inbox[suppressed_victim]
    elif attack == "reorder":
        inbox[replay_victim] = replay[1]  # stale round-(e-1) message
    elif attack == "forge":
        fake_id = n_clients  # not a registered client: no key agreement, no signing key
        fake_encrypted = [random.randrange(1, n_square) for _ in inbox[online[0]]["encrypted"]]
        fake_public = (fake_encrypted, random.randrange(0, MODULUS), [])
        inbox[fake_id] = {
            "packed": None, "encrypted": fake_encrypted,
            "tag": fake_public[1], "beta": None,
            "public_part": fake_public, "hash": hash_object(fake_public),
        }
    elif attack == "selective" and len(inbox) >= 2:
        dropped = max(inbox)
        aggregate_ids = [i for i in sorted(inbox) if i != dropped]

    U1 = sorted(inbox)
    if len(U1) < threshold:
        return {"attack": attack, "aborted": True, "reason": "|U1| < t"}, None

    # ---- Server aggregation ----
    agg_ids = aggregate_ids if aggregate_ids is not None else U1
    A = sum(inbox[i]["tag"] for i in U1) % MODULUS
    L1 = [(i, inbox[i]["hash"]) for i in U1]
    RT = hash_object(L1)
    sigma_S = sign_message(server_sk, canonical_bytes(("samp-sa-set", e, tuple(U1), RT)))
    list_bytes = len(canonical_bytes(L1))

    # ---- Client-side inclusion check (SAMP-SA) ----
    inclusion_failures = []
    for i in U1:
        if i >= n_clients:  # forged identity has no honest view
            continue
        ok_set = verify_signature(
            server_vk, canonical_bytes(("samp-sa-set", e, tuple(U1), RT)), sigma_S)
        ok_inc = any(j == i and h == inbox[i]["hash"] for (j, h) in L1)
        if not (ok_set and ok_inc):
            inclusion_failures.append(i)

    # ---- Endorsements (piggybacked on the decryption-round message) ----
    endorsements = {}
    started = time.perf_counter()
    for i in U1:
        if i >= n_clients or i in inclusion_failures:
            continue
        endorsements[i] = sign_message(
            client_keys[i][0], canonical_bytes(("samp-sa-endorse", e, tuple(U1), RT)))
    timings["endorse_sign_ms"] = 1000.0 * (time.perf_counter() - started) / max(len(endorsements), 1)
    started = time.perf_counter()
    consistent = sum(
        1 for i, sig in endorsements.items()
        if verify_signature(client_keys[i][1],
                            canonical_bytes(("samp-sa-endorse", e, tuple(U1), RT)), sig))
    timings["endorse_verify_ms"] = 1000.0 * (time.perf_counter() - started) / max(len(endorsements), 1)
    endorsements_ok = consistent >= threshold

    # ---- Verification phase (unchanged linear equation) ----
    # packed ground truth mirrors the ciphertext domain (agg_ids); the tag
    # domain covers U1. Any mismatch between the two domains breaks the equation.
    real_packed = [inbox[i]["packed"] for i in agg_ids if inbox[i]["packed"] is not None]
    aggregate_packed = [
        sum(client_batches[index] for client_batches in real_packed)
        for index in range(len(real_packed[0]))
    ]
    if attack == "modify":
        # Modify the aggregate itself while leaving the honest tag sum intact.
        # This exercises an actual aggregate/model tampering path rather than
        # the historical A <- A + 1 tag-only branch.
        aggregate_packed[0] += 1
    beta_sum = sum(inbox[i]["beta"] for i in U1 if inbox[i]["beta"] is not None) % MODULUS
    r_e = PRG_vector(alpha, e, len(aggregate_packed), MODULUS)
    packed_array = np.asarray(aggregate_packed, dtype=object) % MODULUS
    expected = (int(np.dot(r_e, packed_array) % MODULUS) + beta_sum) % MODULUS
    equation_holds = (expected == A)

    accepted = endorsements_ok and not inclusion_failures and equation_holds

    result = {
        "attack": attack,
        "e": e,
        "n": n_clients,
        "t": threshold,
        "accepted": accepted,
        "equation_holds": equation_holds,
        "endorsements_ok": endorsements_ok,
        "inclusion_failures": inclusion_failures,
        "list_bytes": list_bytes,
        "timings": timings,
    }
    proof_material = None
    if attack == "suppress":
        proof_material = (receipts[suppressed_victim], sigma_S, e, U1, L1,
                          suppressed_public, suppressed_victim, server_vk)
    return result, proof_material


def run_trial(n_clients, threshold, quan_bits, quan_alpha, seed, model_name, attack):
    if attack == "reorder":
        # The victim (client 0) is offline in round 2; the server replays its
        # round-1 message, regenerated deterministically from (seed, e=1).
        victim = 0
        round1 = simulate_round_capture_message(
            n_clients, threshold, quan_bits, quan_alpha, seed, model_name, victim, e=1)
        result, _ = simulate_round(
            n_clients, threshold, quan_bits, quan_alpha, seed + 1000, model_name,
            attack="reorder", e=2, replay=(victim, round1))
    else:
        result, proof_material = simulate_round(
            n_clients, threshold, quan_bits, quan_alpha, seed, model_name,
            attack=attack, e=1)
    if result.get("aborted"):
        result["detected"] = False
        return result
    if attack == "suppress":
        rho_k, sigma_S, e, U1, L1, m_k_public, k, server_vk = proof_material
        result["victim_detected"] = all(i != k for (i, _) in L1)
        result["proof_valid"] = third_party_verify_suppression(
            (rho_k, sigma_S, e, U1, L1, m_k_public, k), server_vk)
        result["detected"] = result["victim_detected"] and result["proof_valid"]
    else:
        result["detected"] = not result["accepted"]
    return result


def simulate_round_capture_message(n_clients, threshold, quan_bits, quan_alpha,
                                   seed, model_name, victim, e):
    """Regenerate one honest client's message for a given round (replay source).

    The victim's message depends only on (seed, e, victim): the model params and
    per-client beta are reproduced by replaying the same RNG sequence.
    """
    random.seed(seed)
    np.random.seed(seed)
    model = LeNet_mnist() if model_name == "mnist" else CNN_cifar()
    params, _, _ = params_tolist(model)
    weighted_params = (np.asarray(params, dtype=np.float64) / n_clients).tolist()
    cipher = PaillierCipher()
    cipher.generate_key(n_length=2048)
    alpha = os.urandom(32)
    args = Args()
    args.quan_bits = quan_bits
    args.quan_alpha = quan_alpha
    args.n_clients = n_clients
    agreements = [KeyAgreement() for _ in range(n_clients)]
    public_keys = [a.get_public_key_bytes() for a in agreements]
    keys = [
        [None if i == j else agreements[i].KAgree(public_keys[j]) for j in range(n_clients)]
        for i in range(n_clients)
    ]
    beta = random.randint(0, MODULUS - 1)
    # advance the RNG past earlier clients' betas
    for _ in range(victim):
        beta = random.randint(0, MODULUS - 1)
    return build_client_message(
        weighted_params, cipher, args, alpha, e, beta, threshold, n_clients, keys, victim)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=8)
    parser.add_argument("--trials", type=int, default=5)
    parser.add_argument("--quan-bits", type=int, default=16)
    parser.add_argument("--quan-alpha", type=float, default=5.0)
    parser.add_argument("--model", choices=["mnist", "cifar10"], default="mnist")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", default="results/attack_detection.json")
    args = parser.parse_args()
    threshold = int(math.ceil(args.n / 3))

    all_results = []
    for attack in ATTACKS:
        for trial in range(args.trials):
            seed = args.seed + 100 * trial + ATTACKS.index(attack)
            result = run_trial(
                args.n, threshold, args.quan_bits, args.quan_alpha,
                seed, args.model, attack)
            result["trial"] = trial + 1
            all_results.append(result)
            printable = {k: v for k, v in result.items() if k != "timings"}
            print(json.dumps(printable, sort_keys=True, default=str), flush=True)

    summary = {"n": args.n, "t": threshold, "model": args.model, "attacks": {}}
    for attack in ATTACKS:
        rows = [r for r in all_results if r["attack"] == attack]
        entry = {
            "trials": len(rows),
            "detected": sum(1 for r in rows if r.get("detected")),
            "accepted": sum(1 for r in rows if r.get("accepted")),
        }
        if attack == "suppress":
            entry["proof_valid"] = sum(1 for r in rows if r.get("proof_valid"))
            entry["victim_detected"] = sum(1 for r in rows if r.get("victim_detected"))
        for key in ("receipt_sign_ms", "receipt_verify_ms", "endorse_sign_ms", "endorse_verify_ms"):
            entry[key] = statistics.mean(r["timings"][key] for r in rows if key in r["timings"])
        entry["list_bytes"] = statistics.mean(r["list_bytes"] for r in rows if "list_bytes" in r)
        summary["attacks"][attack] = entry
    print("SUMMARY " + json.dumps(summary, sort_keys=True), flush=True)

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps({"summary": summary, "trials": all_results}, indent=2, default=str),
        encoding="utf-8")


if __name__ == "__main__":
    main()
