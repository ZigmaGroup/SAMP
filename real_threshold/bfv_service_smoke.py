"""Cross-process BFV release-gate smoke over three mutually authenticated services."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
from pathlib import Path
import ssl
import subprocess
import sys
import time
from typing import Any

import aiohttp
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from openfhe import (
    BINARY,
    CCParamsBFVRNS,
    DeserializePublicKeyString,
    GenCryptoContext,
    HEStd_128_classic,
    LEVELEDSHE,
    MULTIPARTY,
    NOISE_FLOODING_MULTIPARTY,
    PKE,
    Serialize,
)

from real_threshold.bfv_frames import OpenFHEBFVBatchAdapter
from real_threshold.bfv_resharing import keygen_chain, reshare, write_holder_keys
from real_threshold.network_protocol_smoke import generate_tls_material
from real_threshold.protocol import (
    BeaconContributor,
    BoardEntry,
    Identity,
    QuorumBoard,
    Witness,
    beacon_context,
    derive_beacon,
    domain_hash,
    make_submission,
)
from real_threshold.state_machine import P1_PROJECTIONS, P1_VERIFICATION_MODULUS
from real_threshold.verification import (
    RoundResponseLog,
    PairwiseMasker,
    verify_aggregate_projection,
)
from real_threshold.wire import qc_to_wire, submission_to_wire


async def post_json(session: aiohttp.ClientSession, url: str, payload: Any) -> tuple[int, Any]:
    async with session.post(url, json=payload) as response:
        return response.status, await response.json()


async def wait_ready(session: aiohttp.ClientSession, urls: list[str]) -> list[dict[str, Any]]:
    deadline = time.monotonic() + 30
    latest: dict[str, dict[str, Any]] = {}
    while time.monotonic() < deadline:
        for url in urls:
            try:
                async with session.get(url + "/health") as response:
                    if response.status == 200:
                        latest[url] = await response.json()
            except aiohttp.ClientError:
                pass
        if len(latest) == len(urls):
            return [latest[url] for url in urls]
        await asyncio.sleep(0.1)
    raise RuntimeError("BFV party services did not become ready")


# Three key holders reshare their n-of-n key generation 2-of-3, so t = 2; with
# h_min = 2 the key holders accept any committed subset of at least
# n_min = t - 1 + h_min = 3 clients. The honest release uses S = {bfv1, bfv2}.
KEY_HOLDERS = 3
KEY_HOLDER_THRESHOLD = 2
MIN_HONEST = 2
HONEST_DECRYPTION_SET = ["bfv1", "bfv2"]


def write_registry(path: Path, identities: list[Identity]) -> dict[str, bytes]:
    public = {identity.name: identity.public_key_bytes for identity in identities}
    path.write_text(
        json.dumps({name: value.hex() for name, value in public.items()}, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return public


def launch_service(
    base: Path,
    tls_files: dict[str, Path],
    name: str,
    index: int,
    port: int,
    client_registry: Path,
    witness_registry: Path,
    holder_registry: Path,
    holder_key: Path,
    extra_args: tuple[str, ...] = (),
):
    log = (base / "logs" / f"{name}.log").open("ab")
    command = [
        sys.executable,
        "-m",
        "real_threshold.bfv_party_service",
        "--name",
        name,
        "--party-index",
        str(index),
        "--port",
        str(port),
        "--state-dir",
        str(base / "state" / name),
        "--client-registry-file",
        str(client_registry),
        "--witness-registry-file",
        str(witness_registry),
        "--max-faulty-witnesses",
        "1",
        "--threshold",
        str(KEY_HOLDER_THRESHOLD),
        "--min-honest",
        str(MIN_HONEST),
        "--holder-registry-file",
        str(holder_registry),
        "--holder-key-file",
        str(holder_key),
        "--tls-cert-file",
        str(tls_files[f"{name}_cert"]),
        "--tls-key-file",
        str(tls_files[f"{name}_key"]),
        "--client-ca-file",
        str(tls_files["ca"]),
        *extra_args,
    ]
    process = subprocess.Popen(
        command,
        cwd=Path(__file__).parent.parent,
        stdout=log,
        stderr=subprocess.STDOUT,
    )
    return process, log


def make_context():
    parameters = CCParamsBFVRNS()
    parameters.SetPlaintextModulus(1032193)
    parameters.SetBatchSize(8)
    parameters.SetMultiplicativeDepth(0)
    parameters.SetSecurityLevel(HEStd_128_classic)
    parameters.SetMultipartyMode(NOISE_FLOODING_MULTIPARTY)
    parameters.SetThresholdNumOfParties(KEY_HOLDERS)
    context = GenCryptoContext(parameters)
    context.Enable(PKE)
    context.Enable(LEVELEDSHE)
    context.Enable(MULTIPARTY)
    return context


async def exercise(args: argparse.Namespace) -> dict[str, Any]:
    args.output_dir.mkdir(parents=True, exist_ok=False)
    for name in ("logs", "state"):
        (args.output_dir / name).mkdir()
    os.chmod(args.output_dir / "state", 0o700)

    clients = [Identity(f"c{index}") for index in range(4)]
    witnesses = [Witness(Identity(f"w{index}")) for index in range(4)]
    client_registry = args.output_dir / "client-registry.json"
    witness_registry = args.output_dir / "witness-registry.json"
    client_public = write_registry(client_registry, clients)
    witness_public = write_registry(
        witness_registry, [witness.identity for witness in witnesses]
    )

    names = [f"bfv{index}" for index in range(KEY_HOLDERS)]
    holder_registry, holder_keys = write_holder_keys(args.output_dir / "holder-keys", names)
    tls_files = generate_tls_material(args.output_dir, names)
    urls = [f"https://127.0.0.1:{args.base_port + index}" for index in range(3)]
    processes = []
    logs = []
    for index, (name, url) in enumerate(zip(names, urls)):
        port = int(url.rsplit(":", 1)[1])
        process, log = launch_service(
            args.output_dir,
            tls_files,
            name,
            index,
            port,
            client_registry,
            witness_registry,
            holder_registry,
            holder_keys[name],
        )
        processes.append(process)
        logs.append(log)

    started = time.perf_counter()
    try:
        client_tls = ssl.create_default_context(ssl.Purpose.SERVER_AUTH, cafile=tls_files["ca"])
        client_tls.load_cert_chain(tls_files["client_cert"], tls_files["client_key"])
        client_tls.minimum_version = ssl.TLSVersion.TLSv1_3
        async with aiohttp.ClientSession(
            timeout=aiohttp.ClientTimeout(total=120),
            connector=aiohttp.TCPConnector(ssl=client_tls),
        ) as session:
            initial_health = await wait_ready(session, urls)
            if any(item["key_ready"] for item in initial_health):
                raise AssertionError("fresh BFV service unexpectedly restored a key")

            context = make_context()
            context_bytes = bytes(Serialize(context, BINARY))


            async def post(url, path, payload):
                return await post_json(session, url + path, payload)

            keygen_started = time.perf_counter()
            joined_public_history = await keygen_chain(post, urls, context_bytes)
            joined_public = joined_public_history[-1]
            keygen_seconds = time.perf_counter() - keygen_started
            reshare_started = time.perf_counter()
            await reshare(post, urls, joined_public)
            reshare_seconds = time.perf_counter() - reshare_started
            public_key = DeserializePublicKeyString(joined_public, BINARY)
            adapter = OpenFHEBFVBatchAdapter(context)

            vectors = [
                [index + 1, -(index + 1), 2 * index, 7, -3, index, 4, 1, 9, -2]
                for index in range(len(clients))
            ]
            attack_encrypted = [
                adapter.encrypt_vector(public_key, vector, 8) for vector in vectors
            ]
            attack_chunk_lengths = attack_encrypted[0][1]
            if any(lengths != attack_chunk_lengths for _, lengths in attack_encrypted):
                raise AssertionError("client BFV chunk layouts differ")
            attack_containers = [container for container, _ in attack_encrypted]
            honest_aggregate = adapter.aggregate_serialized(attack_containers)
            delta, _ = adapter.encrypt_vector(public_key, [1] + [0] * 9, 8)
            modified_aggregate = adapter.aggregate_serialized([honest_aggregate, delta])

            board = QuorumBoard(witness_public, 1)

            def certify_round(
                round_id: int,
                candidate: bytes,
                source_containers: list[bytes],
                selected: tuple[int, ...] | None = None,
                decryption_set: list[str] | None = None,
            ):
                decryption_set = list(names if decryption_set is None else decryption_set)
                retained = selected if selected is not None else tuple(range(len(clients)))
                submissions = [
                    make_submission(round_id, clients[index], source_containers[index])
                    for index in retained
                ]
                manifest_payload = [
                    {"client": item.client_id, "submission_digest": item.digest.hex()}
                    for item in sorted(submissions, key=lambda item: item.client_id)
                ]
                manifest = board.proposal(round_id, "manifest", manifest_payload)
                manifest_qc = board.certify(manifest, witnesses[: board.quorum])
                candidate_entry = board.proposal(
                    round_id,
                    "candidate",
                    {
                        "manifest_digest": manifest.digest.hex(),
                        "aggregate_ciphertext_digest": domain_hash(
                            "SAMP-AGGREGATE-CIPHERTEXT", candidate
                        ).hex(),
                        "decryption_set": decryption_set,
                    },
                )
                candidate_qc = board.certify(candidate_entry, witnesses[: board.quorum])
                payload = {
                    "manifest_qc": qc_to_wire(manifest_qc),
                    "candidate_qc": qc_to_wire(candidate_qc),
                    "submissions": [submission_to_wire(item) for item in submissions],
                    "candidate": candidate.hex(),
                    "decryption_set": decryption_set,
                }
                return payload, manifest_qc, candidate_qc

            singleton_payload, _, _ = certify_round(
                1, attack_containers[0], attack_containers, selected=(0,)
            )
            singleton_results = await asyncio.gather(
                *(
                    post_json(session, url + "/partial-decrypt", singleton_payload)
                    for url in urls
                )
            )
            if any(status == 200 for status, _ in singleton_results):
                raise AssertionError("singleton target manifest released a BFV share")

            target_payload, _, _ = certify_round(
                2, attack_containers[0], attack_containers
            )
            target_results = await asyncio.gather(
                *(post_json(session, url + "/partial-decrypt", target_payload) for url in urls)
            )
            if any(status == 200 for status, _ in target_results):
                raise AssertionError("target-ciphertext substitution released a BFV share")

            modified_payload, _, _ = certify_round(
                3, modified_aggregate, attack_containers
            )
            modified_results = await asyncio.gather(
                *(post_json(session, url + "/partial-decrypt", modified_payload) for url in urls)
            )
            if any(status == 200 for status, _ in modified_results):
                raise AssertionError("modified BFV aggregate released a share")

            roster_started = time.perf_counter()
            roster = board.proposal(
                4, "roster", [{"client": identity.name} for identity in clients]
            )
            roster_qc = board.certify(roster, witnesses[: board.quorum])
            roster_seconds = time.perf_counter() - roster_started

            encryption_started = time.perf_counter()
            encrypted = [adapter.encrypt_vector(public_key, vector, 8) for vector in vectors]
            encryption_seconds = time.perf_counter() - encryption_started
            chunk_lengths = encrypted[0][1]
            if any(lengths != chunk_lengths for _, lengths in encrypted):
                raise AssertionError("client BFV chunk layouts differ")
            containers = [container for container, _ in encrypted]
            aggregation_started = time.perf_counter()
            honest_aggregate = adapter.aggregate_serialized(containers)
            aggregation_seconds = time.perf_counter() - aggregation_started

            authorization_qc_started = time.perf_counter()
            honest_payload, release_manifest_qc, authorized_ciphertext_qc = certify_round(
                4, honest_aggregate, containers, decryption_set=HONEST_DECRYPTION_SET
            )
            honest_urls = [urls[names.index(name)] for name in HONEST_DECRYPTION_SET]
            authorization_qc_seconds = time.perf_counter() - authorization_qc_started
            if release_manifest_qc.entry.previous_digest != roster_qc.entry.digest:
                raise AssertionError("ciphertext manifest is not chained to the fixed roster")
            partial_started = time.perf_counter()
            honest_results = await asyncio.gather(
                *(
                    post_json(session, url + "/partial-decrypt", honest_payload)
                    for url in honest_urls
                )
            )
            partial_seconds = time.perf_counter() - partial_started
            if any(status != 200 for status, _ in honest_results):
                raise AssertionError(f"honest BFV release failed: {honest_results}")
            partials = [bytes.fromhex(body["partial"]) for _, body in honest_results]
            fusion_started = time.perf_counter()
            recovered = adapter.fuse(partials, chunk_lengths)
            fusion_seconds = time.perf_counter() - fusion_started
            expected = [sum(vector[index] for vector in vectors) for index in range(len(vectors[0]))]
            if recovered != expected:
                raise AssertionError(f"BFV fusion mismatch: expected {expected}, got {recovered}")

            # Complete the post-decryption ordering on the same append-only
            # transcript.  This benchmark uses in-process client objects for
            # the beacon and projection phase; the BFV key holders remain
            # separate mTLS processes.
            maskers = [
                PairwiseMasker(
                    identity,
                    response_log=RoundResponseLog(
                        args.output_dir / "client-state" / f"{identity.name}-responses.json"
                    ),
                )
                for identity in clients
            ]
            registrations = {
                masker.identity.name: masker.registration(4) for masker in maskers
            }
            verification_manifest_started = time.perf_counter()
            verification_manifest = board.proposal(
                4,
                "verification-manifest",
                {
                    "source_manifest_digest": release_manifest_qc.entry.digest.hex(),
                    "authorized_ciphertext_entry_digest": (
                        authorized_ciphertext_qc.entry.digest.hex()
                    ),
                    "clients": [
                        {
                            "client": identity.name,
                            "mask_key_digest": registrations[identity.name].digest.hex(),
                        }
                        for identity in clients
                    ],
                },
            )
            verification_manifest_qc = board.certify(
                verification_manifest, witnesses[: board.quorum]
            )
            verification_manifest_seconds = (
                time.perf_counter() - verification_manifest_started
            )

            context_value = beacon_context(4, verification_manifest.digest)
            contributors = [BeaconContributor(identity) for identity in clients]
            beacon_commit_started = time.perf_counter()
            commitments = [
                contributor.commit(context_value) for contributor in contributors
            ]
            beacon_commit_seconds = time.perf_counter() - beacon_commit_started

            plaintext_candidate_started = time.perf_counter()
            plaintext_candidate = board.proposal(
                4,
                "plaintext-candidate",
                {
                    "source_manifest_digest": release_manifest_qc.entry.digest.hex(),
                    "authorized_ciphertext_entry_digest": (
                        authorized_ciphertext_qc.entry.digest.hex()
                    ),
                    "encoded_vector": recovered,
                },
            )
            plaintext_candidate_qc = board.certify(
                plaintext_candidate, witnesses[: board.quorum]
            )
            plaintext_candidate_seconds = time.perf_counter() - plaintext_candidate_started

            beacon_reveal_started = time.perf_counter()
            reveals = [
                contributor.reveal(context_value, plaintext_candidate_qc, board)
                for contributor in contributors
            ]
            beacon = derive_beacon(
                client_public,
                board,
                context_value,
                plaintext_candidate_qc,
                commitments,
                reveals,
                [identity.name for identity in clients],
            )
            beacon_reveal_seconds = time.perf_counter() - beacon_reveal_started

            projection_started = time.perf_counter()
            projection_responses = [
                masker.response(
                    board,
                    verification_manifest_qc,
                    plaintext_candidate_qc,
                    vector,
                    beacon,
                    P1_PROJECTIONS,
                    P1_VERIFICATION_MODULUS,
                    client_public,
                    registrations,
                )
                for masker, vector in zip(maskers, vectors)
            ]
            projection_response_seconds = time.perf_counter() - projection_started
            projection_verify_started = time.perf_counter()
            verify_aggregate_projection(
                client_public,
                board,
                verification_manifest_qc,
                plaintext_candidate_qc,
                projection_responses,
                recovered,
                beacon,
                P1_PROJECTIONS,
                P1_VERIFICATION_MODULUS,
            )
            projection_verify_seconds = time.perf_counter() - projection_verify_started
            integrated_smoke_path_seconds = sum(
                (
                    encryption_seconds,
                    aggregation_seconds,
                    roster_seconds,
                    authorization_qc_seconds,
                    partial_seconds,
                    fusion_seconds,
                    verification_manifest_seconds,
                    beacon_commit_seconds,
                    plaintext_candidate_seconds,
                    beacon_reveal_seconds,
                    projection_response_seconds,
                    projection_verify_seconds,
                )
            )

            outside = urls[names.index("bfv0")]
            status, body = await post_json(session, outside + "/partial-decrypt", honest_payload)
            if status == 200 or "not in the fixed decryption set" not in body.get("error", ""):
                raise AssertionError("a key holder outside S released a partial decryption")
            cached_results = await asyncio.gather(
                *(
                    post_json(session, url + "/partial-decrypt", honest_payload)
                    for url in honest_urls
                )
            )
            if any(status != 200 or not body["cached"] for status, body in cached_results):
                raise AssertionError("idempotent retry did not return cached partial decryptions")

            restart_index = 2
            old_pid = int((await wait_ready(session, [urls[restart_index]]))[0]["pid"])
            processes[restart_index].terminate()
            processes[restart_index].wait(timeout=10)
            replacement, replacement_log = launch_service(
                args.output_dir,
                tls_files,
                names[restart_index],
                restart_index,
                args.base_port + restart_index,
                client_registry,
                witness_registry,
                holder_registry,
                holder_keys[names[restart_index]],
            )
            processes.append(replacement)
            logs.append(replacement_log)
            restarted_health = (await wait_ready(session, [urls[restart_index]]))[0]
            if not restarted_health["key_ready"] or int(restarted_health["pid"]) == old_pid:
                raise AssertionError("BFV service did not restore key state in a new process")

            wrong_keygen = {
                "context": context_bytes.hex(),
                "previous_public_key": joined_public_history[0].hex(),
            }
            status, _ = await post_json(
                session, urls[restart_index] + "/keygen", wrong_keygen
            )
            if status == 200:
                raise AssertionError("restored BFV service accepted a different predecessor key")
            correct_keygen = {
                "context": context_bytes.hex(),
                "previous_public_key": joined_public_history[1].hex(),
            }
            status, body = await post_json(
                session, urls[restart_index] + "/keygen", correct_keygen
            )
            if status != 200 or not body.get("restored"):
                raise AssertionError("restored BFV service rejected its original key chain")
            status, body = await post_json(
                session, urls[restart_index] + "/partial-decrypt", honest_payload
            )
            if status != 200 or not body.get("cached"):
                raise AssertionError("restarted BFV service did not return its durable partial")

            final_health = await wait_ready(session, urls)
            pids = {int(item["pid"]) for item in final_health}
            if len(pids) != 3 or os.getpid() in pids:
                raise AssertionError("BFV key holders are not three independent OS processes")
            if any(item["full_joint_private_key_present"] for item in final_health):
                raise AssertionError("a BFV key holder reported a full joint private key")
            share_files = list((args.output_dir / "state").glob("*/shamir-share.bin"))
            additive_files = list((args.output_dir / "state").glob("*/private-key.bin"))
            if len(share_files) != KEY_HOLDERS or additive_files:
                raise AssertionError(
                    "each BFV service must keep exactly its Shamir share and no additive key"
                )
            predecessor_files = list(
                (args.output_dir / "state").glob("*/predecessor-public-key.sha256")
            )
            if len(predecessor_files) != 2:
                raise AssertionError("non-lead BFV services did not persist their key chain")

            return {
                "backend": "OpenFHE BFV multiparty",
                "security_level": "HEStd_128_classic",
                "multiparty_mode": "NOISE_FLOODING_MULTIPARTY",
                "physical_hosts": 1,
                "key_holder_processes": 3,
                "distinct_key_holder_pids": sorted(pids),
                "transport": "loopback mutual TLS 1.3",
                "full_joint_private_key_present": False,
                "singleton_manifest_released_shares": 0,
                "target_substitution_released_shares": 0,
                "homomorphic_modification_released_shares": 0,
                "authorized_partial_decryptions": len(partials),
                "threshold": KEY_HOLDER_THRESHOLD,
                "key_holders": KEY_HOLDERS,
                "decryption_set": HONEST_DECRYPTION_SET,
                "holder_outside_decryption_set_released": False,
                "additive_keys_deleted_after_resharing": True,
                "idempotent_retry_used_cached_partials": True,
                "restart_restored_key_and_cached_partial": True,
                "restored_key_rejects_different_predecessor": True,
                "recovered_vector": recovered,
                "keygen_seconds": keygen_seconds,
                "reshare_seconds": reshare_seconds,
                "roster_seconds": roster_seconds,
                "roster_fixed_before_honest_encryption": True,
                "client_encryption_seconds": encryption_seconds,
                "homomorphic_aggregation_seconds": aggregation_seconds,
                "authorization_qc_seconds": authorization_qc_seconds,
                "authorized_partial_and_network_seconds": partial_seconds,
                "fusion_seconds": fusion_seconds,
                "verification_manifest_seconds": verification_manifest_seconds,
                "beacon_commit_seconds": beacon_commit_seconds,
                "plaintext_candidate_seconds": plaintext_candidate_seconds,
                "beacon_reveal_seconds": beacon_reveal_seconds,
                "projection_response_seconds": projection_response_seconds,
                "projection_verify_seconds": projection_verify_seconds,
                "integrated_smoke_path_seconds": integrated_smoke_path_seconds,
                "postcommit_projections": P1_PROJECTIONS,
                "postcommit_modulus": P1_VERIFICATION_MODULUS,
                "postcommit_client_execution": "in-process benchmark clients",
                "postcommit_masking": (
                    "pairwise X25519 masks in the component experiment"
                ),
                "plaintext_candidate_bound_to_board": True,
                "postcommit_projection_verified": True,
                "wall_seconds": time.perf_counter() - started,
                "claim_boundary": "single-host multi-process research prototype",
                "status": "PASS",
            }
    finally:
        for process in processes:
            if process.poll() is None:
                process.terminate()
        for process in processes:
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
        for log in logs:
            if not log.closed:
                log.close()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-port", type=int, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    result = asyncio.run(exercise(args))
    (args.output_dir / "summary.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
