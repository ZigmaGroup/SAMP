"""Multi-process network smoke for the durable board and random beacon."""

from __future__ import annotations

import argparse
import asyncio
from datetime import datetime, timedelta, timezone
import ipaddress
import json
import os
from pathlib import Path
import subprocess
import ssl
import sys
import time
from typing import Any

import aiohttp
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.x509.oid import ExtendedKeyUsageOID, NameOID
from cryptography.hazmat.primitives.serialization import (
    Encoding,
    NoEncryption,
    PrivateFormat,
    PublicFormat,
)

from real_threshold.protocol import (
    BoardEntry,
    QuorumBoard,
    QuorumCertificate,
    beacon_context,
    challenge_vectors,
    derive_beacon,
)
from real_threshold.state_machine import P1_PROJECTIONS, P1_VERIFICATION_MODULUS
from real_threshold.wire import (
    commitment_from_wire,
    entry_to_wire,
    qc_to_wire,
    reveal_from_wire,
    signature_from_wire,
)


async def post_json(session: aiohttp.ClientSession, url: str, payload: Any) -> tuple[int, Any]:
    async with session.post(url, json=payload) as response:
        return response.status, await response.json()


async def wait_ready(session: aiohttp.ClientSession, urls: list[str]) -> None:
    deadline = time.monotonic() + 20
    pending = set(urls)
    while pending and time.monotonic() < deadline:
        for url in list(pending):
            try:
                async with session.get(url + "/health") as response:
                    if response.status == 200:
                        pending.remove(url)
            except aiohttp.ClientError:
                pass
        if pending:
            await asyncio.sleep(0.1)
    if pending:
        raise RuntimeError(f"participant services did not become ready: {sorted(pending)}")


def write_private_pem(path: Path, key) -> None:
    path.write_bytes(
        key.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.TraditionalOpenSSL,
            serialization.NoEncryption(),
        )
    )
    os.chmod(path, 0o600)


def generate_tls_material(base: Path, names: list[str]) -> dict[str, Path]:
    tls_dir = base / "tls"
    tls_dir.mkdir()
    now = datetime.now(timezone.utc)
    ca_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    ca_name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "SAMP remote smoke CA")])
    ca_cert = (
        x509.CertificateBuilder()
        .subject_name(ca_name)
        .issuer_name(ca_name)
        .public_key(ca_key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - timedelta(minutes=1))
        .not_valid_after(now + timedelta(days=7))
        .add_extension(x509.BasicConstraints(ca=True, path_length=0), critical=True)
        .sign(ca_key, hashes.SHA256())
    )
    ca_path = tls_dir / "ca.pem"
    ca_path.write_bytes(ca_cert.public_bytes(serialization.Encoding.PEM))

    def issue(common_name: str, extended_usage, server: bool) -> tuple[Path, Path]:
        key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
        subject = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, common_name)])
        builder = (
            x509.CertificateBuilder()
            .subject_name(subject)
            .issuer_name(ca_name)
            .public_key(key.public_key())
            .serial_number(x509.random_serial_number())
            .not_valid_before(now - timedelta(minutes=1))
            .not_valid_after(now + timedelta(days=2))
            .add_extension(x509.BasicConstraints(ca=False, path_length=None), critical=True)
            .add_extension(x509.ExtendedKeyUsage([extended_usage]), critical=False)
        )
        if server:
            builder = builder.add_extension(
                x509.SubjectAlternativeName([x509.IPAddress(ipaddress.ip_address("127.0.0.1"))]),
                critical=False,
            )
        certificate = builder.sign(ca_key, hashes.SHA256())
        key_path = tls_dir / f"{common_name}.key.pem"
        cert_path = tls_dir / f"{common_name}.cert.pem"
        write_private_pem(key_path, key)
        cert_path.write_bytes(certificate.public_bytes(serialization.Encoding.PEM))
        return cert_path, key_path

    client_cert, client_key = issue("coordinator", ExtendedKeyUsageOID.CLIENT_AUTH, False)
    result = {"ca": ca_path, "client_cert": client_cert, "client_key": client_key}
    for name in names:
        cert, key = issue(name, ExtendedKeyUsageOID.SERVER_AUTH, True)
        result[f"{name}_cert"] = cert
        result[f"{name}_key"] = key
    return result


def bootstrap(base: Path, count: int) -> tuple[Path, dict[str, bytes]]:
    base.mkdir(parents=True, exist_ok=False)
    key_dir = base / "keys"
    state_dir = base / "state"
    log_dir = base / "logs"
    for directory in (key_dir, state_dir, log_dir):
        directory.mkdir()
    registry: dict[str, str] = {}
    public_keys: dict[str, bytes] = {}
    for index in range(count):
        name = f"p{index}"
        private = Ed25519PrivateKey.generate()
        private_bytes = private.private_bytes(Encoding.Raw, PrivateFormat.Raw, NoEncryption())
        key_path = key_dir / f"{name}.key"
        key_path.write_bytes(private_bytes)
        os.chmod(key_path, 0o600)
        public = private.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw)
        registry[name] = public.hex()
        public_keys[name] = public
    registry_path = base / "registry.json"
    registry_path.write_text(json.dumps(registry, sort_keys=True) + "\n", encoding="utf-8")
    return registry_path, public_keys


def launch_one(base: Path, registry: Path, tls_files: dict[str, Path], name: str, port: int, max_faulty: int):
    log = (base / "logs" / f"{name}.log").open("ab")
    command = [
        sys.executable,
        "-m", "real_threshold.participant_service",
        "--name", name,
        "--port", str(port),
        "--private-key-file", str(base / "keys" / f"{name}.key"),
        "--registry-file", str(registry),
        "--state-file", str(base / "state" / f"{name}.json"),
        "--max-faulty", str(max_faulty),
        "--tls-cert-file", str(tls_files[f"{name}_cert"]),
        "--tls-key-file", str(tls_files[f"{name}_key"]),
        "--client-ca-file", str(tls_files["ca"]),
    ]
    process = subprocess.Popen(command, cwd=Path(__file__).parent.parent, stdout=log, stderr=subprocess.STDOUT)
    return process, log


async def exercise(args: argparse.Namespace) -> dict[str, Any]:
    count = 4
    max_faulty = 1
    quorum = 3
    registry, public_keys = bootstrap(args.output_dir, count)
    names = [f"p{index}" for index in range(count)]
    tls_files = generate_tls_material(args.output_dir, names)
    ports = [args.base_port + index for index in range(count)]
    urls = [f"https://127.0.0.1:{port}" for port in ports]
    processes = []
    logs = []
    for name, port in zip(names, ports):
        process, log = launch_one(args.output_dir, registry, tls_files, name, port, max_faulty)
        processes.append(process)
        logs.append(log)

    timings: dict[str, float] = {}
    try:
        client_tls = ssl.create_default_context(ssl.Purpose.SERVER_AUTH, cafile=tls_files["ca"])
        client_tls.load_cert_chain(tls_files["client_cert"], tls_files["client_key"])
        client_tls.minimum_version = ssl.TLSVersion.TLSv1_3
        connector = aiohttp.TCPConnector(ssl=client_tls)
        async with aiohttp.ClientSession(
            timeout=aiohttp.ClientTimeout(total=30), connector=connector
        ) as session:
            await wait_ready(session, urls)

            unauthenticated_rejected = False
            unauthenticated_tls = ssl.create_default_context(
                ssl.Purpose.SERVER_AUTH, cafile=tls_files["ca"]
            )
            unauthenticated_tls.minimum_version = ssl.TLSVersion.TLSv1_3
            try:
                async with aiohttp.ClientSession(
                    timeout=aiohttp.ClientTimeout(total=5),
                    connector=aiohttp.TCPConnector(ssl=unauthenticated_tls),
                ) as unauthenticated_session:
                    async with unauthenticated_session.get(urls[0] + "/health") as response:
                        unauthenticated_rejected = response.status != 200
            except aiohttp.ClientError:
                unauthenticated_rejected = True
            if not unauthenticated_rejected:
                raise AssertionError("participant accepted a TLS client without a certificate")

            board = QuorumBoard(public_keys, max_faulty)

            manifest = BoardEntry(1, "manifest", bytes(32), [{"client": name} for name in names])
            started = time.perf_counter()
            responses = await asyncio.gather(
                *(post_json(session, url + "/endorse", entry_to_wire(manifest)) for url in urls)
            )
            timings["manifest_qc_seconds"] = time.perf_counter() - started
            endorsements = tuple(signature_from_wire(body) for status, body in responses if status == 200)
            manifest_qc = QuorumCertificate(manifest, endorsements)
            board.verify(manifest_qc)
            if len(endorsements) < quorum:
                raise AssertionError("manifest did not obtain a quorum")

            context = beacon_context(1, manifest.digest)
            started = time.perf_counter()
            commit_responses = await asyncio.gather(
                *(post_json(session, url + "/beacon/commit", {"context": context.hex()}) for url in urls)
            )
            timings["beacon_commit_seconds"] = time.perf_counter() - started
            commitments = [commitment_from_wire(body) for status, body in commit_responses if status == 200]
            if len(commitments) != count:
                raise AssertionError("not every retained participant committed")

            candidate = BoardEntry(
                1,
                "candidate",
                manifest.digest,
                {
                    "manifest_digest": manifest.digest.hex(),
                    "aggregate_ciphertext_digest": "a5" * 32,
                },
            )
            started = time.perf_counter()
            candidate_responses = await asyncio.gather(
                *(post_json(session, url + "/endorse", entry_to_wire(candidate)) for url in urls)
            )
            timings["candidate_qc_seconds"] = time.perf_counter() - started
            candidate_endorsements = tuple(
                signature_from_wire(body) for status, body in candidate_responses if status == 200
            )
            candidate_qc = QuorumCertificate(candidate, candidate_endorsements)
            board.verify(candidate_qc)

            started = time.perf_counter()
            reveal_responses = await asyncio.gather(
                *(
                    post_json(
                        session,
                        url + "/beacon/reveal",
                        {"context": context.hex(), "candidate_qc": qc_to_wire(candidate_qc)},
                    )
                    for url in urls
                )
            )
            timings["beacon_reveal_seconds"] = time.perf_counter() - started
            reveals = [reveal_from_wire(body) for status, body in reveal_responses if status == 200]
            beacon = derive_beacon(
                public_keys,
                board,
                context,
                candidate_qc,
                commitments,
                reveals,
                names,
            )
            vectors = challenge_vectors(
                beacon, projections=P1_PROJECTIONS, dimension=8, modulus=P1_VERIFICATION_MODULUS
            )
            if len(vectors) != P1_PROJECTIONS or any(len(vector) != 8 for vector in vectors):
                raise AssertionError("post-commit challenges have the wrong shape")

            # A second view for the same slot cannot collect a QC.
            conflict = BoardEntry(1, "manifest", bytes(32), [{"view": "conflict"}])
            conflict_results = await asyncio.gather(
                *(post_json(session, url + "/endorse", entry_to_wire(conflict)) for url in urls)
            )
            conflict_signatures = sum(status == 200 for status, _ in conflict_results)
            if conflict_signatures >= quorum:
                raise AssertionError("conflicting manifest obtained a quorum")

            # Restart one process and verify durable anti-equivocation survives.
            processes[0].terminate()
            processes[0].wait(timeout=10)
            logs[0].close()
            processes[0], logs[0] = launch_one(args.output_dir, registry, tls_files, names[0], ports[0], max_faulty)
            await wait_ready(session, [urls[0]])
            status, _ = await post_json(session, urls[0] + "/endorse", entry_to_wire(conflict))
            if status == 200:
                raise AssertionError("restarted witness forgot its signed slot")

            return {
                "participants": count,
                "max_faulty_witnesses": max_faulty,
                "quorum": quorum,
                "transport": "loopback mutual TLS 1.3",
                "client_certificate_required": True,
                "unauthenticated_tls_client_rejected": unauthenticated_rejected,
                "durable_state": True,
                "conflicting_manifest_signatures": conflict_signatures,
                "restart_preserved_anti_equivocation": True,
                "beacon_contributors": len(reveals),
                "challenge_modulus_bits": P1_VERIFICATION_MODULUS.bit_length(),
                "challenge_projections": P1_PROJECTIONS,
                **timings,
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
    (args.output_dir / "summary.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
