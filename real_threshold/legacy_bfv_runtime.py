"""Opt-in bridge from the legacy FL processes to release-gated BFV services."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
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
from cryptography.hazmat.primitives.serialization import (
    Encoding,
    NoEncryption,
    PrivateFormat,
)
from openfhe import (
    BINARY,
    CCParamsBFVRNS,
    DeserializeCryptoContextString,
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
from real_threshold.bfv_resharing import provision_holders, write_holder_keys
from real_threshold.network_protocol_smoke import generate_tls_material, wait_ready
from real_threshold.protocol import (
    BoardEntry,
    Identity,
    QuorumBoard,
    QuorumCertificate,
    domain_hash,
    make_submission,
)
from real_threshold.wire import (
    entry_to_wire,
    qc_to_wire,
    signature_from_wire,
    submission_from_wire,
    submission_to_wire,
)


PLAINTEXT_MODULUS = 1032193
BATCH_SIZE = 8192
KEY_HOLDERS = 3
WITNESSES = 4
MAX_FAULTY_WITNESSES = 1
# Key holders reshare their n-of-n key generation t-of-n (t = 2 of 3); the
# bridge fixes S = all key holders in every candidate entry.
# n_min = t - 1 + h_min.
THRESHOLD = 2
MIN_HONEST = 2
MIN_ACTIVE_CLIENTS = THRESHOLD - 1 + MIN_HONEST


async def _post_json(
    session: aiohttp.ClientSession, url: str, payload: Any
) -> tuple[int, Any]:
    try:
        async with session.post(url, json=payload) as response:
            return response.status, await response.json()
    except aiohttp.ClientError as error:
        return 599, {"error": str(error)}


def _write_identity(path: Path, name: str) -> tuple[Identity, str]:
    private = Ed25519PrivateKey.generate()
    raw = private.private_bytes(Encoding.Raw, PrivateFormat.Raw, NoEncryption())
    path.write_bytes(raw)
    os.chmod(path, 0o600)
    identity = Identity(name, private)
    return identity, identity.public_key_bytes.hex()


def _make_context():
    parameters = CCParamsBFVRNS()
    parameters.SetPlaintextModulus(PLAINTEXT_MODULUS)
    parameters.SetBatchSize(BATCH_SIZE)
    parameters.SetMultiplicativeDepth(0)
    parameters.SetSecurityLevel(HEStd_128_classic)
    parameters.SetMultipartyMode(NOISE_FLOODING_MULTIPARTY)
    parameters.SetThresholdNumOfParties(KEY_HOLDERS)
    context = GenCryptoContext(parameters)
    context.Enable(PKE)
    context.Enable(LEVELEDSHE)
    context.Enable(MULTIPARTY)
    return context


@dataclass
class ServiceProcess:
    process: subprocess.Popen
    log: Any


class BFVRuntimeSupervisor:
    """Launcher-owned processes; the server receives only public/runtime configuration."""

    def __init__(self, output_dir: Path, base_port: int, num_clients: int, quan_bits: int):
        self.output_dir = output_dir
        self.base_port = base_port
        self.num_clients = num_clients
        self.quan_bits = quan_bits
        self.services: list[ServiceProcess] = []
        self.config: dict[str, Any] | None = None

    def _launch(self, command: list[str], log_name: str) -> None:
        log = (self.output_dir / "logs" / log_name).open("ab")
        process = subprocess.Popen(
            command,
            cwd=Path(__file__).parent.parent,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
        self.services.append(ServiceProcess(process, log))

    def _client_tls_config(self, tls_files: dict[str, Path]) -> dict[str, str]:
        return {
            "ca": str(tls_files["ca"]),
            "client_cert": str(tls_files["client_cert"]),
            "client_key": str(tls_files["client_key"]),
        }

    async def _provision_keys(
        self, urls: list[str], tls_files: dict[str, Path], context_bytes: bytes
    ) -> bytes:
        tls = ssl.create_default_context(ssl.Purpose.SERVER_AUTH, cafile=tls_files["ca"])
        tls.load_cert_chain(tls_files["client_cert"], tls_files["client_key"])
        tls.minimum_version = ssl.TLSVersion.TLSv1_3
        async with aiohttp.ClientSession(
            timeout=aiohttp.ClientTimeout(total=120),
            connector=aiohttp.TCPConnector(ssl=tls),
        ) as session:
            await wait_ready(session, urls)

            async def post(url, path, payload):
                return await _post_json(session, url + path, payload)

            joined_public, _ = await provision_holders(post, urls, context_bytes)
            return joined_public

    def start(self) -> dict[str, Any]:
        if self.num_clients < MIN_ACTIVE_CLIENTS:
            raise ValueError(
                "real BFV runtime needs at least n_min = t - 1 + h_min = "
                f"{MIN_ACTIVE_CLIENTS} FL clients"
            )
        maximum_sum = self.num_clients * ((1 << (self.quan_bits - 1)) - 1)
        if maximum_sum >= PLAINTEXT_MODULUS // 2:
            raise ValueError(
                "BFV plaintext modulus cannot represent the worst-case signed client sum"
            )
        self.output_dir.mkdir(parents=True, exist_ok=False)
        for name in ("logs", "client-keys", "witness-keys", "state", "public"):
            path = self.output_dir / name
            path.mkdir()
            if name in {"client-keys", "witness-keys", "state"}:
                os.chmod(path, 0o700)

        client_registry: dict[str, str] = {}
        client_key_files: list[str] = []
        for index in range(self.num_clients):
            path = self.output_dir / "client-keys" / f"c{index}.key"
            _, public = _write_identity(path, f"c{index}")
            client_registry[f"c{index}"] = public
            client_key_files.append(str(path))
        client_registry_file = self.output_dir / "client-registry.json"
        client_registry_file.write_text(
            json.dumps(client_registry, sort_keys=True) + "\n", encoding="utf-8"
        )

        witness_registry: dict[str, str] = {}
        for index in range(WITNESSES):
            path = self.output_dir / "witness-keys" / f"w{index}.key"
            _, public = _write_identity(path, f"w{index}")
            witness_registry[f"w{index}"] = public
        witness_registry_file = self.output_dir / "witness-registry.json"
        witness_registry_file.write_text(
            json.dumps(witness_registry, sort_keys=True) + "\n", encoding="utf-8"
        )

        witness_names = [f"w{index}" for index in range(WITNESSES)]
        holder_names = [f"bfv{index}" for index in range(KEY_HOLDERS)]
        holder_registry_file, holder_key_files = write_holder_keys(
            self.output_dir / "holder-keys", holder_names
        )
        tls_files = generate_tls_material(
            self.output_dir, witness_names + holder_names
        )
        witness_urls = [
            f"https://127.0.0.1:{self.base_port + index}" for index in range(WITNESSES)
        ]
        holder_urls = [
            f"https://127.0.0.1:{self.base_port + WITNESSES + index}"
            for index in range(KEY_HOLDERS)
        ]

        for index, name in enumerate(witness_names):
            command = [
                sys.executable,
                "-m",
                "real_threshold.participant_service",
                "--name",
                name,
                "--port",
                str(self.base_port + index),
                "--private-key-file",
                str(self.output_dir / "witness-keys" / f"{name}.key"),
                "--registry-file",
                str(witness_registry_file),
                "--state-file",
                str(self.output_dir / "state" / f"{name}.json"),
                "--max-faulty",
                str(MAX_FAULTY_WITNESSES),
                "--tls-cert-file",
                str(tls_files[f"{name}_cert"]),
                "--tls-key-file",
                str(tls_files[f"{name}_key"]),
                "--client-ca-file",
                str(tls_files["ca"]),
            ]
            self._launch(command, f"{name}.log")

        for index, name in enumerate(holder_names):
            command = [
                sys.executable,
                "-m",
                "real_threshold.bfv_party_service",
                "--name",
                name,
                "--party-index",
                str(index),
                "--port",
                str(self.base_port + WITNESSES + index),
                "--state-dir",
                str(self.output_dir / "state" / name),
                "--client-registry-file",
                str(client_registry_file),
                "--witness-registry-file",
                str(witness_registry_file),
                "--max-faulty-witnesses",
                str(MAX_FAULTY_WITNESSES),
                "--threshold",
                str(THRESHOLD),
                "--min-honest",
                str(MIN_HONEST),
                "--holder-registry-file",
                str(holder_registry_file),
                "--holder-key-file",
                str(holder_key_files[name]),
                "--tls-cert-file",
                str(tls_files[f"{name}_cert"]),
                "--tls-key-file",
                str(tls_files[f"{name}_key"]),
                "--client-ca-file",
                str(tls_files["ca"]),
            ]
            self._launch(command, f"{name}.log")

        try:
            context = _make_context()
            context_bytes = bytes(Serialize(context, BINARY))
            joined_public = asyncio.run(
                self._provision_keys(holder_urls, tls_files, context_bytes)
            )
            context_file = self.output_dir / "public" / "context.bin"
            public_key_file = self.output_dir / "public" / "joined-public-key.bin"
            context_file.write_bytes(context_bytes)
            public_key_file.write_bytes(joined_public)
            self.config = {
                "mode": "single-host-multiprocess-openfhe-bfv",
                "context_file": str(context_file),
                "public_key_file": str(public_key_file),
                "client_key_files": client_key_files,
                "client_registry_file": str(client_registry_file),
                "witness_registry_file": str(witness_registry_file),
                "witness_urls": witness_urls,
                "key_holder_urls": holder_urls,
                "key_holder_names": holder_names,
                "decryption_set": holder_names,
                "threshold": THRESHOLD,
                "tls": self._client_tls_config(tls_files),
                "batch_size": BATCH_SIZE,
                "plaintext_modulus": PLAINTEXT_MODULUS,
                "key_holder_processes": KEY_HOLDERS,
                "witness_processes": WITNESSES,
                "max_faulty_witnesses": MAX_FAULTY_WITNESSES,
                "run_dir": str(self.output_dir),
            }
            (self.output_dir / "runtime-public.json").write_text(
                json.dumps(
                    {key: value for key, value in self.config.items() if key != "client_key_files"},
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )
            return dict(self.config)
        except Exception:
            self.stop()
            raise

    def stop(self) -> None:
        for item in self.services:
            if item.process.poll() is None:
                item.process.terminate()
        for item in self.services:
            try:
                item.process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                item.process.kill()
            if not item.log.closed:
                item.log.close()
        self.services.clear()


def split_process_runtime(
    config: dict[str, Any], num_clients: int
) -> tuple[dict[str, Any], tuple[dict[str, Any], ...]]:
    """Return one key-free server config and one single-key config per FL client."""
    private_files = tuple(config.get("client_key_files", ()))
    if num_clients < 1 or len(private_files) != num_clients:
        raise ValueError("real BFV runtime has an invalid client-key assignment")
    public = {
        key: value for key, value in config.items() if key != "client_key_files"
    }
    clients = []
    for private_file in private_files:
        client = dict(public)
        client["client_key_file"] = str(private_file)
        clients.append(client)
    return public, tuple(clients)


def load_public_runtime(config: dict[str, Any]):
    context = DeserializeCryptoContextString(Path(config["context_file"]).read_bytes(), BINARY)
    public_key = DeserializePublicKeyString(Path(config["public_key_file"]).read_bytes(), BINARY)
    return context, public_key, OpenFHEBFVBatchAdapter(context)


def encrypt_client_vector(
    config: dict[str, Any], client_index: int, round_id: int, values: list[int]
) -> tuple[dict[str, Any], tuple[int, ...], float]:
    context, public_key, adapter = load_public_runtime(config)
    private = Ed25519PrivateKey.from_private_bytes(
        Path(config["client_key_file"]).read_bytes()
    )
    identity = Identity(f"c{client_index}", private)
    started = time.perf_counter()
    ciphertext, lengths = adapter.encrypt_vector(
        public_key, values, int(config["batch_size"])
    )
    submission = make_submission(round_id, identity, ciphertext)
    return submission_to_wire(submission), lengths, time.perf_counter() - started


class BFVLegacyRoundCoordinator:
    def __init__(self, config: dict[str, Any]):
        self.config = config
        witness_registry = json.loads(
            Path(config["witness_registry_file"]).read_text(encoding="utf-8")
        )
        self.board = QuorumBoard(
            {name: bytes.fromhex(value) for name, value in witness_registry.items()},
            int(config["max_faulty_witnesses"]),
        )

    def _tls(self) -> ssl.SSLContext:
        value = self.config["tls"]
        tls = ssl.create_default_context(ssl.Purpose.SERVER_AUTH, cafile=value["ca"])
        tls.load_cert_chain(value["client_cert"], value["client_key"])
        tls.minimum_version = ssl.TLSVersion.TLSv1_3
        return tls

    async def _certify(
        self, session: aiohttp.ClientSession, entry: BoardEntry
    ) -> QuorumCertificate:
        responses = await asyncio.gather(
            *(
                _post_json(session, url + "/endorse", entry_to_wire(entry))
                for url in self.config["witness_urls"]
            )
        )
        endorsements = tuple(
            signature_from_wire(body)
            for status, body in responses
            if status == 200
        )
        qc = QuorumCertificate(entry, endorsements)
        self.board.verify(qc)
        self.board.head = entry.digest
        return qc

    async def _run_async(
        self,
        round_id: int,
        submission_wires: list[dict[str, Any]],
        chunk_lengths: tuple[int, ...],
    ) -> tuple[list[int], dict[str, Any]]:
        submissions = [submission_from_wire(value) for value in submission_wires]
        if any(item.round_id != round_id for item in submissions):
            raise ValueError("legacy BFV submission round mismatch")
        _, _, adapter = load_public_runtime(self.config)
        ordered = sorted(submissions, key=lambda item: item.client_id)
        candidate = adapter.aggregate_serialized([item.ciphertext for item in ordered])
        manifest_payload = [
            {"client": item.client_id, "submission_digest": item.digest.hex()}
            for item in ordered
        ]
        holder_urls = dict(zip(self.config["key_holder_names"], self.config["key_holder_urls"]))
        decryption_set = list(self.config["decryption_set"])
        tls = self._tls()
        async with aiohttp.ClientSession(
            timeout=aiohttp.ClientTimeout(total=600),
            connector=aiohttp.TCPConnector(ssl=tls),
        ) as session:
            manifest_entry = self.board.proposal(round_id, "manifest", manifest_payload)
            manifest_qc = await self._certify(session, manifest_entry)
            candidate_entry = self.board.proposal(
                round_id,
                "candidate",
                {
                    "manifest_digest": manifest_entry.digest.hex(),
                    "aggregate_ciphertext_digest": domain_hash(
                        "SAMP-AGGREGATE-CIPHERTEXT", candidate
                    ).hex(),
                    "decryption_set": decryption_set,
                },
            )
            candidate_qc = await self._certify(session, candidate_entry)
            request = {
                "manifest_qc": qc_to_wire(manifest_qc),
                "candidate_qc": qc_to_wire(candidate_qc),
                "submissions": submission_wires,
                "candidate": candidate.hex(),
                "decryption_set": decryption_set,
            }
            started = time.perf_counter()
            responses = await asyncio.gather(
                *(
                    _post_json(session, holder_urls[name] + "/partial-decrypt", request)
                    for name in decryption_set
                )
            )
            service_seconds = time.perf_counter() - started
        failures = [body for status, body in responses if status != 200]
        if failures:
            raise RuntimeError(f"BFV key-holder release failed: {failures}")
        partials = [bytes.fromhex(body["partial"]) for _, body in responses]
        recovered = adapter.fuse(partials, chunk_lengths)
        return recovered, {
            "candidate_bytes": len(candidate),
            "partial_bytes": sum(len(item) for item in partials),
            "key_holder_service_seconds": service_seconds,
            "released_parties": len(partials),
            "manifest_digest": manifest_entry.digest.hex(),
            "candidate_digest": candidate_entry.digest.hex(),
        }

    def run_round(
        self,
        round_id: int,
        submission_wires: list[dict[str, Any]],
        chunk_lengths: tuple[int, ...],
    ) -> tuple[list[int], dict[str, Any]]:
        return asyncio.run(self._run_async(round_id, submission_wires, chunk_lengths))
