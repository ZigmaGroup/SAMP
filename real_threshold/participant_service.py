"""Independent persistent witness and commit-reveal participant service.

The service binds to an explicitly requested address. The local test
configuration uses loopback transport on a trusted host. TLS configuration
and key storage are supplied by the service launcher.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
from pathlib import Path
import secrets
import ssl
from typing import Any

from aiohttp import web
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat

from real_threshold.protocol import (
    Identity,
    ProtocolViolation,
    QuorumBoard,
    beacon_context,
    domain_hash,
)
from real_threshold.wire import (
    entry_from_wire,
    qc_from_wire,
    signature_to_wire,
)


class ParticipantService:
    def __init__(
        self,
        name: str,
        private_key_file: Path,
        registry_file: Path,
        state_file: Path,
        max_faulty: int,
    ) -> None:
        self.name = name
        private = Ed25519PrivateKey.from_private_bytes(private_key_file.read_bytes())
        self.identity = Identity(name, private)
        raw_registry = json.loads(registry_file.read_text(encoding="utf-8"))
        self.public_keys = {key: bytes.fromhex(value) for key, value in raw_registry.items()}
        expected = self.identity.public_key_bytes
        if self.public_keys.get(name) != expected:
            raise RuntimeError("registry public key does not match local private key")
        self.board = QuorumBoard(self.public_keys, max_faulty)
        self.state_file = state_file
        self.lock = asyncio.Lock()
        if state_file.exists():
            self.state = json.loads(state_file.read_text(encoding="utf-8"))
        else:
            self.state = {
                "head": bytes(32).hex(),
                "signed_slots": {},
                "beacon_seeds": {},
                "revealed_candidates": {},
            }
            self._persist()

    def _persist(self) -> None:
        self.state_file.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.state_file.with_suffix(self.state_file.suffix + ".tmp")
        encoded = json.dumps(self.state, sort_keys=True, separators=(",", ":")) + "\n"
        with temporary.open("w", encoding="utf-8") as handle:
            handle.write(encoded)
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(temporary, 0o600)
        os.replace(temporary, self.state_file)

    async def health(self, _request: web.Request) -> web.Response:
        return web.json_response(
            {
                "name": self.name,
                "public_key": self.identity.public_key_bytes.hex(),
                "head": self.state["head"],
            }
        )

    async def endorse(self, request: web.Request) -> web.Response:
        try:
            value = await request.json()
            entry = entry_from_wire(value)
            slot = f"{entry.round_id}:{entry.stage}"
            async with self.lock:
                existing = self.state["signed_slots"].get(slot)
                if existing is not None and existing != entry.digest.hex():
                    raise ProtocolViolation("witness refuses equivocation for this round and stage")
                if self.state["head"] != entry.previous_digest.hex():
                    raise ProtocolViolation("entry does not extend this witness's durable head")
                self.state["signed_slots"][slot] = entry.digest.hex()
                self.state["head"] = entry.digest.hex()
                self._persist()
                signature = self.identity.sign("SAMP-BOARD-WITNESS", entry.digest)
            return web.json_response(signature_to_wire(signature))
        except (ValueError, KeyError, ProtocolViolation) as error:
            return web.json_response({"error": str(error)}, status=409)

    async def commit(self, request: web.Request) -> web.Response:
        try:
            value = await request.json()
            if set(value) != {"context"}:
                raise ValueError("invalid beacon-commit request")
            context = bytes.fromhex(str(value["context"]))
            context_key = context.hex()
            async with self.lock:
                seed_hex = self.state["beacon_seeds"].get(context_key)
                if seed_hex is None:
                    seed = secrets.token_bytes(32)
                    self.state["beacon_seeds"][context_key] = seed.hex()
                    self._persist()
                else:
                    seed = bytes.fromhex(seed_hex)
                commitment = domain_hash("SAMP-BEACON-COMMITMENT", context, seed)
                signature = self.identity.sign("SAMP-BEACON-COMMIT", context + commitment)
            return web.json_response(
                {
                    "client_id": self.name,
                    "commitment": commitment.hex(),
                    "signature": signature_to_wire(signature),
                }
            )
        except (ValueError, KeyError) as error:
            return web.json_response({"error": str(error)}, status=400)

    async def reveal(self, request: web.Request) -> web.Response:
        try:
            value = await request.json()
            if set(value) != {"context", "candidate_qc"}:
                raise ValueError("invalid beacon-reveal request")
            context = bytes.fromhex(str(value["context"]))
            qc = qc_from_wire(value["candidate_qc"])
            self.board.verify(qc)
            if qc.entry.stage != "candidate":
                raise ProtocolViolation("beacon reveal requires a candidate QC")
            expected_context = beacon_context(qc.entry.round_id, qc.entry.previous_digest)
            if not secrets.compare_digest(context, expected_context):
                raise ProtocolViolation("beacon context is not bound to the candidate's manifest")
            context_key = context.hex()
            candidate_hex = qc.entry.digest.hex()
            async with self.lock:
                seed_hex = self.state["beacon_seeds"].get(context_key)
                if seed_hex is None:
                    raise ProtocolViolation("beacon reveal without durable commitment")
                previous_candidate = self.state["revealed_candidates"].get(context_key)
                if previous_candidate is not None and previous_candidate != candidate_hex:
                    raise ProtocolViolation("beacon seed already revealed for a different candidate")
                self.state["revealed_candidates"][context_key] = candidate_hex
                self._persist()
                seed = bytes.fromhex(seed_hex)
                signature = self.identity.sign(
                    "SAMP-BEACON-REVEAL", context + qc.entry.digest + seed
                )
            return web.json_response(
                {
                    "client_id": self.name,
                    "seed": seed.hex(),
                    "signature": signature_to_wire(signature),
                }
            )
        except (ValueError, KeyError, ProtocolViolation) as error:
            return web.json_response({"error": str(error)}, status=409)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--private-key-file", type=Path, required=True)
    parser.add_argument("--registry-file", type=Path, required=True)
    parser.add_argument("--state-file", type=Path, required=True)
    parser.add_argument("--max-faulty", type=int, required=True)
    parser.add_argument("--tls-cert-file", type=Path, required=True)
    parser.add_argument("--tls-key-file", type=Path, required=True)
    parser.add_argument("--client-ca-file", type=Path, required=True)
    args = parser.parse_args()

    service = ParticipantService(
        args.name,
        args.private_key_file,
        args.registry_file,
        args.state_file,
        args.max_faulty,
    )
    app = web.Application(client_max_size=64 * 1024 * 1024)
    app.router.add_get("/health", service.health)
    app.router.add_post("/endorse", service.endorse)
    app.router.add_post("/beacon/commit", service.commit)
    app.router.add_post("/beacon/reveal", service.reveal)
    tls = ssl.create_default_context(ssl.Purpose.CLIENT_AUTH)
    tls.load_cert_chain(args.tls_cert_file, args.tls_key_file)
    tls.load_verify_locations(cafile=args.client_ca_file)
    tls.verify_mode = ssl.CERT_REQUIRED
    tls.minimum_version = ssl.TLSVersion.TLSv1_3
    web.run_app(
        app, host=args.host, port=args.port, print=None, access_log=None, ssl_context=tls
    )


if __name__ == "__main__":
    main()
