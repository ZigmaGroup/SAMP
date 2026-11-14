"""Independent OpenFHE BFV key-holder service with a fail-closed release gate."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
from pathlib import Path
import secrets
import ssl
from typing import Any

from aiohttp import web
from openfhe import (
    BINARY,
    DeserializeCryptoContextString,
    DeserializePrivateKeyString,
    DeserializePublicKeyString,
    Serialize,
)

from real_threshold.bfv_frames import OpenFHEBFVBatchAdapter
from real_threshold.protocol import (
    AggregateReleaseGate,
    ProtocolViolation,
    QuorumBoard,
    domain_hash,
)
from real_threshold.wire import qc_from_wire, submission_from_wire


def atomic_write(path: Path, payload: bytes, mode: int = 0o600) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as handle:
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())
    os.chmod(temporary, mode)
    os.replace(temporary, path)


class BFVPartyService:
    def __init__(
        self,
        name: str,
        party_index: int,
        state_dir: Path,
        client_registry_file: Path,
        witness_registry_file: Path,
        max_faulty_witnesses: int,
    ) -> None:
        if party_index < 0:
            raise ValueError("party index must be non-negative")
        self.name = name
        self.party_index = party_index
        self.state_dir = state_dir
        self.state_dir.mkdir(parents=True, exist_ok=True)
        os.chmod(self.state_dir, 0o700)
        self.context_file = state_dir / "context.bin"
        self.private_key_file = state_dir / "private-key.bin"
        self.public_key_file = state_dir / "joined-public-key.bin"
        self.predecessor_file = state_dir / "predecessor-public-key.sha256"
        self.release_file = state_dir / "release-state.json"
        self.partial_dir = state_dir / "partials"
        self.partial_dir.mkdir(exist_ok=True)
        os.chmod(self.partial_dir, 0o700)

        self.client_public_keys = self._load_registry(client_registry_file)
        witness_public_keys = self._load_registry(witness_registry_file)
        self.board = QuorumBoard(witness_public_keys, max_faulty_witnesses)
        self.gate = AggregateReleaseGate(self.client_public_keys, self.board)
        self.lock = asyncio.Lock()
        self.context = None
        self.secret_key = None
        self.public_key = None
        self.adapter = None
        self.release_state = self._load_release_state()
        self._restore_keys_if_present()

    @staticmethod
    def _load_registry(path: Path) -> dict[str, bytes]:
        value = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(value, dict) or not value:
            raise ValueError(f"empty or invalid registry: {path}")
        result = {str(name): bytes.fromhex(str(key)) for name, key in value.items()}
        if any(len(key) != 32 for key in result.values()):
            raise ValueError(f"registry contains a non-Ed25519 public key: {path}")
        return result

    def _load_release_state(self) -> dict[str, Any]:
        if not self.release_file.exists():
            return {"rounds": {}}
        value = json.loads(self.release_file.read_text(encoding="utf-8"))
        if not isinstance(value, dict) or set(value) != {"rounds"}:
            raise ValueError("invalid durable BFV release state")
        return value

    def _persist_release_state(self) -> None:
        encoded = json.dumps(
            self.release_state, sort_keys=True, separators=(",", ":")
        ).encode("ascii") + b"\n"
        atomic_write(self.release_file, encoded)

    def _restore_keys_if_present(self) -> None:
        present = [
            self.context_file.exists(),
            self.private_key_file.exists(),
            self.public_key_file.exists(),
        ]
        if self.party_index > 0:
            present.append(self.predecessor_file.exists())
        if any(present) and not all(present):
            raise RuntimeError("incomplete BFV key-holder state")
        if all(present):
            self.context = DeserializeCryptoContextString(
                self.context_file.read_bytes(), BINARY
            )
            self.secret_key = DeserializePrivateKeyString(
                self.private_key_file.read_bytes(), BINARY
            )
            self.public_key = DeserializePublicKeyString(
                self.public_key_file.read_bytes(), BINARY
            )
            self.adapter = OpenFHEBFVBatchAdapter(self.context)

    @property
    def key_ready(self) -> bool:
        return all(
            value is not None
            for value in (self.context, self.secret_key, self.public_key, self.adapter)
        )

    async def health(self, _request: web.Request) -> web.Response:
        fingerprint = None
        if self.public_key_file.exists():
            fingerprint = hashlib.sha256(self.public_key_file.read_bytes()).hexdigest()[:16]
        return web.json_response(
            {
                "name": self.name,
                "party_index": self.party_index,
                "pid": os.getpid(),
                "key_ready": self.key_ready,
                "joined_public_key_fingerprint": fingerprint,
                "full_joint_private_key_present": False,
                "full_joint_private_key_constructed": False,
                "released_rounds": len(self.release_state["rounds"]),
            }
        )

    async def keygen(self, request: web.Request) -> web.Response:
        try:
            value = await request.json()
            expected = {"context"} if self.party_index == 0 else {"context", "previous_public_key"}
            if set(value) != expected:
                raise ValueError("invalid BFV key-generation request")
            context_bytes = bytes.fromhex(str(value["context"]))
            previous_bytes = (
                bytes.fromhex(str(value["previous_public_key"]))
                if self.party_index > 0
                else None
            )
            predecessor_digest = (
                hashlib.sha256(previous_bytes).hexdigest().encode("ascii")
                if previous_bytes is not None
                else None
            )
            async with self.lock:
                if self.key_ready:
                    if not secrets.compare_digest(self.context_file.read_bytes(), context_bytes):
                        raise ProtocolViolation("key holder refuses a second crypto context")
                    if self.party_index > 0 and not secrets.compare_digest(
                        self.predecessor_file.read_bytes().strip(), predecessor_digest
                    ):
                        raise ProtocolViolation(
                            "key holder refuses a different predecessor public key"
                        )
                    return web.json_response(
                        {"public_key": self.public_key_file.read_bytes().hex(), "restored": True}
                    )

                context = DeserializeCryptoContextString(context_bytes, BINARY)
                if self.party_index == 0:
                    key_pair = context.KeyGen()
                else:
                    previous = DeserializePublicKeyString(previous_bytes, BINARY)
                    key_pair = context.MultipartyKeyGen(previous)
                if not key_pair.good():
                    raise RuntimeError("OpenFHE multiparty key generation failed")
                private_bytes = bytes(Serialize(key_pair.secretKey, BINARY))
                public_bytes = bytes(Serialize(key_pair.publicKey, BINARY))
                atomic_write(self.context_file, context_bytes)
                atomic_write(self.private_key_file, private_bytes)
                atomic_write(self.public_key_file, public_bytes, mode=0o644)
                if predecessor_digest is not None:
                    atomic_write(self.predecessor_file, predecessor_digest + b"\n")
                self.context = context
                self.secret_key = key_pair.secretKey
                self.public_key = key_pair.publicKey
                self.adapter = OpenFHEBFVBatchAdapter(context)
            return web.json_response({"public_key": public_bytes.hex(), "restored": False})
        except (ValueError, KeyError, RuntimeError, ProtocolViolation) as error:
            return web.json_response({"error": str(error)}, status=409)

    def _validate_candidate_qc(self, manifest_qc, candidate_qc, candidate: bytes) -> None:
        self.board.verify(candidate_qc)
        if candidate_qc.entry.stage != "candidate":
            raise ProtocolViolation("partial decryption requires a candidate QC")
        if candidate_qc.entry.round_id != manifest_qc.entry.round_id:
            raise ProtocolViolation("candidate and manifest round mismatch")
        if candidate_qc.entry.previous_digest != manifest_qc.entry.digest:
            raise ProtocolViolation("candidate QC is not chained to the manifest QC")
        expected = {
            "manifest_digest": manifest_qc.entry.digest.hex(),
            "aggregate_ciphertext_digest": domain_hash(
                "SAMP-AGGREGATE-CIPHERTEXT", candidate
            ).hex(),
        }
        if candidate_qc.entry.payload != expected:
            raise ProtocolViolation("candidate QC does not bind the supplied aggregate")

    async def partial_decrypt(self, request: web.Request) -> web.Response:
        try:
            if not self.key_ready:
                raise ProtocolViolation("BFV key generation has not completed")
            value = await request.json()
            if set(value) != {"manifest_qc", "candidate_qc", "submissions", "candidate"}:
                raise ValueError("invalid BFV partial-decryption request")
            manifest_qc = qc_from_wire(value["manifest_qc"])
            candidate_qc = qc_from_wire(value["candidate_qc"])
            submissions = tuple(submission_from_wire(item) for item in value["submissions"])
            candidate = bytes.fromhex(str(value["candidate"]))
            if not candidate:
                raise ValueError("empty BFV candidate")
            submitted_clients = {item.client_id for item in submissions}
            required_clients = set(self.client_public_keys)
            if submitted_clients != required_clients:
                raise ProtocolViolation(
                    "manifest must contain the complete configured FL cohort"
                )

            self._validate_candidate_qc(manifest_qc, candidate_qc, candidate)
            authorization = self.gate.authorize(
                manifest_qc,
                submissions,
                candidate,
                self.adapter.aggregate_serialized,
            )
            round_key = str(manifest_qc.entry.round_id)
            candidate_digest = domain_hash("SAMP-AGGREGATE-CIPHERTEXT", candidate).hex()
            partial_path = self.partial_dir / f"round-{round_key}.bin"
            async with self.lock:
                previous = self.release_state["rounds"].get(round_key)
                if previous is not None:
                    if previous["candidate_digest"] != candidate_digest:
                        raise ProtocolViolation("key holder refuses a second candidate for this round")
                    if not partial_path.exists():
                        raise ProtocolViolation("durable release record has no cached partial")
                    partial = partial_path.read_bytes()
                    return web.json_response(
                        {
                            "party": self.name,
                            "partial": partial.hex(),
                            "authorization": authorization.hex(),
                            "cached": True,
                        }
                    )

                partial = self.adapter.partial_decrypt(
                    candidate, self.secret_key, lead=self.party_index == 0
                )
                atomic_write(partial_path, partial)
                self.release_state["rounds"][round_key] = {
                    "candidate_digest": candidate_digest,
                    "authorization": authorization.hex(),
                }
                self._persist_release_state()
            return web.json_response(
                {
                    "party": self.name,
                    "partial": partial.hex(),
                    "authorization": authorization.hex(),
                    "cached": False,
                }
            )
        except (ValueError, KeyError, RuntimeError, ProtocolViolation) as error:
            return web.json_response({"error": str(error)}, status=409)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True)
    parser.add_argument("--party-index", type=int, required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--state-dir", type=Path, required=True)
    parser.add_argument("--client-registry-file", type=Path, required=True)
    parser.add_argument("--witness-registry-file", type=Path, required=True)
    parser.add_argument("--max-faulty-witnesses", type=int, required=True)
    parser.add_argument("--tls-cert-file", type=Path, required=True)
    parser.add_argument("--tls-key-file", type=Path, required=True)
    parser.add_argument("--client-ca-file", type=Path, required=True)
    args = parser.parse_args()

    service = BFVPartyService(
        args.name,
        args.party_index,
        args.state_dir,
        args.client_registry_file,
        args.witness_registry_file,
        args.max_faulty_witnesses,
    )
    app = web.Application(client_max_size=1024 * 1024 * 1024)
    app.router.add_get("/health", service.health)
    app.router.add_post("/keygen", service.keygen)
    app.router.add_post("/partial-decrypt", service.partial_decrypt)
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
