"""Independent OpenFHE BFV key-holder service with a fail-closed release gate.

Key generation is the chained n-of-n additive OpenFHE multiparty protocol.
Afterwards every holder reshares its additive secret t-of-n (Shamir, through
``real_threshold.bfv_shamir``): ``/reshare-out`` returns its shares sealed for
each other holder (``real_threshold.bfv_resharing``), ``/reshare-in`` opens the
shares relayed to it, stores the sum s_j as its only secret, and deletes the
additive secret. A partial decryption is released only for a decryption set
S fixed in the certified candidate entry and bound into the authorization:
the holder must be in S, scales s_j by lambda_j^S, and the smallest member of
S produces the lead partial.
"""

from __future__ import annotations

import argparse
import asyncio
import dataclasses
import hashlib
import json
import os
from pathlib import Path
import secrets
import ssl
from typing import Any

from aiohttp import web
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat
from openfhe import (
    BINARY,
    DeserializeCryptoContextString,
    DeserializePrivateKeyString,
    DeserializePublicKeyString,
    Serialize,
)

from real_threshold import bfv_shamir
from real_threshold.bfv_frames import OpenFHEBFVBatchAdapter
from real_threshold.bfv_resharing import (
    ReshareContext,
    load_holder_registry,
    load_x25519_private_key,
    open_share,
    ordered_holders,
    pair_key,
    public_bytes,
    seal_share,
)
from real_threshold.decryption_release_log import DecryptionReleaseLog
from real_threshold.protocol import (
    AggregateReleaseGate,
    Identity,
    ProtocolViolation,
    QuorumBoard,
    canonical_json,
    domain_hash,
)
from real_threshold.state_machine import (
    DECRYPTION_SET_STAGES,
    PartialDecryptionRecord,
)
from real_threshold.state_machine_adapters import (
    Ed25519StateMachineBackend,
    QuorumStageCertifier,
)
from real_threshold.state_machine_wire import machine_from_wire, record_to_wire
from real_threshold.wire import qc_from_wire, submission_from_wire

# The partial decryption carries no NIZK in this prototype (see SECURITY_STATUS).
PARTIAL_DECRYPTION_NO_PROOF = b"SAMP-BFV-PARTIAL-NO-PROOF-V1"


DECRYPTION_AUTHORIZATION_DOMAIN = "SAMP-BFV-DECRYPTION-AUTHORIZATION-V1"


def decryption_set_authorization(authorization: bytes, decryption_set: list[str]) -> bytes:
    """Bind the fixed decryption set S into the release authorization."""

    return domain_hash(
        DECRYPTION_AUTHORIZATION_DOMAIN, authorization, canonical_json(decryption_set)
    )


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
        threshold: int,
        min_honest: int,
        holder_registry_file: Path,
        holder_key_file: Path,
        signing_key_file: Path | None = None,
    ) -> None:
        if party_index < 0:
            raise ValueError("party index must be non-negative")
        if not isinstance(threshold, int) or isinstance(threshold, bool) or threshold < 1:
            raise ValueError("threshold t must be a positive integer")
        # h_min >= 2: with one honest update, t-1 colluding clients could
        # subtract their own inputs from the released sum and recover it.
        if not isinstance(min_honest, int) or isinstance(min_honest, bool) or min_honest < 2:
            raise ValueError("min_honest (h_min) must be an integer >= 2")
        self.threshold = threshold
        self.min_honest = min_honest
        self.n_min = threshold - 1 + min_honest
        self.name = name
        self.party_index = party_index
        self.holders = load_holder_registry(holder_registry_file)
        own = self.holders.get(name)
        if own is None or own.index != party_index:
            raise ValueError("holder registry does not list this holder at its index")
        self.x25519 = load_x25519_private_key(holder_key_file)
        if public_bytes(self.x25519) != own.x25519_public_key:
            raise ValueError("holder X25519 key does not match the holder registry")
        if threshold > len(self.holders):
            raise ValueError("threshold t exceeds the number of key holders n")
        self.holder_order = [entry.name for entry in ordered_holders(self.holders)]
        self.state_dir = state_dir
        self.state_dir.mkdir(parents=True, exist_ok=True)
        os.chmod(self.state_dir, 0o700)
        self.context_file = state_dir / "context.bin"
        self.private_key_file = state_dir / "private-key.bin"  # additive, until resharing
        self.reshare_out_file = state_dir / "reshare-out.json"
        self.reshare_own_file = state_dir / "reshare-own.bin"
        self.share_file = state_dir / "shamir-share.bin"
        self.share_meta_file = state_dir / "shamir-share.json"
        self.public_key_file = state_dir / "joined-public-key.bin"
        self.predecessor_file = state_dir / "predecessor-public-key.sha256"
        # One release log per holder share, shared by both release endpoints.
        self.release_log_file = state_dir / "release-log.json"
        self.legacy_release_file = state_dir / "release-state.json"
        self.partial_dir = state_dir / "partials"
        self.partial_dir.mkdir(exist_ok=True)
        os.chmod(self.partial_dir, 0o700)

        self.client_public_keys = self._load_registry(client_registry_file)
        if self.n_min > len(self.client_public_keys):
            raise ValueError("n_min = t - 1 + h_min exceeds the configured FL cohort")
        witness_public_keys = self._load_registry(witness_registry_file)
        self.witness_public_keys = witness_public_keys
        self.max_faulty_witnesses = max_faulty_witnesses
        self.board = QuorumBoard(witness_public_keys, max_faulty_witnesses)
        # Ed25519 identity for signing state-machine partial-decryption records;
        # it must be this holder's key in the client registry.
        self.identity = None
        if signing_key_file is not None:
            private = Ed25519PrivateKey.from_private_bytes(Path(signing_key_file).read_bytes())
            public = private.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw)
            if self.client_public_keys.get(name) != public:
                raise ValueError("holder signing key does not match the client registry")
            self.identity = Identity(name, private)
        self.gate = AggregateReleaseGate(self.client_public_keys, self.board)
        self.lock = asyncio.Lock()
        self.context = None
        self.secret_key = None  # additive key bytes before resharing
        self.share = None  # serialized Shamir share s_j after resharing
        self.public_key = None
        self.adapter = None
        self.release_log = DecryptionReleaseLog(self.release_log_file)
        self._migrate_legacy_release_state()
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

    def _migrate_legacy_release_state(self) -> None:
        """Fold a pre-shared-log ``release-state.json`` into the release log.

        Earlier versions kept the ``/partial-decrypt`` record in its own file.
        Its entries are recorded in the shared log first, then the old file
        is renamed, so a crash in between only repeats idempotent records.
        """

        if not self.legacy_release_file.exists():
            return
        value = json.loads(self.legacy_release_file.read_text(encoding="utf-8"))
        if not isinstance(value, dict) or set(value) != {"rounds"}:
            raise ValueError("invalid durable BFV release state")
        for round_key, entry in sorted(value["rounds"].items()):
            self.release_log.record(
                int(round_key),
                bytes.fromhex(entry["candidate_digest"]),
                list(entry["decryption_set"]),
                bytes.fromhex(entry["authorization"]),
            )
        os.replace(
            self.legacy_release_file,
            self.legacy_release_file.with_name("release-state.json.migrated"),
        )

    def _restore_keys_if_present(self) -> None:
        present = [self.context_file.exists(), self.public_key_file.exists()]
        if self.party_index > 0:
            present.append(self.predecessor_file.exists())
        if any(present) and not all(present):
            raise RuntimeError("incomplete BFV key-holder state")
        if not all(present):
            if self.private_key_file.exists() or self.share_file.exists():
                raise RuntimeError("BFV key material without its key-generation state")
            return
        share_ready = self.share_file.exists() and self.share_meta_file.exists()
        if self.share_file.exists() != self.share_meta_file.exists():
            raise RuntimeError("incomplete BFV Shamir-share state")
        if not share_ready and not self.private_key_file.exists():
            raise RuntimeError("BFV key holder has neither its additive key nor its share")
        self.context = DeserializeCryptoContextString(self.context_file.read_bytes(), BINARY)
        self.public_key = DeserializePublicKeyString(self.public_key_file.read_bytes(), BINARY)
        if share_ready:
            self.share = self.share_file.read_bytes()
        else:
            self.secret_key = self.private_key_file.read_bytes()
        self.adapter = OpenFHEBFVBatchAdapter(self.context)

    @property
    def keygen_done(self) -> bool:
        return self.context is not None and self.public_key is not None

    @property
    def key_ready(self) -> bool:
        """Ready to release: resharing has completed and s_j is stored."""

        return self.keygen_done and self.share is not None and self.adapter is not None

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
                "threshold": self.threshold,
                "key_holders": len(self.holders),
                "additive_key_present": self.private_key_file.exists(),
                "shamir_share_present": self.share_file.exists(),
                "joined_public_key_fingerprint": fingerprint,
                "full_joint_private_key_present": False,
                "full_joint_private_key_constructed": False,
                "released_rounds": self.release_log.round_count,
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
                if self.keygen_done:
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
                self.secret_key = private_bytes
                self.public_key = key_pair.publicKey
                self.adapter = OpenFHEBFVBatchAdapter(context)
            return web.json_response({"public_key": public_bytes.hex(), "restored": False})
        except (ValueError, KeyError, RuntimeError, ProtocolViolation) as error:
            return web.json_response({"error": str(error)}, status=409)

    def _reshare_context(self, joint_public_key: bytes) -> ReshareContext:
        return ReshareContext.create(
            self.context_file.read_bytes(), joint_public_key, self.threshold, len(self.holders)
        )

    async def reshare_out(self, request: web.Request) -> web.Response:
        """Shamir-share the additive secret; return the shares sealed per holder."""

        try:
            value = await request.json()
            if set(value) != {"joint_public_key"}:
                raise ValueError("invalid BFV resharing request")
            joint = bytes.fromhex(str(value["joint_public_key"]))
            if not joint:
                raise ValueError("empty joint public key")
            async with self.lock:
                if not self.keygen_done:
                    raise ProtocolViolation("BFV key generation has not completed")
                context = self._reshare_context(joint)
                if self.reshare_out_file.exists():
                    stored = json.loads(self.reshare_out_file.read_text(encoding="utf-8"))
                    if stored["joint_public_key_digest"] != context.joint_public_key_digest:
                        raise ProtocolViolation("key holder refuses to reshare for another joint key")
                    return web.json_response(
                        {"holder": self.name, "shares": stored["shares"], "cached": True}
                    )
                if self.secret_key is None:
                    raise ProtocolViolation("additive secret is gone; resharing cannot restart")
                points = [entry.point for entry in ordered_holders(self.holders)]
                shares = bfv_shamir.share_key(self.secret_key, points, self.threshold)
                sealed = {}
                for entry in ordered_holders(self.holders):
                    if entry.name == self.name:
                        continue
                    key = pair_key(self.x25519, self.name, entry)
                    sealed[entry.name] = seal_share(
                        key, shares[entry.point], context, self.name, entry.name
                    ).hex()
                atomic_write(self.reshare_own_file, shares[self.holders[self.name].point])
                atomic_write(
                    self.reshare_out_file,
                    json.dumps(
                        {
                            "joint_public_key_digest": context.joint_public_key_digest,
                            "shares": sealed,
                        },
                        sort_keys=True,
                    ).encode("ascii"),
                )
            return web.json_response({"holder": self.name, "shares": sealed, "cached": False})
        except (ValueError, KeyError, RuntimeError, ProtocolViolation) as error:
            return web.json_response({"error": str(error)}, status=409)

    async def reshare_in(self, request: web.Request) -> web.Response:
        """Open the relayed shares, store s_j, and delete the additive secret."""

        try:
            value = await request.json()
            if set(value) != {"joint_public_key", "shares"} or not isinstance(value["shares"], dict):
                raise ValueError("invalid BFV share-combination request")
            joint = bytes.fromhex(str(value["joint_public_key"]))
            others = set(self.holders) - {self.name}
            if set(value["shares"]) != others:
                raise ProtocolViolation("share combination needs exactly one share from every other holder")
            sealed = {name: bytes.fromhex(str(item)) for name, item in value["shares"].items()}
            received_digests = {
                name: hashlib.sha256(item).hexdigest() for name, item in sorted(sealed.items())
            }
            async with self.lock:
                if not self.keygen_done:
                    raise ProtocolViolation("BFV key generation has not completed")
                context = self._reshare_context(joint)
                if self.share is not None:
                    meta = json.loads(self.share_meta_file.read_text(encoding="utf-8"))
                    if (
                        meta["joint_public_key_digest"] != context.joint_public_key_digest
                        or meta["received"] != received_digests
                    ):
                        raise ProtocolViolation("key holder already combined a different share set")
                    return web.json_response(
                        {"holder": self.name, "point": meta["point"], "cached": True}
                    )
                if not self.reshare_own_file.exists():
                    raise ProtocolViolation("this holder has not produced its own shares yet")
                stored = json.loads(self.reshare_out_file.read_text(encoding="utf-8"))
                if stored["joint_public_key_digest"] != context.joint_public_key_digest:
                    raise ProtocolViolation("relayed shares are for another joint key")
                opened = [self.reshare_own_file.read_bytes()]
                for name in sorted(sealed):
                    key = pair_key(self.x25519, self.name, self.holders[name])
                    opened.append(open_share(key, sealed[name], context, name, self.name))
                share = bfv_shamir.add_keys(opened)
                point = self.holders[self.name].point
                atomic_write(self.share_file, share)
                atomic_write(
                    self.share_meta_file,
                    json.dumps(
                        {
                            "joint_public_key_digest": context.joint_public_key_digest,
                            "point": point,
                            "threshold": self.threshold,
                            "holders": len(self.holders),
                            "received": received_digests,
                        },
                        sort_keys=True,
                    ).encode("ascii"),
                )
                # Only s_j remains: the additive secret and the own share go.
                for path in (self.private_key_file, self.reshare_own_file):
                    path.unlink()
                self.secret_key = None
                self.share = share
            return web.json_response({"holder": self.name, "point": point, "cached": False})
        except (ValueError, KeyError, RuntimeError, ProtocolViolation) as error:
            return web.json_response({"error": str(error)}, status=409)

    def _decryption_set(self, value: Any) -> list[str]:
        if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
            raise ValueError("decryption set must be a list of holder names")
        if len(set(value)) != len(value):
            raise ProtocolViolation("duplicate holder in the decryption set")
        if not set(value) <= set(self.holders):
            raise ProtocolViolation("decryption set names an unknown key holder")
        if len(value) < self.threshold:
            raise ProtocolViolation("decryption set is smaller than the threshold t")
        ordered = [name for name in self.holder_order if name in value]
        if ordered != value:
            raise ProtocolViolation("decryption set is not in holder order")
        return ordered

    def scaled_share(self, decryption_set: list[str]):
        points = [self.holders[name].point for name in decryption_set]
        scaled = bfv_shamir.lagrange_scale(self.share, self.holders[self.name].point, points)
        return DeserializePrivateKeyString(scaled, BINARY)

    def _validate_candidate_qc(
        self, manifest_qc, candidate_qc, candidate: bytes, decryption_set: list[str]
    ) -> None:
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
            "decryption_set": decryption_set,
        }
        if candidate_qc.entry.payload != expected:
            raise ProtocolViolation("candidate QC does not bind the supplied aggregate")

    async def partial_decrypt(self, request: web.Request) -> web.Response:
        try:
            if not self.key_ready:
                raise ProtocolViolation("BFV key generation and resharing have not completed")
            value = await request.json()
            if set(value) != {
                "manifest_qc",
                "candidate_qc",
                "submissions",
                "candidate",
                "decryption_set",
            }:
                raise ValueError("invalid BFV partial-decryption request")
            decryption_set = self._decryption_set(value["decryption_set"])
            if self.name not in decryption_set:
                raise ProtocolViolation("key holder is not in the fixed decryption set")
            manifest_qc = qc_from_wire(value["manifest_qc"])
            candidate_qc = qc_from_wire(value["candidate_qc"])
            submissions = tuple(submission_from_wire(item) for item in value["submissions"])
            candidate = bytes.fromhex(str(value["candidate"]))
            if not candidate:
                raise ValueError("empty BFV candidate")
            # G1: the committed set is any subset of the configured cohort
            # with at least n_min = t - 1 + h_min members. Duplicates are
            # rejected by the release gate. A second subset for the same
            # round yields a different candidate and is refused below by the
            # durable one-candidate-per-round record.
            submitted_clients = {item.client_id for item in submissions}
            if not submitted_clients <= set(self.client_public_keys):
                raise ProtocolViolation(
                    "manifest contains a client outside the configured FL cohort"
                )
            if len(submitted_clients) < self.n_min:
                raise ProtocolViolation(
                    f"manifest has fewer than n_min = t - 1 + h_min = {self.n_min} clients"
                )

            self._validate_candidate_qc(manifest_qc, candidate_qc, candidate, decryption_set)
            authorization = decryption_set_authorization(
                self.gate.authorize(
                    manifest_qc,
                    submissions,
                    candidate,
                    self.adapter.aggregate_serialized,
                ),
                decryption_set,
            )
            round_id = manifest_qc.entry.round_id
            candidate_digest = domain_hash("SAMP-AGGREGATE-CIPHERTEXT", candidate)
            partial_path = self.partial_dir / f"round-{round_id}.bin"
            async with self.lock:
                # The shared log also holds /sm-partial-decrypt releases: one
                # sum per round across both endpoints. This endpoint has no
                # re-fix step, so it also allows only one S per round.
                log = self.release_log
                recorded = log.aggregate(round_id)
                if recorded is not None and recorded != candidate_digest:
                    raise ProtocolViolation(
                        "key holder refuses a second candidate for this round"
                        " (it releases for only one sum per round)"
                    )
                if recorded is not None and not log.has_release(round_id, decryption_set):
                    raise ProtocolViolation(
                        "key holder refuses a second decryption set for this round"
                    )
                if recorded is not None:
                    # Same sum and S: a replay, if the authorization matches.
                    log.record(round_id, candidate_digest, decryption_set, authorization)
                    if not partial_path.exists():
                        raise ProtocolViolation("durable release record has no cached partial")
                    partial = partial_path.read_bytes()
                    cached = True
                else:
                    partial = self.adapter.partial_decrypt(
                        candidate,
                        self.scaled_share(decryption_set),
                        lead=self.name == decryption_set[0],
                    )
                    atomic_write(partial_path, partial)
                    try:
                        log.record(round_id, candidate_digest, decryption_set, authorization)
                    except ProtocolViolation:
                        partial_path.unlink()
                        raise
                    cached = False
            return web.json_response(
                {
                    "party": self.name,
                    "partial": partial.hex(),
                    "authorization": authorization.hex(),
                    "cached": cached,
                }
            )
        except (ValueError, KeyError, RuntimeError, ProtocolViolation) as error:
            return web.json_response({"error": str(error)}, status=409)

    # ------------------------------------------------------------------
    # State-machine release: S and tau_ct come from a certified round state
    # ------------------------------------------------------------------

    @property
    def joint_public_key_digest(self) -> bytes:
        meta = json.loads(self.share_meta_file.read_text(encoding="utf-8"))
        return bytes.fromhex(meta["joint_public_key_digest"])

    def _certified_machine(self, value: Any):
        """Restore the round state and verify its stage-certificate chain."""

        backend = Ed25519StateMachineBackend(self.client_public_keys)
        machine = machine_from_wire(value["state"], backend)
        if not machine.require_stage_certificates:
            raise ProtocolViolation("round state must require stage certificates")
        certificates = [qc_from_wire(item) for item in value["stage_certificates"]]
        if not certificates:
            raise ProtocolViolation("round state carries no stage certificates")
        certifier = QuorumStageCertifier(
            QuorumBoard(self.witness_public_keys, self.max_faulty_witnesses), ()
        )
        certifier.restore_certificates(
            machine, certificates, certificates[0].entry.previous_digest
        )
        parameters = machine.parameters
        if parameters.key_holders != tuple(self.holder_order):
            raise ProtocolViolation("epoch key holders differ from the holder registry")
        if parameters.threshold != self.threshold:
            raise ProtocolViolation("epoch threshold differs from this holder's threshold")
        if not secrets.compare_digest(parameters.public_key_digest, self.joint_public_key_digest):
            raise ProtocolViolation("epoch public-key digest is not this holder's joint key")
        if machine.stage not in DECRYPTION_SET_STAGES:
            raise ProtocolViolation(
                f"partials are released only at a decryption-set stage, not {machine.stage.value}"
            )
        # Every record of M_e is signed by its client under this holder's registry.
        for client_id in machine.contributors:
            for record, domain in (
                (machine.commitments[client_id], "SAMP-COMMITMENT-RECORD-V1"),
                (machine.uploads[client_id], "SAMP-UPLOAD-RECORD-V2"),
            ):
                if not backend.verify_signature(
                    client_id, domain, record.payload, record.signature
                ):
                    raise ProtocolViolation(f"invalid {domain} signature from {client_id}")
        return machine

    async def sm_partial_decrypt(self, request: web.Request) -> web.Response:
        """Release lambda_j^S s_j c_1 + e for the certified S, bound to tau_ct(S).

        The holder recomputes c from the contributor uploads, checks that it
        is in the S fixed by the latest certified decryption-set stage, and
        records (round, c, S, tau_ct) in its durable release log before the
        partial leaves: one sum per round, one release per (round, S), at most
        1 + MAX_DECRYPTION_SET_REFIXES sets per round.
        """

        try:
            if not self.key_ready:
                raise ProtocolViolation("BFV key generation and resharing have not completed")
            if self.identity is None:
                raise ProtocolViolation("holder has no signing key for state-machine records")
            value = await request.json()
            if set(value) != {"state", "stage_certificates"}:
                raise ValueError("invalid state-machine partial-decryption request")
            machine = self._certified_machine(value)
            decryption_set = list(machine.decryption_set)
            if self.name not in decryption_set:
                raise ProtocolViolation("key holder is not in the fixed decryption set")
            aggregate = machine.aggregate_ciphertext
            recomputed = self.adapter.aggregate_serialized(
                [machine.uploads[client_id].ciphertext for client_id in machine.contributors]
            )
            if not secrets.compare_digest(recomputed, aggregate):
                raise ProtocolViolation("aggregate is not the exact sum of the M_e uploads")
            authorization = machine.expected_authorization_digest
            epoch = machine.parameters.setup_epoch_id
            cache = self.partial_dir / f"sm-{authorization.hex()}.bin"
            async with self.lock:
                # Shared with /partial-decrypt: one sum per round across both.
                log = self.release_log
                if cache.exists():
                    partial = cache.read_bytes()
                    fresh = False
                else:
                    partial = self.adapter.partial_decrypt(
                        aggregate,
                        self.scaled_share(decryption_set),
                        lead=self.name == decryption_set[0],
                    )
                    atomic_write(cache, partial)
                    fresh = True
                try:
                    replay = log.record(
                        machine.round_id,
                        domain_hash("SAMP-AGGREGATE-CIPHERTEXT", aggregate),
                        decryption_set,
                        authorization,
                    )
                except ProtocolViolation:
                    if fresh:
                        cache.unlink()
                    raise
            record = PartialDecryptionRecord(
                epoch,
                machine.round_id,
                self.name,
                authorization,
                partial,
                PARTIAL_DECRYPTION_NO_PROOF,
                b"",
            )
            signature = self.identity.sign("SAMP-PARTIAL-DECRYPTION-V1", record.payload)
            record = dataclasses.replace(record, signature=signature.value)
            return web.json_response(
                {
                    "record": record_to_wire(record),
                    "cached": replay,
                    "releases_this_round": log.releases(machine.round_id),
                }
            )
        except (ValueError, KeyError, RuntimeError, ProtocolViolation) as error:
            return web.json_response({"error": str(error)}, status=409)


def make_app(service: BFVPartyService) -> web.Application:
    app = web.Application(client_max_size=1024 * 1024 * 1024)
    app.router.add_get("/health", service.health)
    app.router.add_post("/keygen", service.keygen)
    app.router.add_post("/reshare-out", service.reshare_out)
    app.router.add_post("/reshare-in", service.reshare_in)
    app.router.add_post("/sm-partial-decrypt", service.sm_partial_decrypt)
    app.router.add_post("/partial-decrypt", service.partial_decrypt)
    return app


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
    parser.add_argument("--threshold", type=int, required=True)
    parser.add_argument("--min-honest", type=int, required=True)
    parser.add_argument("--holder-registry-file", type=Path, required=True)
    parser.add_argument("--holder-key-file", type=Path, required=True)
    parser.add_argument("--signing-key-file", type=Path, default=None)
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
        args.threshold,
        args.min_honest,
        args.holder_registry_file,
        args.holder_key_file,
        args.signing_key_file,
    )
    app = make_app(service)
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
