"""Post-candidate masked projection responses for aggregate verification.

Challenges are derived only after the aggregate ciphertext candidate is fixed.
Each retained client then sends one signed response per projection. Pairwise
X25519-derived masks cancel in the aggregate, hiding individual projections
from the server while preserving the aggregate check.

Two paths exist:

* ``ContributorMasker`` (state-machine flow, G1): the mask set is the
  contributor set M_e fixed at UPLOADS_FIXED, and every peer key is the
  ``mask_public_key`` inside that peer's signed, fixed ``UploadRecord``. No
  caller-supplied identity list or key map is accepted. There is no mask
  recovery: if any member of M_e does not return its tag, the masks do not
  cancel and the round takes the fallback path.
* ``PairwiseMasker`` (legacy): active set and keys from a board-certified
  manifest. Kept only for the commit/reveal smoke and regression scripts that
  reproduce recorded runs.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

from cryptography.hazmat.primitives.asymmetric.x25519 import (
    X25519PrivateKey,
    X25519PublicKey,
)
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat

from real_threshold.protocol import (
    CANDIDATE_STAGES,
    Identity,
    ProtocolViolation,
    QuorumBoard,
    QuorumCertificate,
    Signature,
    canonical_json,
    challenge_vectors,
    domain_hash,
    hash_to_field,
    verify_signature,
)
from real_threshold.state_machine import (
    SampRoundStateMachine,
    Stage,
    _u64,
    round_challenges,
)


@dataclass(frozen=True)
class MaskKeyRegistration:
    round_id: int
    client_id: str
    public_key: bytes
    signature: Signature

    @property
    def payload(self) -> bytes:
        return canonical_json(
            {
                "round": self.round_id,
                "client": self.client_id,
                "x25519_public_key": self.public_key.hex(),
            }
        )

    @property
    def digest(self) -> bytes:
        return domain_hash("SAMP-MASK-KEY-REGISTRATION", self.payload)


@dataclass(frozen=True)
class ProjectionResponse:
    round_id: int
    client_id: str
    candidate_digest: bytes
    active_digest: bytes
    challenge_digest: bytes
    tags: tuple[int, ...]
    signature: Signature

    @property
    def payload(self) -> bytes:
        return canonical_json(
            {
                "round": self.round_id,
                "client": self.client_id,
                "candidate_digest": self.candidate_digest.hex(),
                "active_digest": self.active_digest.hex(),
                "challenge_digest": self.challenge_digest.hex(),
                "tags": list(self.tags),
            }
        )


def manifest_client_items(manifest_qc: QuorumCertificate) -> list[dict[str, object]]:
    if manifest_qc.entry.stage == "manifest" and isinstance(
        manifest_qc.entry.payload, list
    ):
        items = manifest_qc.entry.payload
    elif manifest_qc.entry.stage == "verification-manifest" and isinstance(
        manifest_qc.entry.payload, dict
    ):
        items = manifest_qc.entry.payload.get("clients")
    else:
        raise ProtocolViolation("active set requires a certified manifest")
    if not isinstance(items, list) or not all(isinstance(item, dict) for item in items):
        raise ProtocolViolation("manifest has an invalid client list")
    return items


def active_clients_from_manifest(manifest_qc: QuorumCertificate) -> tuple[str, ...]:
    items = manifest_client_items(manifest_qc)
    try:
        clients = tuple(sorted(str(item["client"]) for item in items))
    except (KeyError, TypeError) as error:
        raise ProtocolViolation("manifest has an invalid client list") from error
    if not clients or len(clients) != len(set(clients)):
        raise ProtocolViolation("manifest client list is empty or duplicated")
    return clients


def mask_key_digests_from_manifest(manifest_qc: QuorumCertificate) -> dict[str, bytes]:
    active_clients_from_manifest(manifest_qc)
    items = manifest_client_items(manifest_qc)
    try:
        result = {
            str(item["client"]): bytes.fromhex(str(item["mask_key_digest"]))
            for item in items
        }
    except (KeyError, TypeError, ValueError) as error:
        raise ProtocolViolation("manifest does not bind every per-round mask key") from error
    if any(len(digest) != 32 for digest in result.values()):
        raise ProtocolViolation("manifest contains an invalid mask-key digest")
    return result

def bound_challenges(
    beacon_output: bytes, projections: int, dimension: int, modulus: int
) -> tuple[list[list[int]], bytes]:
    challenges = challenge_vectors(beacon_output, projections, dimension, modulus)
    digest = domain_hash("SAMP-CHALLENGE-SET", canonical_json(challenges))
    return challenges, digest


def candidate_vector_from_qc(candidate_qc: QuorumCertificate) -> tuple[int, ...] | None:
    """Return the board-bound canonical vector for the integrated prototype.

    Older protocol-unit tests use a digest-only ``candidate`` record.  The
    integrated BFV path uses ``plaintext-candidate`` and must carry the exact
    canonical vector so the verifier cannot be asked to check a different
    uncommitted value.
    """
    if candidate_qc.entry.stage != "plaintext-candidate":
        return None
    payload = candidate_qc.entry.payload
    if not isinstance(payload, dict) or set(payload) != {
        "authorized_ciphertext_entry_digest",
        "encoded_vector",
        "source_manifest_digest",
    }:
        raise ProtocolViolation("plaintext candidate has an invalid payload")
    values = payload["encoded_vector"]
    if not isinstance(values, list) or not values:
        raise ProtocolViolation("plaintext candidate has no canonical vector")
    try:
        return tuple(int(value) for value in values)
    except (TypeError, ValueError) as error:
        raise ProtocolViolation("plaintext candidate vector is not integral") from error


_DIGEST_HEX = re.compile(r"[0-9a-f]{64}")


def response_round_key(setup_epoch_id: bytes | None, round_id: int) -> bytes:
    """Identifier of one round for the per-round response record.

    The state-machine flow passes its setup epoch; the legacy manifest flow,
    which has no epoch identifier, passes ``None`` and gets a separate domain.
    """

    if setup_epoch_id is None:
        return domain_hash("SAMP-LEGACY-RESPONSE-ROUND-V1", _u64(round_id))
    if not isinstance(setup_epoch_id, bytes) or len(setup_epoch_id) != 32:
        raise ProtocolViolation("setup epoch must be exactly 32 bytes")
    return domain_hash("SAMP-RESPONSE-ROUND-V1", setup_epoch_id, _u64(round_id))


def write_private_durable(path: Path, payload: bytes) -> None:
    """Replace ``path`` atomically with mode 0600 and fsync file and directory."""

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    descriptor = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(descriptor, "wb") as handle:
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)
    directory = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)


class RoundResponseLog:
    """Durable client record: answer at most one candidate per round.

    A round's offsets and masks are single-use. Answering two candidates (or
    two challenge sets) in one round would give the server tags under
    challenges r and r', whose difference reveals <r - r', x_i> for the
    client's own input. ``record`` writes and fsyncs the round's
    (candidate, challenge) pair before any tag is computed, so a client that
    restarts still refuses any other pair for that round. One log file belongs
    to one client process.
    """

    SCHEMA = "samp-round-response-log-v1"

    def __init__(self, path: Path | str) -> None:
        self.path = Path(path)
        self._rounds = self._load()

    def _load(self) -> dict[bytes, tuple[bytes, bytes]]:
        if not self.path.exists():
            return {}
        try:
            value = json.loads(self.path.read_bytes().decode("ascii"))
        except (UnicodeDecodeError, ValueError) as error:
            raise ProtocolViolation("corrupt round-response log") from error
        if (
            not isinstance(value, dict)
            or set(value) != {"schema", "rounds"}
            or value["schema"] != self.SCHEMA
            or not isinstance(value["rounds"], dict)
        ):
            raise ProtocolViolation("invalid round-response log")
        result: dict[bytes, tuple[bytes, bytes]] = {}
        for round_key, entry in value["rounds"].items():
            if not (
                _DIGEST_HEX.fullmatch(round_key)
                and isinstance(entry, dict)
                and set(entry) == {"candidate", "challenge"}
                and isinstance(entry["candidate"], str)
                and isinstance(entry["challenge"], str)
                and _DIGEST_HEX.fullmatch(entry["candidate"])
                and _DIGEST_HEX.fullmatch(entry["challenge"])
            ):
                raise ProtocolViolation("invalid round-response log entry")
            result[bytes.fromhex(round_key)] = (
                bytes.fromhex(entry["candidate"]),
                bytes.fromhex(entry["challenge"]),
            )
        return result

    def record(
        self, round_key: bytes, candidate_digest: bytes, challenge_digest: bytes
    ) -> None:
        for value, name in (
            (round_key, "round"),
            (candidate_digest, "candidate"),
            (challenge_digest, "challenge"),
        ):
            if not isinstance(value, bytes) or len(value) != 32:
                raise ProtocolViolation(f"{name} digest must be exactly 32 bytes")
        pair = (candidate_digest, challenge_digest)
        existing = self._rounds.get(round_key)
        if existing is not None:
            if existing != pair:
                raise ProtocolViolation(
                    "client answers only one candidate and challenge set per round"
                )
            return
        updated = dict(self._rounds)
        updated[round_key] = pair
        self._persist(updated)
        self._rounds = updated

    def answered(self, round_key: bytes) -> tuple[bytes, bytes] | None:
        return self._rounds.get(round_key)

    def _persist(self, rounds: Mapping[bytes, tuple[bytes, bytes]]) -> None:
        payload = canonical_json(
            {
                "schema": self.SCHEMA,
                "rounds": {
                    round_key.hex(): {
                        "candidate": candidate.hex(),
                        "challenge": challenge.hex(),
                    }
                    for round_key, (candidate, challenge) in sorted(rounds.items())
                },
            }
        ) + b"\n"
        write_private_durable(self.path, payload)


class PairwiseMasker:
    """Legacy manifest-based masker; see the module docstring."""

    def __init__(
        self,
        identity: Identity,
        private_key: X25519PrivateKey | None = None,
        *,
        response_log: RoundResponseLog,
    ) -> None:
        self.identity = identity
        self._private_key = private_key or X25519PrivateKey.generate()
        self._registered_round: int | None = None
        self._response_log = response_log

    @property
    def public_key_bytes(self) -> bytes:
        return self._private_key.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw)

    def registration(self, round_id: int) -> MaskKeyRegistration:
        if self._registered_round is not None and self._registered_round != round_id:
            raise ProtocolViolation("ephemeral mask key cannot be reused across rounds")
        self._registered_round = round_id
        unsigned = MaskKeyRegistration(
            round_id,
            self.identity.name,
            self.public_key_bytes,
            Signature(self.identity.name, b""),
        )
        signature = self.identity.sign("SAMP-MASK-KEY", unsigned.payload)
        return MaskKeyRegistration(
            unsigned.round_id, unsigned.client_id, unsigned.public_key, signature
        )

    def response(
        self,
        board: QuorumBoard,
        manifest_qc: QuorumCertificate,
        candidate_qc: QuorumCertificate,
        vector: Sequence[int],
        beacon_output: bytes,
        projections: int,
        modulus: int,
        signature_public_keys: Mapping[str, bytes],
        mask_registrations: Mapping[str, MaskKeyRegistration],
    ) -> ProjectionResponse:
        board.verify(manifest_qc)
        board.verify(candidate_qc)
        if candidate_qc.entry.stage not in CANDIDATE_STAGES:
            raise ProtocolViolation("projection response requires a candidate QC")
        if candidate_qc.entry.round_id != manifest_qc.entry.round_id:
            raise ProtocolViolation("candidate and manifest rounds differ")
        if candidate_qc.entry.previous_digest != manifest_qc.entry.digest:
            raise ProtocolViolation("candidate is not chained to the supplied manifest")

        active = active_clients_from_manifest(manifest_qc)
        if self.identity.name not in active:
            raise ProtocolViolation("responder is not in the certified active set")
        if set(mask_registrations) != set(active):
            raise ProtocolViolation("mask-key registry must exactly match the active set")
        certified_mask_digests = mask_key_digests_from_manifest(manifest_qc)
        for client_id in active:
            registration = mask_registrations[client_id]
            if (
                registration.round_id != manifest_qc.entry.round_id
                or registration.client_id != client_id
                or registration.signature.signer != client_id
            ):
                raise ProtocolViolation("mask-key registration identity or round mismatch")
            if registration.digest != certified_mask_digests[client_id]:
                raise ProtocolViolation("mask-key registration is not bound by the manifest")
            verify_signature(
                signature_public_keys,
                "SAMP-MASK-KEY",
                registration.payload,
                registration.signature,
            )

        challenges, challenge_digest = bound_challenges(
            beacon_output, projections, len(vector), modulus
        )
        self._response_log.record(
            response_round_key(None, candidate_qc.entry.round_id),
            candidate_qc.entry.digest,
            challenge_digest,
        )

        active_digest = domain_hash("SAMP-ACTIVE-SET", canonical_json(list(active)))
        tags: list[int] = []
        for projection, challenge in enumerate(challenges):
            tag = sum(
                int(coefficient) * int(value)
                for coefficient, value in zip(challenge, vector)
            ) % modulus
            label = canonical_json(
                {
                    "round": candidate_qc.entry.round_id,
                    "candidate": candidate_qc.entry.digest.hex(),
                    "active": active_digest.hex(),
                    "challenge": challenge_digest.hex(),
                    "projection": projection,
                }
            )
            for peer in active:
                if peer == self.identity.name:
                    continue
                try:
                    peer_key = X25519PublicKey.from_public_bytes(
                        mask_registrations[peer].public_key
                    )
                except (KeyError, ValueError) as error:
                    raise ProtocolViolation(f"invalid mask key for {peer}") from error
                shared = self._private_key.exchange(peer_key)
                mask = hash_to_field(shared, label, modulus)
                if self.identity.name < peer:
                    tag = (tag + mask) % modulus
                else:
                    tag = (tag - mask) % modulus
            tags.append(tag)

        unsigned = ProjectionResponse(
            candidate_qc.entry.round_id,
            self.identity.name,
            candidate_qc.entry.digest,
            active_digest,
            challenge_digest,
            tuple(tags),
            Signature(self.identity.name, b""),
        )
        signature = self.identity.sign("SAMP-PROJECTION-RESPONSE", unsigned.payload)
        return ProjectionResponse(
            unsigned.round_id,
            unsigned.client_id,
            unsigned.candidate_digest,
            unsigned.active_digest,
            unsigned.challenge_digest,
            unsigned.tags,
            signature,
        )


def verify_aggregate_projection(
    signature_public_keys: Mapping[str, bytes],
    board: QuorumBoard,
    manifest_qc: QuorumCertificate,
    candidate_qc: QuorumCertificate,
    responses: Sequence[ProjectionResponse],
    aggregate_vector: Sequence[int],
    beacon_output: bytes,
    projections: int,
    modulus: int,
) -> None:
    board.verify(manifest_qc)
    board.verify(candidate_qc)
    if candidate_qc.entry.stage not in CANDIDATE_STAGES:
        raise ProtocolViolation("aggregate projection requires a candidate QC")
    if candidate_qc.entry.round_id != manifest_qc.entry.round_id or \
            candidate_qc.entry.previous_digest != manifest_qc.entry.digest:
        raise ProtocolViolation("candidate is not chained to the supplied manifest")

    bound_candidate = candidate_vector_from_qc(candidate_qc)
    if bound_candidate is not None and tuple(int(value) for value in aggregate_vector) != bound_candidate:
        raise ProtocolViolation("verified vector differs from the certified plaintext candidate")

    active_clients = active_clients_from_manifest(manifest_qc)
    active = set(active_clients)
    by_client = {response.client_id: response for response in responses}
    if set(by_client) != active or len(by_client) != len(responses):
        raise ProtocolViolation("projection responses must exactly match the active set")

    challenges, challenge_digest = bound_challenges(
        beacon_output, projections, len(aggregate_vector), modulus
    )
    active_digest = domain_hash("SAMP-ACTIVE-SET", canonical_json(list(active_clients)))
    for response in responses:
        if response.round_id != candidate_qc.entry.round_id:
            raise ProtocolViolation("projection response round mismatch")
        if response.candidate_digest != candidate_qc.entry.digest:
            raise ProtocolViolation("projection response candidate mismatch")
        if response.active_digest != active_digest:
            raise ProtocolViolation("projection response active-set mismatch")
        if response.challenge_digest != challenge_digest:
            raise ProtocolViolation("projection response challenge mismatch")
        if len(response.tags) != len(challenges):
            raise ProtocolViolation("projection response count mismatch")
        verify_signature(
            signature_public_keys,
            "SAMP-PROJECTION-RESPONSE",
            response.payload,
            response.signature,
        )

    for projection, challenge in enumerate(challenges):
        expected = sum(
            int(coefficient) * int(value)
            for coefficient, value in zip(challenge, aggregate_vector)
        ) % modulus
        observed = sum(response.tags[projection] for response in responses) % modulus
        if observed != expected:
            raise ProtocolViolation(f"aggregate projection {projection} failed")


MASK_LABEL_DOMAIN = "SAMP-TAG-MASK-LABEL-V1"


def contributor_mask_keys(machine: SampRoundStateMachine) -> dict[str, bytes]:
    """Mask set M_e and keys, read only from the fixed upload records."""

    if machine.stage in (
        Stage.EPOCH_SETUP,
        Stage.READINESS_OPEN,
        Stage.ROSTER_FIXED,
        Stage.COMMITMENTS_FIXED,
        Stage.ABORTED,
    ) or not machine.uploads:
        raise ProtocolViolation("mask set requires a fixed contributor set")
    return {
        client_id: machine.uploads[client_id].mask_public_key
        for client_id in machine.contributors
    }


def projection_tags(
    machine: SampRoundStateMachine,
    vector: Sequence[int],
    offsets: Sequence[int],
) -> tuple[int, ...]:
    """Unmasked tags pi_h = <r_{e,h}, [x]_{q_v}> + beta_h mod q_v."""

    if machine.beacon is None:
        raise ProtocolViolation("tags require the fixed challenge seed")
    parameters = machine.parameters
    modulus = parameters.verification_modulus
    if len(vector) != parameters.update_dimension:
        raise ProtocolViolation("tag input dimension mismatch")
    if len(offsets) != parameters.projections:
        raise ProtocolViolation("tag offset count mismatch")
    return tuple(
        (sum(int(r) * int(x) for r, x in zip(challenge, vector)) + int(beta)) % modulus
        for challenge, beta in zip(round_challenges(parameters, machine.beacon), offsets)
    )


class ContributorMasker:
    """Pairwise X25519 tag masks over the fixed contributor set M_e."""

    def __init__(
        self,
        client_id: str,
        private_key: X25519PrivateKey | None = None,
        *,
        response_log: RoundResponseLog,
    ) -> None:
        self.client_id = client_id
        self._private_key = private_key or X25519PrivateKey.generate()
        self._response_log = response_log

    @property
    def public_key_bytes(self) -> bytes:
        return self._private_key.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw)

    def masked_tags(
        self, machine: SampRoundStateMachine, unmasked: Sequence[int]
    ) -> tuple[int, ...]:
        if machine.stage is not Stage.BEACON_FIXED or machine.beacon is None:
            raise ProtocolViolation("masked tags are produced only at BEACON_FIXED")
        parameters = machine.parameters
        modulus = parameters.verification_modulus
        if len(unmasked) != parameters.projections or any(
            not isinstance(value, int)
            or isinstance(value, bool)
            or not 0 <= value < modulus
            for value in unmasked
        ):
            raise ProtocolViolation("unmasked tags must be one field element per projection")

        keys = contributor_mask_keys(machine)
        if self.client_id not in keys:
            raise ProtocolViolation("client is not in the fixed contributor set")
        if keys[self.client_id] != self.public_key_bytes:
            raise ProtocolViolation("fixed upload does not carry this client's mask key")

        candidate_digest = machine.candidate_digest
        beacon_digest = machine.beacon_digest
        self._response_log.record(
            response_round_key(parameters.setup_epoch_id, machine.round_id),
            candidate_digest,
            beacon_digest,
        )

        contributors = tuple(keys)
        set_digest = domain_hash(
            "SAMP-MASK-SET-V1", canonical_json(list(contributors))
        )
        shared_by_peer: dict[str, bytes] = {}
        for peer in contributors:
            if peer == self.client_id:
                continue
            try:
                peer_key = X25519PublicKey.from_public_bytes(keys[peer])
                shared_by_peer[peer] = self._private_key.exchange(peer_key)
            except ValueError as error:
                raise ProtocolViolation(f"invalid mask key for {peer}") from error

        tags: list[int] = []
        for projection, value in enumerate(unmasked):
            label = domain_hash(
                MASK_LABEL_DOMAIN,
                parameters.setup_epoch_id,
                _u64(machine.round_id),
                candidate_digest,
                beacon_digest,
                set_digest,
                _u64(projection),
            )
            tag = value
            for peer, shared in shared_by_peer.items():
                mask = hash_to_field(shared, label, modulus)
                tag = (tag + mask) % modulus if self.client_id < peer else (tag - mask) % modulus
            tags.append(tag)
        return tuple(tags)
