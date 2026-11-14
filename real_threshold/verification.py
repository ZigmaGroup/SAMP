"""Post-candidate masked projection responses for aggregate verification.

Challenges are derived only after the aggregate ciphertext candidate is fixed.
Each retained client then sends one signed response per projection. Pairwise
X25519-derived masks cancel in the aggregate, hiding individual projections
from the server while preserving the aggregate check.
"""

from __future__ import annotations

from dataclasses import dataclass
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


class PairwiseMasker:
    def __init__(
        self,
        identity: Identity,
        private_key: X25519PrivateKey | None = None,
    ) -> None:
        self.identity = identity
        self._private_key = private_key or X25519PrivateKey.generate()
        self._registered_round: int | None = None
        self._challenge_by_candidate: dict[bytes, bytes] = {}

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
        existing = self._challenge_by_candidate.get(candidate_qc.entry.digest)
        if existing is not None and existing != challenge_digest:
            raise ProtocolViolation("client refuses a second challenge set for one candidate")
        self._challenge_by_candidate[candidate_qc.entry.digest] = challenge_digest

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
