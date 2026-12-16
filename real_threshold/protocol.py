"""Protocol-layer invariants shared by the real Paillier and BFV backends.

The module implements signed ciphertext submissions, a client-witnessed
quorum-certified append-only transcript, an aggregate release gate, and a
candidate-bound commit-reveal beacon. It deliberately contains no simulator
fallback.
"""

from __future__ import annotations

import array
import hashlib
import json
import secrets
import sys
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Mapping, Sequence

from cryptography.hazmat.primitives.asymmetric.ed25519 import (
    Ed25519PrivateKey,
    Ed25519PublicKey,
)
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat


class ProtocolViolation(RuntimeError):
    """Raised when a transcript or release invariant is violated."""


CANDIDATE_STAGES = frozenset({"candidate", "plaintext-candidate"})


def canonical_json(value: Any) -> bytes:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    ).encode("ascii")


def domain_hash(domain: str, *parts: bytes) -> bytes:
    h = hashlib.sha256()
    encoded_domain = domain.encode("ascii")
    h.update(len(encoded_domain).to_bytes(2, "big"))
    h.update(encoded_domain)
    for part in parts:
        h.update(len(part).to_bytes(8, "big"))
        h.update(part)
    return h.digest()


@dataclass(frozen=True)
class Signature:
    signer: str
    value: bytes


class Identity:
    def __init__(self, name: str, private_key: Ed25519PrivateKey | None = None):
        self.name = name
        self._private_key = private_key or Ed25519PrivateKey.generate()

    @property
    def public_key_bytes(self) -> bytes:
        return self._private_key.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw)

    def sign(self, domain: str, payload: bytes) -> Signature:
        message = domain_hash(domain, payload)
        return Signature(self.name, self._private_key.sign(message))


def verify_signature(
    public_keys: Mapping[str, bytes], domain: str, payload: bytes, signature: Signature
) -> None:
    try:
        key_bytes = public_keys[signature.signer]
    except KeyError as exc:
        raise ProtocolViolation(f"unknown signer: {signature.signer}") from exc
    try:
        Ed25519PublicKey.from_public_bytes(key_bytes).verify(
            signature.value, domain_hash(domain, payload)
        )
    except Exception as exc:
        raise ProtocolViolation(f"invalid signature from {signature.signer}") from exc


@dataclass(frozen=True)
class CiphertextSubmission:
    round_id: int
    client_id: str
    ciphertext: bytes
    signature: Signature

    @property
    def payload(self) -> bytes:
        return canonical_json(
            {
                "round": self.round_id,
                "client": self.client_id,
                "ciphertext": self.ciphertext.hex(),
            }
        )

    @property
    def digest(self) -> bytes:
        return domain_hash("SAMP-CIPHERTEXT-SUBMISSION", self.payload)


def make_submission(round_id: int, identity: Identity, ciphertext: bytes) -> CiphertextSubmission:
    payload = canonical_json(
        {"round": round_id, "client": identity.name, "ciphertext": ciphertext.hex()}
    )
    return CiphertextSubmission(
        round_id, identity.name, ciphertext, identity.sign("SAMP-CIPHERTEXT", payload)
    )


@dataclass(frozen=True)
class BoardEntry:
    round_id: int
    stage: str
    previous_digest: bytes
    payload: Any

    @property
    def serialized(self) -> bytes:
        return canonical_json(
            {
                "round": self.round_id,
                "stage": self.stage,
                "previous": self.previous_digest.hex(),
                "payload": self.payload,
            }
        )

    @property
    def digest(self) -> bytes:
        return domain_hash("SAMP-BOARD-ENTRY", self.serialized)


@dataclass(frozen=True)
class QuorumCertificate:
    entry: BoardEntry
    endorsements: tuple[Signature, ...]


@dataclass
class Witness:
    identity: Identity
    _signed_slots: dict[tuple[int, str], bytes] = field(default_factory=dict)

    def endorse(self, entry: BoardEntry) -> Signature:
        slot = (entry.round_id, entry.stage)
        existing = self._signed_slots.get(slot)
        if existing is not None and existing != entry.digest:
            raise ProtocolViolation(
                f"witness {self.identity.name} refuses equivocation for {slot}"
            )
        self._signed_slots[slot] = entry.digest
        return self.identity.sign("SAMP-BOARD-WITNESS", entry.digest)


class QuorumBoard:
    """Append-only transcript certified by intersecting client quorums.

    With n witnesses and at most f Byzantine witnesses, q=floor((n+f)/2)+1
    makes any two quorums intersect in at least f+1 witnesses. Since an honest
    witness signs at most one digest per (round, stage), two conflicting QCs
    cannot both exist.
    """

    def __init__(self, public_keys: Mapping[str, bytes], max_faulty_witnesses: int):
        self.public_keys = dict(public_keys)
        self.max_faulty = max_faulty_witnesses
        n = len(self.public_keys)
        if n < 3 * max_faulty_witnesses + 1:
            raise ValueError("quorum board requires n >= 3f + 1")
        self.quorum = (n + max_faulty_witnesses) // 2 + 1
        self.head = bytes(32)

    def proposal(self, round_id: int, stage: str, payload: Any) -> BoardEntry:
        return BoardEntry(round_id, stage, self.head, payload)

    def certify(self, entry: BoardEntry, witnesses: Sequence[Witness]) -> QuorumCertificate:
        if entry.previous_digest != self.head:
            raise ProtocolViolation("entry does not extend the certified board head")
        endorsements = tuple(w.endorse(entry) for w in witnesses)
        qc = QuorumCertificate(entry, endorsements)
        self.verify(qc)
        self.head = entry.digest
        return qc

    def verify(self, qc: QuorumCertificate) -> None:
        distinct: set[str] = set()
        for endorsement in qc.endorsements:
            if endorsement.signer in distinct:
                raise ProtocolViolation("duplicate witness endorsement")
            verify_signature(
                self.public_keys,
                "SAMP-BOARD-WITNESS",
                qc.entry.digest,
                endorsement,
            )
            distinct.add(endorsement.signer)
        if len(distinct) < self.quorum:
            raise ProtocolViolation(
                f"insufficient witness quorum: {len(distinct)} < {self.quorum}"
            )


class AggregateReleaseGate:
    def __init__(self, public_keys: Mapping[str, bytes], board: QuorumBoard):
        self.public_keys = dict(public_keys)
        self.board = board

    def authorize(
        self,
        manifest_qc: QuorumCertificate,
        submissions: Sequence[CiphertextSubmission],
        proposed_aggregate: bytes,
        aggregate: Callable[[Sequence[bytes]], bytes],
    ) -> bytes:
        self.board.verify(manifest_qc)
        if manifest_qc.entry.stage != "manifest":
            raise ProtocolViolation("release gate requires a manifest QC")

        ordered = sorted(submissions, key=lambda item: item.client_id)
        if len({item.client_id for item in ordered}) != len(ordered):
            raise ProtocolViolation("duplicate client in ciphertext submissions")
        for item in ordered:
            if item.round_id != manifest_qc.entry.round_id:
                raise ProtocolViolation("submission round mismatch")
            verify_signature(self.public_keys, "SAMP-CIPHERTEXT", item.payload, item.signature)

        expected_manifest = [
            {"client": item.client_id, "submission_digest": item.digest.hex()}
            for item in ordered
        ]
        if manifest_qc.entry.payload != expected_manifest:
            raise ProtocolViolation("manifest does not match signed ciphertext submissions")

        recomputed = aggregate([item.ciphertext for item in ordered])
        if not secrets.compare_digest(recomputed, proposed_aggregate):
            raise ProtocolViolation("aggregate ciphertext is not the manifest homomorphic sum")
        return domain_hash(
            "SAMP-AUTHORIZED-CIPHERTEXT",
            manifest_qc.entry.digest,
            proposed_aggregate,
        )


@dataclass(frozen=True)
class BeaconCommitment:
    client_id: str
    commitment: bytes
    signature: Signature


@dataclass(frozen=True)
class BeaconReveal:
    client_id: str
    seed: bytes
    signature: Signature


class BeaconContributor:
    def __init__(self, identity: Identity):
        self.identity = identity
        self._seed_by_context: dict[bytes, bytes] = {}

    def commit(self, context: bytes) -> BeaconCommitment:
        if context in self._seed_by_context:
            raise ProtocolViolation("beacon context already committed")
        seed = secrets.token_bytes(32)
        self._seed_by_context[context] = seed
        commitment = domain_hash("SAMP-BEACON-COMMITMENT", context, seed)
        signature = self.identity.sign("SAMP-BEACON-COMMIT", context + commitment)
        return BeaconCommitment(self.identity.name, commitment, signature)

    def reveal(
        self, context: bytes, candidate_qc: QuorumCertificate, board: QuorumBoard
    ) -> BeaconReveal:
        board.verify(candidate_qc)
        if candidate_qc.entry.stage not in CANDIDATE_STAGES:
            raise ProtocolViolation("beacon reveal requires a certified candidate")
        expected_context = beacon_context(
            candidate_qc.entry.round_id, candidate_qc.entry.previous_digest
        )
        if not secrets.compare_digest(context, expected_context):
            raise ProtocolViolation("beacon context is not bound to the certified manifest")
        try:
            seed = self._seed_by_context.pop(context)
        except KeyError as exc:
            raise ProtocolViolation("beacon reveal without prior commitment") from exc
        signature = self.identity.sign(
            "SAMP-BEACON-REVEAL", context + candidate_qc.entry.digest + seed
        )
        return BeaconReveal(self.identity.name, seed, signature)


def beacon_context(round_id: int, manifest_digest: bytes) -> bytes:
    return domain_hash(
        "SAMP-BEACON-CONTEXT", round_id.to_bytes(8, "big"), manifest_digest
    )


def derive_beacon(
    public_keys: Mapping[str, bytes],
    board: QuorumBoard,
    context: bytes,
    candidate_qc: QuorumCertificate,
    commitments: Sequence[BeaconCommitment],
    reveals: Sequence[BeaconReveal],
    required_clients: Iterable[str],
) -> bytes:
    board.verify(candidate_qc)
    if candidate_qc.entry.stage not in CANDIDATE_STAGES:
        raise ProtocolViolation("beacon requires a certified candidate")
    expected_context = beacon_context(
        candidate_qc.entry.round_id, candidate_qc.entry.previous_digest
    )
    if not secrets.compare_digest(context, expected_context):
        raise ProtocolViolation("beacon context is not bound to the certified manifest")
    candidate_digest = candidate_qc.entry.digest
    commits = {item.client_id: item for item in commitments}
    opened = {item.client_id: item for item in reveals}
    required = set(required_clients)
    if set(commits) != required or set(opened) != required:
        raise ProtocolViolation("beacon requires every retained client commitment and reveal")

    seeds: list[bytes] = []
    for client_id in sorted(required):
        commitment = commits[client_id]
        reveal = opened[client_id]
        verify_signature(
            public_keys,
            "SAMP-BEACON-COMMIT",
            context + commitment.commitment,
            commitment.signature,
        )
        verify_signature(
            public_keys,
            "SAMP-BEACON-REVEAL",
            context + candidate_digest + reveal.seed,
            reveal.signature,
        )
        expected = domain_hash("SAMP-BEACON-COMMITMENT", context, reveal.seed)
        if not secrets.compare_digest(expected, commitment.commitment):
            raise ProtocolViolation(f"invalid beacon opening from {client_id}")
        seeds.append(reveal.seed)

    return domain_hash("SAMP-BEACON-OUTPUT", context, candidate_digest, *seeds)


def hash_to_field(seed: bytes, label: bytes, modulus: int) -> int:
    if modulus <= 2:
        raise ValueError("modulus must exceed two")
    width = (modulus.bit_length() + 7) // 8
    limit = (1 << (8 * width)) - ((1 << (8 * width)) % modulus)
    counter = 0
    while True:
        block = domain_hash("SAMP-HASH-TO-FIELD", seed, label, counter.to_bytes(8, "big"))
        for offset in range(0, len(block) - width + 1, width):
            value = int.from_bytes(block[offset : offset + width], "big")
            if value < limit:
                return value % modulus
        counter += 1


XOF_CHALLENGE_DOMAIN = "SAMP-XOF-CHALLENGE-V1"
_ARRAY_CODES = {
    width: code
    for code in "BHILQ"
    for width in (array.array(code).itemsize,)
}


def _xof_input(seed: bytes, projection: int, dimension: int, modulus: int) -> bytes:
    domain = XOF_CHALLENGE_DOMAIN.encode("ascii")
    modulus_bytes = modulus.to_bytes((modulus.bit_length() + 7) // 8, "big")
    parts = (seed, projection.to_bytes(8, "big"), dimension.to_bytes(8, "big"), modulus_bytes)
    return b"".join(
        (len(domain).to_bytes(2, "big"), domain)
        + tuple(len(part).to_bytes(8, "big") + part for part in parts)
    )


def _uniform_from_stream(stream: bytes, width: int, bits: int, modulus: int) -> list[int]:
    """Read little-endian width-byte words, keep the low ``bits`` bits, reject >= q."""

    mask = (1 << bits) - 1
    usable = len(stream) - len(stream) % width
    code = _ARRAY_CODES.get(width)
    if code is not None:
        words = array.array(code)
        words.frombytes(stream[:usable])
        if sys.byteorder != "little":
            words.byteswap()
        masked = (word & mask for word in words)
    else:
        masked = (
            int.from_bytes(stream[offset : offset + width], "little") & mask
            for offset in range(0, usable, width)
        )
    return [value for value in masked if value < modulus]


def xof_challenge_vector(seed: bytes, projection: int, dimension: int, modulus: int) -> list[int]:
    """One uniform challenge vector in Z_q^dimension from a SHAKE256 stream.

    The stream is SHAKE256 over a length-prefixed encoding of the domain tag
    ``SAMP-XOF-CHALLENGE-V1``, the seed, the projection index, the dimension
    and the modulus. Coordinates are consecutive ``ceil(bits / 8)``-byte
    little-endian words, where ``bits = (q - 1).bit_length()``, masked to
    ``bits`` bits; a word >= q is rejected (rejection sampling, so each
    accepted coordinate is exactly uniform). SHAKE output is prefix-consistent,
    so lengthening the read only appends to the same stream.
    """

    bits, width, words = _xof_layout(seed, projection, dimension, modulus)
    xof = hashlib.shake_256(_xof_input(seed, projection, dimension, modulus))
    while True:
        values = _uniform_from_stream(xof.digest(words * width), width, bits, modulus)
        if len(values) >= dimension:
            return values[:dimension]
        words *= 2


def _xof_layout(seed: bytes, projection: int, dimension: int, modulus: int) -> tuple[int, int, int]:
    """Validate inputs; return (bits, word width in bytes, initial word count)."""

    if not isinstance(seed, bytes) or len(seed) != 32:
        raise ProtocolViolation("challenge seed must be exactly 32 bytes")
    if modulus < 2 or dimension < 0 or projection < 0:
        raise ProtocolViolation("invalid challenge parameters")
    bits = (modulus - 1).bit_length()
    width = (bits + 7) // 8
    acceptance = modulus / (1 << bits)  # > 1/2
    words = int(dimension / acceptance) + 64 + dimension // 64
    return bits, width, words


def xof_challenge_vector_numpy(seed: bytes, projection: int, dimension: int, modulus: int):
    """Same stream and rejection rule as ``xof_challenge_vector``, as a uint64 array.

    Requires numpy and ``q_v <= 2^64``. ``xof_challenge_vector`` is the
    reference; tests check the two agree element by element.
    """

    import numpy as np

    bits, width, words = _xof_layout(seed, projection, dimension, modulus)
    if width > 8:
        raise ProtocolViolation("numpy challenge path needs verification_modulus <= 2^64")
    mask = np.uint64((1 << bits) - 1)
    bound = np.uint64(modulus) if modulus < 1 << 64 else None
    xof = hashlib.shake_256(_xof_input(seed, projection, dimension, modulus))
    while True:
        raw = np.frombuffer(xof.digest(words * width), dtype=np.uint8)
        if width in (1, 2, 4, 8):
            values = raw.view(np.dtype(f"<u{width}")).astype(np.uint64)
        else:
            columns = raw.reshape(-1, width).astype(np.uint64)
            values = np.zeros(len(columns), dtype=np.uint64)
            for byte in range(width):
                values |= columns[:, byte] << np.uint64(8 * byte)
        values &= mask
        if bound is not None:
            values = values[values < bound]
        if len(values) >= dimension:
            return np.ascontiguousarray(values[:dimension])
        words *= 2


def xof_challenge_vectors(
    seed: bytes, projections: int, dimension: int, modulus: int
) -> list[list[int]]:
    """Challenge vectors r_1..r_s: one XOF stream per (seed, h)."""

    return [
        xof_challenge_vector(seed, projection, dimension, modulus)
        for projection in range(projections)
    ]


def challenge_vectors(seed: bytes, projections: int, dimension: int, modulus: int) -> list[list[int]]:
    """Legacy per-coordinate HashToField challenges, kept to reproduce recorded data."""

    return [
        [hash_to_field(seed, f"{h}:{j}".encode("ascii"), modulus) for j in range(dimension)]
        for h in range(projections)
    ]
