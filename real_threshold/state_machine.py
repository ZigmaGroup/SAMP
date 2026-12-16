"""Abstract SAMP round state machine.

This module enforces transcript order, identity-set rules, digest binding,
public range checks, aborts, and fresh-round retries. Cryptographic signature,
proof, and final projection checks are delegated to ``StateMachineBackend``.
Bulletin-board, DKG, threshold-decryption, and joint-proof services are
external backend dependencies.

Challenges use random-oracle mode (rho_e = empty): ``fix_beacon`` derives the
challenge seed deterministically from the fixed candidate snapshot digest, so
no external beacon signs anything and every verifier can recompute it. Epoch
parameters must satisfy q_v^s > 2^255 so that candidate grinding with Q_H
oracle queries keeps Q_H * q_v^-s negligible.

Identity sets (dropout tolerance after participant selection, G1):

* roster ``R_e``: fixed from ready clients, ``n_min <= |R_e| <= capacity``;
* committed set: clients whose commitment was fixed, a subset of ``R_e`` of
  size at least ``n_min``;
* contributor set ``M_e``: clients whose upload entered the authorized sum, a
  subset of the committed set of size at least ``n_min``.

Each set is fixed exactly once per round by the stage order, so at most one
contributor set ``M_e`` (and one authorized sum) exists per round. A
different subset requires ``retry`` with a fresh round identifier.

The decryption set S is fixed with ``M_e`` and may be re-fixed for the same
sum at most ``MAX_DECRYPTION_SET_REFIXES`` times before authorization
(``refix_decryption_set``); each S may be fixed only once per round.

After the beacon, a round is accepted on one of two paths: the fast path
(``fix_tags`` from every contributor, then ``verify_final``) or the fallback
path (``fix_fallback_openings`` from at least ``t`` share holders, then
``verify_fallback`` on the product of contributor input commitments).
"""

from __future__ import annotations

import secrets
import unicodedata
from dataclasses import dataclass, field
from enum import Enum
from types import MappingProxyType
from typing import Callable, Mapping, Protocol, Sequence

from cryptography.hazmat.primitives.asymmetric.x25519 import (
    X25519PrivateKey,
    X25519PublicKey,
)

from real_threshold.protocol import (
    ProtocolViolation,
    domain_hash,
    xof_challenge_vector,
    xof_challenge_vector_numpy,
    xof_challenge_vectors,
)


ZERO_DIGEST = bytes(32)
CHALLENGE_SEED_DOMAIN = "SAMP-RO-CHALLENGE-SEED-V1"
# V4: challenges are XOF-expanded (SAMP-XOF-CHALLENGE-V1); V3 used per-coordinate
# HashToField. The bump keeps epochs under the two challenge functions apart.
EPOCH_PARAMETERS_DOMAIN = "SAMP-EPOCH-PARAMETERS-V4"
# Beaconless challenges need s * log2(q_v) > 255.
BEACONLESS_SECURITY_BITS = 255
BLS12_381_SCALAR_FIELD = (
    0x73EDA753299D7D483339D80809A1D80553BDA402FFFE5BFEFFFFFFFF00000001
)
# Challenge profiles (paper Section 5.5). P1: Mersenne field for fast 64-bit
# inner products, 9 * 30.99 = 278.99 bits. P2: native BLS12-381 scalar field,
# 2 * 254.86 = 509.71 bits; a single P2 projection (254.86 bits) is rejected.
P1_VERIFICATION_MODULUS = (1 << 31) - 1
P1_PROJECTIONS = 9
P2_VERIFICATION_MODULUS = BLS12_381_SCALAR_FIELD
P2_PROJECTIONS = 2

X25519_FIELD_PRIME = (1 << 255) - 19
# Canonical u-coordinates of the small-order points of Curve25519 and its twist.
X25519_SMALL_ORDER_U = frozenset(
    {
        0,
        1,
        0x00B8495F16056286FDB1329CEB8D09DA6AC49FF1FAE35616AEB8413B7C7AEBE0,
        0x57119FD0DD4E22D8868E1C58C45C44045BEF839C55B1D0B1248C50A3BC959C5F,
        X25519_FIELD_PRIME - 1,
    }
)
_X25519_PROBE = X25519PrivateKey.from_private_bytes(
    domain_hash("SAMP-X25519-ORDER-PROBE-V1")
)


def validate_mask_public_key(key: bytes) -> None:
    """Reject non-canonical and small-order X25519 mask public keys.

    Canonical means the little-endian u-coordinate is below 2^255 - 19, which
    also excludes a set high bit. Small order is checked against the known
    list and, independently, by a clamped scalar multiplication, which yields
    the all-zero output (an error in OpenSSL) exactly for small-order inputs.
    """

    if not isinstance(key, bytes) or len(key) != 32:
        raise ProtocolViolation("mask public key must be exactly 32 bytes")
    u = int.from_bytes(key, "little")
    if u >= X25519_FIELD_PRIME:
        raise ProtocolViolation("mask public key is not a canonical X25519 encoding")
    if u in X25519_SMALL_ORDER_U:
        raise ProtocolViolation("mask public key has small order")
    try:
        shared = _X25519_PROBE.exchange(X25519PublicKey.from_public_bytes(key))
    except ValueError as error:
        raise ProtocolViolation("mask public key has small order") from error
    if shared == bytes(32):
        raise ProtocolViolation("mask public key has small order")


class Stage(str, Enum):
    EPOCH_SETUP = "epoch-setup"
    READINESS_OPEN = "readiness-open"
    ROSTER_FIXED = "roster-fixed"
    COMMITMENTS_FIXED = "commitments-fixed"
    UPLOADS_FIXED = "uploads-fixed"
    DECRYPTION_SET_REFIXED_1 = "decryption-set-refixed-1"
    DECRYPTION_SET_REFIXED_2 = "decryption-set-refixed-2"
    DECRYPTION_AUTHORIZED = "decryption-authorized"
    AGGREGATE_OFFSETS_FIXED = "aggregate-offsets-fixed"
    CANDIDATE_FIXED = "candidate-fixed"
    BEACON_FIXED = "beacon-fixed"
    TAGS_FIXED = "tags-fixed"
    FALLBACK_OPENINGS_FIXED = "fallback-openings-fixed"
    ACCEPTED = "accepted"
    ABORTED = "aborted"


# At most this many re-fixes of S per round, each for the same authorized sum.
# Every re-fix lets a fresh set of holders release a partial decryption of the
# same aggregate (with fresh flooding noise), so each one counts toward the
# statistical leakage budget; the cap bounds that count per round.
MAX_DECRYPTION_SET_REFIXES = 2
DECRYPTION_SET_REFIX_STAGES = (
    Stage.DECRYPTION_SET_REFIXED_1,
    Stage.DECRYPTION_SET_REFIXED_2,
)
assert len(DECRYPTION_SET_REFIX_STAGES) == MAX_DECRYPTION_SET_REFIXES
# Stages after which S is the current decryption set and partials can be
# authorized against it.
DECRYPTION_SET_STAGES = (Stage.UPLOADS_FIXED,) + DECRYPTION_SET_REFIX_STAGES


def decryption_set_refix_payload(
    decryption_set: Sequence[str], abandoned_authorization: bytes
) -> bytes:
    """Re-fix payload: the new S' and tau_ct of the S it replaces (same sum c)."""

    return decryption_set_payload(decryption_set) + _frame(abandoned_authorization)


def _frame(value: bytes) -> bytes:
    return len(value).to_bytes(8, "big") + value


def _text(value: str) -> bytes:
    if (
        not isinstance(value, str)
        or not value
        or unicodedata.normalize("NFC", value) != value
    ):
        raise ProtocolViolation("text fields must be nonempty canonical UTF-8")
    return _frame(value.encode("utf-8"))


def _u64(value: int) -> bytes:
    if (
        not isinstance(value, int)
        or isinstance(value, bool)
        or not 0 <= value < (1 << 64)
    ):
        raise ProtocolViolation("integer must be a canonical uint64")
    return value.to_bytes(8, "big")


def _integer(value: int) -> bytes:
    if not isinstance(value, int) or isinstance(value, bool):
        raise ProtocolViolation("integer fields must use the integer type")
    sign = b"\x01" if value < 0 else b"\x00"
    magnitude = abs(value)
    width = max(1, (magnitude.bit_length() + 7) // 8)
    return sign + _frame(magnitude.to_bytes(width, "big"))


def _bytes(value: bytes, name: str, *, digest: bool = False) -> bytes:
    if not isinstance(value, bytes) or not value:
        raise ProtocolViolation(f"{name} must be nonempty bytes")
    if digest and len(value) != 32:
        raise ProtocolViolation(f"{name} must be exactly 32 bytes")
    return _frame(value)


def _sequence(values: Sequence[bytes]) -> bytes:
    return _u64(len(values)) + b"".join(_frame(value) for value in values)


def _record_digest(domain: str, payload: bytes) -> bytes:
    return domain_hash(domain, payload)


@dataclass(frozen=True)
class EpochParameters:
    protocol_version: str
    setup_epoch_id: bytes
    server_id: str
    registered_clients: tuple[str, ...]
    key_holders: tuple[str, ...]
    threshold: int
    roster_capacity: int
    min_honest: int
    update_dimension: int
    signed_bits: int
    projections: int
    verification_modulus: int
    backend_id: str
    public_key_digest: bytes
    encoding_parameters_digest: bytes
    proof_parameters_digest: bytes

    def validate(self) -> None:
        _text(self.protocol_version)
        _bytes(self.setup_epoch_id, "setup_epoch_id", digest=True)
        _text(self.server_id)
        _text(self.backend_id)
        _bytes(self.public_key_digest, "public_key_digest", digest=True)
        _bytes(
            self.encoding_parameters_digest,
            "encoding_parameters_digest",
            digest=True,
        )
        _bytes(self.proof_parameters_digest, "proof_parameters_digest", digest=True)
        if not self.registered_clients:
            raise ProtocolViolation("an epoch requires registered clients")
        if len(set(self.registered_clients)) != len(self.registered_clients):
            raise ProtocolViolation("registered client identities must be unique")
        if len(set(self.key_holders)) != len(self.key_holders):
            raise ProtocolViolation("key-holder identities must be unique")
        if not set(self.key_holders).issubset(self.registered_clients):
            raise ProtocolViolation("key holders must be registered clients")
        if not 1 <= self.threshold <= len(self.key_holders):
            raise ProtocolViolation("threshold must fit the key-holder set")
        if not self.threshold <= self.roster_capacity <= len(self.registered_clients):
            raise ProtocolViolation("roster capacity must fit registered clients")
        # h_min >= 2: with one honest update, t-1 colluding clients could
        # subtract their own inputs from the authorized sum and recover it.
        if (
            not isinstance(self.min_honest, int)
            or isinstance(self.min_honest, bool)
            or self.min_honest < 2
        ):
            raise ProtocolViolation("min_honest (h_min) must be an integer >= 2")
        if self.n_min > self.roster_capacity:
            raise ProtocolViolation("n_min = t - 1 + h_min exceeds roster capacity")
        if self.update_dimension < 1 or self.signed_bits < 2 or self.projections < 1:
            raise ProtocolViolation("dimension, signed bits, and projections must be positive")
        if self.verification_modulus <= 2:
            raise ProtocolViolation("verification modulus must exceed two")
        if not beaconless_challenge_space_suffices(
            self.verification_modulus, self.projections
        ):
            raise ProtocolViolation(
                "beaconless challenges require "
                "projections * log2(verification_modulus) > 255"
            )
        delta = (1 << (self.signed_bits - 1)) - 1
        if 2 * self.roster_capacity * delta >= self.verification_modulus:
            raise ProtocolViolation("aggregate range does not fit verification modulus")

    @property
    def payload(self) -> bytes:
        self.validate()
        return b"".join(
            (
                _text(self.protocol_version),
                _bytes(self.setup_epoch_id, "setup_epoch_id", digest=True),
                _text(self.server_id),
                _sequence([_text(item) for item in self.registered_clients]),
                _sequence([_text(item) for item in self.key_holders]),
                _u64(self.threshold),
                _u64(self.roster_capacity),
                _u64(self.min_honest),
                _u64(self.update_dimension),
                _u64(self.signed_bits),
                _u64(self.projections),
                _integer(self.verification_modulus),
                _text(self.backend_id),
                _bytes(self.public_key_digest, "public_key_digest", digest=True),
                _bytes(
                    self.encoding_parameters_digest,
                    "encoding_parameters_digest",
                    digest=True,
                ),
                _bytes(
                    self.proof_parameters_digest,
                    "proof_parameters_digest",
                    digest=True,
                ),
            )
        )

    @property
    def n_min(self) -> int:
        """Minimum active-set size n_min = t - 1 + h_min.

        Fewer than t clients are corrupted, so every identity set of at least
        n_min clients contains at least h_min honest contributors.
        """

        return self.threshold - 1 + self.min_honest

    @property
    def digest(self) -> bytes:
        return _record_digest(EPOCH_PARAMETERS_DOMAIN, self.payload)


def beaconless_challenge_space_suffices(modulus: int, projections: int) -> bool:
    """Return whether modulus ** projections > 2 ** 255, without huge powers."""

    if not isinstance(modulus, int) or not isinstance(projections, int):
        return False
    if projections < 1 or modulus <= 2:
        return False
    if (modulus - 1).bit_length() > BEACONLESS_SECURITY_BITS:
        return True
    if projections > BEACONLESS_SECURITY_BITS:
        return True  # modulus >= 3, so log2(modulus) > 1
    return modulus**projections > 1 << BEACONLESS_SECURITY_BITS


class ContextRecord(Protocol):
    setup_epoch_id: bytes
    round_id: int

    @property
    def payload(self) -> bytes: ...


@dataclass(frozen=True)
class ReadinessRecord:
    setup_epoch_id: bytes
    round_id: int
    client_id: str
    ready: bool
    signature: bytes

    @property
    def payload(self) -> bytes:
        return b"".join(
            (
                _bytes(self.setup_epoch_id, "setup_epoch_id", digest=True),
                _u64(self.round_id),
                _text(self.client_id),
                b"\x01" if self.ready else b"\x00",
            )
        )


@dataclass(frozen=True)
class CommitmentRecord:
    setup_epoch_id: bytes
    round_id: int
    client_id: str
    commitment: bytes
    signature: bytes

    @property
    def payload(self) -> bytes:
        return b"".join(
            (
                _bytes(self.setup_epoch_id, "setup_epoch_id", digest=True),
                _u64(self.round_id),
                _text(self.client_id),
                _bytes(self.commitment, "commitment"),
            )
        )

    @property
    def commitment_digest(self) -> bytes:
        return domain_hash("SAMP-COMMITMENT-V1", self.commitment)


@dataclass(frozen=True)
class UploadRecord:
    setup_epoch_id: bytes
    round_id: int
    client_id: str
    commitment_manifest_digest: bytes
    commitment_digest: bytes
    ciphertext: bytes
    private_offset_bundle_digest: bytes
    mask_public_key: bytes
    proof: bytes
    signature: bytes

    @property
    def payload(self) -> bytes:
        """Signed upload content.

        ``mask_public_key`` is the client's per-round X25519 key for pairwise
        tag masks. Binding it here fixes every contributor's mask key together
        with M_e at UPLOADS_FIXED, before any challenge exists.
        """

        return b"".join(
            (
                _bytes(self.setup_epoch_id, "setup_epoch_id", digest=True),
                _u64(self.round_id),
                _text(self.client_id),
                _bytes(
                    self.commitment_manifest_digest,
                    "commitment_manifest_digest",
                    digest=True,
                ),
                _bytes(self.commitment_digest, "commitment_digest", digest=True),
                _bytes(self.ciphertext, "ciphertext"),
                _bytes(
                    self.private_offset_bundle_digest,
                    "private_offset_bundle_digest",
                    digest=True,
                ),
                _bytes(self.mask_public_key, "mask_public_key", digest=True),
                _bytes(self.proof, "upload proof"),
            )
        )


@dataclass(frozen=True)
class OffsetRecord:
    setup_epoch_id: bytes
    round_id: int
    client_id: str
    authorization_digest: bytes
    offsets: tuple[int, ...]
    proof: bytes
    signature: bytes

    @property
    def payload(self) -> bytes:
        return b"".join(
            (
                _bytes(self.setup_epoch_id, "setup_epoch_id", digest=True),
                _u64(self.round_id),
                _text(self.client_id),
                _bytes(self.authorization_digest, "authorization_digest", digest=True),
                _sequence([_integer(value) for value in self.offsets]),
                _bytes(self.proof, "offset proof"),
            )
        )


@dataclass(frozen=True)
class PartialDecryptionRecord:
    setup_epoch_id: bytes
    round_id: int
    key_holder_id: str
    authorization_digest: bytes
    partial_decryption: bytes
    validity_proof: bytes
    signature: bytes

    @property
    def payload(self) -> bytes:
        return b"".join(
            (
                _bytes(self.setup_epoch_id, "setup_epoch_id", digest=True),
                _u64(self.round_id),
                _text(self.key_holder_id),
                _bytes(self.authorization_digest, "authorization_digest", digest=True),
                _bytes(self.partial_decryption, "partial decryption"),
                _bytes(self.validity_proof, "partial-decryption validity proof"),
            )
        )


@dataclass(frozen=True)
class CandidateRecord:
    setup_epoch_id: bytes
    round_id: int
    signer_id: str
    authorization_digest: bytes
    decryption_share_ids: tuple[str, ...]
    candidate: tuple[int, ...]
    signature: bytes

    @property
    def payload(self) -> bytes:
        return b"".join(
            (
                _bytes(self.setup_epoch_id, "setup_epoch_id", digest=True),
                _u64(self.round_id),
                _text(self.signer_id),
                _bytes(self.authorization_digest, "authorization_digest", digest=True),
                _sequence([_text(item) for item in self.decryption_share_ids]),
                _sequence([_integer(value) for value in self.candidate]),
            )
        )


def derive_challenge_seed(
    setup_epoch_id: bytes, round_id: int, candidate_digest: bytes
) -> bytes:
    """Random-oracle challenge seed H(tr_e) with rho_e = empty.

    ``candidate_digest`` is the CANDIDATE_FIXED snapshot digest, which chains
    the epoch parameters, roster, commitments, contributor uploads, aggregate,
    decryption authorization, offsets, and candidate x*.
    """

    return domain_hash(
        CHALLENGE_SEED_DOMAIN,
        _bytes(setup_epoch_id, "setup_epoch_id", digest=True),
        _u64(round_id),
        _bytes(candidate_digest, "candidate_digest", digest=True),
    )


@dataclass(frozen=True)
class BeaconRecord:
    """Deterministic challenge seed; recomputable by every verifier."""

    setup_epoch_id: bytes
    round_id: int
    candidate_digest: bytes
    output: bytes

    @classmethod
    def derive(
        cls, setup_epoch_id: bytes, round_id: int, candidate_digest: bytes
    ) -> "BeaconRecord":
        return cls(
            setup_epoch_id,
            round_id,
            candidate_digest,
            derive_challenge_seed(setup_epoch_id, round_id, candidate_digest),
        )

    @property
    def payload(self) -> bytes:
        return b"".join(
            (
                _bytes(self.setup_epoch_id, "setup_epoch_id", digest=True),
                _u64(self.round_id),
                _bytes(self.candidate_digest, "candidate_digest", digest=True),
                _bytes(self.output, "challenge seed", digest=True),
            )
        )


def round_challenges(
    parameters: EpochParameters, beacon: BeaconRecord
) -> list[list[int]]:
    """Challenge vectors r_{e,h} in Z_q^d, h < s: one SHAKE256 stream per (seed, h).

    Coordinates are drawn by rejection sampling (``xof_challenge_vectors``,
    domain ``SAMP-XOF-CHALLENGE-V1``). The legacy per-coordinate
    ``challenge_vectors`` is kept only to reproduce recorded data.
    """

    return xof_challenge_vectors(
        beacon.output,
        parameters.projections,
        parameters.update_dimension,
        parameters.verification_modulus,
    )


def shamir_point(parameters: EpochParameters, client_id: str) -> int:
    """Shamir evaluation point of an identity: 1 + its registered index."""

    try:
        return parameters.registered_clients.index(client_id) + 1
    except ValueError as error:
        raise ProtocolViolation(f"{client_id} is not a registered client") from error


def lagrange_at_zero(points: Sequence[tuple[int, int]], modulus: int) -> int:
    """Interpolate the polynomial through ``points`` and evaluate it at 0."""

    return lagrange_at(points, 0, modulus)


def lagrange_at(points: Sequence[tuple[int, int]], target: int, modulus: int) -> int:
    xs = [x for x, _ in points]
    if len(set(xs)) != len(xs) or any(x % modulus == target % modulus for x in xs):
        raise ProtocolViolation("Shamir points must be distinct and nonzero")
    total = 0
    for i, (x_i, y_i) in enumerate(points):
        numerator, denominator = 1, 1
        for j, (x_j, _) in enumerate(points):
            if i != j:
                numerator = numerator * (target - x_j) % modulus
                denominator = denominator * (x_i - x_j) % modulus
        total = (total + y_i * numerator * pow(denominator, -1, modulus)) % modulus
    return total


def reconstruct_shared_vector(
    shares: Mapping[int, Sequence[int]], threshold: int, modulus: int, name: str
) -> tuple[int, ...]:
    """Reconstruct a Shamir-shared vector from shares keyed by evaluation point.

    Uses the ``threshold`` lowest points and rejects the set if any further
    share does not lie on the same degree ``threshold - 1`` polynomials.
    """

    if len(shares) < threshold:
        raise ProtocolViolation(f"fewer than threshold {name} shares")
    lengths = {len(values) for values in shares.values()}
    if len(lengths) != 1:
        raise ProtocolViolation(f"{name} shares have different lengths")
    ordered = sorted(shares)
    basis, extra = ordered[:threshold], ordered[threshold:]
    result = []
    for index in range(lengths.pop()):
        points = [(x, shares[x][index] % modulus) for x in basis]
        for x in extra:
            if lagrange_at(points, x, modulus) != shares[x][index] % modulus:
                raise ProtocolViolation(f"inconsistent {name} shares")
        result.append(lagrange_at_zero(points, modulus))
    return tuple(result)


def candidate_range_bound(contributor_count: int, signed_bits: int) -> int:
    """Largest |x*_j| for a sum of ``contributor_count`` canonical inputs."""

    return contributor_count * ((1 << (signed_bits - 1)) - 1)


def check_candidate_range(
    candidate: Sequence[int], contributor_count: int, signed_bits: int
) -> None:
    """Reject any coordinate outside [-|M_e| * Delta, |M_e| * Delta].

    Epoch parameters require ``2 * capacity * Delta < q_v``, so two in-range
    candidates that agree modulo q_v in every coordinate are equal: adding a
    nonzero multiple of q_v to a coordinate always leaves the range.
    """

    bound = candidate_range_bound(contributor_count, signed_bits)
    for value in candidate:
        if (
            not isinstance(value, int)
            or isinstance(value, bool)
            or value < -bound
            or value > bound
        ):
            raise ProtocolViolation("candidate is outside the public aggregate range")


def projections_mod(
    candidate: Sequence[int], seed: bytes, projections: int, modulus: int
) -> list[int]:
    """<r_h, [x*]_q> mod q for h < s, r_h from ``xof_challenge_vector``.

    Uses numpy when it is installed and q <= 2^31 (exact uint64 arithmetic);
    the numpy challenge path is tested equal to the reference element by element.
    """

    dimension = len(candidate)
    try:
        import numpy as np
    except ImportError:
        np = None
    if np is None or modulus > 1 << 31:
        reduced = [value % modulus for value in candidate]
        return [
            sum(
                r * x
                for r, x in zip(
                    xof_challenge_vector(seed, h, dimension, modulus), reduced
                )
            )
            % modulus
            for h in range(projections)
        ]
    chunk = 1 << 16  # partial sums of products < 2^62 / 2^16 lanes stay < 2^64
    reduced = np.mod(np.asarray(candidate, dtype=np.int64), modulus).astype(np.uint64)
    pad = (-dimension) % chunk
    low = np.concatenate((reduced & np.uint64(0xFFFF), np.zeros(pad, np.uint64)))
    high = np.concatenate((reduced >> np.uint64(16), np.zeros(pad, np.uint64)))
    low, high = low.reshape(-1, chunk), high.reshape(-1, chunk)
    values = []
    for h in range(projections):
        r = xof_challenge_vector_numpy(seed, h, dimension, modulus)
        r = np.concatenate((r, np.zeros(pad, np.uint64))).reshape(-1, chunk)
        low_sum = int((r * low).sum(axis=1, dtype=np.uint64).astype(object).sum())
        high_sum = int((r * high).sum(axis=1, dtype=np.uint64).astype(object).sum())
        values.append(((high_sum << 16) + low_sum) % modulus)
    return values


def aggregate_projection_check(
    *,
    candidate: Sequence[int],
    contributor_count: int,
    signed_bits: int,
    verification_modulus: int,
    projections: int,
    challenge_seed: bytes,
    aggregate_offsets: Sequence[int],
    tag_sums: Sequence[int],
) -> None:
    """Fast-path verification of an unpacked candidate x*.

    Checks the public range of x* over |M_e| contributors, then for every
    h < s that sum_i pi_{i,h} = <r_h, [x*]_q> + beta_h (mod q_v), with r_h the
    XOF challenge from ``challenge_seed``. Raises ``ProtocolViolation``.
    This is the check ``SampRoundStateMachine.accept`` applies on the fast path.
    """

    if not beaconless_challenge_space_suffices(verification_modulus, projections):
        raise ProtocolViolation(
            "beaconless challenges require projections * log2(verification_modulus) > 255"
        )
    if len(aggregate_offsets) != projections or len(tag_sums) != projections:
        raise ProtocolViolation("projection count mismatch")
    check_candidate_range(candidate, contributor_count, signed_bits)
    values = projections_mod(candidate, challenge_seed, projections, verification_modulus)
    for h, (value, beta, tag_sum) in enumerate(zip(values, aggregate_offsets, tag_sums)):
        if (value + beta - tag_sum) % verification_modulus:
            raise ProtocolViolation(f"aggregate projection check failed at h = {h}")


@dataclass(frozen=True)
class TagRecord:
    setup_epoch_id: bytes
    round_id: int
    client_id: str
    candidate_digest: bytes
    beacon_digest: bytes
    tags: tuple[int, ...]
    proof: bytes
    signature: bytes

    @property
    def payload(self) -> bytes:
        return b"".join(
            (
                _bytes(self.setup_epoch_id, "setup_epoch_id", digest=True),
                _u64(self.round_id),
                _text(self.client_id),
                _bytes(self.candidate_digest, "candidate_digest", digest=True),
                _bytes(self.beacon_digest, "beacon_digest", digest=True),
                _sequence([_integer(value) for value in self.tags]),
                _bytes(self.proof, "tag proof"),
            )
        )


@dataclass(frozen=True)
class BlindingShareRecord:
    """One holder's share of the aggregate commitment randomness.

    ``opening_share`` is the holder's share of sum_{i in M_e} omega_i, encoded
    by the backend; the state machine treats it as opaque bytes. At least t
    shares let the verifier reconstruct W = sum omega_i for the fallback check
    prod_{i in M_e} D^x_i == Com(x*; W) on the input commitments.
    """

    setup_epoch_id: bytes
    round_id: int
    client_id: str
    authorization_digest: bytes
    opening_share: bytes
    proof: bytes
    signature: bytes

    @property
    def payload(self) -> bytes:
        return b"".join(
            (
                _bytes(self.setup_epoch_id, "setup_epoch_id", digest=True),
                _u64(self.round_id),
                _text(self.client_id),
                _bytes(self.authorization_digest, "authorization_digest", digest=True),
                _bytes(self.opening_share, "opening share"),
                _bytes(self.proof, "opening-share proof"),
            )
        )


class StateMachineBackend(Protocol):
    """Abstract verification boundary; no implementation is supplied here."""

    def verify_signature(
        self, signer_id: str, domain: str, payload: bytes, signature: bytes
    ) -> bool: ...

    def verify_upload(
        self, record: UploadRecord, commitment: CommitmentRecord
    ) -> bool: ...

    def verify_offset(
        self, record: OffsetRecord, commitments: Sequence[CommitmentRecord]
    ) -> bool: ...

    def verify_partial_decryption(
        self, record: PartialDecryptionRecord, aggregate_ciphertext: bytes
    ) -> bool: ...

    def verify_tag(
        self,
        record: TagRecord,
        commitment: CommitmentRecord,
        candidate: CandidateRecord,
        beacon: BeaconRecord,
    ) -> bool: ...

    def verify_final(
        self,
        candidate: CandidateRecord,
        beacon: BeaconRecord,
        offsets: Sequence[OffsetRecord],
        tags: Sequence[TagRecord],
    ) -> bool: ...

    def verify_blinding_share(
        self, record: BlindingShareRecord, commitments: Sequence[CommitmentRecord]
    ) -> bool: ...

    def verify_fallback(
        self,
        candidate: CandidateRecord,
        commitments: Sequence[CommitmentRecord],
        openings: Sequence[BlindingShareRecord],
    ) -> bool: ...


def canonical_decryption_set(
    parameters: EpochParameters, members: Sequence[str]
) -> tuple[str, ...]:
    """S as a subset of the key holders, |S| >= t, in key-holder order."""

    if isinstance(members, (str, bytes)):
        raise ProtocolViolation("decryption set must be a sequence of identities")
    chosen = list(members)
    if len(set(chosen)) != len(chosen):
        raise ProtocolViolation("duplicate identity in the decryption set")
    if not set(chosen).issubset(parameters.key_holders):
        raise ProtocolViolation("decryption set member is not a key holder")
    if len(chosen) < parameters.threshold:
        raise ProtocolViolation("decryption set is smaller than the threshold")
    return tuple(item for item in parameters.key_holders if item in chosen)


def decryption_set_payload(decryption_set: Sequence[str]) -> bytes:
    return _sequence([_text(item) for item in decryption_set])


def authorization_digest(
    head: bytes, aggregate_ciphertext: bytes, decryption_set: Sequence[str]
) -> bytes:
    """tau_ct: binds the transcript head, the authorized sum, and S."""

    return domain_hash(
        "SAMP-AUTHORIZED-CIPHERTEXT-V2",
        head,
        aggregate_ciphertext,
        decryption_set_payload(decryption_set),
    )


@dataclass(frozen=True)
class StageSnapshot:
    stage: Stage
    previous_digest: bytes
    payload_digest: bytes
    digest: bytes


@dataclass
class SampRoundStateMachine:
    parameters: EpochParameters
    round_id: int
    backend: StateMachineBackend
    require_stage_certificates: bool = False
    stage: Stage = field(init=False)
    history: list[StageSnapshot] = field(init=False, default_factory=list)
    readiness: Mapping[str, ReadinessRecord] = field(init=False, default_factory=dict)
    roster: tuple[str, ...] = field(init=False, default=())
    commitments: Mapping[str, CommitmentRecord] = field(init=False, default_factory=dict)
    uploads: Mapping[str, UploadRecord] = field(init=False, default_factory=dict)
    aggregate_ciphertext: bytes | None = field(init=False, default=None)
    decryption_set: tuple[str, ...] | None = field(init=False, default=None)
    # Every S fixed this round, in order; the last is ``decryption_set``.
    decryption_sets: tuple[tuple[str, ...], ...] = field(init=False, default=())
    authorization_digest: bytes | None = field(init=False, default=None)
    partial_decryptions: Mapping[str, PartialDecryptionRecord] = field(
        init=False, default_factory=dict
    )
    offsets: Mapping[str, OffsetRecord] = field(init=False, default_factory=dict)
    candidate: CandidateRecord | None = field(init=False, default=None)
    beacon: BeaconRecord | None = field(init=False, default=None)
    tags: Mapping[str, TagRecord] = field(init=False, default_factory=dict)
    fallback_openings: Mapping[str, BlindingShareRecord] = field(
        init=False, default_factory=dict
    )
    abort_reason: str | None = field(init=False, default=None)
    _stage_certificates: dict[Stage, bytes] = field(
        init=False, default_factory=dict, repr=False
    )

    def __post_init__(self) -> None:
        self.parameters.validate()
        _u64(self.round_id)
        self.stage = Stage.EPOCH_SETUP
        self._append(Stage.EPOCH_SETUP, self.parameters.payload)

    @property
    def head(self) -> bytes:
        return self.history[-1].digest

    @property
    def stage_certificates(self) -> Mapping[Stage, bytes]:
        return MappingProxyType(dict(self._stage_certificates))

    @property
    def committed(self) -> tuple[str, ...]:
        """Committed identities, in roster order."""

        return tuple(item for item in self.roster if item in self.commitments)

    @property
    def contributors(self) -> tuple[str, ...]:
        """Contributor set M_e (uploads in the authorized sum), in roster order."""

        return tuple(item for item in self.roster if item in self.uploads)

    @property
    def commitment_manifest_digest(self) -> bytes:
        return self._snapshot(Stage.COMMITMENTS_FIXED).digest

    @property
    def candidate_digest(self) -> bytes:
        return self._snapshot(Stage.CANDIDATE_FIXED).digest

    @property
    def beacon_digest(self) -> bytes:
        return self._snapshot(Stage.BEACON_FIXED).digest

    def _snapshot(self, stage: Stage) -> StageSnapshot:
        for item in self.history:
            if item.stage == stage:
                return item
        raise ProtocolViolation(f"stage has not been fixed: {stage.value}")

    def _append(self, stage: Stage, payload: bytes) -> None:
        previous = self.history[-1].digest if self.history else ZERO_DIGEST
        payload_digest = domain_hash("SAMP-STAGE-PAYLOAD-V1", payload)
        digest = domain_hash(
            "SAMP-STAGE-SNAPSHOT-V1",
            self.parameters.setup_epoch_id,
            _u64(self.round_id),
            stage.value.encode("ascii"),
            previous,
            payload_digest,
        )
        self.history.append(StageSnapshot(stage, previous, payload_digest, digest))
        self.stage = stage

    def _require_stage(self, expected: Stage | tuple[Stage, ...]) -> None:
        allowed = expected if isinstance(expected, tuple) else (expected,)
        if self.stage not in allowed:
            names = " or ".join(item.value for item in allowed)
            raise ProtocolViolation(f"expected stage {names}, found {self.stage.value}")
        if self.require_stage_certificates and self.stage not in self._stage_certificates:
            raise ProtocolViolation(
                f"stage lacks a quorum certificate: {self.stage.value}"
            )

    def certify_current_stage(self, certificate_digest: bytes) -> None:
        _bytes(certificate_digest, "stage certificate digest", digest=True)
        existing = self._stage_certificates.get(self.stage)
        if existing is not None and existing != certificate_digest:
            raise ProtocolViolation("stage already has a different certificate")
        self._stage_certificates[self.stage] = certificate_digest

    def _context(self, record: ContextRecord) -> None:
        if record.setup_epoch_id != self.parameters.setup_epoch_id:
            raise ProtocolViolation("record setup epoch mismatch")
        if record.round_id != self.round_id:
            raise ProtocolViolation("record round mismatch")

    def _signature(
        self, signer_id: str, domain: str, payload: bytes, signature: bytes
    ) -> None:
        if not self.backend.verify_signature(signer_id, domain, payload, signature):
            raise ProtocolViolation(f"invalid {domain} signature from {signer_id}")

    def open_readiness(self) -> None:
        self._require_stage(Stage.EPOCH_SETUP)
        self._append(Stage.READINESS_OPEN, b"SAMP-READINESS-OPEN-V1")

    def post_readiness(self, record: ReadinessRecord) -> None:
        self._require_stage(Stage.READINESS_OPEN)
        self._context(record)
        if record.client_id not in self.parameters.registered_clients:
            raise ProtocolViolation("readiness identity is not registered")
        self._signature(
            record.client_id, "SAMP-READINESS-V1", record.payload, record.signature
        )
        self.readiness[record.client_id] = record

    def fix_roster(self, ordered_client_ids: Sequence[str]) -> None:
        self._require_stage(Stage.READINESS_OPEN)
        roster = tuple(ordered_client_ids)
        if len(set(roster)) != len(roster):
            raise ProtocolViolation("roster identities must be unique")
        if not self.parameters.n_min <= len(roster) <= self.parameters.roster_capacity:
            raise ProtocolViolation("roster size is outside [n_min, roster_capacity]")
        for client_id in roster:
            record = self.readiness.get(client_id)
            if record is None or not record.ready:
                raise ProtocolViolation(f"client is not ready: {client_id}")
        readiness_digests = [
            _record_digest("SAMP-READINESS-RECORD-V1", self.readiness[item].payload)
            for item in roster
        ]
        self.roster = roster
        self.readiness = MappingProxyType(dict(self.readiness))
        self._append(
            Stage.ROSTER_FIXED,
            _sequence([_text(item) for item in roster]) + _sequence(readiness_digests),
        )

    def fix_commitments(self, records: Sequence[CommitmentRecord]) -> None:
        """Fix the committed set: a subset of the roster of size >= n_min.

        Rostered clients that drop before committing are excluded; no honest
        client has encrypted yet, so exclusion reveals nothing.
        """

        self._require_stage(Stage.ROSTER_FIXED)
        by_id = self._minimum_subset(records, self.roster, "fixed roster", "commitments")
        for client_id, record in by_id.items():
            self._signature(
                client_id, "SAMP-COMMITMENT-RECORD-V1", record.payload, record.signature
            )
        self.commitments = MappingProxyType(dict(by_id))
        ordered = [
            _record_digest("SAMP-COMMITMENT-RECORD-V1", by_id[item].payload)
            for item in self.committed
        ]
        self._append(Stage.COMMITMENTS_FIXED, _sequence(ordered))

    def fix_uploads(
        self,
        records: Sequence[UploadRecord],
        proposed_aggregate: bytes,
        aggregate: Callable[[Sequence[bytes]], bytes],
        *,
        decryption_set: Sequence[str] | None = None,
    ) -> None:
        """Fix the contributor set M_e, its exact homomorphic sum, and S.

        M_e is any subset of the committed set with |M_e| >= n_min. The stage
        order fixes M_e once per round, so decryptors can authorize at most
        one sum per round; this blocks same-round subset subtraction.

        ``decryption_set`` S (default: every key holder) is fixed here,
        before any share release: it enters the stage payload and the
        authorization digest, and only the members of S may release partial
        decryptions for it. ``refix_decryption_set`` may later replace S for
        the same sum (at most ``MAX_DECRYPTION_SET_REFIXES`` times).
        """

        self._require_stage(Stage.COMMITMENTS_FIXED)
        _bytes(proposed_aggregate, "aggregate ciphertext")
        chosen = canonical_decryption_set(
            self.parameters,
            self.parameters.key_holders if decryption_set is None else decryption_set,
        )
        by_id = self._minimum_subset(records, self.committed, "committed set", "uploads")
        for client_id, record in by_id.items():
            commitment = self.commitments[client_id]
            if record.commitment_manifest_digest != self.commitment_manifest_digest:
                raise ProtocolViolation("upload commitment-manifest digest mismatch")
            if record.commitment_digest != commitment.commitment_digest:
                raise ProtocolViolation("upload commitment digest mismatch")
            self._signature(
                client_id, "SAMP-UPLOAD-RECORD-V2", record.payload, record.signature
            )
            if not self.backend.verify_upload(record, commitment):
                raise ProtocolViolation(f"invalid upload proof from {client_id}")
            # Handled like an invalid proof: the server must exclude the client.
            try:
                validate_mask_public_key(record.mask_public_key)
            except ProtocolViolation as error:
                raise ProtocolViolation(
                    f"invalid mask public key from {client_id}: {error}"
                ) from error
        contributors = tuple(item for item in self.roster if item in by_id)
        recomputed = aggregate([by_id[item].ciphertext for item in contributors])
        if not secrets.compare_digest(recomputed, proposed_aggregate):
            raise ProtocolViolation(
                "aggregate is not the exact contributor-set ciphertext sum"
            )
        self.uploads = MappingProxyType(dict(by_id))
        self.aggregate_ciphertext = proposed_aggregate
        self.decryption_set = chosen
        self.decryption_sets = (chosen,)
        ordered = [
            _record_digest("SAMP-UPLOAD-RECORD-V2", by_id[item].payload)
            for item in contributors
        ]
        self._append(
            Stage.UPLOADS_FIXED,
            _sequence(ordered)
            + _frame(proposed_aggregate)
            + decryption_set_payload(chosen),
        )

    def refix_decryption_set(self, decryption_set: Sequence[str]) -> bytes:
        """Replace S by S' for the same authorized sum c; return tau_ct(S').

        Allowed before ``DECRYPTION_AUTHORIZED`` when a member of S does not
        release. The sum is not an argument: M_e and c stay as fixed at
        ``UPLOADS_FIXED``, so a re-fix cannot authorize a different sum. S'
        must differ from every S already fixed this round, so a holder
        releases at most once per (round, S). The new stage head enters
        tau_ct(S'), so partials released for an abandoned S do not count for
        S'. Every re-fix permits one more set of releases of the same sum and
        counts toward the statistical leakage budget.
        """

        self._require_stage(DECRYPTION_SET_STAGES)
        index = DECRYPTION_SET_STAGES.index(self.stage)
        if index >= MAX_DECRYPTION_SET_REFIXES:
            raise ProtocolViolation("decryption-set re-fix limit reached for this round")
        abandoned = self.expected_authorization_digest
        chosen = canonical_decryption_set(self.parameters, decryption_set)
        if chosen in self.decryption_sets:
            raise ProtocolViolation("decryption set was already fixed in this round")
        self.decryption_set = chosen
        self.decryption_sets = self.decryption_sets + (chosen,)
        self._append(
            DECRYPTION_SET_REFIX_STAGES[index],
            decryption_set_refix_payload(chosen, abandoned),
        )
        return authorization_digest(self.head, self.aggregate_ciphertext, chosen)

    @property
    def expected_authorization_digest(self) -> bytes:
        self._require_stage(DECRYPTION_SET_STAGES)
        if self.aggregate_ciphertext is None or self.decryption_set is None:
            raise ProtocolViolation("aggregate ciphertext is unavailable")
        return authorization_digest(
            self.head, self.aggregate_ciphertext, self.decryption_set
        )

    def authorize_decryption(
        self, records: Sequence[PartialDecryptionRecord]
    ) -> bytes:
        self._require_stage(DECRYPTION_SET_STAGES)
        if self.aggregate_ciphertext is None:
            raise ProtocolViolation("aggregate ciphertext is unavailable")
        authorization = self.expected_authorization_digest
        by_id: dict[str, PartialDecryptionRecord] = {}
        for record in records:
            self._context(record)
            if record.key_holder_id in by_id:
                raise ProtocolViolation("duplicate partial-decryption identity")
            if record.key_holder_id not in self.parameters.key_holders:
                raise ProtocolViolation("unknown partial-decryption identity")
            if record.key_holder_id not in self.decryption_set:
                raise ProtocolViolation(
                    "partial decryption from outside the fixed decryption set"
                )
            if record.authorization_digest != authorization:
                raise ProtocolViolation("partial decryption authorization mismatch")
            self._signature(
                record.key_holder_id,
                "SAMP-PARTIAL-DECRYPTION-V1",
                record.payload,
                record.signature,
            )
            if not self.backend.verify_partial_decryption(
                record, self.aggregate_ciphertext
            ):
                raise ProtocolViolation(
                    f"invalid partial decryption from {record.key_holder_id}"
                )
            by_id[record.key_holder_id] = record
        if len(by_id) < self.parameters.threshold:
            raise ProtocolViolation("fewer than threshold partial decryptions")
        if set(by_id) != set(self.decryption_set):
            raise ProtocolViolation(
                "partial decryptions must come from exactly the fixed decryption set"
            )
        self.authorization_digest = authorization
        self.partial_decryptions = MappingProxyType(dict(by_id))
        ordered = [
            _record_digest("SAMP-PARTIAL-DECRYPTION-V1", by_id[item].payload)
            for item in sorted(by_id)
        ]
        self._append(
            Stage.DECRYPTION_AUTHORIZED,
            _sequence(ordered) + _frame(authorization),
        )
        return authorization

    def fix_aggregate_offsets(self, records: Sequence[OffsetRecord]) -> None:
        self._require_stage(Stage.DECRYPTION_AUTHORIZED)
        if self.authorization_digest is None:
            raise ProtocolViolation("authorized ciphertext digest is unavailable")
        by_id = self._unique_records(records)
        if len(by_id) < self.parameters.threshold:
            raise ProtocolViolation("fewer than threshold aggregate-offset records")
        if not set(by_id).issubset(self.roster):
            raise ProtocolViolation("aggregate-offset identity is outside the roster")
        # Aggregate offsets sum the polynomials of contributors only.
        commitments = self._contributor_commitments()
        for client_id, record in by_id.items():
            if record.authorization_digest != self.authorization_digest:
                raise ProtocolViolation("aggregate-offset authorization mismatch")
            if len(record.offsets) != self.parameters.projections:
                raise ProtocolViolation("aggregate-offset projection count mismatch")
            if any(
                not isinstance(value, int)
                or isinstance(value, bool)
                or value < 0
                or value >= self.parameters.verification_modulus
                for value in record.offsets
            ):
                raise ProtocolViolation("noncanonical aggregate-offset field element")
            self._signature(
                client_id, "SAMP-OFFSET-RECORD-V1", record.payload, record.signature
            )
            if not self.backend.verify_offset(record, commitments):
                raise ProtocolViolation(f"invalid aggregate-offset proof from {client_id}")
        self.offsets = MappingProxyType(dict(by_id))
        ordered = [
            _record_digest("SAMP-OFFSET-RECORD-V1", by_id[item].payload)
            for item in sorted(by_id)
        ]
        self._append(Stage.AGGREGATE_OFFSETS_FIXED, _sequence(ordered))

    def fix_candidate(self, record: CandidateRecord) -> None:
        self._require_stage(Stage.AGGREGATE_OFFSETS_FIXED)
        self._context(record)
        if record.signer_id != self.parameters.server_id:
            raise ProtocolViolation("candidate signer is not the registered server")
        if record.authorization_digest != self.authorization_digest:
            raise ProtocolViolation("candidate authorization digest mismatch")
        if len(set(record.decryption_share_ids)) != len(record.decryption_share_ids):
            raise ProtocolViolation("decryption-share identities must be unique")
        if len(record.decryption_share_ids) < self.parameters.threshold:
            raise ProtocolViolation("candidate has fewer than threshold decryption shares")
        if not set(record.decryption_share_ids).issubset(self.partial_decryptions):
            raise ProtocolViolation("candidate uses an unaccepted decryption share")
        if len(record.candidate) != self.parameters.update_dimension:
            raise ProtocolViolation("candidate dimension mismatch")
        check_candidate_range(
            record.candidate, len(self.contributors), self.parameters.signed_bits
        )
        self._signature(
            record.signer_id, "SAMP-CANDIDATE-RECORD-V1", record.payload, record.signature
        )
        self.candidate = record
        self._append(
            Stage.CANDIDATE_FIXED,
            _record_digest("SAMP-CANDIDATE-RECORD-V1", record.payload),
        )

    def fix_beacon(self) -> BeaconRecord:
        """Fix the random-oracle challenge seed from the candidate snapshot."""

        self._require_stage(Stage.CANDIDATE_FIXED)
        record = BeaconRecord.derive(
            self.parameters.setup_epoch_id, self.round_id, self.candidate_digest
        )
        self.beacon = record
        self._append(
            Stage.BEACON_FIXED,
            _record_digest("SAMP-BEACON-RECORD-V2", record.payload),
        )
        return record

    def fix_tags(self, records: Sequence[TagRecord]) -> None:
        """Fast path: masked projection tags from every contributor in M_e.

        If any contributor's tag is missing, use ``fix_fallback_openings``.
        """

        self._require_stage(Stage.BEACON_FIXED)
        if self.candidate is None or self.beacon is None:
            raise ProtocolViolation("candidate or beacon is unavailable")
        by_id = self._exact_set(records, self.contributors, "contributor set")
        for client_id, record in by_id.items():
            if record.candidate_digest != self.candidate_digest:
                raise ProtocolViolation("tag candidate digest mismatch")
            if record.beacon_digest != self.beacon_digest:
                raise ProtocolViolation("tag beacon digest mismatch")
            if len(record.tags) != self.parameters.projections:
                raise ProtocolViolation("tag projection count mismatch")
            if any(
                not isinstance(value, int)
                or isinstance(value, bool)
                or value < 0
                or value >= self.parameters.verification_modulus
                for value in record.tags
            ):
                raise ProtocolViolation("noncanonical tag field element")
            self._signature(
                client_id, "SAMP-TAG-RECORD-V1", record.payload, record.signature
            )
            if not self.backend.verify_tag(
                record,
                self.commitments[client_id],
                self.candidate,
                self.beacon,
            ):
                raise ProtocolViolation(f"invalid tag proof from {client_id}")
        self.tags = MappingProxyType(dict(by_id))
        ordered = [
            _record_digest("SAMP-TAG-RECORD-V1", by_id[item].payload)
            for item in self.contributors
        ]
        self._append(Stage.TAGS_FIXED, _sequence(ordered))

    def fix_fallback_openings(self, records: Sequence[BlindingShareRecord]) -> None:
        """Fallback path: fix >= t shares of the aggregate commitment randomness.

        Used when some contributor in M_e does not return its tag. Soundness of
        the fallback check rests on commitment binding, not on the beacon, so
        the choice of path does not depend on the challenge. The path taken is
        recorded in the stage history.
        """

        self._require_stage(Stage.BEACON_FIXED)
        if self.candidate is None or self.authorization_digest is None:
            raise ProtocolViolation("candidate or authorization is unavailable")
        by_id = self._unique_records(records)
        if len(by_id) < self.parameters.threshold:
            raise ProtocolViolation("fewer than threshold fallback opening shares")
        if not set(by_id).issubset(self.roster):
            raise ProtocolViolation("fallback opening identity is outside the roster")
        commitments = self._contributor_commitments()
        for client_id, record in by_id.items():
            if record.authorization_digest != self.authorization_digest:
                raise ProtocolViolation("fallback opening authorization mismatch")
            self._signature(
                client_id,
                "SAMP-BLINDING-SHARE-RECORD-V1",
                record.payload,
                record.signature,
            )
            if not self.backend.verify_blinding_share(record, commitments):
                raise ProtocolViolation(
                    f"invalid fallback opening share from {client_id}"
                )
        self.fallback_openings = MappingProxyType(dict(by_id))
        ordered = [
            _record_digest("SAMP-BLINDING-SHARE-RECORD-V1", by_id[item].payload)
            for item in sorted(by_id)
        ]
        self._append(Stage.FALLBACK_OPENINGS_FIXED, _sequence(ordered))

    def accept(self) -> None:
        if self.stage not in (Stage.TAGS_FIXED, Stage.FALLBACK_OPENINGS_FIXED):
            raise ProtocolViolation(
                f"expected stage {Stage.TAGS_FIXED.value} or "
                f"{Stage.FALLBACK_OPENINGS_FIXED.value}, found {self.stage.value}"
            )
        self._require_stage(self.stage)
        if self.candidate is None or self.beacon is None:
            raise ProtocolViolation("candidate or beacon is unavailable")
        if self.stage is Stage.TAGS_FIXED:
            offsets = [self.offsets[item] for item in sorted(self.offsets)]
            tags = [self.tags[item] for item in self.contributors]
            self._check_projections(offsets, tags)
            if not self.backend.verify_final(
                self.candidate, self.beacon, offsets, tags
            ):
                raise ProtocolViolation("final projection verification failed")
        else:
            openings = [
                self.fallback_openings[item] for item in sorted(self.fallback_openings)
            ]
            if not self.backend.verify_fallback(
                self.candidate, self._contributor_commitments(), openings
            ):
                raise ProtocolViolation("fallback commitment verification failed")
        self._append(Stage.ACCEPTED, self.head)

    def aggregate_offsets(self) -> tuple[int, ...]:
        """beta_h for h < s, interpolated from the fixed offset records."""

        if not self.offsets:
            raise ProtocolViolation("aggregate offsets are unavailable")
        return reconstruct_shared_vector(
            {
                shamir_point(self.parameters, client_id): record.offsets
                for client_id, record in self.offsets.items()
            },
            self.parameters.threshold,
            self.parameters.verification_modulus,
            "aggregate-offset",
        )

    def _check_projections(
        self, offsets: Sequence[OffsetRecord], tags: Sequence[TagRecord]
    ) -> None:
        modulus = self.parameters.verification_modulus
        aggregate_projection_check(
            candidate=self.candidate.candidate,
            contributor_count=len(self.contributors),
            signed_bits=self.parameters.signed_bits,
            verification_modulus=modulus,
            projections=self.parameters.projections,
            challenge_seed=self.beacon.output,
            aggregate_offsets=self.aggregate_offsets(),
            tag_sums=[
                sum(record.tags[h] for record in tags) % modulus
                for h in range(self.parameters.projections)
            ],
        )

    def abort(self, reason_code: str) -> None:
        if self.stage in (Stage.ACCEPTED, Stage.ABORTED):
            raise ProtocolViolation("terminal rounds cannot transition to aborted")
        if not reason_code or not reason_code.isascii():
            raise ProtocolViolation("abort reason must be a nonempty public ASCII code")
        self.abort_reason = reason_code
        self._append(Stage.ABORTED, _text(reason_code))

    def retry(self, new_round_id: int) -> "SampRoundStateMachine":
        self._require_stage(Stage.ABORTED)
        if new_round_id == self.round_id:
            raise ProtocolViolation("retry requires a fresh round identifier")
        return SampRoundStateMachine(
            self.parameters,
            new_round_id,
            self.backend,
            require_stage_certificates=self.require_stage_certificates,
        )

    def _unique_records(self, records: Sequence[ContextRecord]) -> dict[str, object]:
        by_id: dict[str, object] = {}
        for record in records:
            self._context(record)
            client_id = getattr(record, "client_id", None)
            if not isinstance(client_id, str):
                raise ProtocolViolation("client record lacks an identity")
            if client_id in by_id:
                raise ProtocolViolation(f"duplicate record for {client_id}")
            by_id[client_id] = record
        return by_id

    def _exact_set(
        self, records: Sequence[ContextRecord], expected: Sequence[str], name: str
    ) -> dict[str, object]:
        by_id = self._unique_records(records)
        if set(by_id) != set(expected):
            raise ProtocolViolation(f"record identity set does not equal the {name}")
        return by_id

    def _minimum_subset(
        self,
        records: Sequence[ContextRecord],
        allowed: Sequence[str],
        name: str,
        label: str,
    ) -> dict[str, object]:
        by_id = self._unique_records(records)
        if not set(by_id).issubset(allowed):
            raise ProtocolViolation(f"{label} identity is outside the {name}")
        if len(by_id) < self.parameters.n_min:
            raise ProtocolViolation(f"fewer than n_min {label}")
        return by_id

    def _contributor_commitments(self) -> list[CommitmentRecord]:
        return [self.commitments[item] for item in self.contributors]
