"""SAMP aggregate verification for the FL simulation.

The FL scripts (client.py/server.py, sequential.py, paper_scalability.py,
attack_experiments.py and the sensitivity runners) verify the unpacked
aggregate x* with the same function the state machine applies on its fast
path, ``real_threshold.state_machine.aggregate_projection_check``:

* public range check |x*_j| <= |M_e| * Delta, so no coordinate can be shifted
  by a multiple of q_v;
* s = 9 projections over q_v = 2^31 - 1 (profile P1), each r_h one SHAKE256
  stream with rejection sampling.

Stage order follows the state machine. Each client uploads its ciphertext and
t-of-n Shamir shares of its 9 offsets beta_i; no tag is sent at upload. Only
after the candidate x* is fixed is the challenge seed derived, as
H(setup epoch, round, candidate digest); each client then returns
pi_{i,h} = <r_h, [x_i]_q> + beta_{i,h}. A verifier reconstructs
beta_h = sum_i beta_{i,h} from t summed shares and checks
sum_i pi_{i,h} = <r_h, [x*]_q> + beta_h for every h.

Simplifications of the simulation: the candidate digest binds only the
setup epoch, round and x* (not a full board transcript); tags are not masked
pairwise (each is hidden by its offset); there are no proofs.
"""

from __future__ import annotations

import secrets
from typing import Iterable, Mapping, Sequence

from real_threshold.protocol import ProtocolViolation, domain_hash
from real_threshold.state_machine import (
    P1_PROJECTIONS,
    P1_VERIFICATION_MODULUS,
    aggregate_projection_check,
    derive_challenge_seed,
    projections_mod,
    reconstruct_shared_vector,
)

MODULUS = P1_VERIFICATION_MODULUS
PROJECTIONS = P1_PROJECTIONS
SETUP_EPOCH_DOMAIN = "SAMP-FL-SETUP-EPOCH-V1"
CANDIDATE_DOMAIN = "SAMP-FL-CANDIDATE-V1"


def _u64(value: int) -> bytes:
    return int(value).to_bytes(8, "big")


def setup_epoch_id(setup_secret: bytes) -> bytes:
    """32-byte epoch identifier of one FL setup (DKG output ``alpha``)."""

    if not isinstance(setup_secret, (bytes, bytearray)) or not setup_secret:
        raise ProtocolViolation("setup identifier must be nonempty bytes")
    return domain_hash(SETUP_EPOCH_DOMAIN, bytes(setup_secret))


def _encode_candidate(candidate: Sequence[int]) -> bytes:
    try:
        import numpy as np
    except ImportError:
        np = None
    if np is not None:
        array = np.asarray(candidate)
        if array.dtype.kind in "iu" and array.ndim == 1:
            return array.astype("<i8").tobytes()
    values = [int(value) for value in candidate]
    if any(not -(1 << 63) <= value < 1 << 63 for value in values):
        raise ProtocolViolation("candidate coordinate does not fit 64 bits")
    return b"".join(value.to_bytes(8, "little", signed=True) for value in values)


def candidate_digest(epoch_id: bytes, round_id: int, candidate: Sequence[int]) -> bytes:
    """Digest of the fixed candidate; the challenge seed is derived from it."""

    return domain_hash(
        CANDIDATE_DOMAIN,
        epoch_id,
        _u64(round_id),
        _u64(len(candidate)),
        _encode_candidate(candidate),
    )


def challenge_seed(setup_secret: bytes, round_id: int, candidate: Sequence[int]) -> bytes:
    """Random-oracle seed for one fixed candidate (state-machine derivation)."""

    epoch = setup_epoch_id(setup_secret)
    return derive_challenge_seed(epoch, round_id, candidate_digest(epoch, round_id, candidate))


def new_offsets(projections: int = PROJECTIONS) -> tuple[int, ...]:
    """Fresh uniform offsets beta_{i,h}, one per projection."""

    return tuple(secrets.randbelow(MODULUS) for _ in range(projections))


def share_offsets(
    offsets: Sequence[int], threshold: int, n_clients: int
) -> dict[int, tuple[int, ...]]:
    """t-of-n Shamir shares of each offset, keyed by recipient rank 0..n-1.

    Recipient ``j`` holds the evaluation at point ``j + 1``.
    """

    if not 1 <= threshold <= n_clients:
        raise ProtocolViolation("threshold must be in [1, n_clients]")
    polynomials = [
        [value % MODULUS] + [secrets.randbelow(MODULUS) for _ in range(threshold - 1)]
        for value in offsets
    ]
    shares = {}
    for recipient in range(n_clients):
        point = recipient + 1
        shares[recipient] = tuple(
            sum(coefficient * pow(point, power, MODULUS) for power, coefficient in enumerate(poly))
            % MODULUS
            for poly in polynomials
        )
    return shares


def sum_vectors(vectors: Iterable[Sequence[int]]) -> tuple[int, ...]:
    """Coordinate-wise sum mod q_v (summed offset shares or summed tags)."""

    total: list[int] | None = None
    for vector in vectors:
        if total is None:
            total = [value % MODULUS for value in vector]
            continue
        if len(vector) != len(total):
            raise ProtocolViolation("vector length mismatch")
        total = [(left + right) % MODULUS for left, right in zip(total, vector)]
    if total is None:
        raise ProtocolViolation("no vectors to sum")
    return tuple(total)


def aggregate_offsets(
    summed_shares: Mapping[int, Sequence[int]], threshold: int
) -> tuple[int, ...]:
    """beta_h from summed shares keyed by holder rank; extra shares must agree."""

    return reconstruct_shared_vector(
        {rank + 1: values for rank, values in summed_shares.items()},
        threshold,
        MODULUS,
        "aggregate-offset",
    )


def client_tags(
    own_input: Sequence[int], seed: bytes, offsets: Sequence[int]
) -> tuple[int, ...]:
    """pi_{i,h} = <r_h, [x_i]_q> + beta_{i,h} mod q_v for h < s."""

    values = projections_mod(own_input, seed, len(offsets), MODULUS)
    return tuple((value + beta) % MODULUS for value, beta in zip(values, offsets))


def verify_candidate(
    candidate: Sequence[int],
    *,
    contributor_count: int,
    signed_bits: int,
    seed: bytes,
    offsets: Sequence[int],
    tag_sums: Sequence[int],
) -> None:
    """The state machine's fast-path check; raises ``ProtocolViolation``.

    A numpy integer array is converted to Python ints; any other non-int
    coordinate (float, bool) is rejected by the range check.
    """

    if hasattr(candidate, "dtype") and getattr(candidate.dtype, "kind", "") in "iu":
        candidate = candidate.tolist()
    aggregate_projection_check(
        candidate=candidate,
        contributor_count=contributor_count,
        signed_bits=signed_bits,
        verification_modulus=MODULUS,
        projections=PROJECTIONS,
        challenge_seed=seed,
        aggregate_offsets=offsets,
        tag_sums=tag_sums,
    )
