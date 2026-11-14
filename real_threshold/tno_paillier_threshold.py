"""Subset-aware threshold operations for TNO distributed Paillier shares.

TNO's public PaillierSharedKey helper currently fixes the reconstruction set to
player IDs 1..degree+1. The underlying Shamir shares support any set of the same
size. These functions make the reconstruction set explicit and fail closed.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

from tno.mpc.encryption_schemes.paillier import PaillierCiphertext
from tno.mpc.protocols.distributed_keygen.paillier_shared_key import PaillierSharedKey


class ThresholdSubsetError(ValueError):
    pass


def reconstruction_threshold(shared_key: PaillierSharedKey) -> int:
    return int(shared_key.share.degree) + 1


def _validated_subset(shared_key: PaillierSharedKey, subset: Sequence[int]) -> tuple[int, ...]:
    normalized = tuple(sorted(int(player) for player in subset))
    threshold = reconstruction_threshold(shared_key)
    if len(normalized) != threshold or len(set(normalized)) != threshold:
        raise ThresholdSubsetError(
            f"reconstruction requires exactly {threshold} distinct player IDs"
        )
    available = set(range(1, int(shared_key.share.n) + 1))
    if not set(normalized).issubset(available):
        raise ThresholdSubsetError("reconstruction subset contains an unknown player")
    return normalized


def partial_decrypt_for_subset(
    shared_key: PaillierSharedKey,
    ciphertext: PaillierCiphertext,
    subset: Sequence[int],
) -> int:
    players = _validated_subset(shared_key, subset)
    player_id = int(shared_key.player_id)
    if player_id not in players:
        raise ThresholdSubsetError("local player is not in the reconstruction subset")
    if int(shared_key.n) != int(ciphertext.scheme.public_key.n):
        raise ThresholdSubsetError("ciphertext uses a different Paillier public key")

    others = [player for player in players if player != player_id]
    numerator = int(shared_key.share.n_fac) * math.prod(others)
    denominator = math.prod(player - player_id for player in others)
    scaled = numerator * int(shared_key.share.shares[player_id])
    if scaled % denominator != 0:
        raise ThresholdSubsetError("non-integral Lagrange exponent")
    exponent = scaled // denominator

    modulus_square = int(shared_key.n_square)
    ciphertext_value = int(ciphertext.get_value())
    if exponent < 0:
        ciphertext_value = pow(ciphertext_value, -1, modulus_square)
        exponent = -exponent
    return pow(ciphertext_value, exponent, modulus_square)


def combine_partial_decryptions(
    shared_key: PaillierSharedKey,
    partials: Mapping[int, int],
    subset: Sequence[int],
) -> int:
    players = _validated_subset(shared_key, subset)
    if set(int(player) for player in partials) != set(players):
        raise ThresholdSubsetError("partial decryptions do not exactly match the reconstruction subset")

    modulus = int(shared_key.n)
    modulus_square = int(shared_key.n_square)
    combined = math.prod(int(partials[player]) for player in players) % modulus_square
    if (combined - 1) % modulus != 0:
        raise ThresholdSubsetError("partial decryptions are inconsistent with one ciphertext")
    return ((combined - 1) // modulus * int(shared_key.theta_inv)) % modulus
