from __future__ import annotations

import asyncio

import pytest
from tno.mpc.communication import Pool
from tno.mpc.protocols.distributed_keygen import DistributedPaillier

from real_threshold.tno_paillier_threshold import (
    ThresholdSubsetError,
    combine_partial_decryptions,
    partial_decrypt_for_subset,
    reconstruction_threshold,
)


def make_pool(party: int, parties: int, base_port: int) -> Pool:
    pool = Pool()
    pool.add_http_server(base_port + party, addr="127.0.0.1")
    for other in range(parties):
        if other != party:
            pool.add_http_client(f"p{other}", "127.0.0.1", base_port + other)
    return pool


async def _exercise_any_threshold_subset():
    parties = 4
    pools = [make_pool(party, parties, 39700) for party in range(parties)]
    await asyncio.sleep(0.2)
    try:
        schemes = await asyncio.gather(
            *[
                DistributedPaillier.from_security_parameter(
                    pool=pool,
                    corruption_threshold=1,
                    key_length=128,
                    prime_threshold=2000,
                    correct_param_biprime=40,
                    stat_sec_shamir=40,
                    distributed=False,
                    precision=0,
                    batch_size=16,
                )
                for pool in pools
            ]
        )
        ciphertext = schemes[0].encrypt(42)
        by_player_id = {int(scheme.secret_key.player_id): scheme for scheme in schemes}
        subset = (2, 3, 4)  # player 1 drops after DKG
        assert reconstruction_threshold(schemes[0].secret_key) == 3
        partials = {
            player: partial_decrypt_for_subset(
                by_player_id[player].secret_key, ciphertext, subset
            )
            for player in subset
        }
        recovered = combine_partial_decryptions(by_player_id[2].secret_key, partials, subset)
        assert recovered == 42
        with pytest.raises(ThresholdSubsetError, match="exactly 3"):
            partial_decrypt_for_subset(by_player_id[2].secret_key, ciphertext, subset[:2])
    finally:
        await asyncio.gather(*(pool.shutdown() for pool in pools))


def test_any_threshold_subset_decrypts_and_below_threshold_fails():
    asyncio.run(_exercise_any_threshold_subset())
