"""One OS-process participant in distributed Paillier DKG and decryption."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import time

from tno.mpc.communication import Pool
from tno.mpc.protocols.distributed_keygen import DistributedPaillier
from tno.mpc.protocols.distributed_keygen.paillier_shared_key import PaillierSharedKey

from real_threshold.tno_paillier_threshold import (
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


async def run(args: argparse.Namespace) -> None:
    if args.parties < 2 * args.corruption_threshold + 1:
        raise ValueError("distributed Paillier requires n >= 2f + 1")
    if args.ciphertexts_per_client < 1:
        raise ValueError("ciphertexts per client must be positive")
    pool = make_pool(args.party, args.parties, args.base_port)
    await asyncio.sleep(0.75)
    started = time.perf_counter()
    try:
        scheme = await DistributedPaillier.from_security_parameter(
            pool=pool,
            corruption_threshold=args.corruption_threshold,
            key_length=args.key_length,
            prime_threshold=2000,
            correct_param_biprime=40,
            stat_sec_shamir=40,
            distributed=True,
            precision=0,
            batch_size=16,
        )
        dkg_seconds = time.perf_counter() - started
        if not isinstance(scheme.secret_key, PaillierSharedKey):
            raise AssertionError("participant did not receive a PaillierSharedKey")
        if any(hasattr(scheme.secret_key, name) for name in ("p", "q", "lambda_")):
            raise AssertionError("participant unexpectedly contains a full Paillier factor/key")

        player_id = int(scheme.secret_key.player_id)
        await pool.broadcast(
            {"process_party": args.party, "player_id": player_id},
            msg_id="SAMP-MP-PLAYER-MAP",
        )
        mappings = {player_id: f"p{args.party}"}
        for sender, mapping in await pool.recv_all(msg_id="SAMP-MP-PLAYER-MAP", timeout=60):
            mappings[int(mapping["player_id"])] = sender
        if len(mappings) != args.parties:
            raise AssertionError("incomplete player-ID mapping")

        if args.logical_clients < args.parties:
            raise ValueError("logical clients must be at least the number of key-holder parties")
        local_client_ids = list(range(args.party, args.logical_clients, args.parties))
        encryption_started = time.perf_counter()
        local_ciphertexts = {
            str(client_id): [scheme.encrypt(client_id + 1) for _ in range(args.ciphertexts_per_client)]
            for client_id in local_client_ids
        }
        encryption_seconds = time.perf_counter() - encryption_started

        aggregation_started = time.perf_counter()
        await pool.broadcast(local_ciphertexts, msg_id="SAMP-MP-CLIENT-CIPHERTEXTS")
        all_client_ciphertexts = {int(key): value for key, value in local_ciphertexts.items()}
        for _sender, received in await pool.recv_all(
            msg_id="SAMP-MP-CLIENT-CIPHERTEXTS", timeout=max(60, args.ciphertexts_per_client)
        ):
            all_client_ciphertexts.update({int(key): value for key, value in received.items()})
        if set(all_client_ciphertexts) != set(range(args.logical_clients)):
            raise AssertionError("incomplete logical-client ciphertext set")
        aggregate_ciphertexts = []
        for batch in range(args.ciphertexts_per_client):
            column = [all_client_ciphertexts[client][batch] for client in range(args.logical_clients)]
            aggregate = column[0]
            for ciphertext in column[1:]:
                aggregate = aggregate + ciphertext
            aggregate_ciphertexts.append(aggregate)
        aggregation_seconds = time.perf_counter() - aggregation_started

        threshold = reconstruction_threshold(scheme.secret_key)
        if args.drop_player_id is None:
            subset = tuple(range(1, threshold + 1))
        else:
            candidates = [
                candidate
                for candidate in range(1, args.parties + 1)
                if candidate != args.drop_player_id
            ]
            subset = tuple(candidates[:threshold])
        if len(subset) != threshold:
            raise AssertionError("not enough online players for reconstruction")

        decryption_status = "SKIPPED_DROPPED"
        partial_seconds = 0.0
        combine_seconds = 0.0
        if player_id in subset:
            partial_started = time.perf_counter()
            local_partials = [
                partial_decrypt_for_subset(scheme.secret_key, ciphertext, subset)
                for ciphertext in aggregate_ciphertexts
            ]
            partial_seconds = time.perf_counter() - partial_started
            online_peers = [mappings[other] for other in subset if other != player_id]
            await pool.broadcast(
                {"player_id": player_id, "partials": local_partials},
                msg_id="SAMP-MP-SUBSET-PARTIAL",
                handler_names=online_peers,
            )
            partials_by_player = {player_id: local_partials}
            for other in subset:
                if other != player_id:
                    message = await pool.recv(
                        mappings[other],
                        msg_id="SAMP-MP-SUBSET-PARTIAL",
                        timeout=max(60, args.ciphertexts_per_client),
                    )
                    partials_by_player[int(message["player_id"])] = [
                        int(value) for value in message["partials"]
                    ]
            combine_started = time.perf_counter()
            recovered = [
                combine_partial_decryptions(
                    scheme.secret_key,
                    {other: partials_by_player[other][batch] for other in subset},
                    subset,
                )
                for batch in range(args.ciphertexts_per_client)
            ]
            combine_seconds = time.perf_counter() - combine_started
            expected = args.logical_clients * (args.logical_clients + 1) // 2
            if any(int(value) != expected for value in recovered):
                raise AssertionError(f"party {args.party} recovered an incorrect aggregate")
            decryption_status = "PASS"

        modulus_fingerprint = hashlib.sha256(
            int(scheme.public_key.n).to_bytes((int(scheme.public_key.n).bit_length() + 7) // 8, "big")
        ).hexdigest()[:16]
        print(f"PARTY={args.party}")
        print(f"PLAYER_ID={player_id}")
        print(f"DKG_SECONDS={dkg_seconds:.6f}")
        print(f"THRESHOLD={threshold}")
        print(f"ONLINE_SUBSET={','.join(str(item) for item in subset)}")
        print(f"DROPPED_PLAYER_ID={args.drop_player_id if args.drop_player_id is not None else 'NONE'}")
        print(f"LOGICAL_CLIENTS={args.logical_clients}")
        print(f"CIPHERTEXTS_PER_CLIENT={args.ciphertexts_per_client}")
        print(f"ENCRYPT_SECONDS={encryption_seconds:.6f}")
        print(f"BROADCAST_AND_AGGREGATE_SECONDS={aggregation_seconds:.6f}")
        print(f"PARTIAL_DECRYPT_SECONDS={partial_seconds:.6f}")
        print(f"COMBINE_SECONDS={combine_seconds:.6f}")
        modulus_bits = int(scheme.public_key.n).bit_length()
        canonical_ciphertext_bytes = (2 * modulus_bits + 7) // 8
        print(f"MODULUS_BITS={modulus_bits}")
        print(f"CANONICAL_CIPHERTEXT_BYTES_PER_CLIENT={canonical_ciphertext_bytes * args.ciphertexts_per_client}")
        print(f"MODULUS_FINGERPRINT={modulus_fingerprint}")
        print("FULL_PRIVATE_KEY_PRESENT=NO")
        print(f"DISTRIBUTED_DECRYPTION={decryption_status}")
    finally:
        await pool.shutdown()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--party", type=int, required=True)
    parser.add_argument("--parties", type=int, default=3)
    parser.add_argument("--corruption-threshold", type=int, default=1)
    parser.add_argument("--key-length", type=int, default=128)
    parser.add_argument("--base-port", type=int, default=39300)
    parser.add_argument("--drop-player-id", type=int)
    parser.add_argument("--logical-clients", type=int, default=3)
    parser.add_argument("--ciphertexts-per-client", type=int, default=1)
    asyncio.run(run(parser.parse_args()))


if __name__ == "__main__":
    main()