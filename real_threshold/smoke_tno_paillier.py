"""Component smoke test for dealer-free Paillier DKG and threshold decryption."""

from __future__ import annotations

import argparse
import asyncio
import time

from tno.mpc.communication import Pool
from tno.mpc.protocols.distributed_keygen import DistributedPaillier


def make_pool(server_port: int, ports: list[int]) -> Pool:
    pool = Pool()
    pool.add_http_server(server_port)
    for port in ports:
        if port != server_port:
            pool.add_http_client(f"client{port}", "127.0.0.1", port)
    return pool


async def run(parties: int, corruption_threshold: int, key_length: int) -> None:
    if parties < 2 * corruption_threshold + 1:
        raise ValueError("TNO DKG requires a dishonest minority: n >= 2f + 1")

    ports = [39100 + i for i in range(parties)]
    pools = [make_pool(port, ports) for port in ports]
    await asyncio.sleep(0.25)
    started = time.perf_counter()
    try:
        schemes = await asyncio.gather(
            *[
                DistributedPaillier.from_security_parameter(
                    pool=pool,
                    corruption_threshold=corruption_threshold,
                    key_length=key_length,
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
        dkg_seconds = time.perf_counter() - started

        public_moduli = {int(s.public_key.n) for s in schemes}
        if len(public_moduli) != 1:
            raise AssertionError("parties did not derive one common Paillier public key")

        plaintext = 42
        ciphertext = schemes[0].encrypt(plaintext)
        partials = {
            scheme.secret_key.player_id: scheme.secret_key.partial_decrypt(ciphertext)
            for scheme in schemes
        }
        minimum = schemes[0].secret_key.share.degree + 1
        ordered = dict(sorted(partials.items()))
        unauthorized = dict(list(ordered.items())[: minimum - 1])
        try:
            schemes[0].secret_key.decrypt(unauthorized)
        except (KeyError, ValueError):
            pass
        else:
            raise AssertionError("a below-threshold subset unexpectedly decrypted")

        authorized = dict(list(ordered.items())[:minimum])
        recovered = int(schemes[0].secret_key.decrypt(authorized))
        if recovered != plaintext:
            raise AssertionError(
                f"threshold combine failed: minimum={minimum}, recovered={recovered}"
            )
        if minimum <= corruption_threshold:
            raise AssertionError("a corruption-sized subset unexpectedly decrypted")

        print(f"PAILLIER_DKG_SECONDS={dkg_seconds:.6f}")
        print(f"PAILLIER_MODULUS_BITS={next(iter(public_moduli)).bit_length()}")
        print(f"PAILLIER_PARTIES={parties}")
        print(f"PAILLIER_CORRUPTION_THRESHOLD={corruption_threshold}")
        print(f"PAILLIER_MINIMUM_COMBINE_SHARES={minimum}")
        print("PAILLIER_SINGLE_SHARE_DECRYPTS=NO")
        print("PAILLIER_THRESHOLD_ROUNDTRIP=PASS")
    finally:
        await asyncio.gather(*(pool.shutdown() for pool in pools))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--parties", type=int, default=3)
    parser.add_argument("--corruption-threshold", type=int, default=1)
    parser.add_argument("--key-length", type=int, default=128)
    args = parser.parse_args()
    asyncio.run(run(args.parties, args.corruption_threshold, args.key_length))


if __name__ == "__main__":
    main()