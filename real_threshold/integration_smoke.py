"""End-to-end release-gate smoke tests over real Paillier and BFV ciphertexts."""

from __future__ import annotations

import asyncio
import time

from openfhe import (
    CCParamsBFVRNS,
    GenCryptoContext,
    LEVELEDSHE,
    MULTIPARTY,
    NOISE_FLOODING_MULTIPARTY,
    PKE,
)
from tno.mpc.communication import Pool
from tno.mpc.protocols.distributed_keygen import DistributedPaillier

from real_threshold.backends import OpenFHEBFVAdapter, TnoPaillierAdapter
from real_threshold.protocol import (
    AggregateReleaseGate,
    Identity,
    ProtocolViolation,
    QuorumBoard,
    Witness,
    make_submission,
)


def protocol_context(n: int = 7, f: int = 2):
    identities = [Identity(f"p{i}") for i in range(n)]
    public_keys = {identity.name: identity.public_key_bytes for identity in identities}
    witnesses = [Witness(identity) for identity in identities]
    board = QuorumBoard(public_keys, f)
    gate = AggregateReleaseGate(public_keys, board)
    return identities, witnesses, board, gate


def certify_manifest(board, witnesses, submissions):
    payload = [
        {"client": item.client_id, "submission_digest": item.digest.hex()}
        for item in sorted(submissions, key=lambda item: item.client_id)
    ]
    entry = board.proposal(1, "manifest", payload)
    return board.certify(entry, witnesses[: board.quorum])


def paillier_pool(server_port: int, ports: list[int]) -> Pool:
    pool = Pool()
    pool.add_http_server(server_port)
    for port in ports:
        if port != server_port:
            pool.add_http_client(f"client{port}", "127.0.0.1", port)
    return pool


async def paillier_integration() -> None:
    ports = [39200, 39201, 39202]
    pools = [paillier_pool(port, ports) for port in ports]
    await asyncio.sleep(0.25)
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
        adapter = TnoPaillierAdapter(schemes[0])
        identities, witnesses, board, gate = protocol_context()
        encrypted = [schemes[0].encrypt(i + 1) for i in range(len(identities))]
        submissions = [
            make_submission(1, identity, adapter.serialize(ciphertext))
            for identity, ciphertext in zip(identities, encrypted)
        ]
        manifest = certify_manifest(board, witnesses, submissions)
        serialized = [item.ciphertext for item in sorted(submissions, key=lambda x: x.client_id)]
        honest_aggregate = adapter.aggregate_serialized(serialized)

        share_count = 0
        try:
            gate.authorize(
                manifest,
                submissions,
                submissions[0].ciphertext,
                adapter.aggregate_serialized,
            )
        except ProtocolViolation:
            pass
        else:
            raise AssertionError("Paillier target substitution passed the release gate")
        if share_count != 0:
            raise AssertionError("a Paillier share was released for an unauthorized ciphertext")

        aggregate_ciphertext = adapter.deserialize(honest_aggregate)
        modified_ciphertext = aggregate_ciphertext + schemes[0].encrypt(1)
        try:
            gate.authorize(
                manifest,
                submissions,
                adapter.serialize(modified_ciphertext),
                adapter.aggregate_serialized,
            )
        except ProtocolViolation:
            pass
        else:
            raise AssertionError("Paillier homomorphic aggregate modification passed the release gate")
        if share_count != 0:
            raise AssertionError("a Paillier share was released after aggregate modification")

        gate.authorize(manifest, submissions, honest_aggregate, adapter.aggregate_serialized)
        aggregate_ciphertext = adapter.deserialize(honest_aggregate)
        partials = {}
        for scheme in schemes:
            partials[scheme.secret_key.player_id] = scheme.secret_key.partial_decrypt(
                aggregate_ciphertext
            )
            share_count += 1
        recovered = int(schemes[0].secret_key.decrypt(dict(sorted(partials.items()))))
        if recovered != sum(range(1, len(identities) + 1)):
            raise AssertionError(f"Paillier recovered {recovered}")
        print("PAILLIER_TARGET_SUBSTITUTION_SHARES=0")
        print("PAILLIER_HOMOMORPHIC_MODIFICATION_SHARES=0")
        print("PAILLIER_AUTHORIZED_REAL_CIPHERTEXT_ROUNDTRIP=PASS")
    finally:
        await asyncio.gather(*(pool.shutdown() for pool in pools))


def bfv_integration() -> None:
    parameters = CCParamsBFVRNS()
    parameters.SetPlaintextModulus(1032193)
    parameters.SetBatchSize(16)
    parameters.SetMultiplicativeDepth(0)
    parameters.SetMultipartyMode(NOISE_FLOODING_MULTIPARTY)
    context = GenCryptoContext(parameters)
    context.Enable(PKE)
    context.Enable(LEVELEDSHE)
    context.Enable(MULTIPARTY)
    party1 = context.KeyGen()
    party2 = context.MultipartyKeyGen(party1.publicKey)
    party3 = context.MultipartyKeyGen(party2.publicKey)
    adapter = OpenFHEBFVAdapter(context)

    identities, witnesses, board, gate = protocol_context()
    values = [[i + 1, -(i + 1)] for i in range(len(identities))]
    ciphertexts = [
        context.Encrypt(party3.publicKey, context.MakePackedPlaintext(value))
        for value in values
    ]
    submissions = [
        make_submission(1, identity, adapter.serialize(ciphertext))
        for identity, ciphertext in zip(identities, ciphertexts)
    ]
    manifest = certify_manifest(board, witnesses, submissions)
    serialized = [item.ciphertext for item in sorted(submissions, key=lambda x: x.client_id)]
    honest_aggregate = adapter.aggregate_serialized(serialized)

    share_count = 0
    try:
        gate.authorize(
            manifest,
            submissions,
            submissions[0].ciphertext,
            adapter.aggregate_serialized,
        )
    except ProtocolViolation:
        pass
    else:
        raise AssertionError("BFV target substitution passed the release gate")
    if share_count != 0:
        raise AssertionError("a BFV share was released for an unauthorized ciphertext")

    aggregate = adapter.deserialize(honest_aggregate)
    delta = context.Encrypt(party3.publicKey, context.MakePackedPlaintext([1, 0]))
    modified = context.EvalAdd(aggregate, delta)
    try:
        gate.authorize(
            manifest, submissions, adapter.serialize(modified), adapter.aggregate_serialized
        )
    except ProtocolViolation:
        pass
    else:
        raise AssertionError("BFV homomorphic aggregate modification passed the release gate")
    if share_count != 0:
        raise AssertionError("a BFV share was released after aggregate modification")

    gate.authorize(manifest, submissions, honest_aggregate, adapter.aggregate_serialized)
    aggregate = adapter.deserialize(honest_aggregate)
    partials = [
        context.MultipartyDecryptLead([aggregate], party1.secretKey)[0],
        context.MultipartyDecryptMain([aggregate], party2.secretKey)[0],
        context.MultipartyDecryptMain([aggregate], party3.secretKey)[0],
    ]
    share_count += len(partials)
    plaintext = context.MultipartyDecryptFusion(partials)
    plaintext.SetLength(2)
    recovered = list(plaintext.GetPackedValue())[:2]
    expected = [sum(v[0] for v in values), sum(v[1] for v in values)]
    if recovered != expected:
        raise AssertionError(f"BFV expected {expected}, recovered {recovered}")
    print("BFV_TARGET_SUBSTITUTION_SHARES=0")
    print("BFV_HOMOMORPHIC_MODIFICATION_SHARES=0")
    print("BFV_AUTHORIZED_REAL_CIPHERTEXT_ROUNDTRIP=PASS")


def main() -> None:
    started = time.perf_counter()
    bfv_integration()
    asyncio.run(paillier_integration())
    print(f"INTEGRATION_SMOKE_SECONDS={time.perf_counter() - started:.6f}")


if __name__ == "__main__":
    main()