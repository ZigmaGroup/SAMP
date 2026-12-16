"""In-process tests for the BFV key-holder release rule under client dropout.

Three ``BFVPartyService`` instances run real OpenFHE BFV key holders: chained
n-of-n key generation, then t-of-n resharing (t = 2), over a five-client
cohort with h_min = 2, so n_min = 3. Every release names a decryption set S
certified in the candidate entry. The
HTTP handlers are exercised through aiohttp's test server without TLS; the
TLS wrapper in ``main`` is unchanged.

The adversarial tests model a compromised bulletin board: QCs are signed
directly with witness keys, bypassing the per-slot equivocation guard of
``Witness``, so the key holder's durable per-round record is the last line of
defence against releasing shares for two different subsets in one round.
"""

from __future__ import annotations

import asyncio
import itertools
import json
from pathlib import Path

import openfhe
import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from real_threshold.bfv_frames import OpenFHEBFVBatchAdapter
from real_threshold.bfv_party_service import BFVPartyService
from real_threshold.bfv_resharing import provision_holders, write_holder_keys
from real_threshold.protocol import (
    BoardEntry,
    Identity,
    QuorumBoard,
    QuorumCertificate,
    domain_hash,
    make_submission,
)
from real_threshold.wire import qc_to_wire, submission_to_wire

openfhe_shamir = pytest.importorskip("real_threshold.bfv_shamir")
try:
    openfhe_shamir.extension()
except openfhe_shamir.ExtensionUnavailable as error:  # pragma: no cover - build-dependent
    pytest.skip(str(error), allow_module_level=True)

KEY_HOLDERS = 3
THRESHOLD = 2
NAMES = [f"bfv{index}" for index in range(KEY_HOLDERS)]
MIN_HONEST = 2
N_MIN = THRESHOLD - 1 + MIN_HONEST
COHORT = 5
DIMENSION = 6
BATCH = 8


def _make_context():
    parameters = openfhe.CCParamsBFVRNS()
    parameters.SetPlaintextModulus(1032193)
    parameters.SetBatchSize(BATCH)
    parameters.SetMultiplicativeDepth(0)
    parameters.SetSecurityLevel(openfhe.HEStd_128_classic)
    parameters.SetMultipartyMode(openfhe.NOISE_FLOODING_MULTIPARTY)
    parameters.SetThresholdNumOfParties(KEY_HOLDERS)
    context = openfhe.GenCryptoContext(parameters)
    context.Enable(openfhe.PKE)
    context.Enable(openfhe.LEVELEDSHE)
    context.Enable(openfhe.MULTIPARTY)
    return context


def _write_registry(path: Path, identities) -> Path:
    path.write_text(
        json.dumps({item.name: item.public_key_bytes.hex() for item in identities}) + "\n",
        encoding="utf-8",
    )
    return path


class Deployment:
    def __init__(self, base: Path):
        self.base = base
        self.clients = [Identity(f"c{index}") for index in range(COHORT)]
        self.witnesses = [Identity(f"w{index}") for index in range(4)]
        self.client_registry = _write_registry(base / "clients.json", self.clients)
        self.witness_registry = _write_registry(base / "witnesses.json", self.witnesses)
        self.holder_registry, self.holder_keys = write_holder_keys(base / "holder-keys", NAMES)
        self.quorum = QuorumBoard(
            {item.name: item.public_key_bytes for item in self.witnesses}, 1
        ).quorum
        self.context = _make_context()
        self.adapter = OpenFHEBFVBatchAdapter(self.context)
        self.public_key = None
        self.containers: list[bytes] = []
        self.chunk_lengths: tuple[int, ...] = ()
        self.vectors = [
            [(index + 1) * (slot + 1) - 3 * slot for slot in range(DIMENSION)]
            for index in range(COHORT)
        ]

    def service(self, index: int, **overrides) -> BFVPartyService:
        options = {"threshold": THRESHOLD, "min_honest": MIN_HONEST}
        options.update(overrides)
        return BFVPartyService(
            f"bfv{index}",
            index,
            self.base / "state" / f"bfv{index}",
            self.client_registry,
            self.witness_registry,
            1,
            options["threshold"],
            options["min_honest"],
            self.holder_registry,
            self.holder_keys[f"bfv{index}"],
        )

    def _certify(self, entry: BoardEntry) -> QuorumCertificate:
        return QuorumCertificate(
            entry,
            tuple(
                witness.sign("SAMP-BOARD-WITNESS", entry.digest)
                for witness in self.witnesses[: self.quorum]
            ),
        )

    def payload(
        self, round_id: int, members, signers=None, decryption_set=None, certified_set=None
    ) -> tuple[dict, bytes]:
        decryption_set = list(NAMES if decryption_set is None else decryption_set)
        certified_set = decryption_set if certified_set is None else list(certified_set)
        signers = signers or {index: self.clients[index] for index in members}
        submissions = [
            make_submission(round_id, signers[index], self.containers[index])
            for index in members
        ]
        ordered = sorted(submissions, key=lambda item: item.client_id)
        candidate = self.adapter.aggregate_serialized([item.ciphertext for item in ordered])
        manifest = BoardEntry(
            round_id,
            "manifest",
            bytes(32),
            [
                {"client": item.client_id, "submission_digest": item.digest.hex()}
                for item in ordered
            ],
        )
        candidate_entry = BoardEntry(
            round_id,
            "candidate",
            manifest.digest,
            {
                "manifest_digest": manifest.digest.hex(),
                "aggregate_ciphertext_digest": domain_hash(
                    "SAMP-AGGREGATE-CIPHERTEXT", candidate
                ).hex(),
                "decryption_set": certified_set,
            },
        )
        return (
            {
                "manifest_qc": qc_to_wire(self._certify(manifest)),
                "candidate_qc": qc_to_wire(self._certify(candidate_entry)),
                "submissions": [submission_to_wire(item) for item in submissions],
                "candidate": candidate.hex(),
                "decryption_set": decryption_set,
            },
            candidate,
        )

    def expected_sum(self, members) -> list[int]:
        return [sum(self.vectors[index][slot] for index in members) for slot in range(DIMENSION)]


def _app(service: BFVPartyService) -> web.Application:
    app = web.Application(client_max_size=64 * 1024 * 1024)
    app.router.add_post("/keygen", service.keygen)
    app.router.add_post("/reshare-out", service.reshare_out)
    app.router.add_post("/reshare-in", service.reshare_in)
    app.router.add_post("/partial-decrypt", service.partial_decrypt)
    return app


class Holders:
    """Three key-holder HTTP endpoints backed by the given service objects."""

    def __init__(self, services):
        self.services = services
        self.clients: list[TestClient] = []

    async def __aenter__(self):
        for service in self.services:
            client = TestClient(TestServer(_app(service)))
            await client.start_server()
            self.clients.append(client)
        return self

    async def __aexit__(self, *_exc):
        for client in self.clients:
            await client.close()

    async def post(self, index: int, path: str, payload) -> tuple[int, dict]:
        response = await self.clients[index].post(path, json=payload)
        return response.status, await response.json()

    async def release(self, payload, holders=None):
        if holders is None:
            holders = [NAMES.index(name) for name in payload["decryption_set"]]
        return [await self.post(index, "/partial-decrypt", payload) for index in holders]


async def _keygen(deployment: Deployment, holders: Holders) -> None:
    """Chained key generation and t-of-n resharing through the coordinator helper."""

    context_bytes = bytes(openfhe.Serialize(deployment.context, openfhe.BINARY))

    async def post(url, path, payload):
        return await holders.post(int(url), path, payload)

    joined, _ = await provision_holders(
        post, [str(index) for index in range(KEY_HOLDERS)], context_bytes
    )
    deployment.joint_public_key = joined
    deployment.public_key = openfhe.DeserializePublicKeyString(joined, openfhe.BINARY)
    encrypted = [
        deployment.adapter.encrypt_vector(deployment.public_key, vector, BATCH)
        for vector in deployment.vectors
    ]
    deployment.containers = [container for container, _ in encrypted]
    deployment.chunk_lengths = encrypted[0][1]


def _run(coroutine):
    return asyncio.run(coroutine)


@pytest.fixture
def deployment(tmp_path):
    return Deployment(tmp_path)


def _assert_refused(results, fragment: str) -> None:
    for status, body in results:
        assert status == 409, body
        assert "partial" not in body
        assert fragment in body["error"]


@pytest.mark.parametrize("members", [(0, 1, 2, 3), (0, 2, 3, 4), (0, 1, 2, 3, 4)])
def test_key_holders_release_for_any_cohort_subset_of_size_at_least_n_min(deployment, members):
    async def scenario():
        async with Holders([deployment.service(i) for i in range(KEY_HOLDERS)]) as holders:
            await _keygen(deployment, holders)
            payload, _ = deployment.payload(7, members)
            results = await holders.release(payload)
            assert all(status == 200 for status, _ in results), results
            partials = [bytes.fromhex(body["partial"]) for _, body in results]
            recovered = deployment.adapter.fuse(partials, deployment.chunk_lengths)
            assert recovered == deployment.expected_sum(members)

    _run(scenario())


def test_subset_smaller_than_n_min_is_refused_without_a_release_record(deployment):
    async def scenario():
        services = [deployment.service(i) for i in range(KEY_HOLDERS)]
        async with Holders(services) as holders:
            await _keygen(deployment, holders)
            payload, _ = deployment.payload(7, tuple(range(N_MIN - 1)))
            _assert_refused(await holders.release(payload), f"n_min = t - 1 + h_min = {N_MIN}")
        assert all(service.release_log.round_count == 0 for service in services)

    _run(scenario())


def test_client_outside_configured_cohort_is_refused(deployment):
    async def scenario():
        async with Holders([deployment.service(i) for i in range(KEY_HOLDERS)]) as holders:
            await _keygen(deployment, holders)
            outsider = Identity("x9")
            signers = {index: deployment.clients[index] for index in range(N_MIN)}
            signers[N_MIN] = outsider
            payload, _ = deployment.payload(7, tuple(range(N_MIN + 1)), signers)
            _assert_refused(await holders.release(payload), "outside the configured FL cohort")

    _run(scenario())


def test_second_different_subset_in_same_round_is_refused_and_persists(deployment):
    first, second = (0, 1, 2, 3), (0, 1, 2, 4)

    async def scenario():
        async with Holders([deployment.service(i) for i in range(KEY_HOLDERS)]) as holders:
            await _keygen(deployment, holders)
            first_payload, _ = deployment.payload(7, first)
            second_payload, _ = deployment.payload(7, second)
            released = await holders.release(first_payload)
            assert all(status == 200 for status, _ in released), released

            _assert_refused(
                await holders.release(second_payload),
                "refuses a second candidate for this round",
            )

        # The refusal survives a restart from durable state.
        async with Holders([deployment.service(i) for i in range(KEY_HOLDERS)]) as holders:
            _assert_refused(
                await holders.release(second_payload),
                "refuses a second candidate for this round",
            )
            replay = await holders.release(first_payload)
            assert all(status == 200 and body["cached"] for status, body in replay), replay
            assert [body["partial"] for _, body in replay] == [
                body["partial"] for _, body in released
            ]

            # A fresh round may use a different subset.
            fresh_payload, _ = deployment.payload(8, second)
            fresh = await holders.release(fresh_payload)
            assert all(status == 200 for status, _ in fresh), fresh
            recovered = deployment.adapter.fuse(
                [bytes.fromhex(body["partial"]) for _, body in fresh],
                deployment.chunk_lengths,
            )
            assert recovered == deployment.expected_sum(second)

    _run(scenario())


def test_split_subsets_in_one_round_never_gather_all_shares(deployment):
    """Holder 0 sees subset A first, holders 1-2 see subset B first."""
    first, second = (0, 1, 2, 3), (1, 2, 3, 4)

    async def scenario():
        async with Holders([deployment.service(i) for i in range(KEY_HOLDERS)]) as holders:
            await _keygen(deployment, holders)
            payload_a, candidate_a = deployment.payload(7, first)
            payload_b, candidate_b = deployment.payload(7, second)
            assert candidate_a != candidate_b

            shares: dict[bytes, set[int]] = {candidate_a: set(), candidate_b: set()}
            for index, payload, candidate in (
                (0, payload_a, candidate_a),
                (1, payload_b, candidate_b),
                (2, payload_b, candidate_b),
            ):
                status, body = await holders.post(index, "/partial-decrypt", payload)
                assert status == 200, body
                shares[candidate].add(index)
            for index, payload, candidate in (
                (0, payload_b, candidate_b),
                (1, payload_a, candidate_a),
                (2, payload_a, candidate_a),
            ):
                status, body = await holders.post(index, "/partial-decrypt", payload)
                _assert_refused([(status, body)], "refuses a second candidate for this round")
            # S is all three holders for both candidates: neither gathers S.
            assert all(len(holders_) < KEY_HOLDERS for holders_ in shares.values()), shares

    _run(scenario())


@pytest.mark.parametrize(
    "overrides, message",
    [
        ({"min_honest": 1}, "min_honest"),
        ({"min_honest": True}, "min_honest"),
        ({"threshold": 0}, "threshold"),
        ({"threshold": 4}, "exceeds the number of key holders"),
        ({"min_honest": 5}, "exceeds the configured FL cohort"),
    ],
)
def test_service_rejects_invalid_dropout_parameters(deployment, overrides, message):
    with pytest.raises(ValueError, match=message):
        deployment.service(0, **overrides)


# --------------------------------------------------------------------------
# t-of-n: resharing and the fixed decryption set S
# --------------------------------------------------------------------------


def _fuse(deployment, results):
    return deployment.adapter.fuse(
        [bytes.fromhex(body["partial"]) for _, body in results], deployment.chunk_lengths
    )


def test_resharing_leaves_only_the_shamir_share(deployment):
    async def scenario():
        services = [deployment.service(i) for i in range(KEY_HOLDERS)]
        async with Holders(services) as holders:
            await _keygen(deployment, holders)
        for service in services:
            assert service.key_ready
            assert service.share_file.exists()
            assert oct(service.share_file.stat().st_mode & 0o777) == "0o600"
            assert not service.private_key_file.exists()
            assert not service.reshare_own_file.exists()

    _run(scenario())


def test_every_decryption_set_of_size_at_least_t_decrypts(deployment):
    members = (0, 1, 2, 3)

    async def scenario():
        async with Holders([deployment.service(i) for i in range(KEY_HOLDERS)]) as holders:
            await _keygen(deployment, holders)
            sets = [
                list(chosen)
                for size in range(THRESHOLD, KEY_HOLDERS + 1)
                for chosen in itertools.combinations(NAMES, size)
            ]
            for round_id, decryption_set in enumerate(sets, start=20):
                payload, _ = deployment.payload(round_id, members, decryption_set=decryption_set)
                results = await holders.release(payload)
                assert all(status == 200 for status, _ in results), (decryption_set, results)
                # The lead partial comes from the smallest member of S.
                assert _fuse(deployment, results) == deployment.expected_sum(members), decryption_set

    _run(scenario())


def test_holder_outside_s_and_malformed_s_are_refused(deployment):
    async def scenario():
        services = [deployment.service(i) for i in range(KEY_HOLDERS)]
        async with Holders(services) as holders:
            await _keygen(deployment, holders)
            payload, _ = deployment.payload(30, (0, 1, 2), decryption_set=["bfv1", "bfv2"])
            _assert_refused(
                await holders.release(payload, holders=[0]), "not in the fixed decryption set"
            )
            for bad, message in (
                (["bfv1"], "smaller than the threshold"),
                (["bfv2", "bfv1"], "not in holder order"),
                (["bfv1", "bfv1"], "duplicate holder"),
                (["bfv1", "bfvX"], "unknown key holder"),
            ):
                bad_payload, _ = deployment.payload(31, (0, 1, 2), decryption_set=bad)
                _assert_refused(await holders.release(bad_payload, holders=[1]), message)
            # S in the request must be the S certified in the candidate entry.
            forged, _ = deployment.payload(
                32, (0, 1, 2), decryption_set=["bfv1", "bfv2"], certified_set=NAMES
            )
            _assert_refused(await holders.release(forged), "does not bind the supplied aggregate")
        assert all(service.release_log.round_count == 0 for service in services)

    _run(scenario())


def test_second_decryption_set_in_a_round_is_refused_also_after_restart(deployment):
    async def scenario():
        async with Holders([deployment.service(i) for i in range(KEY_HOLDERS)]) as holders:
            await _keygen(deployment, holders)
            first, _ = deployment.payload(40, (0, 1, 2), decryption_set=["bfv0", "bfv1"])
            second, _ = deployment.payload(40, (0, 1, 2), decryption_set=["bfv0", "bfv2"])
            released = await holders.release(first)
            assert _fuse(deployment, released) == deployment.expected_sum((0, 1, 2))
            _assert_refused(
                await holders.release(second, holders=[0]),
                "refuses a second decryption set for this round",
            )
        async with Holders([deployment.service(i) for i in range(KEY_HOLDERS)]) as holders:
            _assert_refused(
                await holders.release(second, holders=[0]),
                "refuses a second decryption set for this round",
            )
            replay = await holders.release(first)
            assert all(status == 200 and body["cached"] for status, body in replay), replay

    _run(scenario())


def test_relayed_shares_are_bound_to_pair_and_joint_key(deployment):
    async def scenario():
        services = [deployment.service(i) for i in range(KEY_HOLDERS)]
        async with Holders(services) as holders:
            context_bytes = bytes(openfhe.Serialize(deployment.context, openfhe.BINARY))
            joined = None
            for index in range(KEY_HOLDERS):
                request = {"context": context_bytes.hex()}
                if index:
                    request["previous_public_key"] = joined.hex()
                status, body = await holders.post(index, "/keygen", request)
                assert status == 200, body
                joined = bytes.fromhex(body["public_key"])
            outgoing = {}
            for index in range(KEY_HOLDERS):
                status, body = await holders.post(
                    index, "/reshare-out", {"joint_public_key": joined.hex()}
                )
                assert status == 200, body
                outgoing[body["holder"]] = body["shares"]
            # Retry returns the same persisted shares (one polynomial per holder).
            status, again = await holders.post(0, "/reshare-out", {"joint_public_key": joined.hex()})
            assert status == 200 and again["cached"] and again["shares"] == outgoing["bfv0"]
            status, body = await holders.post(
                0, "/reshare-out", {"joint_public_key": (b"x" + joined[1:]).hex()}
            )
            assert status == 409 and "another joint key" in body["error"]

            def relayed(recipient):
                return {
                    sender: shares[recipient]
                    for sender, shares in outgoing.items()
                    if sender != recipient
                }

            # A share sealed for bfv1 redirected to bfv2 does not open.
            redirected = relayed("bfv2")
            redirected["bfv0"] = outgoing["bfv0"]["bfv1"]
            status, body = await holders.post(
                2, "/reshare-in", {"joint_public_key": joined.hex(), "shares": redirected}
            )
            assert status == 409 and "failed authenticated decryption" in body["error"]
            # A tampered share does not open.
            tampered = relayed("bfv2")
            raw = bytearray(bytes.fromhex(tampered["bfv1"]))
            raw[-1] ^= 1
            tampered["bfv1"] = bytes(raw).hex()
            status, body = await holders.post(
                2, "/reshare-in", {"joint_public_key": joined.hex(), "shares": tampered}
            )
            assert status == 409 and "failed authenticated decryption" in body["error"]
            # A missing share is refused.
            partial = relayed("bfv2")
            del partial["bfv1"]
            status, body = await holders.post(
                2, "/reshare-in", {"joint_public_key": joined.hex(), "shares": partial}
            )
            assert status == 409 and "every other holder" in body["error"]
            assert services[2].private_key_file.exists()  # nothing changed yet
            for index, name in enumerate(NAMES):
                status, body = await holders.post(
                    index, "/reshare-in", {"joint_public_key": joined.hex(), "shares": relayed(name)}
                )
                assert status == 200, body
            status, body = await holders.post(
                2, "/reshare-in", {"joint_public_key": joined.hex(), "shares": relayed("bfv2")}
            )
            assert status == 200 and body["cached"]
            # Releases need resharing: a holder that only has its additive key refuses.
        assert all(service.key_ready for service in services)

    _run(scenario())


def test_release_requires_completed_resharing(deployment):
    async def scenario():
        services = [deployment.service(i) for i in range(KEY_HOLDERS)]
        async with Holders(services) as holders:
            context_bytes = bytes(openfhe.Serialize(deployment.context, openfhe.BINARY))
            status, _ = await holders.post(0, "/keygen", {"context": context_bytes.hex()})
            assert status == 200
            payload = {
                "manifest_qc": {},
                "candidate_qc": {},
                "submissions": [],
                "candidate": "00",
                "decryption_set": NAMES,
            }
            _assert_refused(
                [await holders.post(0, "/partial-decrypt", payload)],
                "resharing have not completed",
            )

    _run(scenario())


def test_restart_after_resharing_restores_the_share(deployment):
    async def scenario():
        async with Holders([deployment.service(i) for i in range(KEY_HOLDERS)]) as holders:
            await _keygen(deployment, holders)
        restarted = [deployment.service(i) for i in range(KEY_HOLDERS)]
        assert all(service.key_ready for service in restarted)
        async with Holders(restarted) as holders:
            payload, _ = deployment.payload(50, (1, 2, 3), decryption_set=["bfv1", "bfv2"])
            results = await holders.release(payload)
            assert _fuse(deployment, results) == deployment.expected_sum((1, 2, 3))

    _run(scenario())


def test_legacy_release_state_is_migrated_into_the_shared_log(deployment):
    """A pre-shared-log release-state.json is folded into release-log.json."""

    state = deployment.base / "state" / "bfv0"
    state.mkdir(parents=True)
    (state / "release-state.json").write_text(
        json.dumps(
            {
                "rounds": {
                    "4": {
                        "candidate_digest": "11" * 32,
                        "decryption_set": ["bfv0", "bfv1"],
                        "authorization": "22" * 32,
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    service = deployment.service(0)
    assert service.release_log.aggregate(4) == bytes.fromhex("11" * 32)
    assert service.release_log.has_release(4, ["bfv0", "bfv1"])
    assert not (state / "release-state.json").exists()
    assert (state / "release-state.json.migrated").exists()
    assert deployment.service(0).release_log.releases(4) == 1
