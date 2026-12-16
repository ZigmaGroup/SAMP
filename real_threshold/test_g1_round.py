"""G1 rounds through the state machine with in-process t-of-n BFV key holders.

Three ``BFVPartyService`` instances (t = 2, n = 3) behind aiohttp test
servers; six clients, h_min = 2 (n_min = 3). Covers the four G1 scenarios and
the holder's refusals on the state-machine release endpoint.
"""

from __future__ import annotations

import asyncio
import copy
import hashlib
import json

import pytest

openfhe = pytest.importorskip("openfhe")
bfv_shamir = pytest.importorskip("real_threshold.bfv_shamir")
try:
    bfv_shamir.extension()
except bfv_shamir.ExtensionUnavailable as error:  # pragma: no cover - build-dependent
    pytest.skip(str(error), allow_module_level=True)

from aiohttp.test_utils import TestClient, TestServer  # noqa: E402
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey  # noqa: E402
from cryptography.hazmat.primitives.serialization import (  # noqa: E402
    Encoding,
    NoEncryption,
    PrivateFormat,
)

from real_threshold.bfv_frames import OpenFHEBFVBatchAdapter  # noqa: E402
from real_threshold.bfv_party_service import BFVPartyService, make_app  # noqa: E402
from real_threshold.bfv_resharing import provision_holders, write_holder_keys  # noqa: E402
from real_threshold.g1_round import (  # noqa: E402
    G1Deployment,
    HolderUnavailable,
    ROUND_PHASES,
    Scenario,
    make_bfv_context,
    make_parameters,
    run_round,
)
from real_threshold.protocol import (  # noqa: E402
    BoardEntry,
    Identity,
    ProtocolViolation,
    QuorumCertificate,
    Witness,
    domain_hash,
    make_submission,
)
from real_threshold.wire import qc_to_wire, submission_to_wire  # noqa: E402

CLIENTS = tuple(f"c{index}" for index in range(6))
HOLDERS = CLIENTS[:3]
THRESHOLD = 2
MIN_HONEST = 2
DIMENSION = 8

SCENARIOS = {
    "a": Scenario("a-no-dropout-fast-path", 1),
    "b": Scenario("b-upload-dropout", 2, upload_dropouts=("c4", "c5")),
    "c": Scenario("c-tag-dropout-fallback", 3, tag_dropouts=("c3",)),
    "d": Scenario("d-decryption-set-member-drops", 4, holder_dropouts=("c1",)),
}


class Cluster:
    def __init__(self, base):
        self.base = base
        self.keys = {name: Ed25519PrivateKey.generate() for name in (*CLIENTS, "server")}
        self.identities = {name: Identity(name, key) for name, key in self.keys.items()}
        self.witnesses = [Witness(Identity(f"w{index}")) for index in range(4)]
        self.client_registry = base / "clients.json"
        self.client_registry.write_text(
            json.dumps({c: self.identities[c].public_key_bytes.hex() for c in CLIENTS}),
            encoding="utf-8",
        )
        self.witness_registry = base / "witnesses.json"
        self.witness_registry.write_text(
            json.dumps({w.identity.name: w.identity.public_key_bytes.hex() for w in self.witnesses}),
            encoding="utf-8",
        )
        self.holder_registry, self.holder_keys = write_holder_keys(base / "holder-keys", HOLDERS)
        self.signing_files = {}
        for name in HOLDERS:
            path = base / f"{name}.ed25519"
            path.write_bytes(
                self.keys[name].private_bytes(Encoding.Raw, PrivateFormat.Raw, NoEncryption())
            )
            self.signing_files[name] = path
        self.context = make_bfv_context(DIMENSION, len(HOLDERS))
        self.adapter = OpenFHEBFVBatchAdapter(self.context)
        self.dropped: set[str] = set()
        self.requests: list[tuple[str, str, dict]] = []

    def service(self, index):
        name = HOLDERS[index]
        return BFVPartyService(
            name, index, self.base / "state" / name, self.client_registry,
            self.witness_registry, 1, THRESHOLD, MIN_HONEST, self.holder_registry,
            self.holder_keys[name], self.signing_files[name],
        )

    async def __aenter__(self):
        self.services = [self.service(index) for index in range(len(HOLDERS))]
        self.clients = {}
        for name, service in zip(HOLDERS, self.services):
            client = TestClient(TestServer(make_app(service)))
            await client.start_server()
            self.clients[name] = client

        async def keygen_post(url, path, payload):
            return await self.raw_post(url, path, payload)

        context_bytes = bytes(openfhe.Serialize(self.context, openfhe.BINARY))
        joined, _ = await provision_holders(keygen_post, list(HOLDERS), context_bytes)
        self.joint_public_key = joined
        self.public_key = openfhe.DeserializePublicKeyString(joined, openfhe.BINARY)
        return self

    async def __aexit__(self, *_exc):
        for client in self.clients.values():
            await client.close()

    async def raw_post(self, holder, path, payload):
        response = await self.clients[holder].post(path, json=payload)
        return response.status, await response.json()

    async def post(self, holder, path, payload):
        if holder in self.dropped:
            raise HolderUnavailable(holder)
        self.requests.append((holder, path, payload))
        return await self.raw_post(holder, path, payload)

    async def drop(self, holders):
        self.dropped.update(holders)

    def deployment(self, workdir, *, key_digest=None, witnesses=None):
        workdir.mkdir(parents=True, exist_ok=True)
        parameters = make_parameters(
            CLIENTS, HOLDERS, threshold=THRESHOLD, min_honest=MIN_HONEST, dimension=DIMENSION,
            joint_public_key_digest=key_digest or hashlib.sha256(self.joint_public_key).digest(),
            setup_epoch_id=b"\x07" * 32,
        )
        return G1Deployment(
            parameters, self.adapter, self.public_key, DIMENSION, self.identities,
            witnesses or self.witnesses, 1, workdir, self.post,
        )


def _run(coroutine):
    return asyncio.run(coroutine)


def test_four_g1_scenarios_reach_accepted(tmp_path):
    async def scenario():
        async with Cluster(tmp_path) as cluster:
            deployment = cluster.deployment(tmp_path / "round")
            results = {}
            for key in "abcd":
                results[key] = await run_round(deployment, SCENARIOS[key], drop_holders=cluster.drop)
            return results

    results = _run(scenario())
    a, b, c, d = (results[key] for key in "abcd")
    assert all(item["stage"] == "accepted" for item in results.values())
    assert a["path"] == "fast" and a["contributors"] == list(CLIENTS)
    assert a["decryption_sets"] == [["c0", "c1"]] and a["decryption_set_refixes"] == 0
    assert b["path"] == "fast" and b["committed"] == 6
    assert b["contributors"] == ["c0", "c1", "c2", "c3"]  # M_e a proper subset
    assert c["path"] == "fallback" and "fallback-openings-fixed" in c["history"]
    assert d["path"] == "fast"
    assert d["decryption_sets"] == [["c0", "c1"], ["c0", "c2"]]
    assert d["decryption_set_refixes"] == 1
    assert "decryption-set-refixed-1" in d["history"]
    # c0 released for S = {c0, c1} before c1's drop was noticed, then for S'.
    assert {k: v for k, v in d["release_attempts"][0].items() if k != "seconds"} == {
        "decryption_set": ["c0", "c1"], "released_by": ["c0"], "unavailable": ["c1"],
    }
    assert all(item["seconds"] > 0 for item in d["release_attempts"])
    assert d["partial_decryptions_released"] == 3
    # Client work is timed per client and kept out of the round latency.
    for result in results.values():
        timings = result["timings"]
        assert timings["round_latency_seconds"] == pytest.approx(
            sum(timings[name] for name in ROUND_PHASES)
        )
        assert all(timings[name] >= 0 for name in ROUND_PHASES)
        assert timings["round_latency_seconds"] < timings["total_seconds"]
        contributors = result["contributors"]
        assert timings["client_encryption_max_seconds"] == max(
            result["client_timings"][c]["encryption_seconds"] for c in contributors
        )
        assert timings["client_tag_max_seconds"] == max(
            result["client_timings"][c]["tag_seconds"]
            for c in contributors if "tag_seconds" in result["client_timings"][c]
        )
        members = result["member_timings"].values()
        assert timings["member_offset_sum_max_seconds"] == max(
            steps["offset_sum_seconds"] for steps in members
        )
        assert timings["end_to_end_round_seconds"] == pytest.approx(
            timings["round_latency_seconds"] + timings["client_encryption_max_seconds"]
            + timings["client_tag_max_seconds"] + timings["member_offset_sum_max_seconds"]
            + timings["fallback_opening_max_seconds"]
        )
        assert set(result["client_timings"]) == set(CLIENTS)
        for steps in result["client_timings"].values():
            assert {"setup_seconds", "commitment_seconds", "share_sealing_seconds",
                    "encryption_seconds"} <= set(steps)
    assert set(b["client_timings"]["c4"]) == {
        "setup_seconds", "commitment_seconds", "share_sealing_seconds", "encryption_seconds",
    }  # c4 committed, then dropped before uploading
    assert "tag_seconds" not in c["client_timings"]["c3"]  # c3 dropped before its tag
    assert all("fallback_opening_seconds" in c["member_timings"][m] for m in ("c0", "c1"))
    assert c["timings"]["fallback_opening_max_seconds"] == max(
        c["member_timings"][m]["fallback_opening_seconds"] for m in ("c0", "c1")
    )
    assert a["timings"]["fallback_opening_max_seconds"] == 0.0
    assert "holder_kill_seconds" in d["timings"] and "holder_kill_seconds" not in a["timings"]


def _captured_release(cluster):
    return next(
        payload for holder, path, payload in cluster.requests if path == "/sm-partial-decrypt"
    )


def test_holder_refusals_on_the_state_machine_endpoint(tmp_path):
    async def scenario():
        async with Cluster(tmp_path) as cluster:
            deployment = cluster.deployment(tmp_path / "round")
            await run_round(deployment, SCENARIOS["a"])
            request = _captured_release(cluster)

            # Replay of the recorded (round, S) returns the cached partial.
            status, body = await cluster.raw_post("c0", "/sm-partial-decrypt", request)
            assert status == 200 and body["cached"] is True
            # A holder outside S refuses.
            status, body = await cluster.raw_post("c2", "/sm-partial-decrypt", request)
            assert status == 409 and "not in the fixed decryption set" in body["error"]
            # Missing or truncated stage certificates.
            for certificates, message in (
                ([], "no stage certificates"),
                (request["stage_certificates"][:-1], "certificate count"),
            ):
                forged = dict(request, stage_certificates=certificates)
                status, body = await cluster.raw_post("c0", "/sm-partial-decrypt", forged)
                assert status == 409 and message in body["error"], body
            # A forged endorsement.
            forged = copy.deepcopy(request)
            endorsement = forged["stage_certificates"][-1]["endorsements"][0]
            flipped = "00" if endorsement["value"][:2] != "00" else "11"
            endorsement["value"] = flipped + endorsement["value"][2:]
            status, body = await cluster.raw_post("c0", "/sm-partial-decrypt", forged)
            assert status == 409 and "invalid signature from w" in body["error"], body
            # A swapped upload ciphertext breaks the certified history.
            forged = copy.deepcopy(request)
            uploads = forged["state"]["uploads"]
            uploads[0]["ciphertext"], uploads[1]["ciphertext"] = (
                uploads[1]["ciphertext"], uploads[0]["ciphertext"]
            )
            status, body = await cluster.raw_post("c0", "/sm-partial-decrypt", forged)
            assert status == 409 and "payload digest is invalid" in body["error"], body

            # An epoch bound to another joint key is refused.
            other = cluster.deployment(tmp_path / "other-key", key_digest=b"\x09" * 32)
            with pytest.raises(ProtocolViolation, match="not this holder's joint key"):
                await run_round(other, Scenario("other-key", 9))

            # A second sum for an already released round (an equivocating
            # board, modelled by fresh witnesses) is refused by the holder.
            equivocating = cluster.deployment(
                tmp_path / "equivocation",
                witnesses=[Witness(w.identity) for w in cluster.witnesses],
            )
            with pytest.raises(ProtocolViolation, match="only one sum per round"):
                await run_round(equivocating, Scenario("second-sum", 1, upload_dropouts=("c5",)))

    _run(scenario())


def test_release_rule_survives_a_holder_restart(tmp_path):
    async def scenario():
        async with Cluster(tmp_path) as cluster:
            deployment = cluster.deployment(tmp_path / "round")
            await run_round(deployment, SCENARIOS["a"])
            request = _captured_release(cluster)
        restarted = Cluster.__new__(Cluster)
        restarted.__dict__.update(cluster.__dict__)
        restarted.services = [cluster.service(index) for index in range(len(HOLDERS))]
        assert all(service.key_ready for service in restarted.services)
        clients = {}
        for name, service in zip(HOLDERS, restarted.services):
            client = TestClient(TestServer(make_app(service)))
            await client.start_server()
            clients[name] = client
        try:
            response = await clients["c0"].post("/sm-partial-decrypt", json=request)
            body = await response.json()
            assert response.status == 200 and body["cached"] is True
        finally:
            for client in clients.values():
                await client.close()

    _run(scenario())


class _DoublingAdapter:
    """A lying coordinator: its 'sum' counts every upload twice."""

    def __init__(self, adapter):
        self.adapter = adapter

    def __getattr__(self, name):
        return getattr(self.adapter, name)

    def aggregate_serialized(self, submissions):
        return self.adapter.aggregate_serialized(list(submissions) * 2)


def test_holder_recomputes_the_aggregate_from_the_uploads(tmp_path):
    async def scenario():
        async with Cluster(tmp_path) as cluster:
            deployment = cluster.deployment(tmp_path / "round")
            deployment.adapter = _DoublingAdapter(cluster.adapter)
            with pytest.raises(ProtocolViolation, match="not the exact sum of the M_e uploads"):
                await run_round(deployment, Scenario("lying-aggregate", 5))
            assert not any(
                path.name == "release-log.json"
                for service in cluster.services
                for path in service.state_dir.iterdir()
            )

    _run(scenario())


def _legacy_request(cluster, round_id, members, containers, decryption_set):
    """A /partial-decrypt request: signed submissions, manifest and candidate QCs."""

    submissions = sorted(
        (
            make_submission(round_id, cluster.identities[client], container)
            for client, container in zip(members, containers)
        ),
        key=lambda item: item.client_id,
    )
    candidate = cluster.adapter.aggregate_serialized([item.ciphertext for item in submissions])
    manifest = BoardEntry(
        round_id, "manifest", bytes(32),
        [{"client": item.client_id, "submission_digest": item.digest.hex()} for item in submissions],
    )
    candidate_entry = BoardEntry(
        round_id, "candidate", manifest.digest,
        {
            "manifest_digest": manifest.digest.hex(),
            "aggregate_ciphertext_digest": domain_hash("SAMP-AGGREGATE-CIPHERTEXT", candidate).hex(),
            "decryption_set": list(decryption_set),
        },
    )

    def certify(entry):
        return qc_to_wire(QuorumCertificate(entry, tuple(
            witness.identity.sign("SAMP-BOARD-WITNESS", entry.digest)
            for witness in cluster.witnesses[:3]
        )))

    return {
        "manifest_qc": certify(manifest),
        "candidate_qc": certify(candidate_entry),
        "submissions": [submission_to_wire(item) for item in submissions],
        "candidate": candidate.hex(),
        "decryption_set": list(decryption_set),
    }


def test_one_sum_per_round_across_both_release_endpoints(tmp_path):
    """/partial-decrypt and /sm-partial-decrypt share one durable release log."""

    async def scenario():
        async with Cluster(tmp_path) as cluster:
            deployment = cluster.deployment(tmp_path / "round")
            await run_round(deployment, SCENARIOS["a"])  # round 1, S = {c0, c1}
            uploads = _captured_release(cluster)["state"]["uploads"]
            same_sum = [bytes.fromhex(item["ciphertext"]) for item in uploads]
            members = [item["client_id"] for item in uploads]
            assert members == list(CLIENTS)
            fresh = [
                cluster.adapter.encrypt_vector(cluster.public_key, [7 * k] * DIMENSION, DIMENSION)[0]
                for k in range(3)
            ]

            # State machine first, then the legacy endpoint for the same round.
            other_sum = _legacy_request(cluster, 1, CLIENTS[:3], fresh, ["c0", "c1"])
            for holder in ("c0", "c1"):
                status, body = await cluster.raw_post(holder, "/partial-decrypt", other_sum)
                assert status == 409 and "only one sum per round" in body["error"], body
            same = _legacy_request(cluster, 1, members, same_sum, ["c0", "c1"])
            status, body = await cluster.raw_post("c0", "/partial-decrypt", same)
            assert status == 409, body
            assert "at most once per (round, decryption set)" in body["error"]
            other_set = _legacy_request(cluster, 1, members, same_sum, ["c0", "c2"])
            status, body = await cluster.raw_post("c0", "/partial-decrypt", other_set)
            assert status == 409 and "second decryption set" in body["error"], body
            assert [service.release_log.releases(1) for service in cluster.services] == [1, 1, 0]
            assert not any((s.partial_dir / "round-1.bin").exists() for s in cluster.services)

            # Legacy endpoint first, then a state-machine round with the same id.
            legacy = _legacy_request(cluster, 7, CLIENTS[:3], fresh, ["c0", "c1"])
            for holder in ("c0", "c1"):
                status, body = await cluster.raw_post(holder, "/partial-decrypt", legacy)
                assert status == 200 and body["cached"] is False, body
            cached = {s.name: sorted(p.name for p in s.partial_dir.iterdir()) for s in cluster.services}
            with pytest.raises(ProtocolViolation, match="only one sum per round"):
                await run_round(deployment, Scenario("after-legacy", 7))
            assert [service.release_log.releases(7) for service in cluster.services] == [1, 1, 0]
            # The refused state-machine partial was not kept either.
            assert cached == {
                s.name: sorted(p.name for p in s.partial_dir.iterdir()) for s in cluster.services
            }

    _run(scenario())


def test_smoke_summary_reports_per_client_and_overhead_against_a():
    from real_threshold.g1_bfv_smoke import SCENARIO_A, summarize

    def result(name, run, latency, setup):
        phases = {phase: latency / len(ROUND_PHASES) for phase in ROUND_PHASES}
        return {
            "scenario": name, "run": run, "path": "fast", "contributors": ["c0", "c1"],
            "decryption_sets": [["c0", "c1"]], "partial_decryptions_released": 2,
            "wall_seconds": latency + 2 * setup,
            "timings": {**phases, "round_latency_seconds": latency,
                        "end_to_end_round_seconds": latency + setup},
            "client_timings": {"c0": {"setup_seconds": setup}, "c1": {"setup_seconds": setup}},
            "member_timings": {},
        }

    results = [
        result(SCENARIO_A, 0, 1.0, 10.0), result("b", 0, 1.5, 10.0),
        result(SCENARIO_A, 1, 3.0, 20.0), result("b", 1, 3.2, 20.0),
    ]
    summary, overhead = summarize(results)
    assert summary[SCENARIO_A]["round_latency_seconds"]["median"] == 2.0
    # Per client: the median over runs x clients, not a sum over clients.
    assert summary[SCENARIO_A]["client_seconds"]["setup_seconds"] == {
        "median": 15.0, "min": 10.0, "max": 20.0, "count": 4,
    }
    assert set(overhead) == {"b"}
    # Paired by run: 0.5 and 0.2, not the difference of the medians (0.35).
    assert overhead["b"]["round_latency_seconds"]["min"] == pytest.approx(0.2)
    assert overhead["b"]["round_latency_seconds"]["max"] == pytest.approx(0.5)
    assert summary[SCENARIO_A]["end_to_end_round_seconds"]["median"] == 17.0
    assert overhead["b"]["end_to_end_round_seconds"]["min"] == pytest.approx(0.2)
