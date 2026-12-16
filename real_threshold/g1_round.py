"""G1 round driver: the state machine with real t-of-n BFV key holders.

One coordinator process runs the round state machine, the quorum board that
certifies every stage, and the clients (simulated in-process). The BFV key
holders are reached through ``post(holder, path, payload)``: separate
processes in ``g1_bfv_smoke``, in-process services in the tests. A holder
releases a partial decryption only from a certified round state
(``BFVPartyService.sm_partial_decrypt``).

Real in this driver:

* BFV encryption of every client vector under the joint key, the exact
  homomorphic sum over M_e (recomputed by every releasing holder), and
  t-of-n threshold decryption with Lagrange-scaled shares for the fixed S;
* Ed25519 signatures on every record, quorum certificates on every stage;
* split Pedersen commitments over BLS12-381, offset and omega shares in
  AES-GCM sealed bundles (pairwise X25519 keys), the aggregate offsets, the
  pairwise-masked projection tags, the projection check (fast path), and the
  fallback check prod D^x_i = Com(x*; W) (fallback path);
* re-fixing S when a member of S does not respond, with the holders' durable
  release records.

ASSUMED (no proof system is implemented; see SECURITY_STATUS): the upload,
offset, partial-decryption, tag, and final NIZKs. ``AssumedNizkConsistency``
accepts them; it is used only by this driver and its tests.
"""

from __future__ import annotations

import asyncio
import itertools
import secrets
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Awaitable, Callable, Mapping, Sequence

from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey
from cryptography.hazmat.primitives.kdf.hkdf import HKDF
from openfhe import (
    CCParamsBFVRNS,
    GenCryptoContext,
    HEStd_128_classic,
    LEVELEDSHE,
    MULTIPARTY,
    NOISE_FLOODING_MULTIPARTY,
    PKE,
)

from real_threshold.bls12_381 import R
from real_threshold.fallback import (
    FallbackOpeningReleaser,
    FallbackReleaseLog,
    PrivateShareBundle,
    check_opening_share,
    client_commitment,
    input_pedersen,
    receive_share_bundle,
    seal_share_bundle,
    sealed_bundle_digests,
    share_bundles_digest,
    shamir_share,
    verify_fallback,
)
from real_threshold.protocol import Identity, ProtocolViolation, QuorumBoard, Witness
from real_threshold.state_machine import (
    P1_PROJECTIONS,
    P1_VERIFICATION_MODULUS,
    CandidateRecord,
    CommitmentRecord,
    EpochParameters,
    OffsetRecord,
    ReadinessRecord,
    SampRoundStateMachine,
    TagRecord,
    UploadRecord,
    shamir_point,
)
from real_threshold.state_machine_adapters import (
    Ed25519StateMachineBackend,
    QuorumStageCertifier,
)
from real_threshold.state_machine_wire import machine_to_wire, record_from_wire
from real_threshold.verification import ContributorMasker, RoundResponseLog, projection_tags
from real_threshold.wire import qc_to_wire

PROOFS_ASSUMED = ("upload", "offset", "partial-decryption", "tag", "final")
SIGNED_BITS = 8
BUNDLE_KEY_INFO = b"SAMP-G1-BUNDLE-KEY-V1"
PLAINTEXT_MODULUS = 1032193


class HolderUnavailable(Exception):
    """The key holder could not be reached (it dropped)."""


class AssumedNizkConsistency:
    """Real: fallback Pedersen check and W_j encoding. ASSUMED: every NIZK."""

    def __init__(self, parameters: EpochParameters) -> None:
        self.parameters = parameters
        self.pedersen = input_pedersen(parameters.update_dimension)

    def verify_upload(self, record, commitment):
        return True  # ASSUMED: upload consistency proof

    def verify_offset(self, record, commitments):
        return True  # ASSUMED: offset proof

    def verify_partial_decryption(self, record, aggregate_ciphertext):
        return True  # ASSUMED: partial-decryption proof

    def verify_tag(self, record, commitment, candidate, beacon):
        return True  # ASSUMED: tag proof

    def verify_final(self, candidate, beacon, offsets, tags):
        return True  # ASSUMED: final proof (the projection equation is checked)

    def verify_blinding_share(self, record, commitments):
        try:
            check_opening_share(record)
        except ProtocolViolation:
            return False
        return True

    def verify_fallback(self, candidate, commitments, openings):
        return verify_fallback(self.parameters, self.pedersen, candidate, commitments, openings)


def make_bfv_context(batch_size: int, holders: int):
    parameters = CCParamsBFVRNS()
    parameters.SetPlaintextModulus(PLAINTEXT_MODULUS)
    parameters.SetBatchSize(batch_size)
    parameters.SetMultiplicativeDepth(0)
    parameters.SetSecurityLevel(HEStd_128_classic)
    parameters.SetMultipartyMode(NOISE_FLOODING_MULTIPARTY)
    parameters.SetThresholdNumOfParties(holders)
    context = GenCryptoContext(parameters)
    context.Enable(PKE)
    context.Enable(LEVELEDSHE)
    context.Enable(MULTIPARTY)
    return context


def make_parameters(
    clients: Sequence[str],
    holders: Sequence[str],
    *,
    threshold: int,
    min_honest: int,
    dimension: int,
    joint_public_key_digest: bytes,
    setup_epoch_id: bytes,
) -> EpochParameters:
    parameters = EpochParameters(
        protocol_version="samp-state-v1",
        setup_epoch_id=setup_epoch_id,
        server_id="server",
        registered_clients=tuple(clients),
        key_holders=tuple(holders),
        threshold=threshold,
        roster_capacity=len(clients),
        min_honest=min_honest,
        update_dimension=dimension,
        signed_bits=SIGNED_BITS,
        projections=P1_PROJECTIONS,
        verification_modulus=P1_VERIFICATION_MODULUS,
        backend_id="SAMP-BFV-OPENFHE-T-OF-N",
        public_key_digest=joint_public_key_digest,
        encoding_parameters_digest=b"\x01" * 32,
        proof_parameters_digest=b"\x02" * 32,
    )
    parameters.validate()
    return parameters


Post = Callable[[str, str, Any], Awaitable[tuple[int, Any]]]


@dataclass
class G1Deployment:
    parameters: EpochParameters
    adapter: Any
    public_key: Any
    batch_size: int
    identities: Mapping[str, Identity]  # clients and the server
    witnesses: Sequence[Witness]
    max_faulty_witnesses: int
    workdir: Path
    post: Post
    x25519: dict[str, X25519PrivateKey] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for client_id in self.parameters.registered_clients:
            self.x25519.setdefault(client_id, X25519PrivateKey.generate())

    @property
    def backend(self) -> Ed25519StateMachineBackend:
        return Ed25519StateMachineBackend(
            {name: identity.public_key_bytes for name, identity in self.identities.items()},
            AssumedNizkConsistency(self.parameters),
        )

    def bundle_key(self, own: str, peer: str) -> bytes:
        shared = self.x25519[own].exchange(self.x25519[peer].public_key())
        names = "|".join(sorted((own, peer))).encode("utf-8")
        return HKDF(
            algorithm=hashes.SHA256(), length=32, salt=None, info=BUNDLE_KEY_INFO + b"|" + names
        ).derive(shared)

    def sign(self, record, signer: str, domain: str):
        signature = self.identities[signer].sign(domain, record.payload)
        return replace(record, signature=signature.value)


class SimClient:
    """One client's round secrets: x_i, offset polynomials, omega_i, rho_i, mask key."""

    def __init__(self, deployment: G1Deployment, client_id: str, round_id: int, values):
        parameters = deployment.parameters
        q = parameters.verification_modulus
        self.deployment = deployment
        self.client_id = client_id
        self.round_id = round_id
        self.values = tuple(values)
        self.polynomials = [
            [secrets.randbelow(q) for _ in range(parameters.threshold)]
            for _ in range(parameters.projections)
        ]
        self.own_offsets = tuple(poly[0] for poly in self.polynomials)
        # One client's own work, by step (reported per client, see run_round).
        self.timings: dict[str, float] = {}
        started = time.perf_counter()
        omega = secrets.randbelow(R)
        self.commitment = client_commitment(
            parameters, self.values, omega, self.polynomials, secrets.randbelow(R)
        )
        started = self._mark("commitment_seconds", started)
        roster = parameters.registered_clients
        omega_shares = shamir_share(omega, parameters, roster, R)
        sealed = {}
        for holder in roster:
            point = shamir_point(parameters, holder)
            evaluations = tuple(
                sum(c * pow(point, k, q) for k, c in enumerate(poly)) % q
                for poly in self.polynomials
            )
            bundle = PrivateShareBundle(
                parameters.setup_epoch_id, round_id, client_id, holder, evaluations,
                omega_shares[holder],
            )
            sealed[holder] = seal_share_bundle(deployment.bundle_key(client_id, holder), bundle)
        self.sealed = sealed
        self.recipient_digests = sealed_bundle_digests(list(sealed.values()))
        self.masker = ContributorMasker(
            client_id,
            response_log=RoundResponseLog(
                deployment.workdir / f"responses-{client_id}.json"
            ),
        )
        started = self._mark("share_sealing_seconds", started)
        self.ciphertext, self.chunk_lengths = deployment.adapter.encrypt_vector(
            deployment.public_key, list(self.values), deployment.batch_size
        )
        self._mark("encryption_seconds", started)

    def _mark(self, name: str, started: float) -> float:
        now = time.perf_counter()
        self.timings[name] = now - started
        return now

    def upload(self, machine: SampRoundStateMachine) -> UploadRecord:
        parameters = self.deployment.parameters
        record = UploadRecord(
            parameters.setup_epoch_id,
            self.round_id,
            self.client_id,
            machine.commitment_manifest_digest,
            machine.commitments[self.client_id].commitment_digest,
            self.ciphertext,
            share_bundles_digest(self.recipient_digests),
            self.masker.public_key_bytes,
            b"assumed-upload-proof",
            b"",
        )
        return self.deployment.sign(record, self.client_id, "SAMP-UPLOAD-RECORD-V2")


def received_bundles(deployment, clients, holder: str, senders) -> dict:
    """Holder ``holder`` opens (AEAD) and checks each sender's sealed bundle."""

    return {
        sender: receive_share_bundle(
            deployment.bundle_key(holder, sender),
            clients[sender].sealed[holder],
            clients[sender].recipient_digests,
            setup_epoch_id=deployment.parameters.setup_epoch_id,
            round_id=clients[sender].round_id,
            sender_id=sender,
            recipient_id=holder,
        )
        for sender in senders
    }


# Round phases (participants' own work excluded); their sum is the round latency.
ROUND_PHASES = (
    "roster_and_commitments_seconds",
    "uploads_seconds",
    "threshold_decryption_seconds",
    "offsets_candidate_beacon_seconds",
    "verification_and_accept_seconds",
)


@dataclass(frozen=True)
class Scenario:
    name: str
    round_id: int
    upload_dropouts: tuple[str, ...] = ()
    tag_dropouts: tuple[str, ...] = ()
    holder_dropouts: tuple[str, ...] = ()  # key holders that stop before releasing


async def run_round(
    deployment: G1Deployment,
    scenario: Scenario,
    *,
    drop_holders: Callable[[Sequence[str]], Awaitable[None]] | None = None,
    values: Mapping[str, Sequence[int]] | None = None,
) -> dict[str, Any]:
    """Drive one round to ACCEPTED; return timings and the evidence summary.

    ``timings`` holds the round's phases without any participant's own work:
    each client's setup (commitment, share sealing, BFV encryption), upload
    record and tag, and each roster member's offset sum or fallback opening,
    run here one after another, are timed per participant into
    ``client_timings`` / ``member_timings`` and subtracted from the phase they
    fall in. ``round_latency_seconds`` is the sum of the phases, so client
    work is never added up across clients. ``end_to_end_round_seconds`` is
    the paper's per-round latency, the whole critical path: the phases plus
    the slowest contributor's encryption (``client_encryption_max_seconds``),
    the slowest tag (``client_tag_max_seconds``), the slowest roster member's
    offset sum (``member_offset_sum_max_seconds``) and, on the fallback path,
    the slowest fallback opening (``fallback_opening_max_seconds``; the
    fallback check itself is in the verification phase). Commitments and
    share sealing stay per client only: here they are pure Python, and the
    paper's commitment cost is the arkworks ``client_commit`` benchmark.
    The clients' Ed25519 signatures on readiness and commitment records, well
    under a millisecond each, stay in the roster phase. Killing a holder
    (scenario d) is test harness work: ``holder_kill_seconds``, outside every
    phase. No dropout is detected by waiting: a withheld tag is known at once
    (no tag deadline elapses) and a killed holder refuses the connection;
    ``release_attempts[*].seconds`` times each release attempt.
    ``total_seconds`` is the unadjusted wall time of the call.
    """

    parameters = deployment.parameters
    epoch = parameters.setup_epoch_id
    clients_ids = parameters.registered_clients
    holders = parameters.key_holders
    t = parameters.threshold
    delta = (1 << (SIGNED_BITS - 1)) - 1
    timings: dict[str, float] = {}
    client_timings: dict[str, dict[str, float]] = {}
    member_timings: dict[str, dict[str, float]] = {}
    total_started = time.perf_counter()
    excluded = 0.0  # participant and harness work inside the current phase

    def mark(name: str, started: float) -> float:
        nonlocal excluded
        now = time.perf_counter()
        timings[name] = now - started - excluded
        excluded = 0.0
        return now

    def own(table: dict, who: str, name: str, started: float) -> None:
        nonlocal excluded
        elapsed = time.perf_counter() - started
        table.setdefault(who, {})[name] = elapsed
        excluded += elapsed

    machine = SampRoundStateMachine(
        parameters, scenario.round_id, deployment.backend, require_stage_certificates=True
    )
    certifier = QuorumStageCertifier(
        QuorumBoard(
            {w.identity.name: w.identity.public_key_bytes for w in deployment.witnesses},
            deployment.max_faulty_witnesses,
        ),
        deployment.witnesses,
    )

    def certify() -> None:
        certifier.certify_current(machine)

    certify()
    started = time.perf_counter()
    if values is None:
        values = {
            client_id: [secrets.randbelow(2 * delta + 1) - delta for _ in range(parameters.update_dimension)]
            for client_id in clients_ids
        }
    clients = {}
    for client_id in clients_ids:
        client_started = time.perf_counter()
        clients[client_id] = SimClient(deployment, client_id, scenario.round_id, values[client_id])
        own(client_timings, client_id, "setup_seconds", client_started)
        client_timings[client_id].update(clients[client_id].timings)
    # Client setup precedes the round: not a round phase.
    excluded = 0.0
    started = time.perf_counter()

    machine.open_readiness()
    certify()
    for client_id in clients_ids:
        machine.post_readiness(
            deployment.sign(
                ReadinessRecord(epoch, scenario.round_id, client_id, True, b""),
                client_id,
                "SAMP-READINESS-V1",
            )
        )
    machine.fix_roster(clients_ids)
    certify()
    machine.fix_commitments(
        [
            deployment.sign(
                CommitmentRecord(epoch, scenario.round_id, client_id, clients[client_id].commitment, b""),
                client_id,
                "SAMP-COMMITMENT-RECORD-V1",
            )
            for client_id in clients_ids
        ]
    )
    certify()
    started = mark("roster_and_commitments_seconds", started)

    # Uploads: clients in upload_dropouts drop after committing.
    uploads = []
    for client_id in clients_ids:
        if client_id in scenario.upload_dropouts:
            continue
        client_started = time.perf_counter()
        uploads.append(clients[client_id].upload(machine))
        own(client_timings, client_id, "upload_record_seconds", client_started)
    ordered = [record.ciphertext for record in uploads]
    machine.fix_uploads(
        uploads,
        deployment.adapter.aggregate_serialized(ordered),
        deployment.adapter.aggregate_serialized,
        decryption_set=holders[:t],
    )
    certify()
    contributors = machine.contributors
    started = mark("uploads_seconds", started)

    # Threshold decryption for the certified S; re-fix S when a member drops.
    if scenario.holder_dropouts and drop_holders is not None:
        kill_started = time.perf_counter()
        await drop_holders(scenario.holder_dropouts)
        timings["holder_kill_seconds"] = time.perf_counter() - kill_started
        excluded += timings["holder_kill_seconds"]
    unavailable: set[str] = set()
    attempts: list[dict[str, Any]] = []
    while True:
        decryption_set = machine.decryption_set
        request = {
            "state": machine_to_wire(machine),
            "stage_certificates": [qc_to_wire(qc) for qc in certifier.certificates_for(machine)],
        }

        async def release(holder: str):
            try:
                return await deployment.post(holder, "/sm-partial-decrypt", request)
            except HolderUnavailable as error:
                return error

        attempt_started = time.perf_counter()
        responses = await asyncio.gather(*(release(holder) for holder in decryption_set))
        attempt_seconds = time.perf_counter() - attempt_started
        dropped = [h for h, r in zip(decryption_set, responses) if isinstance(r, HolderUnavailable)]
        refused = [
            (h, r) for h, r in zip(decryption_set, responses)
            if not isinstance(r, HolderUnavailable) and r[0] != 200
        ]
        if refused:
            raise ProtocolViolation(f"key holder refused to release: {refused}")
        attempts.append(
            {
                "decryption_set": list(decryption_set),
                "released_by": [h for h in decryption_set if h not in dropped],
                "unavailable": dropped,
                "seconds": attempt_seconds,
            }
        )
        if not dropped:
            records = [record_from_wire(body["record"]) for _, body in responses]
            break
        unavailable.update(dropped)
        options = [
            combo
            for combo in itertools.combinations(holders, t)
            if not unavailable & set(combo) and combo not in machine.decryption_sets
        ]
        if not options:
            machine.abort("decryption-set-unavailable")
            raise ProtocolViolation("no decryption set of available holders is left")
        machine.refix_decryption_set(options[0])
        certify()
    authorization = machine.authorize_decryption(records)
    certify()
    recovered = deployment.adapter.fuse(
        [record.partial_decryption for record in records], clients[contributors[0]].chunk_lengths
    )
    candidate = tuple(recovered[: parameters.update_dimension])
    expected = tuple(
        sum(values[client_id][k] for client_id in contributors)
        for k in range(parameters.update_dimension)
    )
    if candidate != expected:
        raise AssertionError("threshold decryption did not recover the M_e sum")
    started = mark("threshold_decryption_seconds", started)

    # Aggregate offsets from online roster members (opened sealed bundles).
    online = [c for c in clients_ids if c not in scenario.upload_dropouts]
    offsets = []
    q = parameters.verification_modulus
    for holder in online:
        member_started = time.perf_counter()
        bundles = received_bundles(deployment, clients, holder, contributors)
        summed = tuple(
            sum(bundles[i].bundle.offset_evaluations[h] for i in contributors) % q
            for h in range(parameters.projections)
        )
        offsets.append(
            deployment.sign(
                OffsetRecord(epoch, scenario.round_id, holder, authorization, summed,
                             b"assumed-offset-proof", b""),
                holder,
                "SAMP-OFFSET-RECORD-V1",
            )
        )
        own(member_timings, holder, "offset_sum_seconds", member_started)
    machine.fix_aggregate_offsets(offsets)
    certify()
    machine.fix_candidate(
        deployment.sign(
            CandidateRecord(epoch, scenario.round_id, "server", authorization,
                            tuple(machine.decryption_set), candidate, b""),
            "server",
            "SAMP-CANDIDATE-RECORD-V1",
        )
    )
    certify()
    machine.fix_beacon()
    certify()
    started = mark("offsets_candidate_beacon_seconds", started)

    tags = []
    for client_id in contributors:
        if client_id in scenario.tag_dropouts:
            continue
        client = clients[client_id]
        client_started = time.perf_counter()
        unmasked = projection_tags(machine, client.values, client.own_offsets)
        masked = client.masker.masked_tags(machine, unmasked)
        tags.append(
            deployment.sign(
                TagRecord(epoch, scenario.round_id, client_id, machine.candidate_digest,
                          machine.beacon_digest, masked, b"assumed-tag-proof", b""),
                client_id,
                "SAMP-TAG-RECORD-V1",
            )
        )
        own(client_timings, client_id, "tag_seconds", client_started)
    if len(tags) == len(contributors):
        path = "fast"
        machine.fix_tags(tags)
    else:
        path = "fallback"
        releasers = [c for c in online if c not in scenario.tag_dropouts][:t]
        openings = []
        for holder in releasers:
            member_started = time.perf_counter()
            releaser = FallbackOpeningReleaser(
                holder,
                FallbackReleaseLog(deployment.workdir / f"fallback-{holder}.json"),
                lambda domain, payload, holder=holder: deployment.identities[holder]
                .sign(domain, payload)
                .value,
            )
            openings.append(
                releaser.release(
                    machine, received_bundles(deployment, clients, holder, clients_ids)
                )
            )
            own(member_timings, holder, "fallback_opening_seconds", member_started)
        machine.fix_fallback_openings(openings)
    certify()
    machine.accept()
    certify()
    mark("verification_and_accept_seconds", started)
    timings["round_latency_seconds"] = sum(timings[name] for name in ROUND_PHASES)
    timings["client_encryption_max_seconds"] = max(
        client_timings[client_id]["encryption_seconds"] for client_id in contributors
    )
    timings["client_tag_max_seconds"] = max(
        (client_timings[c]["tag_seconds"] for c in contributors
         if "tag_seconds" in client_timings[c]),
        default=0.0,
    )
    timings["member_offset_sum_max_seconds"] = max(
        steps["offset_sum_seconds"] for steps in member_timings.values()
        if "offset_sum_seconds" in steps
    )
    timings["fallback_opening_max_seconds"] = max(
        (steps["fallback_opening_seconds"] for steps in member_timings.values()
         if "fallback_opening_seconds" in steps),
        default=0.0,
    )
    timings["end_to_end_round_seconds"] = (
        timings["round_latency_seconds"]
        + timings["client_encryption_max_seconds"]
        + timings["client_tag_max_seconds"]
        + timings["member_offset_sum_max_seconds"]
        + timings["fallback_opening_max_seconds"]
    )
    timings["total_seconds"] = time.perf_counter() - total_started
    return {
        "scenario": scenario.name,
        "round_id": scenario.round_id,
        "stage": machine.stage.value,
        "path": path,
        "roster": len(machine.roster),
        "committed": len(machine.committed),
        "contributors": list(contributors),
        "upload_dropouts": list(scenario.upload_dropouts),
        "tag_dropouts": list(scenario.tag_dropouts),
        "holder_dropouts": list(scenario.holder_dropouts),
        "decryption_sets": [list(item) for item in machine.decryption_sets],
        "decryption_set_refixes": len(machine.decryption_sets) - 1,
        "release_attempts": attempts,
        "partial_decryptions_released": sum(len(a["released_by"]) for a in attempts),
        "recovered_sum_matches_plaintext": True,
        "history": [snapshot.stage.value for snapshot in machine.history],
        "certified_stages": len(certifier.certificates_for(machine)),
        "head": machine.head.hex(),
        "timings": timings,
        "client_timings": client_timings,
        "member_timings": member_timings,
    }
