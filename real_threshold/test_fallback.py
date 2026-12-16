"""Fallback path: split commitments, shared omega_i, one W_j release per round.

The core cases (correct fallback, forged x*, wrong W_j) run under P1 and P2.
Real: BLS12-381 Pedersen commitments, the fallback check, Ed25519 signatures,
and the durable release log. The NIZKs come from TestOnlyAssumedProofsBackend
(test only, proofs assumed valid).
"""

from __future__ import annotations

import hashlib
import secrets
from dataclasses import replace

import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from real_threshold.bls12_381 import (
    G1,
    P,
    R,
    decode_scalar,
    encode_scalar,
    input_pedersen,
    offset_pedersen,
)
from real_threshold.fallback import (
    BLINDING_SHARE_DOMAIN,
    FALLBACK_OPENING_NO_PROOF,
    FallbackOpeningReleaser,
    FallbackReleaseLog,
    PrivateShareBundle,
    SplitCommitment,
    TestOnlyAssumedProofsBackend,
    client_commitment,
    ed25519_message,
    open_share_bundle,
    receive_share_bundle,
    seal_share_bundle,
    sealed_bundle_digests,
    shamir_share,
    share_bundles_digest,
    verify_fallback,
)
from real_threshold.protocol import ProtocolViolation
from real_threshold.state_machine import (
    P1_PROJECTIONS,
    P1_VERIFICATION_MODULUS,
    P2_PROJECTIONS,
    P2_VERIFICATION_MODULUS,
    CandidateRecord,
    CommitmentRecord,
    EpochParameters,
    OffsetRecord,
    PartialDecryptionRecord,
    ReadinessRecord,
    SampRoundStateMachine,
    Stage,
    UploadRecord,
    shamir_point,
)
from real_threshold.test_state_machine import aggregate_ciphertexts, int_bytes, mask_key
from real_threshold.verification import response_round_key

IDS = ("p0", "p1", "p2", "p3")
SERVER = "server"
SIGNING_KEYS = {
    identity: Ed25519PrivateKey.from_private_bytes(bytes([index + 1]) * 32)
    for index, identity in enumerate((*IDS, SERVER))
}
DELTA = 2 ** (8 - 1) - 1


def pair_key(a, b):
    """Stand-in for the pairwise key k_{i,j} (key agreement is out of scope)."""
    return hashlib.sha256("|".join(sorted((a, b))).encode()).digest()


def p2_parameters(**overrides):
    values = dict(
        protocol_version="samp-state-v1",
        setup_epoch_id=b"f" * 32,
        server_id=SERVER,
        registered_clients=IDS,
        key_holders=("p0", "p1", "p2"),
        threshold=2,
        roster_capacity=4,
        min_honest=2,
        update_dimension=3,
        signed_bits=8,
        projections=P2_PROJECTIONS,
        verification_modulus=P2_VERIFICATION_MODULUS,
        backend_id="SAMP-BFV",
        public_key_digest=b"k" * 32,
        encoding_parameters_digest=b"n" * 32,
        proof_parameters_digest=b"z" * 32,
    )
    values.update(overrides)
    return EpochParameters(**values)


def p1_parameters(**overrides):
    return p2_parameters(
        projections=P1_PROJECTIONS, verification_modulus=P1_VERIFICATION_MODULUS, **overrides
    )


PROFILES = pytest.mark.parametrize(
    "make_parameters", [p1_parameters, p2_parameters], ids=["P1", "P2"]
)


def signer(identity):
    key = SIGNING_KEYS[identity]
    return lambda domain, payload: key.sign(ed25519_message(domain, payload))


def signed(record, identity, domain):
    return replace(record, signature=signer(identity)(domain, record.payload))


class Client:
    """One client's secrets for a round: x_i, offset polynomials, omega_i, rho_i."""

    def __init__(self, parameters, client_id, round_id, *, omega_share_error=None):
        q = parameters.verification_modulus
        self.client_id = client_id
        self.values = tuple(
            secrets.randbelow(2 * DELTA + 1) - DELTA
            for _ in range(parameters.update_dimension)
        )
        self.polynomials = [
            [secrets.randbelow(q) for _ in range(parameters.threshold)]
            for _ in range(parameters.projections)
        ]
        self.offsets = tuple(poly[0] for poly in self.polynomials)
        self.omega = secrets.randbelow(R)
        self.rho = secrets.randbelow(R)
        self.commitment = client_commitment(
            parameters, self.values, self.omega, self.polynomials, self.rho
        )
        omega_shares = shamir_share(self.omega, parameters, IDS, R)
        for holder, error in (omega_share_error or {}).items():
            omega_shares[holder] = (omega_shares[holder] + error) % R
        self.bundles = {}
        for holder in IDS:
            point = shamir_point(parameters, holder)
            evaluations = tuple(
                sum(c * pow(point, k, q) for k, c in enumerate(poly)) % q
                for poly in self.polynomials
            )
            self.bundles[holder] = PrivateShareBundle(
                parameters.setup_epoch_id,
                round_id,
                client_id,
                holder,
                evaluations,
                omega_shares[holder],
            )
        self.sealed = {
            holder: seal_share_bundle(pair_key(client_id, holder), bundle)
            for holder, bundle in self.bundles.items()
        }
        self.recipient_digests = sealed_bundle_digests(list(self.sealed.values()))
        self.upload_bundle_digest = share_bundles_digest(self.recipient_digests)


class Round:
    """Drive a round to BEACON_FIXED with p3 dropping after its commitment."""

    def __init__(self, tmp_path, *, contributors=("p0", "p1", "p2"), round_id=5,
                 parameters=None, clients=None, candidate_shift=None):
        self.parameters = parameters or p2_parameters()
        self.backend = TestOnlyAssumedProofsBackend(
            self.parameters,
            {identity: key.public_key() for identity, key in SIGNING_KEYS.items()},
        )
        self.machine = SampRoundStateMachine(self.parameters, round_id, self.backend)
        self.tmp_path = tmp_path
        self.clients = clients or {
            client_id: Client(self.parameters, client_id, round_id) for client_id in IDS
        }
        self.contributors = contributors
        machine, epoch = self.machine, self.parameters.setup_epoch_id

        machine.open_readiness()
        for client_id in IDS:
            machine.post_readiness(
                signed(ReadinessRecord(epoch, round_id, client_id, True, b""),
                       client_id, "SAMP-READINESS-V1")
            )
        machine.fix_roster(IDS)
        machine.fix_commitments([
            signed(CommitmentRecord(epoch, round_id, client_id,
                                    self.clients[client_id].commitment, b""),
                   client_id, "SAMP-COMMITMENT-RECORD-V1")
            for client_id in IDS
        ])
        uploads = []
        for index, client_id in enumerate(IDS, start=1):
            if client_id not in contributors:
                continue
            uploads.append(signed(UploadRecord(
                epoch, round_id, client_id,
                machine.commitment_manifest_digest,
                machine.commitments[client_id].commitment_digest,
                int_bytes(index),
                self.clients[client_id].upload_bundle_digest,
                mask_key(client_id),
                b"assumed-upload-proof",
                b"",
            ), client_id, "SAMP-UPLOAD-RECORD-V2"))
        machine.fix_uploads(
            uploads, aggregate_ciphertexts([u.ciphertext for u in uploads]), aggregate_ciphertexts,
            decryption_set=("p0", "p1"),
        )
        authorization = machine.expected_authorization_digest
        machine.authorize_decryption([
            signed(PartialDecryptionRecord(epoch, round_id, holder, authorization,
                                           f"share-{holder}".encode(), b"assumed", b""),
                   holder, "SAMP-PARTIAL-DECRYPTION-V1")
            for holder in ("p0", "p1")
        ])
        q = self.parameters.verification_modulus
        offsets = []
        for holder in ("p0", "p1", "p2"):
            summed = tuple(
                sum(self.clients[i].bundles[holder].offset_evaluations[h] for i in contributors) % q
                for h in range(self.parameters.projections)
            )
            offsets.append(signed(OffsetRecord(epoch, round_id, holder, authorization,
                                               summed, b"assumed-offset-proof", b""),
                                  holder, "SAMP-OFFSET-RECORD-V1"))
        machine.fix_aggregate_offsets(offsets)
        self.true_candidate = tuple(
            sum(self.clients[i].values[j] for i in contributors)
            for j in range(self.parameters.update_dimension)
        )
        candidate = list(self.true_candidate)
        if candidate_shift is not None:
            index, delta = candidate_shift
            candidate[index] += delta
        machine.fix_candidate(signed(CandidateRecord(
            epoch, round_id, SERVER, authorization, ("p0", "p1"), tuple(candidate), b""
        ), SERVER, "SAMP-CANDIDATE-RECORD-V1"))
        machine.fix_beacon()

    def releaser(self, holder, name=None):
        log = FallbackReleaseLog(self.tmp_path / (name or f"release-{holder}.json"))
        return FallbackOpeningReleaser(holder, log, signer(holder))

    def bundles_for(self, holder):
        """Holder ``holder`` opens every sender's sealed bundle (AEAD checked)."""
        return {
            client_id: receive_share_bundle(
                pair_key(client_id, holder),
                self.clients[client_id].sealed[holder],
                self.clients[client_id].recipient_digests,
                setup_epoch_id=self.parameters.setup_epoch_id,
                round_id=self.machine.round_id,
                sender_id=client_id,
                recipient_id=holder,
            )
            for client_id in IDS
        }

    def openings(self, holders=("p0", "p1")):
        return [self.releaser(holder).release(self.machine, self.bundles_for(holder))
                for holder in holders]


# --------------------------------------------------------------------------
# BLS12-381 and Pedersen
# --------------------------------------------------------------------------


def test_g1_generator_encoding_and_order():
    generator = G1.generator()
    assert generator.encode().hex() == (
        "97f1d3a73197d7942695638c4fa9ac0fc3688c4f9774b905a14e3a3f171bac58"
        "6c55e83ff97a1aeffb3af00adb22c6bb"
    )
    assert (generator * R).is_identity
    assert generator * (R - 1) == -generator
    assert G1.decode(generator.encode()) == generator
    assert G1.decode(G1.identity().encode()).is_identity


def test_g1_decode_rejects_noncanonical_and_off_subgroup_points():
    generator = G1.generator().encode()
    with pytest.raises(ProtocolViolation):
        G1.decode(bytes([generator[0] & 0x7F]) + generator[1:])  # uncompressed flag
    with pytest.raises(ProtocolViolation):
        G1.decode(bytes([0x80 | 0x1A]) + b"\xff" * 47)  # x >= p
    with pytest.raises(ProtocolViolation):
        G1.decode(bytes([0xC0]) + b"\x00" * 46 + b"\x01")  # dirty identity
    # A curve point outside the prime-order subgroup.
    x = 0
    while True:
        rhs = (x ** 3 + 4) % P
        y = pow(rhs, (P + 1) // 4, P)
        if y * y % P == rhs:
            point = G1(x, y, 1)
            if not point.in_subgroup():
                break
        x += 1
    with pytest.raises(ProtocolViolation, match="subgroup"):
        G1.decode(point.encode())
    assert not (point * R).is_identity


def test_pedersen_commitments_add_homomorphically():
    pedersen = input_pedersen(3)
    a = pedersen.commit((1, -2, 3), 7)
    b = pedersen.commit((2, 2, -9), R - 7)
    assert a + b == pedersen.commit((3, 0, -6), 0)
    assert pedersen.commit((1, -2, 3), 7) != pedersen.commit((1, -2, 4), 7)


def test_pedersen_commit_matches_the_reduced_scalar_definition():
    """commit uses centered scalars; the point equals sum (v mod R) G_l."""

    pedersen = input_pedersen(8)
    values = (0, 1, -1, -32768, R // 2, R // 2 + 1, R - 1, -(R // 2) - 5)
    expected = pedersen.blinding_generator * 11
    for generator, value in zip(pedersen.generators, values):
        expected = expected + generator * (value % R)
    assert pedersen.commit(values, 11) == expected


def test_input_and_offset_commitments_use_independent_generators():
    inputs = input_pedersen(3)
    offsets = offset_pedersen(9, 2)
    assert offsets.size == 9 * 2
    input_points = {point.encode() for point in (inputs.blinding_generator, *inputs.generators)}
    offset_points = {point.encode() for point in (offsets.blinding_generator, *offsets.generators)}
    assert len(input_points) == 4 and len(offset_points) == 19
    assert not input_points & offset_points


def test_input_commitment_does_not_depend_on_the_offsets():
    parameters = p1_parameters()
    client = Client(parameters, "p0", 5)
    split = SplitCommitment.decode(client.commitment)
    assert split.input_commitment == input_pedersen(3).commit(client.values, client.omega)
    other = [[(c + 1) % parameters.verification_modulus for c in poly] for poly in client.polynomials]
    changed = SplitCommitment.decode(
        client_commitment(parameters, client.values, client.omega, other, client.rho)
    )
    assert changed.input_commitment == split.input_commitment
    assert changed.offset_commitment != split.offset_commitment


def test_split_commitment_encoding_is_checked():
    parameters = p1_parameters()
    client = Client(parameters, "p0", 5)
    assert SplitCommitment.decode(client.commitment).encode() == client.commitment
    with pytest.raises(ProtocolViolation, match="two compressed G1 points"):
        SplitCommitment.decode(client.commitment[:48])
    with pytest.raises(ProtocolViolation, match="canonical in Z_"):
        client_commitment(parameters, client.values, client.omega,
                          [[parameters.verification_modulus, 0]] * 9, client.rho)
    with pytest.raises(ProtocolViolation, match="degree t - 1"):
        client_commitment(parameters, client.values, client.omega, [[0, 0]] * 2, client.rho)


def test_scalar_encoding_is_canonical():
    assert decode_scalar(encode_scalar(R - 1)) == R - 1
    with pytest.raises(ProtocolViolation):
        decode_scalar(R.to_bytes(32, "big"))
    with pytest.raises(ProtocolViolation):
        encode_scalar(R)


# --------------------------------------------------------------------------
# Fallback acceptance and rejection
# --------------------------------------------------------------------------


@PROFILES
def test_correct_fallback_is_accepted(tmp_path, make_parameters):
    round_ = Round(tmp_path, parameters=make_parameters())
    openings = round_.openings()
    assert all(record.proof == FALLBACK_OPENING_NO_PROOF for record in openings)
    round_.machine.fix_fallback_openings(openings)
    round_.machine.accept()
    assert round_.machine.stage is Stage.ACCEPTED


def test_released_w_sums_only_the_board_fixed_contributors(tmp_path):
    round_ = Round(tmp_path)
    (record,) = round_.openings(("p1",))
    expected = sum(round_.clients[i].bundles["p1"].blinding_share for i in ("p0", "p1", "p2")) % R
    assert decode_scalar(record.opening_share) == expected  # p3 (dropped) excluded


def test_any_t_openings_reconstruct_w(tmp_path):
    round_ = Round(tmp_path)
    openings = round_.openings(("p0", "p1", "p2", "p3"))
    machine = round_.machine
    commitments = [machine.commitments[item] for item in machine.contributors]
    for pair in (("p0", "p3"), ("p1", "p2"), ("p2", "p3")):
        chosen = [record for record in openings if record.client_id in pair]
        assert verify_fallback(round_.parameters, round_.backend.pedersen,
                               machine.candidate, commitments, chosen)


@PROFILES
def test_forged_candidate_is_rejected(tmp_path, make_parameters):
    round_ = Round(tmp_path, parameters=make_parameters(), candidate_shift=(1, 1))
    round_.machine.fix_fallback_openings(round_.openings())
    with pytest.raises(ProtocolViolation, match="fallback commitment verification failed"):
        round_.machine.accept()


@PROFILES
def test_forged_candidate_with_moved_value_is_rejected(tmp_path, make_parameters):
    round_ = Round(tmp_path, parameters=make_parameters())
    machine = round_.machine
    moved = list(round_.true_candidate)
    moved[0] += 1
    moved[2] -= 1
    candidate = replace(machine.candidate, candidate=tuple(moved))
    commitments = [machine.commitments[item] for item in machine.contributors]
    openings = round_.openings()
    assert verify_fallback(round_.parameters, round_.backend.pedersen,
                           machine.candidate, commitments, openings)
    assert not verify_fallback(round_.parameters, round_.backend.pedersen,
                               candidate, commitments, openings)


def test_p1_candidate_shifted_by_q_v_is_rejected_by_the_commitment(tmp_path):
    # Under P1 the relation is over Z_R, not mod q_v, so +q_v is caught by the
    # commitment itself (the range check at fix_candidate also catches it). Under
    # P2, q_v = R and only the range check can catch it (test_candidate_forgery).
    round_ = Round(tmp_path, parameters=p1_parameters())
    machine = round_.machine
    q = round_.parameters.verification_modulus
    shifted = list(round_.true_candidate)
    shifted[0] += q
    commitments = [machine.commitments[item] for item in machine.contributors]
    assert not verify_fallback(round_.parameters, round_.backend.pedersen,
                               replace(machine.candidate, candidate=tuple(shifted)),
                               commitments, round_.openings())


@PROFILES
def test_wrong_w_share_is_rejected(tmp_path, make_parameters):
    round_ = Round(tmp_path, parameters=make_parameters())
    good = round_.openings(("p0", "p1", "p2"))
    wrong_value = (decode_scalar(good[1].opening_share) + 1) % R
    wrong = signed(replace(good[1], opening_share=encode_scalar(wrong_value)),
                   "p1", BLINDING_SHARE_DOMAIN)
    # Exactly t shares, one wrong: the reconstructed W is wrong.
    round_.machine.fix_fallback_openings([good[0], wrong])
    with pytest.raises(ProtocolViolation, match="fallback commitment verification failed"):
        round_.machine.accept()

    # More than t shares, one wrong: the shares are inconsistent.
    other = Round(tmp_path / "other", parameters=round_.parameters, clients=round_.clients)
    shares = other.openings(("p0", "p1", "p2"))
    bad = signed(replace(shares[2], opening_share=encode_scalar(
        (decode_scalar(shares[2].opening_share) + 5) % R)), "p2", BLINDING_SHARE_DOMAIN)
    other.machine.fix_fallback_openings([shares[0], shares[1], bad])
    with pytest.raises(ProtocolViolation, match="inconsistent fallback opening shares"):
        other.machine.accept()


def test_wrong_omega_share_in_a_bundle_only_causes_rejection(tmp_path):
    # A malicious sender commits to (and seals) a wrong omega share for p0.
    parameters = p2_parameters()
    clients = {client_id: Client(parameters, client_id, 5) for client_id in IDS}
    clients["p2"] = Client(parameters, "p2", 5, omega_share_error={"p0": 1})
    round_ = Round(tmp_path, parameters=parameters, clients=clients)
    first = round_.releaser("p0").release(round_.machine, round_.bundles_for("p0"))
    second = round_.releaser("p1").release(round_.machine, round_.bundles_for("p1"))
    round_.machine.fix_fallback_openings([first, second])
    with pytest.raises(ProtocolViolation, match="fallback commitment verification failed"):
        round_.machine.accept()


def test_unsigned_or_proof_carrying_opening_is_rejected(tmp_path):
    round_ = Round(tmp_path)
    openings = round_.openings()
    with pytest.raises(ProtocolViolation):
        round_.machine.fix_fallback_openings([replace(openings[0], signature=b"x" * 64), openings[1]])
    with pytest.raises(ProtocolViolation):
        round_.machine.fix_fallback_openings([
            signed(replace(openings[0], proof=b"some-proof"), "p0", BLINDING_SHARE_DOMAIN),
            openings[1],
        ])


# --------------------------------------------------------------------------
# One release per round
# --------------------------------------------------------------------------


def test_second_subset_release_is_refused_also_after_restart(tmp_path):
    first = Round(tmp_path, contributors=("p0", "p1", "p2"))
    released = first.releaser("p0", "holder.json").release(first.machine, first.bundles_for("p0"))
    # Idempotent re-release of the same subset.
    again = first.releaser("p0", "holder.json").release(first.machine, first.bundles_for("p0"))
    assert again.opening_share == released.opening_share

    # A forked board for the same round with another contributor subset.
    fork = Round(tmp_path, contributors=("p0", "p1", "p3"), clients=first.clients)
    assert fork.machine.contributors != first.machine.contributors
    with pytest.raises(ProtocolViolation, match="only one contributor set per round"):
        first.releaser("p0", "holder.json").release(fork.machine, fork.bundles_for("p0"))

    # Restart: a new releaser instance loads the durable log and still refuses.
    restarted = FallbackOpeningReleaser(
        "p0", FallbackReleaseLog(tmp_path / "holder.json"), signer("p0")
    )
    with pytest.raises(ProtocolViolation, match="only one contributor set per round"):
        restarted.release(fork.machine, fork.bundles_for("p0"))
    assert oct((tmp_path / "holder.json").stat().st_mode & 0o777) == "0o600"

    # The next round is independent.
    nxt = Round(tmp_path, contributors=("p0", "p1", "p3"), round_id=6)
    restarted.release(nxt.machine, nxt.bundles_for("p0"))


def test_two_subset_releases_would_reveal_a_single_omega(tmp_path):
    # The reason for the rule: W(S) - W(S') for subsets differing in one client.
    first = Round(tmp_path, contributors=("p0", "p1", "p2"))
    fork = Round(tmp_path, contributors=("p0", "p1", "p3"), clients=first.clients)
    def w(round_, holders):
        shares = {
            shamir_point(round_.parameters, h): (sum(
                round_.clients[i].bundles[h].blinding_share for i in round_.machine.contributors
            ) % R,) for h in holders
        }
        from real_threshold.state_machine import reconstruct_shared_vector
        return reconstruct_shared_vector(shares, 2, R, "w")[0]
    difference = (w(first, ("p0", "p1")) - w(fork, ("p0", "p1"))) % R
    assert difference == (first.clients["p2"].omega - first.clients["p3"].omega) % R


def test_release_only_at_beacon_fixed_and_with_all_contributor_bundles(tmp_path):
    round_ = Round(tmp_path)
    bundles = round_.bundles_for("p0")
    del bundles["p1"]
    with pytest.raises(ProtocolViolation, match="missing share bundle"):
        round_.releaser("p0").release(round_.machine, bundles)
    round_.machine.fix_fallback_openings(round_.openings())
    with pytest.raises(ProtocolViolation, match="only at beacon-fixed"):
        round_.releaser("p2").release(round_.machine, round_.bundles_for("p2"))


def test_release_log_rejects_corrupt_files(tmp_path):
    path = tmp_path / "log.json"
    path.write_bytes(b"{not json")
    with pytest.raises(ProtocolViolation):
        FallbackReleaseLog(path)
    path.write_bytes(b'{"schema":"samp-fallback-release-log-v1","rounds":{"00":{}}}')
    with pytest.raises(ProtocolViolation):
        FallbackReleaseLog(path)


# --------------------------------------------------------------------------
# Sealed bundles: AEAD context and the upload-record digest
# --------------------------------------------------------------------------


def opened(sealed, *, key=None, **context):
    expected = dict(
        setup_epoch_id=sealed.setup_epoch_id,
        round_id=sealed.round_id,
        sender_id=sealed.sender_id,
        recipient_id=sealed.recipient_id,
    )
    expected.update(context)
    return open_share_bundle(
        key or pair_key(sealed.sender_id, sealed.recipient_id), sealed, **expected
    )


def test_sealed_bundle_opens_only_in_its_round_sender_and_recipient():
    parameters = p2_parameters()
    client = Client(parameters, "p1", 5)
    sealed = client.sealed["p0"]
    assert opened(sealed) == client.bundles["p0"]
    for context in ({"round_id": 6}, {"sender_id": "p2"}, {"recipient_id": "p3"},
                    {"setup_epoch_id": b"g" * 32}):
        with pytest.raises(ProtocolViolation, match="another"):
            opened(sealed, **context)


@pytest.mark.parametrize(
    "header",
    [{"round_id": 6}, {"sender_id": "p2"}, {"recipient_id": "p3"}, {"setup_epoch_id": b"g" * 32}],
    ids=["round", "sender", "recipient", "epoch"],
)
def test_rewritten_header_fails_the_aead_tag(header):
    # The associated data binds the context: rewriting the header to match
    # another (round, i, j) does not produce an openable bundle.
    parameters = p2_parameters()
    client = Client(parameters, "p1", 5)
    sealed = client.sealed["p0"]
    moved = replace(sealed, **header)
    # Opened with the very key it was sealed under, so only the associated
    # data can cause the failure.
    with pytest.raises(ProtocolViolation, match="authenticated decryption"):
        opened(moved, key=pair_key("p1", "p0"))


def test_tampered_bundle_ciphertext_and_wrong_key_are_rejected():
    client = Client(p2_parameters(), "p1", 5)
    sealed = client.sealed["p0"]
    flipped = bytes([sealed.ciphertext[0] ^ 1]) + sealed.ciphertext[1:]
    with pytest.raises(ProtocolViolation, match="authenticated decryption"):
        opened(replace(sealed, ciphertext=flipped))
    with pytest.raises(ProtocolViolation, match="authenticated decryption"):
        opened(sealed, key=pair_key("p1", "p2"))


def test_holder_rejects_a_bundle_not_committed_in_the_upload_record(tmp_path):
    round_ = Round(tmp_path)
    holder = "p0"
    # Sender p1 equivocates: it sends p0 a validly sealed bundle with another
    # omega share than the one its upload record commits to.
    honest = round_.clients["p1"].bundles[holder]
    other = seal_share_bundle(
        pair_key("p1", holder),
        replace(honest, blinding_share=(honest.blinding_share + 1) % R),
    )
    received = round_.bundles_for(holder)
    received["p1"] = receive_share_bundle(
        pair_key("p1", holder), other, round_.clients["p1"].recipient_digests,
        setup_epoch_id=round_.parameters.setup_epoch_id, round_id=5,
        sender_id="p1", recipient_id=holder,
    )
    with pytest.raises(ProtocolViolation, match="not the one in its upload record"):
        round_.releaser(holder).release(round_.machine, received)

    # A digest list rewritten to include the other bundle no longer matches
    # the signed upload record.
    digests = dict(round_.clients["p1"].recipient_digests)
    digests[holder] = other.digest
    received["p1"] = replace(received["p1"], recipient_digests=tuple(sorted(digests.items())))
    with pytest.raises(ProtocolViolation, match="does not match its upload record"):
        round_.releaser(holder).release(round_.machine, received)
    round_key = response_round_key(round_.parameters.setup_epoch_id, 5)
    assert round_.releaser(holder).log.released(round_key) is None  # nothing recorded


def test_bundle_from_another_round_is_rejected_by_the_upload_digest(tmp_path):
    # A sealed bundle replayed from round 4 cannot be opened as round 5 and
    # does not match the round-5 upload record.
    round_ = Round(tmp_path)
    old = Client(round_.parameters, "p1", 4)
    with pytest.raises(ProtocolViolation, match="another"):
        receive_share_bundle(
            pair_key("p1", "p0"), old.sealed["p0"], old.recipient_digests,
            setup_epoch_id=round_.parameters.setup_epoch_id, round_id=5,
            sender_id="p1", recipient_id="p0",
        )
