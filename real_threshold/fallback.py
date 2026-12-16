"""G1 fallback path: split commitments, shared input randomness, Pedersen check.

Each contributor publishes two Pedersen commitments over BLS12-381 G1, with
independent generator sets and independent randomness:

    D^x_i = omega_i g_0 + sum_l x_{i,l} g_l            (input only)
    D^f_i = rho_i  k_0 + sum_{h,k} f_{i,h,k} k_{h,k}   (offset polynomials)

where f_{i,h,k} is coefficient k of the degree-(t-1) offset polynomial f_{i,h}
over Z_{q_v} (so beta_{i,h} = f_{i,h,0}). The commitment record carries the
pair (D^x_i, D^f_i). D^f_i is what the offset proofs refer to; the fallback
does not use it.

``omega_i`` is Shamir-shared t-of-n modulo q_zk = R (the BLS12-381 scalar
field) to every roster member, inside the private share bundle sent at upload
time (next to the offset evaluations f_{i,h}(j)). ``rho_i`` is never shared.
Each bundle travels sealed with AES-256-GCM under the pairwise key k_{i,j};
the associated data binds (epoch, round, sender i, recipient j), so a bundle
replayed into another round or redirected to another pair fails to open. The
upload record's ``private_offset_bundle_digest`` commits to the sender's
sealed-bundle digest for every recipient; holder j checks that commitment and
its own entry before it uses the bundle in a release.

When some member of M_e returns no tag, the round takes the fallback path.
Each holder j then releases once per round, for the board-fixed M_e only,

    W_j = sum_{i in M_e} omega_{i,j}  (mod R),

signed and bound to the authorization digest. W_j carries no proof: a wrong
W_j can only make the check below fail. The verifier reconstructs W from any
t shares W_j and checks

    prod_{i in M_e} D^x_i = Com(x*; W)

(written additively in the code). The offsets and F take no part, so the
check works for every verification modulus (P1 and P2): x* and the x_i are
integers far below R, so the relation over Z_R is the integer relation.
Soundness rests on the binding of the input commitment, not on the challenge.

Why not commit the offsets with the inputs: prod D_i would then open to the
integer sum of the beta_i, while the offset records give F only modulo q_v.
Bridging the two needs that integer sum in public, which reveals how often
each offset coefficient wrapped mod q_v, more than the ideal functionality
lets out.

Why at most one release per round: W_j for two different subsets S and S' of
the committed set would let the server reconstruct W(S) - W(S') =
sum_{i in S \\ S'} omega_i - sum_{i in S' \\ S} omega_i, which for subsets that
differ in one client is that client's omega_i. With omega_i known, D^x_i no
longer hides x_i: the server can test guesses for the input.
``FallbackReleaseLog`` therefore records the (authorization, M_e) pair durably
before W_j is released and refuses any other pair for the round, also after a
restart.

``TestOnlyAssumedProofsBackend`` is a TEST-ONLY backend: signatures are real
Ed25519 and the fallback check is real, but every NIZK (upload, offset,
partial decryption, tag, final) is ASSUMED VALID without verification. No
SNARK is implemented.
"""

from __future__ import annotations

import json
import os
import secrets
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Callable, Mapping, Sequence

from cryptography.exceptions import InvalidSignature, InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

from real_threshold.bls12_381 import (
    POINT_BYTES as G1_BYTES,
    R,
    G1,
    PedersenParameters,
    decode_scalar,
    encode_scalar,
    input_pedersen,
    offset_pedersen,
    sum_points,
)
from real_threshold.protocol import ProtocolViolation, canonical_json, domain_hash
from real_threshold.state_machine import (
    BlindingShareRecord,
    CandidateRecord,
    CommitmentRecord,
    EpochParameters,
    SampRoundStateMachine,
    Stage,
    _integer,
    _sequence,
    _text,
    _u64,
    _bytes,
    reconstruct_shared_vector,
    shamir_point,
)
from real_threshold.verification import (
    _DIGEST_HEX,
    response_round_key,
    write_private_durable,
)

Q_ZK = R
FALLBACK_OPENING_NO_PROOF = b"SAMP-FALLBACK-OPENING-NO-PROOF-V1"
BLINDING_SHARE_DOMAIN = "SAMP-BLINDING-SHARE-RECORD-V1"
SHARE_BUNDLE_DOMAIN = "SAMP-PRIVATE-SHARE-BUNDLE-V1"
SHARE_BUNDLES_DOMAIN = "SAMP-SEALED-SHARE-BUNDLES-V2"
SEALED_BUNDLE_DOMAIN = "SAMP-SEALED-SHARE-BUNDLE-V1"
BUNDLE_AEAD_DOMAIN = b"SAMP-SHARE-BUNDLE-AEAD-V1"
AEAD_NONCE_BYTES = 12
CONTRIBUTOR_SET_DOMAIN = "SAMP-FALLBACK-CONTRIBUTOR-SET-V1"


# ----------------------------------------------------------------------------
# Client side: commitment and Shamir shares of omega_i
# ----------------------------------------------------------------------------


def shamir_share(
    secret: int,
    parameters: EpochParameters,
    holders: Sequence[str],
    modulus: int,
    *,
    randbelow: Callable[[int], int] = secrets.randbelow,
) -> dict[str, int]:
    """t-of-n Shamir shares of ``secret`` at the points ``1 + registered index``."""

    coefficients = [secret % modulus] + [
        randbelow(modulus) for _ in range(parameters.threshold - 1)
    ]
    shares = {}
    for holder in holders:
        point = shamir_point(parameters, holder)
        value = 0
        for coefficient in reversed(coefficients):
            value = (value * point + coefficient) % modulus
        shares[holder] = value
    return shares


@dataclass(frozen=True)
class SplitCommitment:
    """(D^x_i, D^f_i): input commitment and offset-polynomial commitment."""

    input_commitment: G1
    offset_commitment: G1

    def encode(self) -> bytes:
        return self.input_commitment.encode() + self.offset_commitment.encode()

    @classmethod
    def decode(cls, data: bytes) -> "SplitCommitment":
        if not isinstance(data, bytes) or len(data) != 2 * G1_BYTES:
            raise ProtocolViolation("split commitment must be two compressed G1 points")
        return cls(G1.decode(data[:G1_BYTES]), G1.decode(data[G1_BYTES:]))


def offset_coefficients(
    parameters: EpochParameters, polynomials: Sequence[Sequence[int]]
) -> tuple[int, ...]:
    """Row-major (h, k) coefficients of the s offset polynomials, in [0, q_v)."""

    if len(polynomials) != parameters.projections or any(
        len(polynomial) != parameters.threshold for polynomial in polynomials
    ):
        raise ProtocolViolation("offset polynomials must be s polynomials of degree t - 1")
    flat = tuple(coefficient for polynomial in polynomials for coefficient in polynomial)
    if any(
        not isinstance(value, int) or not 0 <= value < parameters.verification_modulus
        for value in flat
    ):
        raise ProtocolViolation("offset coefficients must be canonical in Z_{q_v}")
    return flat


def client_commitment(
    parameters: EpochParameters,
    values: Sequence[int],
    blinding: int,
    offset_polynomials: Sequence[Sequence[int]],
    offset_blinding: int,
) -> bytes:
    """Encoded (D^x_i, D^f_i) with independent randomness omega_i and rho_i."""

    inputs = input_pedersen(parameters.update_dimension)
    offsets = offset_pedersen(parameters.projections, parameters.threshold)
    return SplitCommitment(
        inputs.commit(values, blinding),
        offsets.commit(offset_coefficients(parameters, offset_polynomials), offset_blinding),
    ).encode()


@dataclass(frozen=True)
class PrivateShareBundle:
    """What contributor ``sender_id`` sends privately to holder ``recipient_id``."""

    setup_epoch_id: bytes
    round_id: int
    sender_id: str
    recipient_id: str
    offset_evaluations: tuple[int, ...]
    blinding_share: int

    @property
    def payload(self) -> bytes:
        return b"".join(
            (
                _bytes(self.setup_epoch_id, "setup_epoch_id", digest=True),
                _u64(self.round_id),
                _text(self.sender_id),
                _text(self.recipient_id),
                _sequence([_integer(value) for value in self.offset_evaluations]),
                _bytes(encode_scalar(self.blinding_share), "blinding share"),
            )
        )

    @property
    def digest(self) -> bytes:
        return domain_hash(SHARE_BUNDLE_DOMAIN, self.payload)


def bundle_associated_data(
    setup_epoch_id: bytes, round_id: int, sender_id: str, recipient_id: str
) -> bytes:
    """AEAD associated data: (epoch, round, sender i, recipient j)."""

    return BUNDLE_AEAD_DOMAIN + b"\x00" + b"".join(
        (
            _bytes(setup_epoch_id, "setup_epoch_id", digest=True),
            _u64(round_id),
            _text(sender_id),
            _text(recipient_id),
        )
    )


@dataclass(frozen=True)
class SealedShareBundle:
    """A ``PrivateShareBundle`` sealed under k_{i,j}; header is the AEAD context."""

    setup_epoch_id: bytes
    round_id: int
    sender_id: str
    recipient_id: str
    nonce: bytes
    ciphertext: bytes

    @property
    def associated_data(self) -> bytes:
        return bundle_associated_data(
            self.setup_epoch_id, self.round_id, self.sender_id, self.recipient_id
        )

    @property
    def digest(self) -> bytes:
        return domain_hash(
            SEALED_BUNDLE_DOMAIN,
            self.associated_data,
            _bytes(self.nonce, "nonce"),
            _bytes(self.ciphertext, "ciphertext"),
        )


def _check_key(key: bytes) -> None:
    if not isinstance(key, bytes) or len(key) != 32:
        raise ProtocolViolation("pairwise bundle key must be 32 bytes")


def seal_share_bundle(
    key: bytes, bundle: PrivateShareBundle, *, nonce: bytes | None = None
) -> SealedShareBundle:
    _check_key(key)
    nonce = os.urandom(AEAD_NONCE_BYTES) if nonce is None else nonce
    if len(nonce) != AEAD_NONCE_BYTES:
        raise ProtocolViolation("bundle nonce must be 12 bytes")
    plaintext = canonical_json(
        {
            "offset_evaluations": list(bundle.offset_evaluations),
            "blinding_share": encode_scalar(bundle.blinding_share).hex(),
        }
    )
    header = (bundle.setup_epoch_id, bundle.round_id, bundle.sender_id, bundle.recipient_id)
    ciphertext = AESGCM(key).encrypt(nonce, plaintext, bundle_associated_data(*header))
    return SealedShareBundle(*header, nonce, ciphertext)


def open_share_bundle(
    key: bytes,
    sealed: SealedShareBundle,
    *,
    setup_epoch_id: bytes,
    round_id: int,
    sender_id: str,
    recipient_id: str,
) -> PrivateShareBundle:
    """Open a bundle for the expected (epoch, round, i, j); reject anything else.

    The associated data is rebuilt from the expected context, not from the
    sealed header, so a bundle sealed for another round or pair fails the tag
    check even if its header was rewritten.
    """

    _check_key(key)
    expected = (setup_epoch_id, round_id, sender_id, recipient_id)
    if (sealed.setup_epoch_id, sealed.round_id, sealed.sender_id, sealed.recipient_id) != expected:
        raise ProtocolViolation("share bundle is bound to another (epoch, round, sender, recipient)")
    try:
        plaintext = AESGCM(key).decrypt(
            sealed.nonce, sealed.ciphertext, bundle_associated_data(*expected)
        )
    except (InvalidTag, ValueError) as error:
        raise ProtocolViolation("share bundle failed authenticated decryption") from error
    try:
        value = json.loads(plaintext.decode("ascii"))
    except (UnicodeDecodeError, ValueError) as error:
        raise ProtocolViolation("malformed share bundle plaintext") from error
    if (
        not isinstance(value, dict)
        or set(value) != {"offset_evaluations", "blinding_share"}
        or not isinstance(value["offset_evaluations"], list)
        or not all(
            isinstance(item, int) and not isinstance(item, bool) and item >= 0
            for item in value["offset_evaluations"]
        )
        or not isinstance(value["blinding_share"], str)
        or not _DIGEST_HEX.fullmatch(value["blinding_share"])
    ):
        raise ProtocolViolation("malformed share bundle plaintext")
    return PrivateShareBundle(
        *expected,
        tuple(value["offset_evaluations"]),
        decode_scalar(bytes.fromhex(value["blinding_share"])),
    )


def sealed_bundle_digests(bundles: Sequence[SealedShareBundle]) -> tuple[tuple[str, bytes], ...]:
    """(recipient, sealed digest) for one sender's bundles, sorted by recipient."""

    senders = {(bundle.setup_epoch_id, bundle.round_id, bundle.sender_id) for bundle in bundles}
    recipients = [bundle.recipient_id for bundle in bundles]
    if len(senders) != 1 or len(set(recipients)) != len(recipients):
        raise ProtocolViolation("share bundles must come from one sender, one per recipient")
    return tuple(
        sorted((bundle.recipient_id, bundle.digest) for bundle in bundles)
    )


def share_bundles_digest(recipient_digests: Sequence[tuple[str, bytes]]) -> bytes:
    """``private_offset_bundle_digest`` over the sender's sealed-bundle digests."""

    ordered = sorted(recipient_digests)
    names = [name for name, _ in ordered]
    if len(set(names)) != len(names):
        raise ProtocolViolation("duplicate recipient in the share bundle list")
    return domain_hash(
        SHARE_BUNDLES_DOMAIN,
        _sequence([_text(name) + _bytes(digest, "digest", digest=True) for name, digest in ordered]),
    )


@dataclass(frozen=True)
class ReceivedShareBundle:
    """What holder j keeps from sender i: its sealed bundle, the sender's full
    list of sealed-bundle digests (relayed with it), and the opened bundle."""

    sealed: SealedShareBundle
    recipient_digests: tuple[tuple[str, bytes], ...]
    bundle: PrivateShareBundle


def receive_share_bundle(
    key: bytes,
    sealed: SealedShareBundle,
    recipient_digests: Sequence[tuple[str, bytes]],
    *,
    setup_epoch_id: bytes,
    round_id: int,
    sender_id: str,
    recipient_id: str,
) -> ReceivedShareBundle:
    bundle = open_share_bundle(
        key,
        sealed,
        setup_epoch_id=setup_epoch_id,
        round_id=round_id,
        sender_id=sender_id,
        recipient_id=recipient_id,
    )
    return ReceivedShareBundle(sealed, tuple(sorted(recipient_digests)), bundle)


# ----------------------------------------------------------------------------
# Holder side: one durable release of W_j per round
# ----------------------------------------------------------------------------


def contributor_set_digest(contributors: Sequence[str]) -> bytes:
    return domain_hash(CONTRIBUTOR_SET_DOMAIN, _sequence([_text(item) for item in contributors]))


class FallbackReleaseLog:
    """Durable holder record: release W_j for at most one M_e per round.

    ``record`` writes and fsyncs ``round -> (authorization digest, M_e digest)``
    before W_j leaves the holder, and refuses any other pair for that round,
    also after a restart. Re-releasing the recorded pair is allowed.
    """

    SCHEMA = "samp-fallback-release-log-v1"

    def __init__(self, path: Path | str) -> None:
        self.path = Path(path)
        self._rounds = self._load()

    def _load(self) -> dict[bytes, tuple[bytes, bytes]]:
        if not self.path.exists():
            return {}
        try:
            value = json.loads(self.path.read_bytes().decode("ascii"))
        except (UnicodeDecodeError, ValueError) as error:
            raise ProtocolViolation("corrupt fallback-release log") from error
        if (
            not isinstance(value, dict)
            or set(value) != {"schema", "rounds"}
            or value["schema"] != self.SCHEMA
            or not isinstance(value["rounds"], dict)
        ):
            raise ProtocolViolation("invalid fallback-release log")
        result: dict[bytes, tuple[bytes, bytes]] = {}
        for round_key, entry in value["rounds"].items():
            if not (
                _DIGEST_HEX.fullmatch(round_key)
                and isinstance(entry, dict)
                and set(entry) == {"authorization", "contributors"}
                and all(
                    isinstance(entry[name], str) and _DIGEST_HEX.fullmatch(entry[name])
                    for name in ("authorization", "contributors")
                )
            ):
                raise ProtocolViolation("invalid fallback-release log entry")
            result[bytes.fromhex(round_key)] = (
                bytes.fromhex(entry["authorization"]),
                bytes.fromhex(entry["contributors"]),
            )
        return result

    def record(self, round_key: bytes, authorization: bytes, contributors: bytes) -> None:
        for value, name in (
            (round_key, "round"),
            (authorization, "authorization"),
            (contributors, "contributor-set"),
        ):
            if not isinstance(value, bytes) or len(value) != 32:
                raise ProtocolViolation(f"{name} digest must be exactly 32 bytes")
        pair = (authorization, contributors)
        existing = self._rounds.get(round_key)
        if existing is not None:
            if existing != pair:
                raise ProtocolViolation(
                    "holder releases fallback openings for only one contributor set per round"
                )
            return
        updated = dict(self._rounds)
        updated[round_key] = pair
        payload = canonical_json(
            {
                "schema": self.SCHEMA,
                "rounds": {
                    key.hex(): {"authorization": auth.hex(), "contributors": members.hex()}
                    for key, (auth, members) in sorted(updated.items())
                },
            }
        ) + b"\n"
        write_private_durable(self.path, payload)
        self._rounds = updated

    def released(self, round_key: bytes) -> tuple[bytes, bytes] | None:
        return self._rounds.get(round_key)


def check_bundle_against_upload(
    item: ReceivedShareBundle, upload_digest: bytes, holder_id: str
) -> None:
    """The bundle holder j uses is the one sender i committed to in its upload."""

    if share_bundles_digest(item.recipient_digests) != upload_digest:
        raise ProtocolViolation(
            f"share bundle list from {item.bundle.sender_id} does not match its upload record"
        )
    if dict(item.recipient_digests).get(holder_id) != item.sealed.digest:
        raise ProtocolViolation(
            f"share bundle from {item.bundle.sender_id} is not the one in its upload record"
        )
    sealed = item.sealed
    if (sealed.setup_epoch_id, sealed.round_id, sealed.sender_id, sealed.recipient_id) != (
        item.bundle.setup_epoch_id,
        item.bundle.round_id,
        item.bundle.sender_id,
        item.bundle.recipient_id,
    ):
        raise ProtocolViolation("opened share bundle does not match its sealed header")


class FallbackOpeningReleaser:
    """Holder j: compute and release W_j for the board-fixed M_e only.

    No caller-supplied identity list is accepted: the contributor set and the
    authorization digest are read from the state machine after the challenge
    seed is fixed. For every member of M_e the holder checks that the bundle
    it received is the one committed in that member's upload record. Bundles
    from committed clients outside M_e (dropouts) are ignored.
    """

    def __init__(
        self,
        holder_id: str,
        log: FallbackReleaseLog,
        sign: Callable[[str, bytes], bytes],
    ) -> None:
        self.holder_id = holder_id
        self.log = log
        self.sign = sign

    def release(
        self,
        machine: SampRoundStateMachine,
        received: Mapping[str, ReceivedShareBundle],
    ) -> BlindingShareRecord:
        if machine.stage is not Stage.BEACON_FIXED:
            raise ProtocolViolation("fallback openings are released only at beacon-fixed")
        if self.holder_id not in machine.roster:
            raise ProtocolViolation("holder is not in the fixed roster")
        authorization = machine.authorization_digest
        if authorization is None:
            raise ProtocolViolation("authorization digest is unavailable")
        parameters = machine.parameters
        contributors = machine.contributors
        total = 0
        for client_id in contributors:
            item = received.get(client_id)
            if item is None:
                raise ProtocolViolation(f"missing share bundle from contributor {client_id}")
            bundle = item.bundle
            check_bundle_against_upload(
                item, machine.uploads[client_id].private_offset_bundle_digest, self.holder_id
            )
            if (
                bundle.setup_epoch_id != parameters.setup_epoch_id
                or bundle.round_id != machine.round_id
                or bundle.sender_id != client_id
                or bundle.recipient_id != self.holder_id
            ):
                raise ProtocolViolation(f"share bundle from {client_id} is bound to another context")
            total = (total + bundle.blinding_share) % Q_ZK
        self.log.record(
            response_round_key(parameters.setup_epoch_id, machine.round_id),
            authorization,
            contributor_set_digest(contributors),
        )
        record = BlindingShareRecord(
            parameters.setup_epoch_id,
            machine.round_id,
            self.holder_id,
            authorization,
            encode_scalar(total),
            FALLBACK_OPENING_NO_PROOF,
            b"",
        )
        return replace(record, signature=self.sign(BLINDING_SHARE_DOMAIN, record.payload))


# ----------------------------------------------------------------------------
# Verifier
# ----------------------------------------------------------------------------


def check_opening_share(record: BlindingShareRecord) -> None:
    """Structural check of W_j; there is deliberately no proof to verify."""

    if record.proof != FALLBACK_OPENING_NO_PROOF:
        raise ProtocolViolation("fallback opening share carries an unexpected proof field")
    decode_scalar(record.opening_share)


def verify_fallback(
    parameters: EpochParameters,
    pedersen: PedersenParameters,
    candidate: CandidateRecord,
    commitments: Sequence[CommitmentRecord],
    openings: Sequence[BlindingShareRecord],
) -> bool:
    """Check prod_{i in M_e} D^x_i = Com(x*; W); the offsets take no part."""

    if pedersen.size != parameters.update_dimension:
        raise ProtocolViolation("Pedersen dimension does not match the epoch")
    aggregate = sum_points(
        SplitCommitment.decode(record.commitment).input_commitment for record in commitments
    )
    for record in openings:
        check_opening_share(record)
    (blinding,) = reconstruct_shared_vector(
        {
            shamir_point(parameters, record.client_id): (decode_scalar(record.opening_share),)
            for record in openings
        },
        parameters.threshold,
        Q_ZK,
        "fallback opening",
    )
    return aggregate == pedersen.commit(candidate.candidate, blinding)


def ed25519_message(domain: str, payload: bytes) -> bytes:
    return domain.encode("ascii") + b"\x00" + payload


class TestOnlyAssumedProofsBackend:
    """TEST ONLY - every NIZK is ASSUMED VALID; do not use outside tests.

    Real: Ed25519 signatures and the Pedersen fallback check over BLS12-381.
    Assumed: upload, offset, partial-decryption, tag, and final proofs (no
    SNARK is implemented). W_j has no proof by design; only its encoding is
    checked.
    """

    __test__ = False  # not a pytest test class

    def __init__(
        self,
        parameters: EpochParameters,
        verify_keys: Mapping[str, Ed25519PublicKey],
    ) -> None:
        self.parameters = parameters
        self.verify_keys = dict(verify_keys)
        self.pedersen = input_pedersen(parameters.update_dimension)

    def verify_signature(self, signer_id, domain, payload, signature):
        key = self.verify_keys.get(signer_id)
        if key is None:
            return False
        try:
            key.verify(signature, ed25519_message(domain, payload))
        except InvalidSignature:
            return False
        return True

    def verify_upload(self, record, commitment):
        return True  # ASSUMED (test only)

    def verify_offset(self, record, commitments):
        return True  # ASSUMED (test only)

    def verify_partial_decryption(self, record, aggregate_ciphertext):
        return True  # ASSUMED (test only)

    def verify_tag(self, record, commitment, candidate, beacon):
        return True  # ASSUMED (test only)

    def verify_final(self, candidate, beacon, offsets, tags):
        return True  # ASSUMED (test only)

    def verify_blinding_share(self, record, commitments):
        try:
            check_opening_share(record)
        except ProtocolViolation:
            return False
        return True

    def verify_fallback(self, candidate, commitments, openings):
        return verify_fallback(self.parameters, self.pedersen, candidate, commitments, openings)
