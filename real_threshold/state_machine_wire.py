"""Strict, canonical wire format for public SAMP round state.

The decoder rejects duplicate/unknown fields, noncanonical hexadecimal data,
booleans used as integers, malformed stage histories, and inconsistent public
state.  This format carries no private keys or secret shares.
"""

from __future__ import annotations

import json
import unicodedata
from types import MappingProxyType
from typing import Any, Mapping, TypeVar

from real_threshold.protocol import (
    BoardEntry,
    ProtocolViolation,
    QuorumCertificate,
    Signature,
    canonical_json,
    domain_hash,
)
from real_threshold.state_machine import (
    ZERO_DIGEST,
    BeaconRecord,
    BlindingShareRecord,
    CandidateRecord,
    CommitmentRecord,
    EpochParameters,
    OffsetRecord,
    PartialDecryptionRecord,
    ReadinessRecord,
    SampRoundStateMachine,
    Stage,
    StageSnapshot,
    StateMachineBackend,
    TagRecord,
    UploadRecord,
    DECRYPTION_SET_REFIX_STAGES,
    DECRYPTION_SET_STAGES,
    _frame,
    authorization_digest as _authorization_digest,
    canonical_decryption_set,
    decryption_set_payload,
    decryption_set_refix_payload,
    validate_mask_public_key,
    _record_digest,
    _sequence,
    _text as _state_text,
)


WIRE_SCHEMA = "samp-round-state-v7"
T = TypeVar("T")


def _reject_constant(value: str) -> None:
    raise ProtocolViolation(f"non-finite JSON number is not allowed: {value}")


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ProtocolViolation(f"duplicate JSON field: {key}")
        result[key] = value
    return result


def strict_loads(payload: bytes | str) -> Any:
    """Parse JSON while rejecting duplicate fields and non-finite numbers."""

    if isinstance(payload, bytes):
        try:
            payload = payload.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ProtocolViolation("wire data is not valid UTF-8") from exc
    if not isinstance(payload, str):
        raise ProtocolViolation("wire data must be bytes or text")
    try:
        return json.loads(
            payload,
            object_pairs_hook=_unique_object,
            parse_constant=_reject_constant,
        )
    except ProtocolViolation:
        raise
    except (json.JSONDecodeError, TypeError, ValueError) as exc:
        raise ProtocolViolation("invalid JSON wire data") from exc


def _object(value: Any, fields: set[str], name: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ProtocolViolation(f"{name} must be a JSON object")
    actual = set(value)
    if actual != fields:
        missing = sorted(fields - actual)
        unknown = sorted(actual - fields)
        raise ProtocolViolation(
            f"{name} fields mismatch; missing={missing}, unknown={unknown}"
        )
    return value


def _text(value: Any, name: str) -> str:
    if (
        not isinstance(value, str)
        or not value
        or unicodedata.normalize("NFC", value) != value
    ):
        raise ProtocolViolation(f"{name} must be nonempty NFC text")
    return value


def _uint(value: Any, name: str) -> int:
    if (
        not isinstance(value, int)
        or isinstance(value, bool)
        or not 0 <= value < (1 << 64)
    ):
        raise ProtocolViolation(f"{name} must be a canonical uint64")
    return value


def _integer(value: Any, name: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool):
        raise ProtocolViolation(f"{name} must be an integer")
    return value


def _boolean(value: Any, name: str) -> bool:
    if not isinstance(value, bool):
        raise ProtocolViolation(f"{name} must be a boolean")
    return value


def _hex(value: Any, name: str, *, size: int | None = None) -> bytes:
    if not isinstance(value, str) or not value or value != value.lower():
        raise ProtocolViolation(f"{name} must be nonempty lowercase hexadecimal")
    if len(value) % 2 or any(char not in "0123456789abcdef" for char in value):
        raise ProtocolViolation(f"{name} must be canonical hexadecimal")
    try:
        decoded = bytes.fromhex(value)
    except ValueError as exc:
        raise ProtocolViolation(f"{name} must be canonical hexadecimal") from exc
    if size is not None and len(decoded) != size:
        raise ProtocolViolation(f"{name} must encode exactly {size} bytes")
    return decoded


def _list(value: Any, name: str) -> list[Any]:
    if not isinstance(value, list):
        raise ProtocolViolation(f"{name} must be a JSON array")
    return value


def _nullable_hex(value: Any, name: str, *, size: int | None = None) -> bytes | None:
    return None if value is None else _hex(value, name, size=size)


_PARAMETER_FIELDS = {
    "protocol_version",
    "setup_epoch_id",
    "server_id",
    "registered_clients",
    "key_holders",
    "threshold",
    "roster_capacity",
    "min_honest",
    "update_dimension",
    "signed_bits",
    "projections",
    "verification_modulus",
    "backend_id",
    "public_key_digest",
    "encoding_parameters_digest",
    "proof_parameters_digest",
}


def parameters_to_wire(parameters: EpochParameters) -> dict[str, Any]:
    parameters.validate()
    return {
        "protocol_version": parameters.protocol_version,
        "setup_epoch_id": parameters.setup_epoch_id.hex(),
        "server_id": parameters.server_id,
        "registered_clients": list(parameters.registered_clients),
        "key_holders": list(parameters.key_holders),
        "threshold": parameters.threshold,
        "roster_capacity": parameters.roster_capacity,
        "min_honest": parameters.min_honest,
        "update_dimension": parameters.update_dimension,
        "signed_bits": parameters.signed_bits,
        "projections": parameters.projections,
        "verification_modulus": parameters.verification_modulus,
        "backend_id": parameters.backend_id,
        "public_key_digest": parameters.public_key_digest.hex(),
        "encoding_parameters_digest": parameters.encoding_parameters_digest.hex(),
        "proof_parameters_digest": parameters.proof_parameters_digest.hex(),
    }


def parameters_from_wire(value: Any) -> EpochParameters:
    item = _object(value, _PARAMETER_FIELDS, "epoch parameters")
    registered = tuple(
        _text(entry, "registered client")
        for entry in _list(item["registered_clients"], "registered_clients")
    )
    holders = tuple(
        _text(entry, "key holder")
        for entry in _list(item["key_holders"], "key_holders")
    )
    parameters = EpochParameters(
        protocol_version=_text(item["protocol_version"], "protocol_version"),
        setup_epoch_id=_hex(item["setup_epoch_id"], "setup_epoch_id", size=32),
        server_id=_text(item["server_id"], "server_id"),
        registered_clients=registered,
        key_holders=holders,
        threshold=_uint(item["threshold"], "threshold"),
        roster_capacity=_uint(item["roster_capacity"], "roster_capacity"),
        min_honest=_uint(item["min_honest"], "min_honest"),
        update_dimension=_uint(item["update_dimension"], "update_dimension"),
        signed_bits=_uint(item["signed_bits"], "signed_bits"),
        projections=_uint(item["projections"], "projections"),
        verification_modulus=_integer(
            item["verification_modulus"], "verification_modulus"
        ),
        backend_id=_text(item["backend_id"], "backend_id"),
        public_key_digest=_hex(
            item["public_key_digest"], "public_key_digest", size=32
        ),
        encoding_parameters_digest=_hex(
            item["encoding_parameters_digest"],
            "encoding_parameters_digest",
            size=32,
        ),
        proof_parameters_digest=_hex(
            item["proof_parameters_digest"], "proof_parameters_digest", size=32
        ),
    )
    parameters.validate()
    return parameters


_RECORD_SCHEMAS: dict[type[Any], tuple[tuple[str, str], ...]] = {
    ReadinessRecord: (
        ("setup_epoch_id", "digest"),
        ("round_id", "uint"),
        ("client_id", "text"),
        ("ready", "bool"),
        ("signature", "bytes"),
    ),
    CommitmentRecord: (
        ("setup_epoch_id", "digest"),
        ("round_id", "uint"),
        ("client_id", "text"),
        ("commitment", "bytes"),
        ("signature", "bytes"),
    ),
    UploadRecord: (
        ("setup_epoch_id", "digest"),
        ("round_id", "uint"),
        ("client_id", "text"),
        ("commitment_manifest_digest", "digest"),
        ("commitment_digest", "digest"),
        ("ciphertext", "bytes"),
        ("private_offset_bundle_digest", "digest"),
        ("mask_public_key", "digest"),
        ("proof", "bytes"),
        ("signature", "bytes"),
    ),
    OffsetRecord: (
        ("setup_epoch_id", "digest"),
        ("round_id", "uint"),
        ("client_id", "text"),
        ("authorization_digest", "digest"),
        ("offsets", "integers"),
        ("proof", "bytes"),
        ("signature", "bytes"),
    ),
    PartialDecryptionRecord: (
        ("setup_epoch_id", "digest"),
        ("round_id", "uint"),
        ("key_holder_id", "text"),
        ("authorization_digest", "digest"),
        ("partial_decryption", "bytes"),
        ("validity_proof", "bytes"),
        ("signature", "bytes"),
    ),
    CandidateRecord: (
        ("setup_epoch_id", "digest"),
        ("round_id", "uint"),
        ("signer_id", "text"),
        ("authorization_digest", "digest"),
        ("decryption_share_ids", "texts"),
        ("candidate", "integers"),
        ("signature", "bytes"),
    ),
    BeaconRecord: (
        ("setup_epoch_id", "digest"),
        ("round_id", "uint"),
        ("candidate_digest", "digest"),
        ("output", "digest"),
    ),
    TagRecord: (
        ("setup_epoch_id", "digest"),
        ("round_id", "uint"),
        ("client_id", "text"),
        ("candidate_digest", "digest"),
        ("beacon_digest", "digest"),
        ("tags", "integers"),
        ("proof", "bytes"),
        ("signature", "bytes"),
    ),
    BlindingShareRecord: (
        ("setup_epoch_id", "digest"),
        ("round_id", "uint"),
        ("client_id", "text"),
        ("authorization_digest", "digest"),
        ("opening_share", "bytes"),
        ("proof", "bytes"),
        ("signature", "bytes"),
    ),
}
_RECORD_TYPES = {record_type.__name__: record_type for record_type in _RECORD_SCHEMAS}


def _encode_field(value: Any, kind: str) -> Any:
    if kind in ("digest", "bytes"):
        return value.hex()
    if kind in ("integers", "texts"):
        return list(value)
    return value


def _decode_field(value: Any, kind: str, name: str) -> Any:
    if kind == "digest":
        return _hex(value, name, size=32)
    if kind == "bytes":
        return _hex(value, name)
    if kind == "text":
        return _text(value, name)
    if kind == "uint":
        return _uint(value, name)
    if kind == "bool":
        return _boolean(value, name)
    if kind == "integers":
        return tuple(
            _integer(entry, name) for entry in _list(value, name)
        )
    if kind == "texts":
        return tuple(_text(entry, name) for entry in _list(value, name))
    raise AssertionError(f"unknown wire field kind: {kind}")


def record_to_wire(record: Any) -> dict[str, Any]:
    schema = _RECORD_SCHEMAS.get(type(record))
    if schema is None:
        raise ProtocolViolation("unsupported state-machine record type")
    result = {"type": type(record).__name__}
    for name, kind in schema:
        result[name] = _encode_field(getattr(record, name), kind)
    return result


def record_from_wire(value: Any, expected_type: type[T] | None = None) -> T | Any:
    if not isinstance(value, dict):
        raise ProtocolViolation("record must be a JSON object")
    type_name = value.get("type")
    if not isinstance(type_name, str) or type_name not in _RECORD_TYPES:
        raise ProtocolViolation("unknown record type")
    record_type = _RECORD_TYPES[type_name]
    if expected_type is not None and record_type is not expected_type:
        raise ProtocolViolation(
            f"expected {expected_type.__name__}, found {record_type.__name__}"
        )
    schema = _RECORD_SCHEMAS[record_type]
    item = _object(value, {"type", *(name for name, _ in schema)}, "record")
    values = {
        name: _decode_field(item[name], kind, f"{type_name}.{name}")
        for name, kind in schema
    }
    return record_type(**values)


def snapshot_to_wire(snapshot: StageSnapshot) -> dict[str, Any]:
    return {
        "stage": snapshot.stage.value,
        "previous_digest": snapshot.previous_digest.hex(),
        "payload_digest": snapshot.payload_digest.hex(),
        "digest": snapshot.digest.hex(),
    }


def snapshot_from_wire(value: Any) -> StageSnapshot:
    item = _object(
        value,
        {"stage", "previous_digest", "payload_digest", "digest"},
        "stage snapshot",
    )
    try:
        stage = Stage(_text(item["stage"], "snapshot stage"))
    except ValueError as exc:
        raise ProtocolViolation("unknown state-machine stage") from exc
    return StageSnapshot(
        stage=stage,
        previous_digest=_hex(
            item["previous_digest"], "snapshot previous_digest", size=32
        ),
        payload_digest=_hex(
            item["payload_digest"], "snapshot payload_digest", size=32
        ),
        digest=_hex(item["digest"], "snapshot digest", size=32),
    )


def stage_certificate_to_wire(
    certificate: QuorumCertificate,
) -> dict[str, Any]:
    """Encode one state-stage QC without accepting arbitrary board payloads."""

    payload = _object(
        certificate.entry.payload,
        {"protocol_version", "setup_epoch_id", "stage", "snapshot_digest"},
        "stage-certificate payload",
    )
    return {
        "entry": {
            "round_id": certificate.entry.round_id,
            "stage": certificate.entry.stage,
            "previous_digest": certificate.entry.previous_digest.hex(),
            "payload": dict(payload),
        },
        "endorsements": [
            {"signer": signature.signer, "value": signature.value.hex()}
            for signature in certificate.endorsements
        ],
    }


def stage_certificate_from_wire(value: Any) -> QuorumCertificate:
    item = _object(value, {"entry", "endorsements"}, "stage certificate")
    entry = _object(
        item["entry"],
        {"round_id", "stage", "previous_digest", "payload"},
        "stage-certificate entry",
    )
    payload = _object(
        entry["payload"],
        {"protocol_version", "setup_epoch_id", "stage", "snapshot_digest"},
        "stage-certificate payload",
    )
    canonical_payload = {
        "protocol_version": _text(
            payload["protocol_version"], "certificate protocol_version"
        ),
        "setup_epoch_id": _hex(
            payload["setup_epoch_id"], "certificate setup_epoch_id", size=32
        ).hex(),
        "stage": _text(payload["stage"], "certificate state stage"),
        "snapshot_digest": _hex(
            payload["snapshot_digest"], "certificate snapshot_digest", size=32
        ).hex(),
    }
    endorsements = []
    for encoded in _list(item["endorsements"], "certificate endorsements"):
        signature = _object(
            encoded, {"signer", "value"}, "certificate endorsement"
        )
        endorsements.append(
            Signature(
                _text(signature["signer"], "certificate signer"),
                _hex(signature["value"], "certificate signature", size=64),
            )
        )
    return QuorumCertificate(
        BoardEntry(
            _uint(entry["round_id"], "certificate round_id"),
            _text(entry["stage"], "certificate board stage"),
            _hex(
                entry["previous_digest"],
                "certificate previous_digest",
                size=32,
            ),
            canonical_payload,
        ),
        tuple(endorsements),
    )


_MACHINE_FIELDS = {
    "schema",
    "parameters",
    "round_id",
    "require_stage_certificates",
    "stage",
    "history",
    "readiness",
    "roster",
    "commitments",
    "uploads",
    "aggregate_ciphertext",
    "decryption_sets",
    "authorization_digest",
    "partial_decryptions",
    "offsets",
    "candidate",
    "beacon",
    "tags",
    "fallback_openings",
    "abort_reason",
    "stage_certificates",
}


def _ordered_records(records: Mapping[str, Any]) -> list[dict[str, Any]]:
    return [record_to_wire(records[key]) for key in sorted(records)]


def machine_to_wire(machine: SampRoundStateMachine) -> dict[str, Any]:
    return {
        "schema": WIRE_SCHEMA,
        "parameters": parameters_to_wire(machine.parameters),
        "round_id": machine.round_id,
        "require_stage_certificates": machine.require_stage_certificates,
        "stage": machine.stage.value,
        "history": [snapshot_to_wire(item) for item in machine.history],
        "readiness": _ordered_records(machine.readiness),
        "roster": list(machine.roster),
        "commitments": _ordered_records(machine.commitments),
        "uploads": _ordered_records(machine.uploads),
        "aggregate_ciphertext": (
            None
            if machine.aggregate_ciphertext is None
            else machine.aggregate_ciphertext.hex()
        ),
        "decryption_sets": [list(item) for item in machine.decryption_sets],
        "authorization_digest": (
            None
            if machine.authorization_digest is None
            else machine.authorization_digest.hex()
        ),
        "partial_decryptions": _ordered_records(machine.partial_decryptions),
        "offsets": _ordered_records(machine.offsets),
        "candidate": (
            None if machine.candidate is None else record_to_wire(machine.candidate)
        ),
        "beacon": None if machine.beacon is None else record_to_wire(machine.beacon),
        "tags": _ordered_records(machine.tags),
        "fallback_openings": _ordered_records(machine.fallback_openings),
        "abort_reason": machine.abort_reason,
        "stage_certificates": [
            {"stage": stage.value, "digest": digest.hex()}
            for stage, digest in sorted(
                machine.stage_certificates.items(), key=lambda pair: pair[0].value
            )
        ],
    }


def _record_map(
    value: Any,
    record_type: type[T],
    identity_field: str,
    name: str,
) -> dict[str, T]:
    result: dict[str, T] = {}
    for encoded in _list(value, name):
        record = record_from_wire(encoded, record_type)
        identity = getattr(record, identity_field)
        if identity in result:
            raise ProtocolViolation(f"duplicate {name} identity: {identity}")
        result[identity] = record
    return result


_SETUP_STAGES = (
    Stage.EPOCH_SETUP,
    Stage.READINESS_OPEN,
    Stage.ROSTER_FIXED,
    Stage.COMMITMENTS_FIXED,
    Stage.UPLOADS_FIXED,
)
_RELEASE_STAGES = (
    Stage.DECRYPTION_AUTHORIZED,
    Stage.AGGREGATE_OFFSETS_FIXED,
    Stage.CANDIDATE_FIXED,
    Stage.BEACON_FIXED,
)
# Between uploads and authorization S may be re-fixed 0..MAX times, in order;
# after the beacon a round takes exactly one of two acceptance paths.
_STAGE_PATHS = tuple(
    _SETUP_STAGES + DECRYPTION_SET_REFIX_STAGES[:refixes] + _RELEASE_STAGES + ending
    for refixes in range(len(DECRYPTION_SET_REFIX_STAGES) + 1)
    for ending in (
        (Stage.TAGS_FIXED, Stage.ACCEPTED),
        (Stage.FALLBACK_OPENINGS_FIXED, Stage.ACCEPTED),
    )
)


def _is_path_prefix(stages: tuple[Stage, ...]) -> bool:
    return any(stages == path[: len(stages)] for path in _STAGE_PATHS)


def _stage_reached(history: list[StageSnapshot], stage: Stage) -> bool:
    return any(item.stage is stage for item in history)


def _stage_digest(history: list[StageSnapshot], stage: Stage) -> bytes:
    for snapshot in history:
        if snapshot.stage is stage:
            return snapshot.digest
    raise ProtocolViolation(f"stage has not been fixed: {stage.value}")


def _last_decryption_set_digest(history: list[StageSnapshot]) -> bytes:
    """Head at which the current S was fixed: the tau_ct(S) transcript head."""

    for snapshot in reversed(history):
        if snapshot.stage in DECRYPTION_SET_STAGES:
            return snapshot.digest
    raise ProtocolViolation("decryption set has not been fixed")


def _validate_history(
    history: list[StageSnapshot],
    parameters: EpochParameters,
    round_id: int,
    stage: Stage,
) -> None:
    if not history or history[-1].stage is not stage:
        raise ProtocolViolation("history head does not match current stage")
    stages = tuple(item.stage for item in history)
    if stages[-1] is Stage.ABORTED:
        prefix = stages[:-1]
        if not prefix or Stage.ACCEPTED in prefix or not _is_path_prefix(prefix):
            raise ProtocolViolation("aborted history is not a valid stage prefix")
    elif not _is_path_prefix(stages):
        raise ProtocolViolation("history is not a valid stage prefix")

    previous = ZERO_DIGEST
    for snapshot in history:
        if snapshot.previous_digest != previous:
            raise ProtocolViolation("stage history previous-digest chain is broken")
        expected = domain_hash(
            "SAMP-STAGE-SNAPSHOT-V1",
            parameters.setup_epoch_id,
            round_id.to_bytes(8, "big"),
            snapshot.stage.value.encode("ascii"),
            previous,
            snapshot.payload_digest,
        )
        if snapshot.digest != expected:
            raise ProtocolViolation("stage snapshot digest is invalid")
        previous = snapshot.digest
    first_payload = domain_hash("SAMP-STAGE-PAYLOAD-V1", parameters.payload)
    if history[0].payload_digest != first_payload:
        raise ProtocolViolation("epoch-setup payload digest is invalid")


def _validate_context(
    records: Mapping[str, Any], parameters: EpochParameters, round_id: int
) -> None:
    for identity, record in records.items():
        if record.setup_epoch_id != parameters.setup_epoch_id:
            raise ProtocolViolation(f"record epoch mismatch for {identity}")
        if record.round_id != round_id:
            raise ProtocolViolation(f"record round mismatch for {identity}")


def _validate_snapshot_payloads(
    history: list[StageSnapshot],
    parameters: EpochParameters,
    roster: tuple[str, ...],
    readiness: Mapping[str, ReadinessRecord],
    commitments: Mapping[str, CommitmentRecord],
    uploads: Mapping[str, UploadRecord],
    aggregate: bytes | None,
    decryption_sets: tuple[tuple[str, ...], ...],
    authorization: bytes | None,
    partials: Mapping[str, PartialDecryptionRecord],
    offsets: Mapping[str, OffsetRecord],
    candidate: CandidateRecord | None,
    beacon: BeaconRecord | None,
    tags: Mapping[str, TagRecord],
    fallback_openings: Mapping[str, BlindingShareRecord],
    abort_reason: str | None,
) -> None:
    committed = [identity for identity in roster if identity in commitments]
    contributors = [identity for identity in roster if identity in uploads]
    payloads: dict[Stage, bytes] = {
        Stage.EPOCH_SETUP: parameters.payload,
        Stage.READINESS_OPEN: b"SAMP-READINESS-OPEN-V1",
    }
    if roster:
        payloads[Stage.ROSTER_FIXED] = _sequence(
            [_state_text(identity) for identity in roster]
        ) + _sequence(
            [
                _record_digest(
                    "SAMP-READINESS-RECORD-V1", readiness[identity].payload
                )
                for identity in roster
            ]
        )
    if commitments:
        payloads[Stage.COMMITMENTS_FIXED] = _sequence(
            [
                _record_digest(
                    "SAMP-COMMITMENT-RECORD-V1", commitments[identity].payload
                )
                for identity in committed
            ]
        )
    if uploads and aggregate is not None and decryption_sets:
        payloads[Stage.UPLOADS_FIXED] = (
            _sequence(
                [
                    _record_digest("SAMP-UPLOAD-RECORD-V2", uploads[identity].payload)
                    for identity in contributors
                ]
            )
            + _frame(aggregate)
            + decryption_set_payload(decryption_sets[0])
        )
    if partials and authorization is not None:
        payloads[Stage.DECRYPTION_AUTHORIZED] = _sequence(
            [
                _record_digest(
                    "SAMP-PARTIAL-DECRYPTION-V1", partials[identity].payload
                )
                for identity in sorted(partials)
            ]
        ) + _frame(authorization)
    if offsets:
        payloads[Stage.AGGREGATE_OFFSETS_FIXED] = _sequence(
            [
                _record_digest("SAMP-OFFSET-RECORD-V1", offsets[identity].payload)
                for identity in sorted(offsets)
            ]
        )
    if candidate is not None:
        payloads[Stage.CANDIDATE_FIXED] = _record_digest(
            "SAMP-CANDIDATE-RECORD-V1", candidate.payload
        )
    if beacon is not None:
        payloads[Stage.BEACON_FIXED] = _record_digest(
            "SAMP-BEACON-RECORD-V2", beacon.payload
        )
    if tags:
        payloads[Stage.TAGS_FIXED] = _sequence(
            [
                _record_digest("SAMP-TAG-RECORD-V1", tags[identity].payload)
                for identity in contributors
            ]
        )
    if fallback_openings:
        payloads[Stage.FALLBACK_OPENINGS_FIXED] = _sequence(
            [
                _record_digest(
                    "SAMP-BLINDING-SHARE-RECORD-V1",
                    fallback_openings[identity].payload,
                )
                for identity in sorted(fallback_openings)
            ]
        )
    if abort_reason is not None:
        payloads[Stage.ABORTED] = _state_text(abort_reason)

    for snapshot in history:
        if snapshot.stage is Stage.ACCEPTED:
            payload = snapshot.previous_digest
        elif snapshot.stage in DECRYPTION_SET_REFIX_STAGES:
            index = DECRYPTION_SET_REFIX_STAGES.index(snapshot.stage) + 1
            if aggregate is None or index >= len(decryption_sets):
                raise ProtocolViolation(
                    f"missing state needed for {snapshot.stage.value} snapshot"
                )
            # The replaced S was current at the previous head, for the same c.
            payload = decryption_set_refix_payload(
                decryption_sets[index],
                _authorization_digest(
                    snapshot.previous_digest, aggregate, decryption_sets[index - 1]
                ),
            )
        else:
            try:
                payload = payloads[snapshot.stage]
            except KeyError as exc:
                raise ProtocolViolation(
                    f"missing state needed for {snapshot.stage.value} snapshot"
                ) from exc
        expected = domain_hash("SAMP-STAGE-PAYLOAD-V1", payload)
        if snapshot.payload_digest != expected:
            raise ProtocolViolation(
                f"{snapshot.stage.value} snapshot payload digest is invalid"
            )


def machine_from_wire(
    value: Any,
    backend: StateMachineBackend,
    *,
    expected_head: bytes | None = None,
) -> SampRoundStateMachine:
    item = _object(value, _MACHINE_FIELDS, "round state")
    if item["schema"] != WIRE_SCHEMA:
        raise ProtocolViolation("unsupported round-state schema")
    parameters = parameters_from_wire(item["parameters"])
    round_id = _uint(item["round_id"], "round_id")
    require_certificates = _boolean(
        item["require_stage_certificates"], "require_stage_certificates"
    )
    try:
        stage = Stage(_text(item["stage"], "stage"))
    except ValueError as exc:
        raise ProtocolViolation("unknown current stage") from exc
    history = [
        snapshot_from_wire(entry) for entry in _list(item["history"], "history")
    ]
    _validate_history(history, parameters, round_id, stage)

    readiness = _record_map(item["readiness"], ReadinessRecord, "client_id", "readiness")
    commitments = _record_map(
        item["commitments"], CommitmentRecord, "client_id", "commitments"
    )
    uploads = _record_map(item["uploads"], UploadRecord, "client_id", "uploads")
    partials = _record_map(
        item["partial_decryptions"],
        PartialDecryptionRecord,
        "key_holder_id",
        "partial_decryptions",
    )
    offsets = _record_map(item["offsets"], OffsetRecord, "client_id", "offsets")
    tags = _record_map(item["tags"], TagRecord, "client_id", "tags")
    fallback_openings = _record_map(
        item["fallback_openings"],
        BlindingShareRecord,
        "client_id",
        "fallback_openings",
    )
    for records in (
        readiness,
        commitments,
        uploads,
        partials,
        offsets,
        tags,
        fallback_openings,
    ):
        _validate_context(records, parameters, round_id)
    if not set(readiness).issubset(parameters.registered_clients):
        raise ProtocolViolation("readiness contains an unregistered identity")
    if readiness and not _stage_reached(history, Stage.READINESS_OPEN):
        raise ProtocolViolation("readiness exists before the readiness stage")

    roster = tuple(
        _text(entry, "roster identity") for entry in _list(item["roster"], "roster")
    )
    if len(set(roster)) != len(roster):
        raise ProtocolViolation("roster identities must be unique")
    if not set(roster).issubset(parameters.registered_clients):
        raise ProtocolViolation("roster contains an unregistered identity")
    if _stage_reached(history, Stage.ROSTER_FIXED):
        if not parameters.n_min <= len(roster) <= parameters.roster_capacity:
            raise ProtocolViolation("fixed roster size is outside [n_min, roster_capacity]")
        if any(client not in readiness or not readiness[client].ready for client in roster):
            raise ProtocolViolation("fixed roster lacks a ready record")
    elif roster:
        raise ProtocolViolation("roster exists before roster fixation")

    if _stage_reached(history, Stage.COMMITMENTS_FIXED):
        if not set(commitments).issubset(roster):
            raise ProtocolViolation("commitment identity is outside the fixed roster")
        if len(commitments) < parameters.n_min:
            raise ProtocolViolation("committed set is smaller than n_min")
    elif commitments:
        raise ProtocolViolation("commitments exist before fixation")
    if _stage_reached(history, Stage.UPLOADS_FIXED):
        if not set(uploads).issubset(commitments):
            raise ProtocolViolation("upload identity is outside the committed set")
        if len(uploads) < parameters.n_min:
            raise ProtocolViolation("contributor set is smaller than n_min")
        commitment_manifest = _stage_digest(history, Stage.COMMITMENTS_FIXED)
        for identity, record in uploads.items():
            if record.commitment_manifest_digest != commitment_manifest:
                raise ProtocolViolation("upload commitment-manifest digest mismatch")
            if record.commitment_digest != commitments[identity].commitment_digest:
                raise ProtocolViolation("upload commitment digest mismatch")
            validate_mask_public_key(record.mask_public_key)
    elif uploads:
        raise ProtocolViolation("uploads exist before fixation")

    aggregate = _nullable_hex(item["aggregate_ciphertext"], "aggregate_ciphertext")
    authorization = _nullable_hex(
        item["authorization_digest"], "authorization_digest", size=32
    )
    decryption_sets_list = []
    for encoded in _list(item["decryption_sets"], "decryption_sets"):
        members = [
            _text(entry, "decryption_set member")
            for entry in _list(encoded, "decryption_set")
        ]
        chosen = canonical_decryption_set(parameters, members)
        if list(chosen) != members:
            raise ProtocolViolation("decryption set is not in key-holder order")
        decryption_sets_list.append(chosen)
    decryption_sets = tuple(decryption_sets_list)
    if len(set(decryption_sets)) != len(decryption_sets):
        raise ProtocolViolation("a decryption set was fixed twice in this round")
    if _stage_reached(history, Stage.UPLOADS_FIXED) != (aggregate is not None):
        raise ProtocolViolation("aggregate presence does not match stage history")
    fixed_sets = sum(1 for snapshot in history if snapshot.stage in DECRYPTION_SET_STAGES)
    if len(decryption_sets) != fixed_sets:
        raise ProtocolViolation("decryption sets do not match stage history")
    decryption_set = decryption_sets[-1] if decryption_sets else None
    if _stage_reached(history, Stage.DECRYPTION_AUTHORIZED):
        if authorization is None or len(partials) < parameters.threshold:
            raise ProtocolViolation("authorized decryption state is incomplete")
        if not set(partials).issubset(parameters.key_holders):
            raise ProtocolViolation("partial decryption identity is not a key holder")
        if set(partials) != set(decryption_set):
            raise ProtocolViolation(
                "partial decryptions do not come from exactly the fixed decryption set"
            )
        expected_authorization = _authorization_digest(
            _last_decryption_set_digest(history),
            aggregate,
            decryption_set,
        )
        if authorization != expected_authorization:
            raise ProtocolViolation("authorized ciphertext digest is invalid")
        if any(record.authorization_digest != authorization for record in partials.values()):
            raise ProtocolViolation("partial decryption authorization mismatch")
    elif authorization is not None or partials:
        raise ProtocolViolation("decryption authorization exists before its stage")

    if _stage_reached(history, Stage.AGGREGATE_OFFSETS_FIXED):
        if len(offsets) < parameters.threshold or not set(offsets).issubset(roster):
            raise ProtocolViolation("aggregate-offset state is incomplete")
        for record in offsets.values():
            if record.authorization_digest != authorization:
                raise ProtocolViolation("aggregate-offset authorization mismatch")
            if len(record.offsets) != parameters.projections:
                raise ProtocolViolation("aggregate-offset projection count mismatch")
            if any(
                value < 0 or value >= parameters.verification_modulus
                for value in record.offsets
            ):
                raise ProtocolViolation("noncanonical aggregate-offset field element")
    elif offsets:
        raise ProtocolViolation("aggregate offsets exist before fixation")

    candidate = (
        None
        if item["candidate"] is None
        else record_from_wire(item["candidate"], CandidateRecord)
    )
    beacon = (
        None
        if item["beacon"] is None
        else record_from_wire(item["beacon"], BeaconRecord)
    )
    for record, name in ((candidate, "candidate"), (beacon, "beacon")):
        if record is not None and (
            record.setup_epoch_id != parameters.setup_epoch_id
            or record.round_id != round_id
        ):
            raise ProtocolViolation(f"{name} context mismatch")
    if _stage_reached(history, Stage.CANDIDATE_FIXED) != (candidate is not None):
        raise ProtocolViolation("candidate presence does not match stage history")
    if _stage_reached(history, Stage.BEACON_FIXED) != (beacon is not None):
        raise ProtocolViolation("beacon presence does not match stage history")
    if candidate is not None:
        if candidate.signer_id != parameters.server_id:
            raise ProtocolViolation("candidate signer is not the registered server")
        if candidate.authorization_digest != authorization:
            raise ProtocolViolation("candidate authorization digest mismatch")
        if len(set(candidate.decryption_share_ids)) != len(
            candidate.decryption_share_ids
        ):
            raise ProtocolViolation("candidate decryption-share identities repeat")
        if len(candidate.decryption_share_ids) < parameters.threshold or not set(
            candidate.decryption_share_ids
        ).issubset(partials):
            raise ProtocolViolation("candidate decryption-share set is invalid")
        delta = (1 << (parameters.signed_bits - 1)) - 1
        bound = len(uploads) * delta
        if len(candidate.candidate) != parameters.update_dimension or any(
            value < -bound or value > bound for value in candidate.candidate
        ):
            raise ProtocolViolation("candidate is outside the public aggregate range")
    if beacon is not None:
        if beacon.candidate_digest != _stage_digest(
            history, Stage.CANDIDATE_FIXED
        ):
            raise ProtocolViolation("beacon candidate digest mismatch")
        expected_beacon = BeaconRecord.derive(
            parameters.setup_epoch_id, round_id, beacon.candidate_digest
        )
        if beacon != expected_beacon:
            raise ProtocolViolation("challenge seed is not the random-oracle derivation")
    if _stage_reached(history, Stage.TAGS_FIXED):
        if set(tags) != set(uploads):
            raise ProtocolViolation("tag identities do not equal the contributor set")
        candidate_digest = _stage_digest(history, Stage.CANDIDATE_FIXED)
        beacon_digest = _stage_digest(history, Stage.BEACON_FIXED)
        for record in tags.values():
            if record.candidate_digest != candidate_digest:
                raise ProtocolViolation("tag candidate digest mismatch")
            if record.beacon_digest != beacon_digest:
                raise ProtocolViolation("tag beacon digest mismatch")
            if len(record.tags) != parameters.projections or any(
                value < 0 or value >= parameters.verification_modulus
                for value in record.tags
            ):
                raise ProtocolViolation("tag field elements are invalid")
    elif tags:
        raise ProtocolViolation("tags exist before fixation")
    if _stage_reached(history, Stage.FALLBACK_OPENINGS_FIXED):
        if len(fallback_openings) < parameters.threshold or not set(
            fallback_openings
        ).issubset(roster):
            raise ProtocolViolation("fallback opening state is incomplete")
        if any(
            record.authorization_digest != authorization
            for record in fallback_openings.values()
        ):
            raise ProtocolViolation("fallback opening authorization mismatch")
    elif fallback_openings:
        raise ProtocolViolation("fallback openings exist before fixation")

    abort_reason = item["abort_reason"]
    if stage is Stage.ABORTED:
        if not isinstance(abort_reason, str) or not abort_reason or not abort_reason.isascii():
            raise ProtocolViolation("aborted state requires an ASCII reason code")
    elif abort_reason is not None:
        raise ProtocolViolation("non-aborted state carries an abort reason")

    certificates: dict[Stage, bytes] = {}
    history_stages = {snapshot.stage for snapshot in history}
    for encoded in _list(item["stage_certificates"], "stage_certificates"):
        cert = _object(encoded, {"stage", "digest"}, "stage certificate")
        try:
            cert_stage = Stage(_text(cert["stage"], "certificate stage"))
        except ValueError as exc:
            raise ProtocolViolation("unknown certified stage") from exc
        if cert_stage not in history_stages or cert_stage in certificates:
            raise ProtocolViolation("duplicate or nonhistorical stage certificate")
        certificates[cert_stage] = _hex(
            cert["digest"], "stage certificate digest", size=32
        )
    if require_certificates:
        for snapshot in history[:-1]:
            if snapshot.stage not in certificates:
                raise ProtocolViolation("historical stage lacks a certificate")

    _validate_snapshot_payloads(
        history,
        parameters,
        roster,
        readiness,
        commitments,
        uploads,
        aggregate,
        decryption_sets,
        authorization,
        partials,
        offsets,
        candidate,
        beacon,
        tags,
        fallback_openings,
        abort_reason,
    )

    machine = SampRoundStateMachine(
        parameters,
        round_id,
        backend,
        require_stage_certificates=require_certificates,
    )
    machine.stage = stage
    machine.history = history
    machine.readiness = MappingProxyType(readiness)
    machine.roster = roster
    machine.commitments = MappingProxyType(commitments)
    machine.uploads = MappingProxyType(uploads)
    machine.aggregate_ciphertext = aggregate
    machine.decryption_set = decryption_set
    machine.decryption_sets = decryption_sets
    machine.authorization_digest = authorization
    machine.partial_decryptions = MappingProxyType(partials)
    machine.offsets = MappingProxyType(offsets)
    machine.candidate = candidate
    machine.beacon = beacon
    machine.tags = MappingProxyType(tags)
    machine.fallback_openings = MappingProxyType(fallback_openings)
    machine.abort_reason = abort_reason
    machine._stage_certificates = certificates
    if expected_head is not None:
        if not isinstance(expected_head, bytes) or len(expected_head) != 32:
            raise ProtocolViolation("expected_head must be exactly 32 bytes")
        if machine.head != expected_head:
            raise ProtocolViolation("restored state does not match trusted head")
    return machine


def dumps_machine(machine: SampRoundStateMachine) -> bytes:
    return canonical_json(machine_to_wire(machine))


def loads_machine(
    payload: bytes | str,
    backend: StateMachineBackend,
    *,
    expected_head: bytes | None = None,
) -> SampRoundStateMachine:
    return machine_from_wire(
        strict_loads(payload), backend, expected_head=expected_head
    )
