"""Strict JSON wire encoding for signed SAMP protocol objects."""

from __future__ import annotations

from typing import Any

from real_threshold.protocol import (
    BeaconCommitment,
    BeaconReveal,
    BoardEntry,
    CiphertextSubmission,
    QuorumCertificate,
    Signature,
)


def signature_to_wire(signature: Signature) -> dict[str, str]:
    return {"signer": signature.signer, "value": signature.value.hex()}


def signature_from_wire(value: Any) -> Signature:
    if not isinstance(value, dict) or set(value) != {"signer", "value"}:
        raise ValueError("invalid signature encoding")
    return Signature(str(value["signer"]), bytes.fromhex(str(value["value"])))


def entry_to_wire(entry: BoardEntry) -> dict[str, Any]:
    return {
        "round_id": entry.round_id,
        "stage": entry.stage,
        "previous_digest": entry.previous_digest.hex(),
        "payload": entry.payload,
    }


def entry_from_wire(value: Any) -> BoardEntry:
    if not isinstance(value, dict) or set(value) != {
        "round_id", "stage", "previous_digest", "payload"
    }:
        raise ValueError("invalid board-entry encoding")
    return BoardEntry(
        int(value["round_id"]),
        str(value["stage"]),
        bytes.fromhex(str(value["previous_digest"])),
        value["payload"],
    )


def qc_to_wire(qc: QuorumCertificate) -> dict[str, Any]:
    return {
        "entry": entry_to_wire(qc.entry),
        "endorsements": [signature_to_wire(item) for item in qc.endorsements],
    }


def qc_from_wire(value: Any) -> QuorumCertificate:
    if not isinstance(value, dict) or set(value) != {"entry", "endorsements"}:
        raise ValueError("invalid quorum-certificate encoding")
    endorsements = value["endorsements"]
    if not isinstance(endorsements, list):
        raise ValueError("invalid endorsement list")
    return QuorumCertificate(
        entry_from_wire(value["entry"]),
        tuple(signature_from_wire(item) for item in endorsements),
    )



def submission_to_wire(submission: CiphertextSubmission) -> dict[str, Any]:
    return {
        "round_id": submission.round_id,
        "client_id": submission.client_id,
        "ciphertext": submission.ciphertext.hex(),
        "signature": signature_to_wire(submission.signature),
    }


def submission_from_wire(value: Any) -> CiphertextSubmission:
    if not isinstance(value, dict) or set(value) != {
        "round_id", "client_id", "ciphertext", "signature"
    }:
        raise ValueError("invalid ciphertext-submission encoding")
    ciphertext = bytes.fromhex(str(value["ciphertext"]))
    if not ciphertext:
        raise ValueError("ciphertext submission is empty")
    return CiphertextSubmission(
        int(value["round_id"]),
        str(value["client_id"]),
        ciphertext,
        signature_from_wire(value["signature"]),
    )

def commitment_from_wire(value: Any) -> BeaconCommitment:
    if not isinstance(value, dict) or set(value) != {"client_id", "commitment", "signature"}:
        raise ValueError("invalid commitment encoding")
    return BeaconCommitment(
        str(value["client_id"]),
        bytes.fromhex(str(value["commitment"])),
        signature_from_wire(value["signature"]),
    )


def reveal_from_wire(value: Any) -> BeaconReveal:
    if not isinstance(value, dict) or set(value) != {"client_id", "seed", "signature"}:
        raise ValueError("invalid reveal encoding")
    return BeaconReveal(
        str(value["client_id"]),
        bytes.fromhex(str(value["seed"])),
        signature_from_wire(value["signature"]),
    )
