"""Durable key-holder record of partial-decryption releases per round.

A key holder writes and fsyncs an entry before its partial decryption leaves
the holder, and refuses, also after a restart:

* a second sum for the round (the aggregate digest is fixed by the first
  release; re-fixing S never changes the sum);
* a second authorization for the same (round, S): at most one release per
  holder per (round, S);
* more distinct decryption sets than ``1 + MAX_DECRYPTION_SET_REFIXES``.

Re-releasing the recorded (round, S, authorization) is allowed (the holder
returns its cached partial). Every distinct S released counts toward the
statistical leakage budget of the round's sum.

A holder keeps one log for its Shamir share, shared by both of its release
endpoints (``/partial-decrypt`` and ``/sm-partial-decrypt``), so the rules
hold across them. The sum is identified by
``domain_hash("SAMP-AGGREGATE-CIPHERTEXT", c)`` on both endpoints.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path
from typing import Sequence

from real_threshold.protocol import ProtocolViolation
from real_threshold.state_machine import MAX_DECRYPTION_SET_REFIXES

_DIGEST_HEX = re.compile(r"[0-9a-f]{64}")


def decryption_set_key(decryption_set: Sequence[str]) -> str:
    return hashlib.sha256(
        json.dumps(list(decryption_set), separators=(",", ":")).encode("utf-8")
    ).hexdigest()


class DecryptionReleaseLog:
    SCHEMA = "samp-decryption-release-log-v1"

    def __init__(self, path: Path | str, max_refixes: int = MAX_DECRYPTION_SET_REFIXES):
        if not isinstance(max_refixes, int) or max_refixes < 0:
            raise ValueError("max_refixes must be a non-negative integer")
        self.path = Path(path)
        self.max_sets = 1 + max_refixes
        self._rounds = self._load()

    def _load(self) -> dict[str, dict]:
        if not self.path.exists():
            return {}
        try:
            value = json.loads(self.path.read_bytes().decode("ascii"))
        except (UnicodeDecodeError, ValueError) as error:
            raise ProtocolViolation("corrupt decryption-release log") from error
        if (
            not isinstance(value, dict)
            or set(value) != {"schema", "rounds"}
            or value["schema"] != self.SCHEMA
            or not isinstance(value["rounds"], dict)
        ):
            raise ProtocolViolation("invalid decryption-release log")
        for round_key, entry in value["rounds"].items():
            if not (
                isinstance(round_key, str)
                and round_key.isdigit()
                and isinstance(entry, dict)
                and set(entry) == {"aggregate", "releases"}
                and isinstance(entry["aggregate"], str)
                and _DIGEST_HEX.fullmatch(entry["aggregate"])
                and isinstance(entry["releases"], dict)
                and 1 <= len(entry["releases"]) <= self.max_sets
                and all(
                    isinstance(key, str)
                    and _DIGEST_HEX.fullmatch(key)
                    and isinstance(item, str)
                    and _DIGEST_HEX.fullmatch(item)
                    for key, item in entry["releases"].items()
                )
            ):
                raise ProtocolViolation("invalid decryption-release log entry")
        return value["rounds"]

    @property
    def round_count(self) -> int:
        return len(self._rounds)

    def releases(self, round_id: int) -> int:
        entry = self._rounds.get(str(round_id))
        return 0 if entry is None else len(entry["releases"])

    def aggregate(self, round_id: int) -> bytes | None:
        """The digest of the round's one sum, or None if nothing was released."""

        entry = self._rounds.get(str(round_id))
        return None if entry is None else bytes.fromhex(entry["aggregate"])

    def has_release(self, round_id: int, decryption_set: Sequence[str]) -> bool:
        entry = self._rounds.get(str(round_id))
        return entry is not None and decryption_set_key(decryption_set) in entry["releases"]

    def record(
        self,
        round_id: int,
        aggregate_digest: bytes,
        decryption_set: Sequence[str],
        authorization: bytes,
    ) -> bool:
        """Record a release; return True if it was already recorded (a replay)."""

        if not isinstance(round_id, int) or round_id < 0:
            raise ProtocolViolation("round must be a non-negative integer")
        for value, name in ((aggregate_digest, "aggregate"), (authorization, "authorization")):
            if not isinstance(value, bytes) or len(value) != 32:
                raise ProtocolViolation(f"{name} digest must be exactly 32 bytes")
        round_key = str(round_id)
        set_key = decryption_set_key(decryption_set)
        entry = self._rounds.get(round_key)
        if entry is not None:
            if entry["aggregate"] != aggregate_digest.hex():
                raise ProtocolViolation("key holder releases for only one sum per round")
            previous = entry["releases"].get(set_key)
            if previous is not None:
                if previous != authorization.hex():
                    raise ProtocolViolation(
                        "key holder releases at most once per (round, decryption set)"
                    )
                return True
            if len(entry["releases"]) >= self.max_sets:
                raise ProtocolViolation("decryption-set re-fix limit reached for this round")
            releases = dict(entry["releases"])
        else:
            releases = {}
        releases[set_key] = authorization.hex()
        rounds = dict(self._rounds)
        rounds[round_key] = {"aggregate": aggregate_digest.hex(), "releases": releases}
        self._write(rounds)
        self._rounds = rounds
        return False

    def _write(self, rounds: dict) -> None:
        payload = json.dumps({"schema": self.SCHEMA, "rounds": rounds}, sort_keys=True)
        temporary = self.path.with_name(self.path.name + ".tmp")
        descriptor = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        try:
            os.write(descriptor, payload.encode("ascii"))
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
        os.replace(temporary, self.path)
        directory = os.open(self.path.parent, os.O_RDONLY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
