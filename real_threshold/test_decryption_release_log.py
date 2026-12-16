"""Key-holder release rule: one sum per round, one release per (round, S), capped."""

from __future__ import annotations

import hashlib
import json

import pytest

from real_threshold.decryption_release_log import DecryptionReleaseLog
from real_threshold.protocol import ProtocolViolation


def digest(label: str) -> bytes:
    return hashlib.sha256(label.encode()).digest()


C = digest("aggregate")


def test_one_release_per_round_and_set_with_replay(tmp_path):
    log = DecryptionReleaseLog(tmp_path / "log.json")
    assert log.record(3, C, ["p0", "p1"], digest("tau-01")) is False
    assert log.record(3, C, ["p0", "p1"], digest("tau-01")) is True  # replay
    with pytest.raises(ProtocolViolation, match="at most once per"):
        log.record(3, C, ["p0", "p1"], digest("tau-01-other-head"))
    # Another round is independent.
    assert log.record(4, digest("other"), ["p0", "p1"], digest("tau-4")) is False


def test_refixed_sets_are_allowed_for_the_same_sum_up_to_the_cap(tmp_path):
    log = DecryptionReleaseLog(tmp_path / "log.json")
    log.record(3, C, ["p0", "p1"], digest("a"))
    log.record(3, C, ["p1", "p2"], digest("b"))
    log.record(3, C, ["p0", "p2"], digest("c"))
    assert log.releases(3) == 3
    with pytest.raises(ProtocolViolation, match="re-fix limit"):
        log.record(3, C, ["p0", "p1", "p2"], digest("d"))


def test_a_different_sum_in_the_round_is_refused(tmp_path):
    log = DecryptionReleaseLog(tmp_path / "log.json")
    log.record(3, C, ["p0", "p1"], digest("a"))
    with pytest.raises(ProtocolViolation, match="only one sum per round"):
        log.record(3, digest("another aggregate"), ["p1", "p2"], digest("b"))
    with pytest.raises(ProtocolViolation, match="only one sum per round"):
        log.record(3, digest("another aggregate"), ["p0", "p1"], digest("a"))


def test_rules_survive_a_restart(tmp_path):
    path = tmp_path / "log.json"
    first = DecryptionReleaseLog(path)
    first.record(3, C, ["p0", "p1"], digest("a"))
    first.record(3, C, ["p1", "p2"], digest("b"))
    assert oct(path.stat().st_mode & 0o777) == "0o600"
    restarted = DecryptionReleaseLog(path)
    assert restarted.record(3, C, ["p1", "p2"], digest("b")) is True
    with pytest.raises(ProtocolViolation, match="at most once per"):
        restarted.record(3, C, ["p0", "p1"], digest("x"))
    with pytest.raises(ProtocolViolation, match="only one sum"):
        restarted.record(3, digest("other"), ["p0", "p2"], digest("y"))
    restarted.record(3, C, ["p0", "p2"], digest("c"))
    with pytest.raises(ProtocolViolation, match="re-fix limit"):
        DecryptionReleaseLog(path).record(3, C, ["p0", "p1", "p2"], digest("d"))


def test_cap_is_configurable_and_zero_means_no_refix(tmp_path):
    log = DecryptionReleaseLog(tmp_path / "log.json", max_refixes=0)
    log.record(1, C, ["p0", "p1"], digest("a"))
    with pytest.raises(ProtocolViolation, match="re-fix limit"):
        log.record(1, C, ["p1", "p2"], digest("b"))
    with pytest.raises(ValueError):
        DecryptionReleaseLog(tmp_path / "other.json", max_refixes=-1)


@pytest.mark.parametrize(
    "content",
    [
        b"not json",
        json.dumps({"schema": "other", "rounds": {}}).encode(),
        json.dumps(
            {"schema": DecryptionReleaseLog.SCHEMA, "rounds": {"x": {}}}
        ).encode(),
        json.dumps(
            {
                "schema": DecryptionReleaseLog.SCHEMA,
                "rounds": {"1": {"aggregate": "00" * 32, "releases": {}}},
            }
        ).encode(),
    ],
)
def test_corrupt_log_is_rejected(tmp_path, content):
    path = tmp_path / "log.json"
    path.write_bytes(content)
    with pytest.raises(ProtocolViolation):
        DecryptionReleaseLog(path)


def test_digest_lengths_are_checked(tmp_path):
    log = DecryptionReleaseLog(tmp_path / "log.json")
    with pytest.raises(ProtocolViolation, match="32 bytes"):
        log.record(1, b"short", ["p0"], digest("a"))
    with pytest.raises(ProtocolViolation, match="32 bytes"):
        log.record(1, C, ["p0"], b"short")


def test_lookups_used_by_the_release_endpoints(tmp_path):
    log = DecryptionReleaseLog(tmp_path / "log.json")
    assert log.round_count == 0 and log.aggregate(3) is None
    assert not log.has_release(3, ["p0", "p1"])
    log.record(3, C, ["p0", "p1"], digest("a"))
    assert log.round_count == 1 and log.aggregate(3) == C
    assert log.has_release(3, ["p0", "p1"])
    assert not log.has_release(3, ["p0", "p2"]) and not log.has_release(4, ["p0", "p1"])
