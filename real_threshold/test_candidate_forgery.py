"""A server cannot shift the unpacked candidate by multiples of q_v.

Counterpart of ``test_packed_tag_forgery.py`` for the state-machine flow:
adding a multiple of q_v to a coordinate is caught by the public range check
at CANDIDATE_FIXED, and moving value between coordinates inside the range is
caught by the s = 9 projection check that ``accept`` evaluates.
"""

from __future__ import annotations

import random

import pytest

from real_threshold.protocol import ProtocolViolation
from real_threshold.state_machine import (
    CandidateRecord,
    SampRoundStateMachine,
    Stage,
    TagRecord,
    aggregate_projection_check,
    candidate_range_bound,
)
from real_threshold.test_state_machine import (
    TestBackend,
    build_until,
    honest_tag_values,
    parameters,
    signed,
)

HONEST = (3, -2, 9)  # the candidate build_until posts, i.e. the true sum
CONTRIBUTORS = ("p0", "p1", "p2")
Q = parameters().verification_modulus


def machine_at_offsets():
    machine = SampRoundStateMachine(parameters(), 7, TestBackend())
    build_until(machine, Stage.AGGREGATE_OFFSETS_FIXED)
    return machine


def post_candidate(machine, vector):
    record = CandidateRecord(
        machine.parameters.setup_epoch_id,
        machine.round_id,
        "server",
        machine.authorization_digest,
        ("p0", "p1"),
        tuple(vector),
        b"",
    )
    machine.fix_candidate(
        signed(record, "server", "SAMP-CANDIDATE-RECORD-V1", machine.backend)
    )


def honest_clients_answer(machine):
    """Tags of honest clients: over their true inputs, whose sum is HONEST."""

    records = []
    for client_id, values in honest_tag_values(
        machine, CONTRIBUTORS, candidate=HONEST
    ).items():
        record = TagRecord(
            machine.parameters.setup_epoch_id,
            machine.round_id,
            client_id,
            machine.candidate_digest,
            machine.beacon_digest,
            values,
            b"valid-tag-proof",
            b"",
        )
        records.append(signed(record, client_id, "SAMP-TAG-RECORD-V1", machine.backend))
    machine.fix_tags(records)


def test_honest_candidate_is_accepted():
    machine = machine_at_offsets()
    post_candidate(machine, HONEST)
    machine.fix_beacon()
    honest_clients_answer(machine)
    machine.accept()
    assert machine.stage is Stage.ACCEPTED


def test_parameters_make_in_range_congruent_candidates_equal():
    epoch = parameters()
    bound = candidate_range_bound(epoch.roster_capacity, epoch.signed_bits)
    assert 2 * bound < epoch.verification_modulus


@pytest.mark.parametrize(
    "shift",
    [
        {0: Q},
        {1: -Q},
        {2: 2 * Q},
        {0: Q, 1: -Q},  # value-preserving mod q_v in every projection
        {0: 7 * Q, 2: -7 * Q},
    ],
)
def test_multiples_of_q_are_rejected_by_the_range_check(shift):
    machine = machine_at_offsets()
    forged = [value + shift.get(index, 0) for index, value in enumerate(HONEST)]
    with pytest.raises(ProtocolViolation, match="outside the public aggregate range"):
        post_candidate(machine, forged)
    assert machine.stage is Stage.AGGREGATE_OFFSETS_FIXED


@pytest.mark.parametrize(
    "forged",
    [
        (3 + 5, -2 - 5, 9),  # move 5 units from coordinate 1 to 0
        (3, -2 + 100, 9 - 100),
        (-3, -2, 9 + 6),
        (3, -2, 10),
    ],
)
def test_moving_value_inside_the_range_is_rejected_by_the_projection_check(forged):
    machine = machine_at_offsets()
    post_candidate(machine, forged)  # passes the range check
    machine.fix_beacon()
    honest_clients_answer(machine)
    with pytest.raises(ProtocolViolation, match="aggregate projection check failed"):
        machine.accept()
    assert machine.stage is Stage.TAGS_FIXED


def test_projection_check_rejects_random_in_range_shifts():
    rng = random.Random(5)
    epoch = parameters()
    bound = candidate_range_bound(3, epoch.signed_bits)
    machine = machine_at_offsets()
    post_candidate(machine, HONEST)
    machine.fix_beacon()
    seed = machine.beacon.output
    betas = machine.aggregate_offsets()
    tags = honest_tag_values(machine, CONTRIBUTORS)
    tag_sums = [sum(item[h] for item in tags.values()) % Q for h in range(len(betas))]
    check = dict(
        contributor_count=3,
        signed_bits=epoch.signed_bits,
        verification_modulus=Q,
        projections=epoch.projections,
        challenge_seed=seed,
        aggregate_offsets=betas,
        tag_sums=tag_sums,
    )
    aggregate_projection_check(candidate=HONEST, **check)
    for _ in range(200):
        forged = [
            max(-bound, min(bound, value + rng.randint(-3, 3))) for value in HONEST
        ]
        if tuple(forged) == HONEST:
            continue
        with pytest.raises(ProtocolViolation, match="projection check failed"):
            aggregate_projection_check(candidate=forged, **check)
    with pytest.raises(ProtocolViolation, match="outside the public aggregate range"):
        aggregate_projection_check(candidate=(HONEST[0] + Q, *HONEST[1:]), **check)
