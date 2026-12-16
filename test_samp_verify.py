"""Unit tests for encryption.samp_verify, the FL binding of the state machine check."""

import itertools
import unittest

import numpy as np

from encryption import samp_verify
from real_threshold.protocol import ProtocolViolation
from real_threshold.state_machine import projections_mod

Q = samp_verify.MODULUS


class SampVerifyTest(unittest.TestCase):
    def setUp(self):
        self.inputs = [[5, -3, 7, 0], [-2, 9, 1, 4], [8, 8, -8, -1]]
        self.offsets = [samp_verify.new_offsets() for _ in self.inputs]
        self.candidate = [sum(column) for column in zip(*self.inputs)]
        self.seed = samp_verify.challenge_seed(b"setup", 4, self.candidate)

    def tag_sums(self, seed=None):
        seed = self.seed if seed is None else seed
        return samp_verify.sum_vectors(
            samp_verify.client_tags(own, seed, beta)
            for own, beta in zip(self.inputs, self.offsets)
        )

    def check(self, candidate, *, seed=None, tag_sums=None, offsets=None):
        samp_verify.verify_candidate(
            candidate,
            contributor_count=len(self.inputs),
            signed_bits=8,
            seed=self.seed if seed is None else seed,
            offsets=samp_verify.sum_vectors(self.offsets) if offsets is None else offsets,
            tag_sums=self.tag_sums() if tag_sums is None else tag_sums,
        )

    def test_profile_is_p1_with_nine_projections(self):
        self.assertEqual(samp_verify.PROJECTIONS, 9)
        self.assertEqual(Q, 2**31 - 1)
        self.assertGreater(Q**samp_verify.PROJECTIONS, 2**255)
        self.assertEqual(len(samp_verify.new_offsets()), 9)

    def test_any_threshold_holders_reconstruct_the_offsets(self):
        threshold, n_clients = 3, 5
        shares = [samp_verify.share_offsets(beta, threshold, n_clients) for beta in self.offsets]
        expected = samp_verify.sum_vectors(self.offsets)
        for holders in itertools.combinations(range(n_clients), threshold):
            summed = {
                holder: samp_verify.sum_vectors(share[holder] for share in shares)
                for holder in holders
            }
            self.assertEqual(samp_verify.aggregate_offsets(summed, threshold), expected)

    def test_inconsistent_extra_share_is_rejected(self):
        shares = samp_verify.share_offsets(self.offsets[0], 2, 4)
        bad = dict(shares)
        bad[3] = tuple((value + 1) % Q for value in bad[3])
        with self.assertRaises(ProtocolViolation):
            samp_verify.aggregate_offsets(bad, 2)

    def test_tag_is_projection_plus_offset(self):
        own, beta = self.inputs[0], self.offsets[0]
        tags = samp_verify.client_tags(own, self.seed, beta)
        projections = projections_mod(own, self.seed, 9, Q)
        self.assertEqual(tags, tuple((p + b) % Q for p, b in zip(projections, beta)))

    def test_honest_candidate_is_accepted_also_as_numpy(self):
        self.check(self.candidate)
        self.check(np.asarray(self.candidate, dtype=np.int64))

    def test_wrong_tags_offsets_or_seed_are_rejected(self):
        tags = list(self.tag_sums())
        tags[8] = (tags[8] + 1) % Q
        with self.assertRaises(ProtocolViolation):
            self.check(self.candidate, tag_sums=tags)
        offsets = list(samp_verify.sum_vectors(self.offsets))
        offsets[0] = (offsets[0] + 1) % Q
        with self.assertRaises(ProtocolViolation):
            self.check(self.candidate, offsets=offsets)
        other_seed = samp_verify.challenge_seed(b"setup", 5, self.candidate)
        with self.assertRaises(ProtocolViolation):
            self.check(self.candidate, seed=other_seed)

    def test_out_of_range_candidate_is_rejected(self):
        forged = list(self.candidate)
        forged[0] += Q
        with self.assertRaisesRegex(ProtocolViolation, "outside the public aggregate range"):
            self.check(forged)

    def test_seed_binds_setup_round_and_candidate(self):
        seeds = {
            samp_verify.challenge_seed(b"setup", 4, self.candidate),
            samp_verify.challenge_seed(b"other", 4, self.candidate),
            samp_verify.challenge_seed(b"setup", 5, self.candidate),
            samp_verify.challenge_seed(b"setup", 4, [*self.candidate[:-1], self.candidate[-1] + 1]),
            samp_verify.challenge_seed(b"setup", 4, self.candidate[:-1]),
        }
        self.assertEqual(len(seeds), 5)
        self.assertEqual(
            samp_verify.challenge_seed(b"setup", 4, self.candidate),
            samp_verify.challenge_seed(b"setup", 4, np.asarray(self.candidate)),
        )


if __name__ == "__main__":
    unittest.main()
