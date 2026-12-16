"""Forgeries that fooled the old packed tag check are now rejected.

The FL simulation used to check sum_i tag_i == <PRG(alpha, e), packed mod q_v>
+ beta over the Paillier-packed sums, with the challenge known at upload.
Adding any multiple of q_v to a packed sum left that check unchanged while
changing the unpacked weights.

The FL scripts now follow the state machine (``encryption.samp_verify``):
the combiner unpacks the candidate x*, the challenge seed is derived from x*
after it is fixed, every client answers 9 tags over its own input, and the
verifier applies ``aggregate_projection_check`` (range check plus s = 9 XOF
projections). These tests replay the same forgeries and assert rejection.
"""

import unittest
from types import SimpleNamespace

import numpy as np

from encryption import samp_utils, samp_verify
from real_threshold.protocol import ProtocolViolation

Q = samp_verify.MODULUS
N_CLIENTS = 8
THRESHOLD = 3
QUAN_BITS = 16
QUAN_ALPHA = 20.0
DIMENSION = 1000
ROUND = 3
SETUP = b"forgery-test-setup"


class _PackingOnlyPaillier:
    """Supplies the key size that get_batch_config uses; no encryption here."""

    key_length = 2048

    def get_n(self):
        return 1 << 2047


class PackedTagForgeryTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(7)
        args = SimpleNamespace(
            quan_bits=QUAN_BITS,
            n_clients=N_CLIENTS,
            enc_batch_size=4096,
            quan_alpha=QUAN_ALPHA,
            quant_weight_scale=1.0,
        )
        cipher = _PackingOnlyPaillier()
        packed_by_client, cls.inputs, cls.offsets, shares = [], [], [], []
        for _ in range(N_CLIENTS):
            update = list(rng.normal(0.0, 1.0, DIMENSION) / N_CLIENTS)
            packed, quan_list, slot_bits, batch_size = samp_utils.samp_pack_params(
                update, cipher, args
            )
            offsets = samp_verify.new_offsets()
            packed_by_client.append([int(v) for v in packed])
            cls.inputs.append(samp_utils.samp_client_input(quan_list, QUAN_BITS))
            cls.offsets.append(offsets)
            shares.append(samp_verify.share_offsets(offsets, THRESHOLD, N_CLIENTS))
        cls.slot_bits = slot_bits
        cls.batch_size = batch_size
        cls.honest = [sum(column) for column in zip(*packed_by_client)]
        summed = {
            holder: samp_verify.sum_vectors(share[holder] for share in shares)
            for holder in range(THRESHOLD)
        }
        cls.aggregate_offsets = samp_verify.aggregate_offsets(summed, THRESHOLD)

    def unpack(self, packed_sums):
        return samp_utils.samp_unpack_signed(
            packed_sums, self.slot_bits, self.batch_size, DIMENSION, QUAN_BITS, N_CLIENTS
        )

    def verify(self, packed_sums):
        """Client view: unpack, derive the seed, collect honest tags, check."""
        candidate = self.unpack(packed_sums)  # ValueError: decoding range check
        seed = samp_verify.challenge_seed(SETUP, ROUND, candidate)
        tags = [
            samp_verify.client_tags(own, seed, offsets)
            for own, offsets in zip(self.inputs, self.offsets)
        ]
        samp_verify.verify_candidate(
            candidate,
            contributor_count=N_CLIENTS,
            signed_bits=QUAN_BITS,
            seed=seed,
            offsets=self.aggregate_offsets,
            tag_sums=samp_verify.sum_vectors(tags),
        )
        return candidate

    def assertRejected(self, packed_sums):
        with self.assertRaises((ProtocolViolation, ValueError)):
            self.verify(packed_sums)

    def test_honest_aggregate_is_accepted(self):
        candidate = self.verify(self.honest)
        self.assertEqual(candidate, [sum(column) for column in zip(*self.inputs)])

    def test_plain_change_is_rejected(self):
        tampered = list(self.honest)
        tampered[0] += 1
        self.assertRejected(tampered)

    def test_adding_q_to_a_packed_sum_is_rejected(self):
        forged = list(self.honest)
        forged[0] += Q
        # The forgery does change the unpacked aggregate ...
        self.assertNotEqual(self.unpack(forged), self.unpack(self.honest))
        # ... and the state-machine check rejects it.
        self.assertRejected(forged)

    def test_slot_aligned_multiple_of_q_is_rejected(self):
        # D = c * (2^(31 * slot_bits) - 1) = 0 (mod q) moves c steps between two
        # coordinates; it decodes without a range error.
        self.assertEqual(self.slot_bits, 22)
        c = 1000
        forged = list(self.honest)
        forged[1] += c * ((1 << (31 * self.slot_bits)) - 1)
        moved = np.flatnonzero(
            np.asarray(self.unpack(forged)) != np.asarray(self.unpack(self.honest))
        )
        self.assertEqual(len(moved), 2)
        self.assertRejected(forged)

    def test_bfv_coordinate_plus_q_is_rejected_by_the_range_check(self):
        candidate = [sum(column) for column in zip(*self.inputs)]
        forged = list(candidate)
        forged[5] += Q
        seed = samp_verify.challenge_seed(SETUP, ROUND, forged)
        tags = [
            samp_verify.client_tags(own, seed, offsets)
            for own, offsets in zip(self.inputs, self.offsets)
        ]
        with self.assertRaisesRegex(ProtocolViolation, "outside the public aggregate range"):
            samp_verify.verify_candidate(
                forged,
                contributor_count=N_CLIENTS,
                signed_bits=QUAN_BITS,
                seed=seed,
                offsets=self.aggregate_offsets,
                tag_sums=samp_verify.sum_vectors(tags),
            )

    def test_known_challenge_does_not_help_after_candidate_fixing(self):
        # Even a forger who knows the challenges for the honest candidate cannot
        # reuse them: the seed is derived from the forged candidate itself.
        honest = self.unpack(self.honest)
        forged = list(honest)
        forged[0] += 1
        forged[1] -= 1
        self.assertNotEqual(
            samp_verify.challenge_seed(SETUP, ROUND, honest),
            samp_verify.challenge_seed(SETUP, ROUND, forged),
        )


if __name__ == "__main__":
    unittest.main()
