"""The Sec. 7.3 protocol regression at P1 (s = 9) and its legacy s = 5 option."""

import tempfile
import unittest
from pathlib import Path

from real_threshold import run_protocol_regression as regression
from real_threshold.protocol import challenge_vectors, domain_hash
from real_threshold.state_machine import P1_PROJECTIONS, P1_VERIFICATION_MODULUS


class ProtocolRegressionTest(unittest.TestCase):
    def test_default_profile_is_p1(self):
        self.assertEqual(regression.PROJECTIONS, P1_PROJECTIONS)
        self.assertEqual(regression.PROJECTIONS, 9)
        self.assertEqual(regression.MODULUS, P1_VERIFICATION_MODULUS)
        self.assertEqual(regression.LEGACY_PROJECTIONS, 5)

    def test_one_trial_passes_at_s9_and_at_legacy_s5(self):
        for projections in (9, 5):
            with self.subTest(projections=projections), tempfile.TemporaryDirectory() as scratch:
                trial = regression.run_trial(42000, Path(scratch), projections)
                self.assertTrue(trial["passed"], trial)
                # The forged delta is orthogonal to exactly this many challenges.
                beacon = domain_hash(
                    "SAMP-REGRESSION-LEGACY-PUBLIC", (42000).to_bytes(8, "big")
                )
                challenges = challenge_vectors(
                    beacon, projections, regression.DIMENSION, regression.MODULUS
                )
                delta = trial["orthogonal_delta"]
                self.assertTrue(any(delta))
                for row in challenges:
                    self.assertEqual(
                        sum(a * b for a, b in zip(row, delta)) % regression.MODULUS, 0
                    )

    def test_an_s5_delta_does_not_survive_nine_public_challenges(self):
        beacon = domain_hash("SAMP-REGRESSION-LEGACY-PUBLIC", (42001).to_bytes(8, "big"))
        five = challenge_vectors(beacon, 5, regression.DIMENSION, regression.MODULUS)
        nine = challenge_vectors(beacon, 9, regression.DIMENSION, regression.MODULUS)
        delta = regression.nullspace_vector(five, regression.MODULUS)
        self.assertTrue(
            any(sum(a * b for a, b in zip(row, delta)) % regression.MODULUS for row in nine)
        )


if __name__ == "__main__":
    unittest.main()
