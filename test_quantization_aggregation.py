"""Regression tests for weighted q16 aggregation used by T-BFV/BatchCrypt."""

import unittest

import numpy as np

from encryption.quantize import (
    batch_padding,
    packed_slot_bits,
    quantize,
    unbatching_padding,
    unquantize,
    quantize_signed,
    unquantize_signed,
    encode_paillier_biased,
    decode_paillier_biased_aggregate,
    quantize_paillier_biased,
    quantization_diagnostics,
    unquantize_paillier_biased_aggregate,
)


class WeightedAggregationQuantizationTest(unittest.TestCase):
    bits = 16
    alpha = 20.0
    clients = 8

    def test_quantization_diagnostics_reports_clipping_and_error(self):
        values = np.array([-2.0, -1.0, 0.0, 0.5, 2.0])
        result = quantization_diagnostics(values, 8, alpha=1.0)

        self.assertEqual(result['total_values'], 5)
        self.assertEqual(result['clipped_values'], 2)
        self.assertAlmostEqual(result['clipped_fraction'], 0.4)
        self.assertAlmostEqual(result['effective_alpha'], 1.0)
        self.assertAlmostEqual(result['max_abs_over_alpha'], 2.0)
        self.assertGreater(result['quantization_rmse'], 0.0)

    def test_quantization_diagnostics_uses_weighted_boundary(self):
        result = quantization_diagnostics(
            np.array([-0.51, -0.5, 0.5, 0.51]),
            16,
            alpha=4.0,
            aggregation_weight=0.125,
        )

        self.assertEqual(result['clipped_values'], 2)
        self.assertAlmostEqual(result['effective_alpha'], 0.5)

    def _encoded_sum(self, values, weights):
        scale = max(weights)
        encoded = [
            quantize(
                np.asarray(value) * weight,
                self.bits,
                self.clients,
                self.alpha,
                aggregation_weight=scale,
            )
            for value, weight in zip(values, weights)
        ]
        return np.sum(np.asarray(encoded, dtype=object), axis=0)

    def test_equal_weight_resolution_is_not_degraded_by_client_count(self):
        # This small value became zero with the old alpha*n scale.
        values = [np.array([0.001, -0.001, 0.015, -0.015])] * self.clients
        weights = [1.0 / self.clients] * self.clients
        decoded = unquantize(
            self._encoded_sum(values, weights), self.bits, self.clients, self.alpha,
            aggregation_weight=max(weights),
        )
        expected = np.average(values, axis=0, weights=weights)
        np.testing.assert_allclose(decoded, expected, atol=self.alpha / (2 ** 15 - 1))
        self.assertNotEqual(decoded[0], 0.0)
        self.assertNotEqual(decoded[1], 0.0)

    def test_nonuniform_fedavg_weights(self):
        rng = np.random.default_rng(20260812)
        values = rng.uniform(-1.0, 1.0, size=(self.clients, 257))
        raw_weights = np.arange(1, self.clients + 1, dtype=float)
        weights = raw_weights / raw_weights.sum()
        decoded = unquantize(
            self._encoded_sum(values, weights), self.bits, self.clients, self.alpha,
            aggregation_weight=max(weights),
        )
        expected = np.average(values, axis=0, weights=weights)
        # At most one rounding error per client can accumulate.
        step = self.alpha / (2 ** 15 - 1)
        np.testing.assert_allclose(decoded, expected, atol=self.clients * step / 2 + 1e-5)

    def test_batchcrypt_pack_sum_unpack_preserves_slots(self):
        rng = np.random.default_rng(7)
        values = rng.uniform(-2.0, 2.0, size=(self.clients, 113))
        weights = np.full(self.clients, 1.0 / self.clients)
        slot_bits = packed_slot_bits(self.bits, self.clients)
        batch_size = 11
        packed = [
            batch_padding(
                quantize(
                    value * weight, self.bits, self.clients, self.alpha,
                    aggregation_weight=max(weights),
                ),
                max_bits=4096,
                slot_bits=slot_bits,
                batch_size=batch_size,
            )
            for value, weight in zip(values, weights)
        ]
        packed_sum = np.sum(np.asarray(packed, dtype=object), axis=0)
        unpacked = unbatching_padding(packed_sum, slot_bits, batch_size)[: values.shape[1]]
        decoded = unquantize(
            unpacked, self.bits, self.clients, self.alpha,
            aggregation_weight=max(weights),
        )
        expected = np.average(values, axis=0, weights=weights)
        step = self.alpha / (2 ** 15 - 1)
        np.testing.assert_allclose(decoded, expected, atol=self.clients * step / 2 + 1e-5)

    def test_tbfv_centered_plaintext_recovery(self):
        values = np.tile(np.array([0.25, -0.25, 0.001, -0.001]), (self.clients, 1))
        weights = np.full(self.clients, 1.0 / self.clients)
        encoded_sum = np.sum(
            [
                quantize_signed(
                    value * weight, self.bits, self.alpha,
                    aggregation_weight=max(weights),
                )
                for value, weight in zip(values, weights)
            ],
            axis=0,
        )
        plain_modulus = 1032193
        # TenSEAL exposes residues above p/2 as negative centered values.
        centered = np.array(
            [x - plain_modulus if x > plain_modulus // 2 else x for x in encoded_sum],
            dtype=object,
        )
        decoded = unquantize_signed(
            centered, self.bits, self.alpha,
            aggregation_weight=max(weights),
        )
        np.testing.assert_allclose(
            decoded,
            values[0],
            atol=self.alpha / (2 ** 15 - 1),
        )

    def test_negative_half_steps_round_symmetrically(self):
        scale = (2 ** (self.bits - 1) - 1) / (self.alpha / self.clients)
        half_step = 0.5 / scale
        encoded = quantize_signed(
            [-half_step, half_step], self.bits, self.alpha,
            aggregation_weight=1.0 / self.clients,
        )
        np.testing.assert_array_equal(encoded, [-1, 1])

    def test_packed_extremes_do_not_carry_between_slots(self):
        slot_bits = packed_slot_bits(self.bits, self.clients)
        weights = np.full(self.clients, 1.0 / self.clients)
        values = np.tile(np.array([-self.alpha, self.alpha]), (self.clients, 1))
        packed = [
            batch_padding(
                quantize(
                    value * weight, self.bits, self.clients, self.alpha,
                    aggregation_weight=max(weights),
                ),
                max_bits=4096, slot_bits=slot_bits, batch_size=2,
            )
            for value, weight in zip(values, weights)
        ]
        unpacked = unbatching_padding(
            np.sum(np.asarray(packed, dtype=object), axis=0), slot_bits, 2
        )[:2]
        decoded = unquantize(
            unpacked, self.bits, self.clients, self.alpha,
            aggregation_weight=max(weights),
        )
        np.testing.assert_allclose(decoded, [-self.alpha, self.alpha], atol=1e-5)

    def test_paillier_raw_slot_depends_only_on_allowed_sum(self):
        first = np.array([1, -1] + [0] * (self.clients - 2), dtype=object)
        second = np.zeros(self.clients, dtype=object)
        first_raw = sum(encode_paillier_biased(first, self.bits))
        second_raw = sum(encode_paillier_biased(second, self.bits))
        self.assertEqual(first_raw, second_raw)
        self.assertEqual(
            int(decode_paillier_biased_aggregate([first_raw], self.bits, self.clients)[0]),
            0,
        )

    def test_paillier_biased_quantization_round_trip(self):
        rng = np.random.default_rng(20260929)
        values = rng.uniform(-2.0, 2.0, size=(self.clients, 113))
        weights = np.full(self.clients, 1.0 / self.clients)
        encoded_sum = np.sum(
            [
                quantize_paillier_biased(
                    value * weight,
                    self.bits,
                    self.clients,
                    self.alpha,
                    aggregation_weight=max(weights),
                )
                for value, weight in zip(values, weights)
            ],
            axis=0,
        )
        decoded = unquantize_paillier_biased_aggregate(
            encoded_sum,
            self.bits,
            self.clients,
            self.alpha,
            aggregation_weight=max(weights),
        )
        expected = np.average(values, axis=0, weights=weights)
        step = self.alpha / (2 ** 15 - 1)
        np.testing.assert_allclose(decoded, expected, atol=self.clients * step / 2 + 1e-5)


if __name__ == "__main__":
    unittest.main()
