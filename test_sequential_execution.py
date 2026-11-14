import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from sequential import PHASE_FIELDS, _IncrementalAggregator, _floating_state_values
from utils.checkpoint import experiment_signature


def make_args(**overrides):
    values = dict(
        enc=False,
        algorithm='paillier',
        use_threshold=False,
        quan_bits=16,
        quan_alpha=20.0,
        quant_weight_scale=0.5,
        n_clients=2,
        isBatch=True,
        enc_batch_size=16,
        data_dir='',
    )
    values.update(overrides)
    return SimpleNamespace(**values)


class SequentialExecutionTest(unittest.TestCase):
    def test_plaintext_incremental_aggregation_matches_weighted_sum(self):
        args = make_args()
        aggregator = _IncrementalAggregator(args, {}, 3, [0.25, 0.75], epoch=0)
        with tempfile.TemporaryDirectory() as temporary:
            paths = [Path(temporary) / 'a.pt', Path(temporary) / 'b.pt']
            for path in paths:
                torch.save({}, path)
            aggregator.add({'rank': 0, 'payload': [1.0, 2.0, 3.0], '_path': str(paths[0])})
            aggregator.add({'rank': 1, 'payload': [5.0, 6.0, 7.0], '_path': str(paths[1])})
        np.testing.assert_allclose(aggregator.decode(), [4.0, 5.0, 6.0])

    def test_execution_mode_only_changes_signature_when_enabled(self):
        base = SimpleNamespace(algorithm='ckks', sequential_clients=False)
        sequential = SimpleNamespace(algorithm='ckks', sequential_clients=True)
        self.assertNotIn('execution_mode', experiment_signature(base))
        self.assertEqual(experiment_signature(sequential)['execution_mode'], 'sequential_clients_v1')

    def test_phase_schema_separates_measurement_boundaries(self):
        required = {
            'client_crypto_max_seconds', 'client_crypto_sum_seconds',
            'server_homomorphic_aggregate_seconds',
            'server_decrypt_or_combine_seconds', 'paper_agg_time_seconds',
            'online_protocol_seconds', 'round_wall_seconds',
            'partial_decrypt_mode', 'verification_mode',
            'quant_clipped_fraction', 'quantization_rmse',
        }
        self.assertTrue(required.issubset(set(PHASE_FIELDS)))

    def test_quantization_diagnostics_exclude_integer_model_buffers(self):
        model = torch.nn.BatchNorm1d(3)
        model.num_batches_tracked.fill_(97)
        values = _floating_state_values(model, 0.5)

        self.assertEqual(values.size, 12)
        self.assertNotIn(48.5, values.tolist())


if __name__ == '__main__':
    unittest.main()
