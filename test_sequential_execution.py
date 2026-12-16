import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

import tenseal as ts

from encryption.bfv import bfv_dec, bfv_enc
from encryption.quantize import unquantize_signed
from sequential import (
    PHASE_FIELDS,
    _IncrementalAggregator,
    _attach_offset_shares,
    _bfv_client_input,
    _client_secret_path,
    _floating_state_values,
    _runs_samp_check,
)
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

    def _samp_bfv_round(self, temporary, updates, tamper=None):
        """Client steps of one SAMP-BFV round, then the aggregator's decode."""
        context = ts.context(ts.SCHEME_TYPE.BFV, poly_modulus_degree=8192, plain_modulus=1032193)
        for name in ('bfv_ctx', 'bfv_ctx_full'):
            (Path(temporary) / name).write_bytes(context.serialize(save_secret_key=True))
        args = make_args(
            enc=True, algorithm='bfv', use_threshold=True, threshold=2,
            n_clients=len(updates), data_dir=temporary, topk=1.0, isSpars='full',
        )
        kwargs = {'threshold_setup': {'alpha': b'\x07' * 32}}
        aggregator = _IncrementalAggregator(args, kwargs, len(updates[0]), [1.0] * len(updates), epoch=3)
        aggregator.spool = temporary
        ciphertexts = []
        for rank, update in enumerate(updates):
            upload_path = Path(temporary) / 'upload_{}.pt'.format(rank)
            params = list(update)
            upload = {'rank': rank}
            own_input = _bfv_client_input(params, args)
            upload['payload'] = bfv_enc(params, context, args)
            _attach_offset_shares(upload, args, own_input, upload_path, rank)
            if tamper is not None and rank == 0:
                tamper(_client_secret_path(upload_path, rank))
            ciphertexts.append(upload['payload'])
            aggregator.add(upload)
        return args, context, aggregator, ciphertexts

    def test_samp_bfv_runs_the_s9_check_and_matches_plain_bfv_decode(self):
        updates = [
            [0.5, -1.25, 3.0, -9.5, 0.0] * 7,
            [-2.0, 4.5, 0.25, 1.0, -0.75] * 7,
            [1.5, 1.5, -6.0, 2.0, 8.0] * 7,
        ]
        with tempfile.TemporaryDirectory() as temporary:
            args, context, aggregator, _ = self._samp_bfv_round(temporary, updates)
            self.assertTrue(_runs_samp_check(args))
            result = aggregator.decode()
            # Plain BFV decrypt of the same aggregate gives the same floats.
            expected, _ = bfv_dec(
                aggregator.value, context, context.secret_key(), True,
                args.quan_bits, args.n_clients, batch_size=args.enc_batch_size,
                alpha=args.quan_alpha, aggregation_weight=args.quant_weight_scale,
                return_timing=True,
            )
            self.assertEqual(result, expected.tolist()[:len(updates[0])])
            quantized = [_bfv_client_input(list(update), args) for update in updates]
            sums = [sum(column) for column in zip(*quantized)]
            np.testing.assert_allclose(
                result,
                unquantize_signed(sums, args.quan_bits, alpha=args.quan_alpha,
                                  aggregation_weight=args.quant_weight_scale),
            )
            self.assertEqual(aggregator.contributors, [0, 1, 2])
            self.assertEqual(len(aggregator.client_tag_seconds), 3)
            self.assertEqual(
                set(aggregator.member_offset_sum_seconds), set(aggregator.summed_offset_shares)
            )
            self.assertGreater(aggregator.verification_seconds, 0.0)
            self.assertEqual(list(Path(temporary).glob('client_secret_*.pt')), [])

    def test_samp_bfv_rejects_a_client_whose_tags_cover_another_input(self):
        def lie(path):
            state = torch.load(path, weights_only=False)
            state['own_input'][4] += 1
            torch.save(state, path)

        updates = [[0.5, -1.25, 3.0, -9.5, 0.0], [-2.0, 4.5, 0.25, 1.0, -0.75]]
        with tempfile.TemporaryDirectory() as temporary:
            _, _, aggregator, _ = self._samp_bfv_round(temporary, updates, tamper=lie)
            with self.assertRaisesRegex(ValueError, 'Sequential SAMP verification failed'):
                aggregator.decode()

    def test_only_the_two_samp_schemes_run_the_check(self):
        self.assertTrue(_runs_samp_check(make_args(enc=True, algorithm='paillier', use_threshold=True)))
        self.assertTrue(_runs_samp_check(make_args(enc=True, algorithm='bfv', use_threshold=True)))
        self.assertFalse(_runs_samp_check(make_args(enc=True, algorithm='bfv')))
        self.assertFalse(_runs_samp_check(make_args(enc=True, algorithm='ckks', use_threshold=True)))
        self.assertFalse(_runs_samp_check(make_args(algorithm='paillier', use_threshold=True)))

    def test_quantization_diagnostics_exclude_integer_model_buffers(self):
        model = torch.nn.BatchNorm1d(3)
        model.num_batches_tracked.fill_(97)
        values = _floating_state_values(model, 0.5)

        self.assertEqual(values.size, 12)
        self.assertNotIn(48.5, values.tolist())


if __name__ == '__main__':
    unittest.main()
