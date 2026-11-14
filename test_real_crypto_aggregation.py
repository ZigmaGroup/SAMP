import unittest
from types import SimpleNamespace

import numpy as np
import tenseal as ts
import torch

from client import params_tolist, params_tomodel
from encryption.bfv import bfv_dec, bfv_enc
from encryption.paillier import PaillierCipher, paillier_dec, paillier_enc
from encryption.samp_utils import compute_tag_packed


def make_args(algorithm, clients=4):
    return SimpleNamespace(
        algorithm=algorithm,
        isBatch=True,
        isSpars='full',
        quan_bits=16,
        quan_alpha=20.0,
        quant_weight_scale=1.0 / clients,
        n_clients=clients,
        enc_batch_size=32,
        topk=0.2,
    )


class RealCryptoAggregationTest(unittest.TestCase):
    clients = 4

    def setUp(self):
        rng = np.random.default_rng(20260812)
        self.values = rng.uniform(-1.0, 1.0, size=(self.clients, 12))
        self.expected = np.mean(self.values, axis=0)

    def test_real_paillier_homomorphic_sum(self):
        args = make_args('paillier', self.clients)
        cipher = PaillierCipher()
        cipher.generate_key(n_length=512)
        encrypted = [
            paillier_enc((row / self.clients).tolist(), cipher, args)
            for row in self.values
        ]
        modulus = cipher.get_n() ** 2
        aggregate = list(encrypted[0])
        for client_cipher in encrypted[1:]:
            aggregate = [
                (left * right) % modulus
                for left, right in zip(aggregate, client_cipher)
            ]
        decoded = paillier_dec(aggregate, cipher, self.values.shape[1], args)
        step = args.quan_alpha / (2 ** 15 - 1)
        np.testing.assert_allclose(decoded, self.expected, atol=self.clients * step / 2 + 1e-5)

    def test_real_bfv_homomorphic_sum(self):
        args = make_args('bfv', self.clients)
        args.enc_batch_size = 16
        context = ts.context(
            ts.SCHEME_TYPE.BFV, poly_modulus_degree=4096,
            plain_modulus=1032193,
        )
        secret_key = context.secret_key()
        encrypted = [
            bfv_enc((row / self.clients).tolist(), context, args)
            for row in self.values
        ]
        aggregate = list(encrypted[0])
        for client_cipher in encrypted[1:]:
            for index, payload in enumerate(client_cipher):
                left = ts.BFVVector.load(context, aggregate[index])
                left += ts.BFVVector.load(context, payload)
                aggregate[index] = left.serialize()
        decoded = bfv_dec(
            aggregate, context, secret_key, True, args.quan_bits,
            args.n_clients, batch_size=args.enc_batch_size,
            alpha=args.quan_alpha, aggregation_weight=args.quant_weight_scale,
        )[: self.values.shape[1]]
        step = args.quan_alpha / (2 ** 15 - 1)
        np.testing.assert_allclose(decoded, self.expected, atol=self.clients * step / 2 + 1e-5)

    def test_phase_timing_preserves_crypto_results(self):
        paillier_args = make_args('paillier', self.clients)
        cipher = PaillierCipher()
        cipher.generate_key(n_length=512)
        encrypted, enc_timing = paillier_enc(
            (self.values[0] / self.clients).tolist(), cipher, paillier_args,
            return_timing=True,
        )
        decoded, dec_timing = paillier_dec(
            encrypted, cipher, self.values.shape[1], paillier_args,
            return_timing=True,
        )
        self.assertEqual(len(decoded), self.values.shape[1])
        for value in list(enc_timing.values()) + list(dec_timing.values()):
            self.assertGreaterEqual(value, 0.0)

        bfv_args = make_args('bfv', self.clients)
        bfv_args.enc_batch_size = 16
        context = ts.context(
            ts.SCHEME_TYPE.BFV, poly_modulus_degree=4096,
            plain_modulus=1032193,
        )
        encrypted, enc_timing = bfv_enc(
            (self.values[0] / self.clients).tolist(), context, bfv_args,
            return_timing=True,
        )
        decoded, dec_timing = bfv_dec(
            encrypted, context, context.secret_key(), True, bfv_args.quan_bits,
            bfv_args.n_clients, batch_size=bfv_args.enc_batch_size,
            alpha=bfv_args.quan_alpha,
            aggregation_weight=bfv_args.quant_weight_scale,
            return_timing=True,
        )
        self.assertEqual(len(decoded[:self.values.shape[1]]), self.values.shape[1])
        for value in list(enc_timing.values()) + list(dec_timing.values()):
            self.assertGreaterEqual(value, 0.0)

    def test_packed_tag_rejects_tampering(self):
        packed = [np.array([101, 202], dtype=object), np.array([303, 404], dtype=object)]
        alpha = b'test-public-seed'
        epoch = 7
        betas = [17, 29]
        tags = [
            compute_tag_packed(value, alpha, epoch, beta)[0]
            for value, beta in zip(packed, betas)
        ]
        modulus = 2147483647
        aggregate = np.sum(np.asarray(packed, dtype=object), axis=0)
        beta = sum(betas) % modulus
        expected = compute_tag_packed(aggregate, alpha, epoch, beta)[0]
        self.assertEqual(sum(tags) % modulus, expected)
        aggregate[0] += 1
        tampered = compute_tag_packed(aggregate, alpha, epoch, beta)[0]
        self.assertNotEqual(sum(tags) % modulus, tampered)

    def test_batchnorm_integer_buffer_is_preserved(self):
        model = torch.nn.BatchNorm1d(3)
        model.num_batches_tracked.fill_(7)
        local, counts, shapes = params_tolist(model)
        candidate = [0.0] * len(local)
        params_tomodel(model, candidate, counts, shapes, make_args('paillier'), local)
        self.assertEqual(model.num_batches_tracked.item(), 7)


if __name__ == '__main__':
    unittest.main()
