"""Segment timing: BatchCrypt (paillier_enc/paillier_dec) vs SAMP-Paillier paths.

Run from the repository root with PYTHONPATH=. and the training interpreter:

    PYTHONPATH=. python benchmarks/paillier_baseline/bench_execution_model.py \
        --d 44426 --reps 2 --start spawn      # main.py's start method
    ... --start fork                          # same code, no spawn startup

Per call it times: an empty 4-worker Pool's lifecycle; BatchCrypt
encryption/decryption as main.py runs them (paillier_enc / paillier_dec:
4-process Pool when > 4 ciphertexts); SAMP-Paillier's sequential
encryption/decryption of the same packed batches; and per-ciphertext costs in
one process (decrypt with the precomputed key vs ``_static_decrypt``, which
rebuilds the private key, and encrypt via the method vs ``_static_encrypt``).
Top-level imports mirror main.py so spawn children re-import the same modules.
Diagnostic only; not a paper number. The 4-process Pool path it diagnosed was
removed after commit f81ce35: paillier_enc / paillier_dec now run sequentially
with the precomputed key, so on later commits the BatchCrypt and SAMP-Paillier
rows measure the same execution model (the Pool and _static_* rows remain as
reference measurements).
"""
import argparse, json, statistics, sys, time
import torch, tenseal as ts  # noqa: F401  (as main.py)
import torch.multiprocessing as mp
import numpy as np
from types import SimpleNamespace
from multiprocessing import Pool
from encryption.paillier import (PaillierCipher, paillier_enc, paillier_dec,
                                 _static_decrypt, _static_encrypt)
from encryption import samp_utils


def _noop(x):
    return x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--d', type=int, default=44426)
    ap.add_argument('--start', default='spawn')
    ap.add_argument('--reps', type=int, default=2)
    a = ap.parse_args()
    mp.set_start_method(a.start, force=True)
    args = SimpleNamespace(quan_bits=16, quan_alpha=5.0, isBatch=True, isSpars='full',
                           n_clients=8, enc_batch_size=4096, quant_weight_scale=1.0)
    cipher = PaillierCipher(); cipher.generate_key(n_length=2048)
    rng = np.random.default_rng(0)
    params = (rng.standard_normal(a.d) * 0.01).tolist()
    out = {'d': a.d, 'start_method': a.start, 'runs': []}
    for rep in range(a.reps):
        r = {}
        # Pool lifecycle alone, as paillier_enc/dec use it (4 workers).
        t = time.perf_counter(); pool = Pool(4); pool.starmap(_noop, [(i,) for i in range(4)])
        pool.close(); pool.join(); r['pool4_lifecycle_s'] = time.perf_counter() - t
        # BatchCrypt encryption (parallel when > 4 ciphertexts).
        cts, tm = paillier_enc(params, cipher, args, return_timing=True)
        r['bc_encode_s'], r['bc_encrypt_s'] = tm['encode_seconds'], tm['encrypt_seconds']
        r['ciphertexts'] = len(cts)
        # SAMP-Paillier encryption (sequential).
        t = time.perf_counter(); packed, *_ = samp_utils.samp_pack_params(params, cipher, args)
        r['samp_encode_s'] = time.perf_counter() - t
        t = time.perf_counter(); scts = samp_utils.samp_encrypt_packed(packed, cipher)
        r['samp_encrypt_s'] = time.perf_counter() - t
        # Decryption of the 1-client "sum" (same count of ciphertexts).
        _, tm = paillier_dec(cts, cipher, a.d, args, return_timing=True)
        r['bc_decrypt_s'], r['bc_decode_s'] = tm['decrypt_seconds'], tm['decode_seconds']
        t = time.perf_counter(); samp_utils.samp_decrypt_packed(scts, cipher)
        r['samp_decrypt_s'] = time.perf_counter() - t
        # Per-ciphertext costs in this process (sequential, 50 ciphertexts).
        n = cipher.public_key.get_n(); p, q = cipher.privacy_key.get_p_q(); sub = cts[:50]
        t = time.perf_counter(); [cipher.privacy_key.decrypt(c) for c in sub]
        r['dec_precomputed_key_ms'] = 1000 * (time.perf_counter() - t) / len(sub)
        t = time.perf_counter(); [_static_decrypt(c, n, p, q) for c in sub]
        r['dec_static_rebuilds_key_ms'] = 1000 * (time.perf_counter() - t) / len(sub)
        t = time.perf_counter(); [cipher.encrypt(int(v)) for v in packed[:50]]
        r['enc_method_ms'] = 1000 * (time.perf_counter() - t) / 50
        t = time.perf_counter(); [_static_encrypt(int(v), n) for v in packed[:50]]
        r['enc_static_ms'] = 1000 * (time.perf_counter() - t) / 50
        out['runs'].append(r)
        print(json.dumps(r), flush=True)
    print(json.dumps(out))


if __name__ == '__main__':
    main()
