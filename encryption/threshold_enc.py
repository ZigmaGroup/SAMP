"""Functional CKKS/BFV decryption interfaces and Paillier adapter.

The TenSEAL paths decrypt with a complete secret key and check the number
of responses before returning a decoded value.
"""
import tenseal as ts
import numpy as np
import os
import pickle

def TPPartialDec_CKKS(sk_i, ciphertext_serial, ckks_ctx):
    """Decrypt a CKKS ciphertext with the supplied secret key and serialize its plaintext."""
    cipher = ts.CKKSVector.load(ckks_ctx, ciphertext_serial)

    plain = cipher.decrypt(sk_i)
    
    return pickle.dumps(plain)

def TPCombine_CKKS(partial_shares, ckks_ctx, threshold):
    """Check the response count and return the first decoded plaintext."""
    if len(partial_shares) < threshold:
        raise ValueError(f"Need at least {threshold} shares, got {len(partial_shares)}")

    first_share = pickle.loads(partial_shares[0])
    return np.array(first_share)

def TPPartialDec_BFV(sk_i, ciphertext_serial, bfv_ctx):
    """Decrypt a BFV ciphertext with the supplied secret key."""
    cipher = ts.BFVVector.load(bfv_ctx, ciphertext_serial)
    plain = cipher.decrypt(sk_i)
    return pickle.dumps(plain)

def TPCombine_BFV(partial_shares, bfv_ctx, threshold):
    """Combine simulated BFV partial decryptions batch by batch."""
    if len(partial_shares) < threshold:
        raise ValueError(f"Need at least {threshold} shares, got {len(partial_shares)}")
    first_client_batches = partial_shares[0]
    if not isinstance(first_client_batches, (list, tuple)):
        first_client_batches = [first_client_batches]
    plaintext = []
    for batch_share in first_client_batches:
        plaintext.extend(pickle.loads(batch_share))
    return np.asarray(plaintext, dtype=np.int64)

def TPPartialDec_Paillier(sk_i_share, ciphertext, paillier_cipher, threshold_setup=None):
    """Return the plaintext through the functional Paillier response interface."""
    from encryption.threshold_paillier import TPPartialDec_Paillier as optimized_partial_dec
    return optimized_partial_dec(sk_i_share, ciphertext, paillier_cipher, threshold_setup)

def TPCombine_Paillier(partial_shares, threshold, paillier_cipher=None):
    """Combine functional Paillier responses after the threshold-count check."""
    from encryption.threshold_paillier import TPCombine_Paillier as optimized_combine
    return optimized_combine(partial_shares, threshold, paillier_cipher)

