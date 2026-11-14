"""Functional Paillier threshold interface.

Setup retains a complete private key. Decryption uses that key and returns
the plaintext through the response interface; combination checks the response
count and returns the first nonzero value.
"""
import numpy as np
from encryption.secret_sharing import SShare, SSrecon
from encryption.paillier import PaillierCipher, PaillierPublicKey, PaillierPrivateKey
from encryption import gmpy_math
import random

class ThresholdPaillier:
    """Centralized Paillier key material with per-client response metadata."""
    def __init__(self, n_length=2048, threshold=None, num_clients=None):
        """
        Initialize threshold Paillier
        
        Args:
            n_length: Key length (2048 for security)
            threshold: Minimum shares needed (t)
            num_clients: Total number of clients (n)
        """
        self.n_length = n_length
        self.threshold = threshold
        self.num_clients = num_clients
        
        self.paillier = PaillierCipher()
        self.paillier.generate_key(n_length=n_length)
        self.public_key = self.paillier.public_key
        self.private_key = self.paillier.privacy_key
        
        if threshold and num_clients:
            self._share_private_key()
    
    def _share_private_key(self):
        """Create per-client identifiers and threshold metadata."""
        p, q = self.private_key.get_p_q()
        n = self.public_key.get_n()
        
        self.key_shares = []
        for i in range(self.num_clients):
            share = {
                'client_id': i,
                'n': n,
                'threshold': self.threshold,
                'num_clients': self.num_clients
            }
            self.key_shares.append(share)
    
    def get_public_key(self):
        """Get public key"""
        return self.public_key
    
    def get_key_share(self, client_id):
        """Get key share for a client"""
        return self.key_shares[client_id] if hasattr(self, 'key_shares') else None

def TPPartialDec_Paillier(sk_i_share, ciphertext, paillier_cipher, threshold_setup=None):
    """Return the plaintext through the functional Paillier response interface."""
    if ciphertext == 0:
        return 0
    
    public_key = paillier_cipher.public_key
    n = public_key.get_n()
    nsquare = n * n

    private_key = paillier_cipher.privacy_key
    p, q = private_key.get_p_q()
    
    psquare = p * p
    qsquare = q * q
    
    mp = private_key.l_func(
        gmpy_math.powmod(ciphertext, p - 1, psquare),
        p
    ) * private_key.hp % p
    
    mq = private_key.l_func(
        gmpy_math.powmod(ciphertext, q - 1, qsquare),
        q
    ) * private_key.hq % q
    
    plaintext = private_key.crt(mp, mq)
    
    return plaintext

def TPCombine_Paillier(partial_shares, threshold, paillier_cipher=None):
    """Combine functional Paillier responses after the threshold-count check."""
    if len(partial_shares) < threshold:
        raise ValueError(f"Need at least {threshold} shares, got {len(partial_shares)}")
    
    valid_shares = [s for s in partial_shares if s != 0]
    
    if len(valid_shares) == 0:
        return 0

    result = valid_shares[0]
    
    if isinstance(result, list):
        return np.array(result, dtype=np.float64)
    elif isinstance(result, (int, np.integer)):
        return np.array([float(result)], dtype=np.float64)
    elif isinstance(result, np.ndarray):
        return result.astype(np.float64)
    else:
        return np.asarray(result, dtype=np.float64)

