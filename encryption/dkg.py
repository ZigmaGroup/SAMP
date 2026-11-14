"""Centralized key setup for the functional threshold experiment interfaces.
"""
import random
import tenseal as ts
import os
from encryption.secret_sharing import SShare
from encryption.key_agreement import KeyAgreement
import pickle

def TPSetup(security_param: int, threshold: int, num_clients: int, data_dir: str, algorithm: str = 'ckks'):
    """Initialize centralized keys and per-client metadata for functional experiments."""
    os.makedirs(data_dir, exist_ok=True)
    
    alpha = os.urandom(32)  # 256-bit random seed

    if algorithm == 'ckks':
        ckks_ctx = ts.context(
            ts.SCHEME_TYPE.CKKS,
            poly_modulus_degree=8192,
            coeff_mod_bit_sizes=[60, 40, 40, 60]
        )
        ckks_ctx.global_scale = 2**40
        ckks_ctx.generate_galois_keys()
        
        sk_full = ckks_ctx.secret_key()
        
        sk_bytes = ckks_ctx.serialize(save_secret_key=True)
        
        sk_shares = []
        for i in range(num_clients):
            share_data = {
                'client_id': i,
                'threshold': threshold,
                'total_clients': num_clients
            }
            sk_shares.append(pickle.dumps(share_data))
        
        ckks_ctx.make_context_public()
        pk = ckks_ctx.serialize(save_secret_key=False)
        
        ckks_file = os.path.join(data_dir, 'context_params')
        with open(ckks_file, "wb") as f:
            f.write(pk)
        
        full_ctx_file = os.path.join(data_dir, 'context_params_full')
        with open(full_ctx_file, "wb") as f:
            f.write(ckks_ctx.serialize(save_secret_key=True))
    
    elif algorithm == 'bfv':
        bfv_ctx = ts.context(
            ts.SCHEME_TYPE.BFV,
            poly_modulus_degree=8192,
            plain_modulus=1032193
        )
        sk_full = bfv_ctx.secret_key()
        full_context_bytes = bfv_ctx.serialize(save_secret_key=True)
        
        sk_shares = []
        for i in range(num_clients):
            share_data = {
                'client_id': i,
                'threshold': threshold,
                'total_clients': num_clients
            }
            sk_shares.append(pickle.dumps(share_data))
        
        bfv_ctx.make_context_public()
        pk = bfv_ctx.serialize(save_secret_key=False)
        
        bfv_file = os.path.join(data_dir, 'bfv_ctx')
        with open(bfv_file, "wb") as f:
            f.write(pk)
        
        full_ctx_file = os.path.join(data_dir, 'bfv_ctx_full')
        with open(full_ctx_file, "wb") as f:
            f.write(full_context_bytes)
    
    elif algorithm == 'paillier':
        from encryption.paillier import PaillierCipher
        paillier = PaillierCipher()
        paillier.generate_key(n_length=2048)
        public_key = paillier.get_public_key()
        private_key = paillier.privacy_key
        
        p, q = private_key.get_p_q()
        n = public_key.get_n()
        
        sk_shares = []
        for i in range(num_clients):
            share_data = {
                'client_id': i,
                'threshold': threshold,
                'total_clients': num_clients,
                'n': n
            }
            sk_shares.append(pickle.dumps(share_data))

        pk = public_key
        paillier_public_key = public_key
        paillier_cipher = paillier
    else:
        raise ValueError(f"Unsupported algorithm: {algorithm}")
    
    public_keys = []
    key_agreements = []
    for i in range(num_clients):
        ka = KeyAgreement()
        public_keys.append(ka.get_public_key_bytes())
        key_agreements.append({
            'private_bytes': ka.get_private_key_bytes(),
            'public_bytes': ka.get_public_key_bytes()
        })

    alpha_file = os.path.join(data_dir, 'alpha_seed')
    with open(alpha_file, "wb") as f:
        f.write(alpha)

    return {
        'pk': pk,
        'sk_shares': sk_shares,
        'public_keys': public_keys,
        'key_agreements': key_agreements,
        'alpha': alpha,
        'threshold': threshold,
        'num_clients': num_clients,
        'paillier_public_key': paillier_public_key if algorithm == 'paillier' else None,
        'paillier_cipher': paillier_cipher if algorithm == 'paillier' else None,
        'n': n if algorithm == 'paillier' else None
    }

