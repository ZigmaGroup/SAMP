"""
BBGLR Cryptographic Primitives

Implements:
- Key Agreement (ECDH-based)
- PRG (Pseudo-Random Generator using HKDF)
- Shamir Secret Sharing (t-of-n)
- Serialization utilities
"""
import hashlib
import hmac
import numpy as np
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.hazmat.primitives.kdf.hkdf import HKDF
from cryptography.hazmat.backends import default_backend
import secrets


class KeyAgreement:
    """
    ECDH-based key agreement for pairwise shared keys
    """
    def __init__(self, curve=ec.SECP256R1()):
        self.curve = curve
        self.private_key = ec.generate_private_key(curve, default_backend())
        self.public_key = self.private_key.public_key()
    
    def get_public_key_bytes(self):
        """Serialize public key to bytes"""
        public_numbers = self.public_key.public_numbers()
        # Format: x (32 bytes) + y (32 bytes) for P-256
        x_bytes = public_numbers.x.to_bytes(32, 'big')
        y_bytes = public_numbers.y.to_bytes(32, 'big')
        return x_bytes + y_bytes
    
    @staticmethod
    def public_key_from_bytes(data: bytes, curve=ec.SECP256R1()):
        """Deserialize public key from bytes"""
        x = int.from_bytes(data[:32], 'big')
        y = int.from_bytes(data[32:], 'big')
        public_numbers = ec.EllipticCurvePublicNumbers(x, y, curve)
        return public_numbers.public_key(default_backend())
    
    def agree(self, peer_public_key_bytes: bytes):
        """
        Compute shared secret with peer
        
        Args:
            peer_public_key_bytes: Serialized public key of peer
            
        Returns:
            Shared secret (bytes)
        """
        peer_public_key = self.public_key_from_bytes(peer_public_key_bytes)
        shared_key = self.private_key.exchange(ec.ECDH(), peer_public_key)
        return shared_key


class PRG:
    """
    Pseudo-Random Generator using HKDF
    
    Generates deterministic random vectors from a seed and round ID
    """
    @staticmethod
    def generate_vector(shared_key: bytes, round_id: int, dim: int, dtype=np.float64):
        """
        Generate a deterministic random vector from shared key and round ID
        
        Args:
            shared_key: Shared secret key (bytes)
            round_id: Round identifier
            dim: Dimension of the vector
            dtype: NumPy dtype for the vector
            
        Returns:
            Random vector of shape (dim,)
        """
        # Use HKDF to expand the key
        info = f"BBGLR_Round_{round_id}".encode('utf-8')
        hkdf = HKDF(
            algorithm=hashes.SHA256(),
            length=dim * 8,  # 8 bytes per float64
            salt=None,
            info=info,
            backend=default_backend()
        )
        key_material = hkdf.derive(shared_key)
        
        # Convert bytes to numpy array
        arr = np.frombuffer(key_material, dtype=np.float64)
        if len(arr) < dim:
            # If not enough bytes, extend using HMAC
            extended = key_material
            counter = 0
            while len(extended) < dim * 8:
                h = hmac.new(shared_key, extended + counter.to_bytes(4, 'big'), hashlib.sha256)
                extended += h.digest()
                counter += 1
            arr = np.frombuffer(extended[:dim*8], dtype=np.float64)
        
        # Normalize to reasonable range to avoid overflow
        result = arr[:dim].astype(dtype)
        # Replace NaN and Inf with 0 first
        result = np.where(np.isfinite(result), result, 0.0)
        # Map to [-0.1, 0.1] using modulo arithmetic
        result = (result % 0.2) - 0.1
        # Ensure no NaN or Inf remain
        result = np.where(np.isfinite(result), result, 0.0)
        return result


class ShamirSecretSharing:
    """
    Shamir Secret Sharing (t-of-n threshold scheme)
    
    Splits a secret into n shares such that any t shares can reconstruct it
    """
    @staticmethod
    def share(secret: np.ndarray, threshold: int, num_shares: int, prime: int = None):
        """
        Split secret into shares using Shamir secret sharing
        
        Args:
            secret: Secret vector to share
            threshold: Minimum number of shares needed (t)
            num_shares: Total number of shares (n)
            prime: Prime modulus (if None, uses 2^31 - 1 for int32)
            
        Returns:
            List of tuples (share_id, share_vector) where share_id is 1-indexed
        """
        if prime is None:
            prime = 2**31 - 1  # Mersenne prime for int32
        
        dim = len(secret)
        shares = []
        
        # Convert secret to integers modulo prime
        # Scale by 1000 to preserve 3 decimal places
        secret_scaled = np.round(secret * 1000).astype(np.int64)
        # Map to [0, prime) range (handle negative values correctly)
        secret_int = ((secret_scaled % prime) + prime) % prime
        
        # For each share
        for share_id in range(1, num_shares + 1):
            share_vector = np.zeros(dim, dtype=np.int64)
            
            # For each dimension
            for d in range(dim):
                # Generate random coefficients for polynomial
                coeffs = [int(secret_int[d])]  # a_0 = secret
                for _ in range(threshold - 1):
                    coeffs.append(secrets.randbelow(prime))
                
                # Evaluate polynomial at share_id: f(x) = a_0 + a_1*x + ... + a_{t-1}*x^{t-1}
                value = int(coeffs[0])  # Start with a_0
                for i in range(1, len(coeffs)):
                    term = (coeffs[i] * pow(share_id, i, prime)) % prime
                    value = (value + term) % prime
                
                share_vector[d] = value
            
            shares.append((share_id, share_vector))
        
        return shares
    
    @staticmethod
    def reconstruct(shares: list, threshold: int, prime: int = None):
        """
        Reconstruct secret from shares using Lagrange interpolation
        
        Args:
            shares: List of tuples (share_id, share_vector)
            threshold: Minimum number of shares needed (t)
            prime: Prime modulus (must match the one used in share)
            
        Returns:
            Reconstructed secret vector
        """
        if len(shares) < threshold:
            raise ValueError(f"Need at least {threshold} shares, got {len(shares)}")
        
        if prime is None:
            prime = 2**31 - 1
        
        # Use first threshold shares
        shares = shares[:threshold]
        share_ids = [s[0] for s in shares]
        share_vectors = [s[1] for s in shares]
        
        dim = len(share_vectors[0])
        secret = np.zeros(dim, dtype=np.int64)
        
        # Lagrange interpolation for each dimension
        # f(0) = Σ_i (y_i * L_i(0)) where L_i(0) is the Lagrange basis polynomial
        for d in range(dim):
            value = 0
            for i, share_id_i in enumerate(share_ids):
                # Compute Lagrange basis polynomial L_i(0)
                # L_i(0) = Π_{j≠i} (0 - x_j) / (x_i - x_j) = Π_{j≠i} (-x_j) / (x_i - x_j)
                numerator = 1
                denominator = 1
                for j, share_id_j in enumerate(share_ids):
                    if i != j:
                        # numerator *= (-x_j) mod prime
                        neg_xj = (-share_id_j) % prime
                        numerator = (numerator * neg_xj) % prime
                        # denominator *= (x_i - x_j) mod prime
                        # Handle negative difference correctly
                        diff = share_id_i - share_id_j
                        diff_mod = diff % prime
                        if diff_mod == 0:
                            raise ValueError(f"Duplicate share_id: {share_id_i}")
                        denominator = (denominator * diff_mod) % prime
                
                # Modular inverse of denominator
                if denominator == 0:
                    raise ValueError(f"Division by zero in Lagrange interpolation: share_ids={share_ids}")
                inv_denom = pow(denominator, prime - 2, prime)  # Fermat's little theorem
                lagrange_coeff = (numerator * inv_denom) % prime
                
                # Add contribution
                contribution = (share_vectors[i][d] * lagrange_coeff) % prime
                value = (value + contribution) % prime
            
            secret[d] = value
        
        # Convert back to float
        secret_float = secret.astype(np.float64) / 1000.0
        return secret_float

