"""
Encryption Interface for CKKSA
Provides abstraction for both Mock and Real CKKS implementations
"""
import numpy as np
from abc import ABC, abstractmethod
from typing import List, Union
import tenseal as ts


class EncryptionInterface(ABC):
    """
    Abstract interface for CKKS encryption operations.
    Supports both Mock (identity) and Real CKKS implementations.
    """
    
    @abstractmethod
    def encrypt_vector(self, plain_vector: np.ndarray) -> bytes:
        """
        Encrypt a vector using CKKS.
        
        Args:
            plain_vector: 1D numpy array of floats
            
        Returns:
            Serialized ciphertext (bytes)
        """
        pass
    
    @abstractmethod
    def decrypt_vector(self, ciphertext: bytes) -> np.ndarray:
        """
        Decrypt a ciphertext to get plain vector.
        
        Args:
            ciphertext: Serialized ciphertext (bytes)
            
        Returns:
            1D numpy array of floats
        """
        pass
    
    @abstractmethod
    def add_ciphertexts(self, cipher1: bytes, cipher2: bytes) -> bytes:
        """
        Perform homomorphic addition: Enc(a) + Enc(b) = Enc(a + b)
        
        Args:
            cipher1: First encrypted vector
            cipher2: Second encrypted vector
            
        Returns:
            Encrypted sum (serialized bytes)
        """
        pass
    
    @abstractmethod
    def get_public_context(self) -> bytes:
        """
        Get public context (for server, no secret key).
        
        Returns:
            Serialized public context
        """
        pass


class MockCKKSA(EncryptionInterface):
    """
    Mock CKKS implementation for Phase 1 validation.
    Uses identity mapping: encryption/decryption are no-ops,
    ciphertext addition is plaintext addition.
    """
    
    def __init__(self):
        """Initialize Mock CKKS (no actual encryption setup needed)"""
        self._context_serialized = b"mock_context"
    
    def encrypt_vector(self, plain_vector: np.ndarray) -> bytes:
        """
        Serialize plaintext for the identity-encryption adapter.
        """
        # Serialize as: length (4 bytes) + data (float32 array)
        data = plain_vector.astype(np.float32).tobytes()
        length = len(data).to_bytes(4, byteorder='big')
        return length + data
    
    def decrypt_vector(self, ciphertext: bytes) -> np.ndarray:
        """
        Deserialize plaintext for the identity-encryption adapter.
        """
        length = int.from_bytes(ciphertext[:4], byteorder='big')
        data = ciphertext[4:4+length]
        return np.frombuffer(data, dtype=np.float32)
    
    def add_ciphertexts(self, cipher1: bytes, cipher2: bytes) -> bytes:
        """
        Add the decoded vectors and serialize the result.
        """
        vec1 = self.decrypt_vector(cipher1)
        vec2 = self.decrypt_vector(cipher2)
        
        # Ensure same length
        min_len = min(len(vec1), len(vec2))
        vec1 = vec1[:min_len]
        vec2 = vec2[:min_len]
        
        sum_vec = vec1 + vec2
        return self.encrypt_vector(sum_vec)
    
    def get_public_context(self) -> bytes:
        """Return mock public context"""
        return self._context_serialized


class RealCKKSA(EncryptionInterface):
    """
    Real CKKS implementation using TenSEAL.
    Provides actual homomorphic encryption with approximate arithmetic.
    """
    
    def __init__(self, poly_modulus_degree: int = 8192, 
                 coeff_mod_bit_sizes: List[int] = None,
                 global_scale: float = 2**40):
        """
        Initialize CKKS context with secret key.
        
        Args:
            poly_modulus_degree: Polynomial modulus degree (power of 2)
            coeff_mod_bit_sizes: Coefficient modulus bit sizes
            global_scale: Global scale for encoding
        """
        if coeff_mod_bit_sizes is None:
            coeff_mod_bit_sizes = [60, 40, 40, 60]
        
        # Create context with secret key
        self.context = ts.context(
            ts.SCHEME_TYPE.CKKS,
            poly_modulus_degree=poly_modulus_degree,
            coeff_mod_bit_sizes=coeff_mod_bit_sizes
        )
        self.context.global_scale = global_scale
        self.context.generate_galois_keys()
        
        # Store secret key for decryption
        self.secret_key = self.context.secret_key()
        
        # Create public context (without secret key) for server
        self.public_context = ts.context(
            ts.SCHEME_TYPE.CKKS,
            poly_modulus_degree=poly_modulus_degree,
            coeff_mod_bit_sizes=coeff_mod_bit_sizes
        )
        self.public_context.global_scale = global_scale
        self.public_context.generate_galois_keys()
        # Note: public_context doesn't have secret key
    
    def encrypt_vector(self, plain_vector: np.ndarray) -> bytes:
        """
        Encrypt a vector using CKKS.
        
        Args:
            plain_vector: 1D numpy array of floats
            
        Returns:
            Serialized ciphertext (bytes)
        """
        # Convert to list for TenSEAL
        plain_list = plain_vector.tolist()
        
        # Encrypt using CKKS
        cipher = ts.ckks_vector(self.context, plain_list)
        
        # Serialize
        return cipher.serialize()
    
    def decrypt_vector(self, ciphertext: bytes) -> np.ndarray:
        """
        Decrypt a ciphertext to get plain vector.
        
        Args:
            ciphertext: Serialized ciphertext (bytes)
            
        Returns:
            1D numpy array of floats
        """
        # Load ciphertext
        cipher = ts.CKKSVector.load(self.context, ciphertext)
        
        # Decrypt
        plain_list = cipher.decrypt()
        
        return np.array(plain_list, dtype=np.float32)
    
    def add_ciphertexts(self, cipher1: bytes, cipher2: bytes) -> bytes:
        """
        Perform homomorphic addition: Enc(a) + Enc(b) = Enc(a + b)
        
        Args:
            cipher1: First encrypted vector
            cipher2: Second encrypted vector
            
        Returns:
            Encrypted sum (serialized bytes)
        """
        # Load both ciphertexts using public context (no secret key needed)
        c1 = ts.CKKSVector.load(self.public_context, cipher1)
        c2 = ts.CKKSVector.load(self.public_context, cipher2)
        
        # Homomorphic addition
        sum_cipher = c1 + c2
        
        # Serialize result
        return sum_cipher.serialize()
    
    def get_public_context(self) -> bytes:
        """
        Get public context (for server, no secret key).
        
        Returns:
            Serialized public context
        """
        # Serialize public context (without secret key)
        return self.public_context.serialize(save_secret_key=False)
    
    @classmethod
    def from_public_context(cls, public_context_bytes: bytes):
        """
        Create a RealCKKSA instance from public context (for server).
        This instance can only encrypt and add, cannot decrypt.
        
        Args:
            public_context_bytes: Serialized public context
            
        Returns:
            RealCKKSA instance (decryption disabled)
        """
        instance = cls.__new__(cls)
        instance.public_context = ts.context_from(public_context_bytes)
        instance.context = None  # No secret key
        instance.secret_key = None
        return instance

