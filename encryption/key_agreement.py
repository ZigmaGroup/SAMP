"""
Key Agreement Protocol (ECDH-based) for pairwise key generation
"""
import hashlib
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.hazmat.primitives.kdf.hkdf import HKDF
from cryptography.hazmat.backends import default_backend
import pickle


class KeyAgreement:
    """Key agreement protocol for generating pairwise keys"""
    
    def __init__(self, private_key=None):
        """
        Initialize key agreement
        
        Args:
            private_key: EC private key (if None, generates new one)
        """
        if private_key is None:
            self.private_key = ec.generate_private_key(ec.SECP256R1(), default_backend())
        else:
            self.private_key = private_key
        self.public_key = self.private_key.public_key()
    
    def get_public_key_bytes(self):
        """Serialize public key to bytes"""
        return self.public_key.public_bytes(
            encoding=serialization.Encoding.X962,
            format=serialization.PublicFormat.UncompressedPoint
        )

    def get_private_key_bytes(self):
        """Serialize private key to PKCS8 bytes (pickle-safe)"""
        return self.private_key.private_bytes(
            encoding=serialization.Encoding.PEM,
            format=serialization.PrivateFormat.PKCS8,
            encryption_algorithm=serialization.NoEncryption()
        )

    @classmethod
    def from_private_bytes(cls, private_key_bytes):
        """Reconstruct KeyAgreement from serialized private key bytes"""
        private_key = serialization.load_pem_private_key(
            private_key_bytes, password=None, backend=default_backend()
        )
        return cls(private_key)

    @staticmethod
    def public_key_from_bytes(public_key_bytes):
        """Deserialize public key from bytes"""
        return ec.EllipticCurvePublicKey.from_encoded_point(
            ec.SECP256R1(),
            public_key_bytes
        )
    
    def KAgree(self, peer_public_key_bytes):
        """
        Key agreement: derive shared secret from peer's public key
        
        Args:
            peer_public_key_bytes: Peer's public key as bytes
        
        Returns:
            Shared key (32 bytes)
        """
        peer_public_key = self.public_key_from_bytes(peer_public_key_bytes)
        shared_secret = self.private_key.exchange(ec.ECDH(), peer_public_key)
        
        # Derive key using HKDF
        kdf = HKDF(
            algorithm=hashes.SHA256(),
            length=32,
            salt=None,
            info=b'secureagg_key_agreement',
            backend=default_backend()
        )
        derived_key = kdf.derive(shared_secret)
        return derived_key


def KAgree(sk_i, pk_j_bytes):
    """
    Key agreement wrapper function
    
    Args:
        sk_i: KeyAgreement instance with private key
        pk_j_bytes: Peer's public key as bytes
    
    Returns:
        Shared key
    """
    if isinstance(sk_i, KeyAgreement):
        return sk_i.KAgree(pk_j_bytes)
    else:
        # If sk_i is a KeyAgreement instance stored differently
        key_agreement = KeyAgreement(sk_i)
        return key_agreement.KAgree(pk_j_bytes)

