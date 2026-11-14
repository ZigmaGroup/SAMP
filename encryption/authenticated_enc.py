"""
Authenticated Encryption (AES-GCM) for secure communication
"""
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
import os
import pickle


def AEnc(key: bytes, plaintext: bytes) -> bytes:
    """
    Authenticated encryption
    
    Args:
        key: 32-byte encryption key
        plaintext: Data to encrypt
    
    Returns:
        Encrypted data (nonce + ciphertext + tag)
    """
    aesgcm = AESGCM(key)
    nonce = os.urandom(12)  # 96-bit nonce for GCM
    ciphertext = aesgcm.encrypt(nonce, plaintext, None)
    # Prepend nonce to ciphertext
    return nonce + ciphertext


def AEDec(key: bytes, ciphertext: bytes) -> bytes:
    """
    Authenticated decryption
    
    Args:
        key: 32-byte decryption key
        ciphertext: Encrypted data (nonce + ciphertext + tag)
    
    Returns:
        Decrypted plaintext
    """
    aesgcm = AESGCM(key)
    nonce = ciphertext[:12]
    encrypted_data = ciphertext[12:]
    plaintext = aesgcm.decrypt(nonce, encrypted_data, None)
    return plaintext


def AEnc_message(key: bytes, message: object) -> bytes:
    """
    Encrypt a message object (serializes first)
    
    Args:
        key: Encryption key
        message: Object to encrypt (will be pickled)
    
    Returns:
        Encrypted bytes
    """
    plaintext = pickle.dumps(message)
    return AEnc(key, plaintext)


def AEDec_message(key: bytes, ciphertext: bytes) -> object:
    """
    Decrypt a message object (deserializes after decryption)
    
    Args:
        key: Decryption key
        ciphertext: Encrypted bytes
    
    Returns:
        Decrypted object
    """
    plaintext = AEDec(key, ciphertext)
    return pickle.loads(plaintext)

