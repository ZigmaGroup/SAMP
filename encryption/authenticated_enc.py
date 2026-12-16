"""
Authenticated Encryption (AES-GCM) for secure communication.

Every call binds associated data. For relayed Shamir shares use
``share_associated_data(kind, round_id, sender, recipient)``: a share sealed
for one (kind, round, sender i, recipient j) does not open under any other,
so a relayed share cannot be replayed into another round or redirected to
another pair. Decryption failures raise ``ShareAuthenticationError``; callers
treat them as a rejection, never skip them.
"""
from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
import os
import pickle
import struct

SHARE_AAD_DOMAIN = b"SAMP-FL-SHARE-AEAD-V1"


class ShareAuthenticationError(ValueError):
    """A relayed share failed authenticated decryption for its expected context."""


def share_associated_data(kind: str, round_id: int, sender: int, recipient: int) -> bytes:
    """Associated data (domain, kind, round, sender i, recipient j)."""
    kind_bytes = kind.encode("ascii")
    return (
        SHARE_AAD_DOMAIN
        + struct.pack(">H", len(kind_bytes))
        + kind_bytes
        + struct.pack(">QQQ", int(round_id), int(sender), int(recipient))
    )


def _check_associated_data(associated_data: bytes) -> None:
    if not isinstance(associated_data, bytes) or not associated_data:
        raise ValueError("associated data is required")


def AEnc(key: bytes, plaintext: bytes, associated_data: bytes) -> bytes:
    """
    Authenticated encryption

    Args:
        key: 32-byte encryption key
        plaintext: Data to encrypt
        associated_data: context bound to the ciphertext (required)

    Returns:
        Encrypted data (nonce + ciphertext + tag)
    """
    _check_associated_data(associated_data)
    aesgcm = AESGCM(key)
    nonce = os.urandom(12)  # 96-bit nonce for GCM
    ciphertext = aesgcm.encrypt(nonce, plaintext, associated_data)
    # Prepend nonce to ciphertext
    return nonce + ciphertext


def AEDec(key: bytes, ciphertext: bytes, associated_data: bytes) -> bytes:
    """
    Authenticated decryption

    Args:
        key: 32-byte decryption key
        ciphertext: Encrypted data (nonce + ciphertext + tag)
        associated_data: the context the ciphertext must be bound to

    Returns:
        Decrypted plaintext

    Raises:
        ShareAuthenticationError: wrong key, tampered data, or another context
    """
    _check_associated_data(associated_data)
    aesgcm = AESGCM(key)
    nonce = ciphertext[:12]
    encrypted_data = ciphertext[12:]
    try:
        return aesgcm.decrypt(nonce, encrypted_data, associated_data)
    except (InvalidTag, ValueError) as error:
        raise ShareAuthenticationError("authenticated decryption failed") from error


def AEnc_message(key: bytes, message: object, associated_data: bytes) -> bytes:
    """
    Encrypt a message object (serializes first)
    """
    plaintext = pickle.dumps(message)
    return AEnc(key, plaintext, associated_data)


def AEDec_message(key: bytes, ciphertext: bytes, associated_data: bytes) -> object:
    """
    Decrypt a message object (deserializes after decryption). The payload is
    unpickled only after the tag over (ciphertext, associated data) verified.
    """
    plaintext = AEDec(key, ciphertext, associated_data)
    return pickle.loads(plaintext)
