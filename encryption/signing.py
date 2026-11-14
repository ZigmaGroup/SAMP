"""Ed25519 signing helpers for the SAMP-SA (suppression-accountable) extension.

The base SAMP protocol is unchanged; SAMP-SA wraps it with three additional
artifacts (submission receipts, a signed submission list, and active-set
endorsements) so that a malicious server cannot silently suppress an honest
client's submitted update.
"""

import hashlib
import pickle

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import (
    Ed25519PrivateKey,
    Ed25519PublicKey,
)


def generate_signing_keypair():
    """Return (private_key_bytes, public_key_bytes), both 32-byte raw values."""
    private_key = Ed25519PrivateKey.generate()
    sk_raw = private_key.private_bytes(
        serialization.Encoding.Raw,
        serialization.PrivateFormat.Raw,
        serialization.NoEncryption(),
    )
    vk_raw = private_key.public_key().public_bytes(
        serialization.Encoding.Raw,
        serialization.PublicFormat.Raw,
    )
    return sk_raw, vk_raw


def sign_message(sk_raw, message: bytes) -> bytes:
    return Ed25519PrivateKey.from_private_bytes(sk_raw).sign(message)


def verify_signature(vk_raw, message: bytes, signature: bytes) -> bool:
    try:
        Ed25519PublicKey.from_public_bytes(vk_raw).verify(signature, message)
        return True
    except InvalidSignature:
        return False


def canonical_bytes(obj) -> bytes:
    """Deterministic byte encoding for hashing/signing protocol artifacts."""
    return pickle.dumps(obj, protocol=4)


def hash_object(obj) -> bytes:
    """SHA-256 over the canonical encoding of an arbitrary Python object."""
    return hashlib.sha256(canonical_bytes(obj)).digest()
