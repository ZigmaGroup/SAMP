"""
BBGLR: Bonawitz-style Secure Aggregation Protocol

A secure aggregation protocol that uses pairwise masks and secret sharing
to protect individual client updates while allowing the server to compute
the sum of updates.
"""

from .protocol import BBGLRServer, BBGLRClient
from .crypto import KeyAgreement, PRG, ShamirSecretSharing

__all__ = ['BBGLRServer', 'BBGLRClient', 'KeyAgreement', 'PRG', 'ShamirSecretSharing']

