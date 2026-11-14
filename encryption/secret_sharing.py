"""
Shamir Secret Sharing implementation for threshold secret sharing
"""
import random
import numpy as np
from typing import List, Tuple


def _extended_gcd(a: int, b: int) -> Tuple[int, int, int]:
    """Extended Euclidean Algorithm"""
    if a == 0:
        return b, 0, 1
    gcd, x1, y1 = _extended_gcd(b % a, a)
    x = y1 - (b // a) * x1
    y = x1
    return gcd, x, y


def _mod_inverse(a: int, m: int) -> int:
    """Modular inverse using extended Euclidean algorithm"""
    gcd, x, _ = _extended_gcd(a % m, m)
    if gcd != 1:
        raise ValueError(f"Modular inverse does not exist for {a} mod {m}")
    return (x % m + m) % m


def _evaluate_polynomial(coefficients: List[int], x: int, prime: int) -> int:
    """Evaluate polynomial at point x"""
    result = 0
    for coeff in reversed(coefficients):
        result = (result * x + coeff) % prime
    return result


def _lagrange_interpolation(points: List[Tuple[int, int]], prime: int) -> int:
    """Lagrange interpolation to recover secret"""
    secret = 0
    for i, (xi, yi) in enumerate(points):
        numerator = 1
        denominator = 1
        for j, (xj, _) in enumerate(points):
            if i != j:
                numerator = (numerator * (-xj)) % prime
                denominator = (denominator * (xi - xj)) % prime
        lagrange_basis = (numerator * _mod_inverse(denominator, prime)) % prime
        secret = (secret + yi * lagrange_basis) % prime
    return secret


def SShare(secret: int, threshold: int, num_shares: int, prime: int = None) -> List[Tuple[int, int]]:
    """
    Shamir Secret Sharing: Split secret into t-out-of-n shares
    
    Args:
        secret: The secret value to share
        threshold: Minimum number of shares needed (t)
        num_shares: Total number of shares (n)
        prime: Prime modulus (if None, uses a large prime)
    
    Returns:
        List of (share_index, share_value) tuples
    """
    if prime is None:
        # Use the field modulus 2^31 - 1
        prime = 2147483647  # 2^31 - 1
    
    # Generate random coefficients for polynomial
    coefficients = [secret] + [random.randint(1, prime - 1) for _ in range(threshold - 1)]
    
    # Generate shares
    shares = []
    for i in range(1, num_shares + 1):
        share_value = _evaluate_polynomial(coefficients, i, prime)
        shares.append((i, share_value))
    
    return shares


def SSrecon(shares: List[Tuple[int, int]], threshold: int, prime: int = None) -> int:
    """
    Reconstruct secret from shares using Lagrange interpolation
    
    Args:
        shares: List of (share_index, share_value) tuples
        threshold: Minimum number of shares needed
        prime: Prime modulus (must match the one used in SShare)
    
    Returns:
        Reconstructed secret value
    """
    if len(shares) < threshold:
        raise ValueError(f"Need at least {threshold} shares, got {len(shares)}")
    
    if prime is None:
        prime = 2147483647  # Must match SShare
    
    # Use first t shares
    selected_shares = shares[:threshold]
    
    return _lagrange_interpolation(selected_shares, prime)

