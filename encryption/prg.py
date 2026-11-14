"""
Pseudo-Random Generator (PRG) based on seed
"""
import hashlib
import numpy as np


def PRG(seed: bytes, length: int, modulus: int = None) -> np.ndarray:
    """
    Pseudo-Random Generator: Generate deterministic random vector
    
    Args:
        seed: Seed bytes (typically alpha || epoch)
        length: Length of output vector
        modulus: Modulus for output values (if None, returns floats in [0,1))
    
    Returns:
        Random vector of specified length
    """
    # Use SHA256 in counter mode
    output = []
    counter = 0
    
    while len(output) < length:
        # Hash seed || counter
        h = hashlib.sha256()
        h.update(seed)
        h.update(counter.to_bytes(8, 'big'))
        hash_bytes = h.digest()
        
        # Convert hash to integers
        for i in range(0, len(hash_bytes), 4):
            if len(output) >= length:
                break
            value = int.from_bytes(hash_bytes[i:i+4], 'big')
            if modulus is not None:
                value = value % modulus
            else:
                # Normalize to [0, 1)
                value = value / (2**32)
            output.append(value)
        
        counter += 1
    
    return np.array(output[:length])


def PRG_vector(alpha: bytes, epoch: int, dimension: int, modulus: int = None) -> np.ndarray:
    """
    Generate PRG vector for a specific epoch
    
    Args:
        alpha: Public random seed
        epoch: Training round/epoch number
        dimension: Dimension of the vector
        modulus: Modulus for output values
    
    Returns:
        Random vector r_e = PRG(alpha || e)
    """
    # Concatenate alpha and epoch
    seed = alpha + epoch.to_bytes(8, 'big')
    return PRG(seed, dimension, modulus)

