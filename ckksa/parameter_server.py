"""
Parameter Server for CKKSA
Honest-but-curious server that only sees encrypted model partitions
"""
import threading
from typing import List, Dict, Optional
from .encryption_interface import EncryptionInterface, RealCKKSA


class ParameterServer:
    """
    Parameter Server for CKKSA.
    
    The server:
    - Holds encrypted model partitions (never sees plaintext)
    - Only has public key (cannot decrypt)
    - Applies updates immediately upon receipt (asynchronous)
    - Provides pull (get encrypted model) and push (apply encrypted update) interfaces
    """
    
    def __init__(self, num_partitions: int, public_context: bytes, 
                 encryption: Optional[EncryptionInterface] = None):
        """
        Initialize parameter server.
        
        Args:
            num_partitions: Number of model partitions
            public_context: Serialized public CKKS context (no secret key)
            encryption: Encryption interface (if None, creates from public_context)
        """
        self.num_partitions = num_partitions
        
        # Initialize encryption interface (server can only encrypt/add, not decrypt)
        if encryption is None:
            if public_context == b"mock_context":
                # Mock mode
                from .encryption_interface import MockCKKSA
                self.encryption = MockCKKSA()
            else:
                # Real CKKS mode - create from public context
                self.encryption = RealCKKSA.from_public_context(public_context)
        else:
            self.encryption = encryption
        
        # Encrypted model partitions: {partition_id: encrypted_bytes}
        self.encrypted_partitions: Dict[int, bytes] = {}
        
        # Lock for thread-safe updates
        self.lock = threading.Lock()
        
        # Statistics
        self.update_count = 0
        self.client_updates: Dict[int, int] = {}  # {client_id: update_count}
    
    def initialize_model(self, encrypted_partitions: Dict[int, bytes]):
        """
        Initialize encrypted model partitions.
        Called once at startup with encrypted initial model.
        
        Args:
            encrypted_partitions: Dictionary mapping partition_id -> encrypted_bytes
        """
        with self.lock:
            if len(encrypted_partitions) != self.num_partitions:
                raise ValueError(
                    f"Expected {self.num_partitions} partitions, "
                    f"got {len(encrypted_partitions)}"
                )
            self.encrypted_partitions = encrypted_partitions.copy()
            print(f"Server: Initialized {self.num_partitions} encrypted partitions")
    
    def pull_model(self) -> Dict[int, bytes]:
        """
        Pull current encrypted model partitions.
        Client calls this to get the latest encrypted model.
        
        Returns:
            Dictionary mapping partition_id -> encrypted_bytes
        """
        with self.lock:
            # Return copy of current encrypted partitions
            return self.encrypted_partitions.copy()
    
    def push_update(self, client_id: int, partition_id: int, 
                   encrypted_update: bytes) -> bool:
        """
        Push encrypted update to server.
        Server immediately applies update: Enc(W) ← Enc(W) + Enc(Δ)
        
        This is asynchronous - server doesn't wait for other clients.
        
        Args:
            client_id: ID of client sending update
            partition_id: Which partition to update
            encrypted_update: Encrypted update vector (bytes)
            
        Returns:
            True if update was applied successfully
        """
        if partition_id < 0 or partition_id >= self.num_partitions:
            raise ValueError(f"Invalid partition_id: {partition_id}")
        
        with self.lock:
            if partition_id not in self.encrypted_partitions:
                raise ValueError(f"Partition {partition_id} not initialized")
            
            # Get current encrypted partition
            current_encrypted = self.encrypted_partitions[partition_id]
            
            # Homomorphic addition: Enc(W) + Enc(Δ) = Enc(W + Δ)
            updated_encrypted = self.encryption.add_ciphertexts(
                current_encrypted, 
                encrypted_update
            )
            
            # Update partition immediately (asynchronous, no barrier)
            self.encrypted_partitions[partition_id] = updated_encrypted
            
            # Update statistics
            self.update_count += 1
            self.client_updates[client_id] = self.client_updates.get(client_id, 0) + 1
            
            return True
    
    def get_statistics(self) -> Dict:
        """
        Get server statistics.
        
        Returns:
            Dictionary with statistics
        """
        with self.lock:
            return {
                'total_updates': self.update_count,
                'client_updates': self.client_updates.copy(),
                'num_partitions': self.num_partitions
            }
    
    def reset_statistics(self):
        """Reset statistics counters"""
        with self.lock:
            self.update_count = 0
            self.client_updates = {}

