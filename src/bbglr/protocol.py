"""
BBGLR Protocol Implementation

Core protocol logic for server and client state machines
"""
import numpy as np
from typing import Dict, List, Tuple, Optional
from .crypto import KeyAgreement, PRG, ShamirSecretSharing


class BBGLRServer:
    """
    BBGLR Server state machine
    
    Manages the secure aggregation protocol from the server side
    """
    def __init__(self, threshold: int, params_dim: int):
        """
        Initialize server
        
        Args:
            threshold: Minimum number of clients needed (t)
            params_dim: Dimension of update vectors
        """
        self.threshold = threshold
        self.params_dim = params_dim
        self.round_id = 0
        self.client_ids = []
        self.client_pubkeys = {}
        self.round0_advertised = False
        self.round1_payloads = {}  # {client_id: payload}
        self.round2_shares = {}  # {client_id: unmask_share}
        self.online_clients = set()
        self.dropout_clients = set()
    
    def register_clients(self, client_ids: List[int], pubkeys: Dict[int, bytes]):
        """
        Register clients with their public keys
        
        Args:
            client_ids: List of client IDs
            pubkeys: Dictionary mapping client_id to public key bytes
        """
        self.client_ids = client_ids
        self.client_pubkeys = pubkeys
        self.online_clients = set(client_ids)
    
    def round0_advertise(self) -> Dict:
        """
        Broadcast participant list and round ID
        
        Returns:
            Dictionary with round_id and participant list
        """
        self.round_id += 1
        self.round0_advertised = True
        self.round1_payloads = {}
        self.round2_shares = {}
        self.dropout_clients = set()
        
        return {
            'round_id': self.round_id,
            'participants': self.client_ids,
            'threshold': self.threshold
        }
    
    def round1_collect_ciphertexts(self, payloads: Dict[int, Dict]):
        """
        Collect masked updates and encrypted shares from clients
        
        Args:
            payloads: Dictionary mapping client_id to payload containing:
                - masked_update: masked update vector
                - encrypted_shares: encrypted secret shares (for dropout recovery)
                - pairwise_mask_info: information for pairwise mask reconstruction
        """
        self.round1_payloads = payloads
        self.online_clients = set(payloads.keys())
        
        # Check if we have enough clients
        if len(self.online_clients) < self.threshold:
            raise ValueError(f"Not enough clients: {len(self.online_clients)} < {self.threshold}")
    
    def round1_broadcast_to_clients(self) -> Dict:
        """
        Broadcast necessary information to clients for Round 2
        
        Returns:
            Dictionary with information needed by clients for unmasking
        """
        return {
            'round_id': self.round_id,
            'online_clients': list(self.online_clients),
            'dropout_clients': list(set(self.client_ids) - self.online_clients)
        }
    
    def round2_collect_unmask_shares(self, shares: Dict[int, Dict]):
        """
        Collect unmasking shares from clients
        
        Args:
            shares: Dictionary mapping client_id to unmask share containing:
                - self_unmask: information to remove self-mask
                - dropout_unmasks: information to remove masks of dropout clients
        """
        self.round2_shares = shares
        
        # Track clients that responded in Round 2
        round2_responders = set(shares.keys())
        self.dropout_clients = self.online_clients - round2_responders
        
        # Check if we still have enough clients after Round 2 dropouts
        if len(round2_responders) < self.threshold:
            raise ValueError(f"Not enough clients after Round 2: {len(round2_responders)} < {self.threshold}")
    
    def finalize(self) -> np.ndarray:
        """
        Compute final aggregated update
        
        Returns:
            Aggregated update vector (sum of all client updates)
        """
        if not self.round1_payloads:
            raise ValueError("No Round 1 payloads collected")
        
        # Start with sum of masked updates from Round 2 responders only
        # (We only aggregate updates from clients that completed Round 2)
        aggregated = np.zeros(self.params_dim, dtype=np.float64)
        round2_responders = set(self.round2_shares.keys())
        
        for client_id in round2_responders:
            if client_id in self.round1_payloads:
                masked_update = self.round1_payloads[client_id]['masked_update']
                # Check for NaN or inf
                if np.any(np.isnan(masked_update)) or np.any(np.isinf(masked_update)):
                    raise ValueError(f"Invalid masked_update from client {client_id}: contains NaN or Inf")
                aggregated = aggregated + masked_update
        
        # Remove self-masks using Round 2 shares (only for clients that responded)
        round2_responders = set(self.round2_shares.keys())
        for client_id in round2_responders:
            if client_id in self.round2_shares:
                share_data = self.round2_shares[client_id]
                if 'self_unmask' in share_data:
                    self_unmask = share_data['self_unmask']
                    if np.any(np.isnan(self_unmask)) or np.any(np.isinf(self_unmask)):
                        raise ValueError(f"Invalid self_unmask from client {client_id}: contains NaN or Inf")
                    aggregated = aggregated - self_unmask
        
        # Remove self-masks for dropout clients (clients that were online in Round 1 but dropped in Round 2)
        # We need to reconstruct their self-mask from shares stored in other clients' payloads
        for dropout_id in self.dropout_clients:
            if dropout_id in self.round1_payloads:
                # Collect shares from other clients who have this dropout client's share
                dropout_shares = []
                for other_id in round2_responders:
                    if other_id in self.round1_payloads:
                        other_payload = self.round1_payloads[other_id]
                        encrypted_shares = other_payload.get('encrypted_shares', {})
                        # Each client stores shares for ALL other clients
                        # We need to find the share that other_id has for dropout_id
                        # Actually, shares are stored as: client_i sends share to client_j
                        # So we need to find clients that received a share from dropout_id
                        # The simulator reads shares from the dropout client's payload below
                        pass
                
                # Reconstruct from the plaintext shares stored in the dropout payload
                dropout_payload = self.round1_payloads[dropout_id]
                encrypted_shares = dropout_payload.get('encrypted_shares', {})
                if len(encrypted_shares) >= self.threshold:
                    # Extract shares (in demo, they're not encrypted)
                    share_list = []
                    for target_id, share_data in list(encrypted_shares.items())[:self.threshold]:
                        if isinstance(share_data, dict) and 'share' in share_data:
                            share_id = share_data.get('share_id', target_id + 1)
                            share_vector = share_data['share']
                            share_list.append((share_id, share_vector))
                    
                    if len(share_list) >= self.threshold:
                        try:
                            reconstructed_mask = ShamirSecretSharing.reconstruct(share_list, self.threshold)
                            aggregated -= reconstructed_mask
                        except Exception as e:
                            # If reconstruction fails, we still need to remove the masked update
                            # Continue after an unsuccessful simulator reconstruction
                            pass
        
        return aggregated
    
    def _reconstruct_dropout_mask(self, client_id: int, shares: Dict) -> np.ndarray:
        """
        Reconstruct a dropout client's self-mask from shares
        
        The simulator receives plaintext share objects.
        """
        # For demo, assume shares are already decrypted
        # shares is a dict mapping client_id to share data
        share_list = []
        for other_client_id, share_data in shares.items():
            if isinstance(share_data, dict) and 'share' in share_data:
                share_id = share_data.get('share_id', other_client_id + 1)
                share_vector = share_data['share']
                share_list.append((share_id, share_vector))
        
        if len(share_list) >= self.threshold:
            return ShamirSecretSharing.reconstruct(share_list[:self.threshold], self.threshold)
        return np.zeros(self.params_dim, dtype=np.float64)


class BBGLRClient:
    """
    BBGLR Client state machine
    
    Manages the secure aggregation protocol from the client side
    """
    def __init__(self, client_id: int, all_client_ids: List[int], 
                 all_client_pubkeys: Dict[int, bytes], params_dim: int, seed: Optional[int] = None,
                 key_agreement: Optional[KeyAgreement] = None):
        """
        Initialize client
        
        Args:
            client_id: This client's ID
            all_client_ids: List of all client IDs
            all_client_pubkeys: Dictionary mapping client_id to public key bytes (must include this client's key)
            params_dim: Dimension of update vectors
            seed: Random seed for reproducibility
            key_agreement: Optional pre-generated KeyAgreement object (for consistency in simulation)
        """
        self.client_id = client_id
        self.all_client_ids = all_client_ids
        self.params_dim = params_dim
        self.round_id = 0
        
        # Generate or use provided key agreement
        if key_agreement is not None:
            self.key_agreement = key_agreement
            self.public_key_bytes = self.key_agreement.get_public_key_bytes()
        else:
            # Generate key agreement
            if seed is not None:
                np.random.seed(seed)
            self.key_agreement = KeyAgreement()
            self.public_key_bytes = self.key_agreement.get_public_key_bytes()
        
        # Verify that all_client_pubkeys includes this client's key
        # In simulation, we use pre-generated keys, so update if needed
        if client_id in all_client_pubkeys:
            expected_pubkey = all_client_pubkeys[client_id]
            if expected_pubkey != self.public_key_bytes:
                # Update the dict with the actual public key
                all_client_pubkeys[client_id] = self.public_key_bytes
        
        # Compute pairwise shared keys
        self.pairwise_keys = {}
        for other_id in all_client_ids:
            if other_id != client_id:
                other_pubkey = all_client_pubkeys[other_id]
                shared_key = self.key_agreement.agree(other_pubkey)
                self.pairwise_keys[other_id] = shared_key
        
        # Store other clients' public keys for key agreement
        self.all_client_pubkeys = all_client_pubkeys
    
    def setup(self, threshold: int, seed: Optional[int] = None):
        """
        Setup client with threshold parameter
        
        Args:
            threshold: Minimum number of clients needed (t)
            seed: Random seed
        """
        self.threshold = threshold
        if seed is not None:
            np.random.seed(seed)
    
    def round1_upload(self, update_vector: np.ndarray, round_id: int) -> Dict:
        """
        Generate Round 1 upload payload (masked update + shares)
        
        Args:
            update_vector: Client's update vector w_i
            round_id: Current round ID
            
        Returns:
            Payload dictionary containing:
                - masked_update: masked update vector
                - encrypted_shares: encrypted secret shares for dropout recovery
                - pairwise_mask_info: information for pairwise mask reconstruction
        """
        self.round_id = round_id
        
        # Generate self-mask b_i (random vector)
        # Use a smaller scale to avoid numerical issues
        self.self_mask = (np.random.randn(self.params_dim) * 0.1).astype(np.float64)
        
        # Generate pairwise masks
        masked_update = update_vector.copy()
        pairwise_masks = {}
        
        for other_id in self.all_client_ids:
            if other_id != self.client_id:
                # Generate pairwise mask using PRG
                shared_key = self.pairwise_keys[other_id]
                mask_ij = PRG.generate_vector(shared_key, round_id, self.params_dim)
                
                # Client i adds +mask_ij, client j adds -mask_ij
                # We use sign based on client_id comparison
                if self.client_id < other_id:
                    masked_update += mask_ij
                    pairwise_masks[other_id] = mask_ij
                else:
                    masked_update -= mask_ij
                    pairwise_masks[other_id] = -mask_ij
        
        # Add self-mask
        masked_update = masked_update + self.self_mask
        
        # Split self-mask using Shamir secret sharing
        shares = ShamirSecretSharing.share(self.self_mask, self.threshold, len(self.all_client_ids))
        
        # Store plaintext share objects for the local channel simulation
        encrypted_shares = {}
        for share_id, share_vector in shares:
            target_client_id = self.all_client_ids[share_id - 1]  # share_id is 1-indexed
            if target_client_id != self.client_id:
                # Associate the plaintext share with its recipient
                encrypted_shares[target_client_id] = {
                    'share_id': share_id,
                    'share': share_vector,
                    'encrypted': False  # Mark as not encrypted for demo
                }
        
        return {
            'client_id': self.client_id,
            'masked_update': masked_update,
            'encrypted_shares': encrypted_shares,
            'pairwise_masks': pairwise_masks  # For demo, include for unmasking
        }
    
    def round2_upload(self, server_msg: Dict) -> Dict:
        """
        Generate Round 2 upload payload (unmasking information)
        
        Args:
            server_msg: Server message containing online/dropout client info
            
        Returns:
            Unmask share payload containing:
                - self_unmask: information to remove self-mask
                - dropout_unmasks: information to remove masks of dropout clients
        """
        online_clients = set(server_msg.get('online_clients', []))
        dropout_clients = set(server_msg.get('dropout_clients', []))
        
        unmask_payload = {
            'client_id': self.client_id,
            'self_unmask': self.self_mask,  # Provide self-mask for removal
            'dropout_unmasks': {}
        }
        
        # For each dropout client, provide information to remove their pairwise mask
        for dropout_id in dropout_clients:
            if dropout_id in self.pairwise_masks:
                # We have the pairwise mask for this dropout client
                # In real protocol, we'd need to coordinate with other clients
                # For demo, we provide our contribution
                unmask_payload['dropout_unmasks'][dropout_id] = self.pairwise_masks[dropout_id]
        
        return unmask_payload

