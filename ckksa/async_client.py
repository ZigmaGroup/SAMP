"""
Asynchronous Client for CKKSA
Each client independently and asynchronously:
1. Pulls encrypted model from server
2. Decrypts to get plain model
3. Computes gradient on local data
4. Computes update Δ = -α·G
5. Partitions and encrypts update
6. Pushes encrypted update to server
"""
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from typing import Dict, List, Optional
from .encryption_interface import EncryptionInterface
from .model_partition import ModelPartition
from .parameter_server import ParameterServer


class AsyncClient:
    """
    Asynchronous client for CKKSA.
    
    Each client:
    - Has local data and CKKS secret key
    - Independently pulls/pushes updates (no synchronization)
    - Computes gradients on local mini-batches
    """
    
    def __init__(self, client_id: int, 
                 model: nn.Module,
                 train_loader: torch.utils.data.DataLoader,
                 encryption: EncryptionInterface,
                 model_partition: ModelPartition,
                 server: ParameterServer,
                 learning_rate: float = 0.001):
        """
        Initialize asynchronous client.
        
        Args:
            client_id: Unique client identifier
            model: PyTorch model (local copy)
            train_loader: DataLoader for local training data
            encryption: Encryption interface (with secret key)
            model_partition: Model partitioner
            server: Parameter server reference
            learning_rate: Learning rate α for SGD
        """
        self.client_id = client_id
        self.model = model
        self.train_dataset = train_loader.dataset
        self.train_loader_kwargs = {
            'batch_size': train_loader.batch_size,
            'shuffle': train_loader.shuffle if hasattr(train_loader, 'shuffle') else True,
            'drop_last': train_loader.drop_last if hasattr(train_loader, 'drop_last') else True
        }
        self.encryption = encryption
        self.model_partition = model_partition
        self.server = server
        self.learning_rate = learning_rate
        
        # Statistics
        self.update_count = 0
        self.pull_count = 0
        self._data_iter = None
    
    def get_model_params(self) -> np.ndarray:
        """
        Extract model parameters as 1D numpy array.
        
        Returns:
            1D array of all model parameters
        """
        params = []
        for param in self.model.parameters():
            params.append(param.data.cpu().numpy().flatten())
        return np.concatenate(params)
    
    def set_model_params(self, params: np.ndarray):
        """
        Set model parameters from 1D numpy array.
        
        Args:
            params: 1D array of all model parameters
        """
        idx = 0
        for param in self.model.parameters():
            param_size = param.numel()
            param_data = params[idx:idx+param_size].reshape(param.shape)
            param.data = torch.from_numpy(param_data).to(param.device)
            idx += param_size
    
    def compute_gradient(self) -> np.ndarray:
        """
        Compute gradient on a local mini-batch.
        
        Returns:
            1D array of gradients (same shape as model parameters)
        """
        # Create a DataLoader for the next mini-batch
        train_loader = torch.utils.data.DataLoader(
            self.train_dataset,
            **self.train_loader_kwargs
        )
        batch = next(iter(train_loader))
        
        inputs, targets = batch
        inputs = inputs.to(next(self.model.parameters()).device)
        targets = targets.to(next(self.model.parameters()).device)
        
        # Forward pass
        self.model.train()
        outputs = self.model(inputs)
        loss = nn.functional.cross_entropy(outputs, targets)
        
        # Backward pass
        self.model.zero_grad()
        loss.backward()
        
        # Extract gradients
        grads = []
        for param in self.model.parameters():
            if param.grad is not None:
                grads.append(param.grad.data.cpu().numpy().flatten())
            else:
                grads.append(np.zeros_like(param.data.cpu().numpy().flatten()))
        
        return np.concatenate(grads)
    
    def train_step(self) -> Dict:
        """
        Perform one asynchronous training step:
        1. Pull encrypted model from server
        2. Decrypt to get plain model
        3. Compute gradient on local mini-batch
        4. Compute update Δ = -α·G
        5. Partition and encrypt update
        6. Push encrypted update to server
        
        Returns:
            Dictionary with step statistics
        """
        # Step 1: Pull encrypted model partitions from server
        encrypted_partitions = self.server.pull_model()
        self.pull_count += 1
        
        # Step 2: Decrypt partitions and reconstruct model
        decrypted_partitions = []
        for partition_id in range(self.model_partition.num_partitions):
            encrypted_bytes = encrypted_partitions[partition_id]
            decrypted_partition = self.encryption.decrypt_vector(encrypted_bytes)
            decrypted_partitions.append(decrypted_partition)
        
        # Merge partitions into full model
        model_params = self.model_partition.merge_partitions(decrypted_partitions)
        self.set_model_params(model_params)
        
        # Step 3: Compute gradient on local mini-batch
        gradient = self.compute_gradient()
        
        # Step 4: Compute update Δ = -α·G
        update = -self.learning_rate * gradient
        
        # Step 5: Partition update
        update_partitions = self.model_partition.split_model(update)
        
        # Step 6: Encrypt and push each partition update
        for partition_id, update_partition in enumerate(update_partitions):
            encrypted_update = self.encryption.encrypt_vector(update_partition)
            self.server.push_update(
                client_id=self.client_id,
                partition_id=partition_id,
                encrypted_update=encrypted_update
            )
        
        self.update_count += 1
        
        return {
            'client_id': self.client_id,
            'update_count': self.update_count,
            'pull_count': self.pull_count,
            'gradient_norm': np.linalg.norm(gradient),
            'update_norm': np.linalg.norm(update)
        }
    
    def get_statistics(self) -> Dict:
        """
        Get client statistics.
        
        Returns:
            Dictionary with statistics
        """
        return {
            'client_id': self.client_id,
            'update_count': self.update_count,
            'pull_count': self.pull_count
        }

