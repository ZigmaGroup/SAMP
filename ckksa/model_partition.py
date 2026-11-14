"""
Model Partitioning for CKKSA
Splits global model into partitions for parallel processing
"""
import numpy as np
from typing import List, Tuple


class ModelPartition:
    """
    Handles partitioning of model parameters for CKKSA.
    Model is split into npu partitions for parallel encryption/decryption.
    """
    
    def __init__(self, total_params: int, num_partitions: int):
        """
        Initialize model partitioner.
        
        Args:
            total_params: Total number of model parameters
            num_partitions: Number of partitions (npu)
        """
        self.total_params = total_params
        self.num_partitions = num_partitions
        
        # Calculate partition sizes
        base_size = total_params // num_partitions
        remainder = total_params % num_partitions
        
        self.partition_sizes = []
        self.partition_starts = []
        
        start = 0
        for i in range(num_partitions):
            size = base_size + (1 if i < remainder else 0)
            self.partition_sizes.append(size)
            self.partition_starts.append(start)
            start += size
    
    def split_model(self, model_params: np.ndarray) -> List[np.ndarray]:
        """
        Split model parameters into partitions.
        
        Args:
            model_params: 1D array of all model parameters
            
        Returns:
            List of partition arrays
        """
        if len(model_params) != self.total_params:
            raise ValueError(
                f"Model size mismatch: expected {self.total_params}, "
                f"got {len(model_params)}"
            )
        
        partitions = []
        for i in range(self.num_partitions):
            start = self.partition_starts[i]
            size = self.partition_sizes[i]
            partition = model_params[start:start+size].copy()
            partitions.append(partition)
        
        return partitions
    
    def merge_partitions(self, partitions: List[np.ndarray]) -> np.ndarray:
        """
        Merge partitions back into full model.
        
        Args:
            partitions: List of partition arrays
            
        Returns:
            Merged model parameters (1D array)
        """
        if len(partitions) != self.num_partitions:
            raise ValueError(
                f"Partition count mismatch: expected {self.num_partitions}, "
                f"got {len(partitions)}"
            )
        
        # Verify sizes
        for i, part in enumerate(partitions):
            if len(part) != self.partition_sizes[i]:
                raise ValueError(
                    f"Partition {i} size mismatch: expected {self.partition_sizes[i]}, "
                    f"got {len(part)}"
                )
        
        # Concatenate all partitions
        return np.concatenate(partitions)
    
    def get_partition_info(self) -> List[Tuple[int, int]]:
        """
        Get partition information (start, size) for each partition.
        
        Returns:
            List of (start_index, size) tuples
        """
        return [
            (self.partition_starts[i], self.partition_sizes[i])
            for i in range(self.num_partitions)
        ]

