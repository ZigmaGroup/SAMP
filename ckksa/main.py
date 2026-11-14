"""
Main entry point for CKKSA (CKKS-based Encrypted Asynchronous SGD)
"""
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.multiprocessing as mp
from typing import Dict, List
import time
import os

from .encryption_interface import MockCKKSA, RealCKKSA, EncryptionInterface
from .parameter_server import ParameterServer
from .async_client import AsyncClient
from .model_partition import ModelPartition

# Import model and dataset utilities
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from models.model import LeNet_mnist, CNN_fmnist, resnet20, CNN_cifar
from models.resnet50 import resnet50
from utils.dataset import load_dataset


def model_init(dataset: str, device: torch.device) -> nn.Module:
    """Initialize model for dataset"""
    if dataset == 'MNIST':
        return LeNet_mnist().to(device)
    elif dataset == 'FashionMNIST':
        return CNN_fmnist().to(device)
    elif dataset == 'CIFAR10':
        return resnet20(in_channels=3, num_classes=10).to(device)
    elif dataset == 'CIFAR100':
        return resnet50(in_channels=3, num_classes=100).to(device)
    else:
        raise ValueError(f"Unsupported dataset: {dataset}")


def get_model_param_count(model: nn.Module) -> int:
    """Get total number of model parameters"""
    return sum(p.numel() for p in model.parameters())


def initialize_encrypted_model(model: nn.Module, 
                               encryption: EncryptionInterface,
                               model_partition: ModelPartition) -> Dict[int, bytes]:
    """
    Initialize encrypted model partitions.
    One client initializes the model, encrypts it, and sends to server.
    
    Args:
        model: Initial PyTorch model
        encryption: Encryption interface
        model_partition: Model partitioner
        
    Returns:
        Dictionary mapping partition_id -> encrypted_bytes
    """
    # Get model parameters as 1D array
    params = []
    for param in model.parameters():
        params.append(param.data.cpu().numpy().flatten())
    model_params = np.concatenate(params)
    
    # Split into partitions
    partitions = model_partition.split_model(model_params)
    
    # Encrypt each partition
    encrypted_partitions = {}
    for partition_id, partition in enumerate(partitions):
        encrypted_partitions[partition_id] = encryption.encrypt_vector(partition)
    
    return encrypted_partitions


def run_ckksa(args):
    """
    Run CKKSA training.
    
    Args:
        args: Command line arguments
    """
    print("=" * 60)
    print("CKKSA: CKKS-based Encrypted Asynchronous SGD")
    print("=" * 60)
    
    # Set random seeds
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    
    # Initialize device
    device = torch.device("cuda" if args.cuda and torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Load dataset
    print(f"Loading dataset: {args.dataset}")
    client_train_datasets, client_test_datasets, data_info, server_test_sets = load_dataset(args)
    
    # Initialize model to get parameter count
    model = model_init(args.dataset, device)
    total_params = get_model_param_count(model)
    print(f"Model parameters: {total_params}")
    
    # Initialize encryption (shared by all clients)
    # In CKKSA, clients jointly generate the key, so they all share the same secret key
    if args.mock:
        print("Using MockCKKSA (Phase 1: Identity mapping)")
        shared_encryption = MockCKKSA()
        public_context = shared_encryption.get_public_context()
    else:
        print("Using RealCKKSA (Phase 2: TenSEAL)")
        shared_encryption = RealCKKSA(
            poly_modulus_degree=args.poly_modulus_degree,
            global_scale=2**40
        )
        public_context = shared_encryption.get_public_context()
    
    # Initialize model partition
    model_partition = ModelPartition(
        total_params=total_params,
        num_partitions=args.num_partitions
    )
    print(f"Model partitioned into {args.num_partitions} partitions")
    
    # Initialize parameter server
    server = ParameterServer(
        num_partitions=args.num_partitions,
        public_context=public_context,
        encryption=None  # Server will create from public_context
    )
    
    # Initialize encrypted model (one client does this)
    print("Initializing encrypted model...")
    encrypted_partitions = initialize_encrypted_model(
        model, shared_encryption, model_partition
    )
    server.initialize_model(encrypted_partitions)
    print("Encrypted model initialized on server")
    
    # Create clients
    clients = []
    for client_id in range(args.n_clients):
        # Create local model copy
        local_model = model_init(args.dataset, device)
        
        # Create local data loader
        train_dataset = client_train_datasets[client_id]
        train_loader = torch.utils.data.DataLoader(
            train_dataset,
            batch_size=args.batch_size,
            shuffle=True,
            drop_last=True
        )
        
        # All clients share the same encryption (same secret key)
        client_encryption = shared_encryption
        
        # Create client
        client = AsyncClient(
            client_id=client_id,
            model=local_model,
            train_loader=train_loader,
            encryption=client_encryption,
            model_partition=model_partition,
            server=server,
            learning_rate=args.lr
        )
        clients.append(client)
    
    print(f"Created {len(clients)} clients")
    
    # Run asynchronous training
    print("\nStarting asynchronous training...")
    print(f"Total steps per client: {args.steps}")
    print("-" * 60)
    
    # Each client runs independently (no synchronization)
    import threading
    
    def client_train_loop(client: AsyncClient, steps: int):
        """Training loop for a single client"""
        for step in range(steps):
            stats = client.train_step()
            if (step + 1) % args.log_interval == 0:
                print(f"Client {client.client_id} | Step {step+1}/{steps} | "
                      f"Updates: {stats['update_count']} | "
                      f"Grad norm: {stats['gradient_norm']:.4f}")
    
    # Start all clients in parallel threads
    threads = []
    for client in clients:
        thread = threading.Thread(
            target=client_train_loop,
            args=(client, args.steps)
        )
        thread.start()
        threads.append(thread)
    
    # Wait for all clients to finish
    for thread in threads:
        thread.join()
    
    print("\n" + "=" * 60)
    print("Training completed!")
    print("=" * 60)
    
    # Print statistics
    server_stats = server.get_statistics()
    print(f"\nServer Statistics:")
    print(f"  Total updates: {server_stats['total_updates']}")
    print(f"  Client updates: {server_stats['client_updates']}")
    
    print(f"\nClient Statistics:")
    for client in clients:
        stats = client.get_statistics()
        print(f"  Client {stats['client_id']}: "
              f"{stats['update_count']} updates, "
              f"{stats['pull_count']} pulls")


def main():
    """Main entry point"""
    parser = argparse.ArgumentParser(description='CKKSA: CKKS-based Encrypted Asynchronous SGD')
    
    # Dataset and model
    parser.add_argument('--dataset', type=str, default='MNIST',
                       choices=['MNIST', 'FashionMNIST', 'CIFAR10', 'CIFAR100'],
                       help='Dataset name')
    parser.add_argument('--batch-size', type=int, default=64,
                       help='Batch size for local training')
    
    # Training parameters
    parser.add_argument('--n-clients', type=int, default=4,
                       help='Number of clients')
    parser.add_argument('--steps', type=int, default=100,
                       help='Number of training steps per client')
    parser.add_argument('--lr', type=float, default=0.001,
                       help='Learning rate')
    
    # CKKSA parameters
    parser.add_argument('--num-partitions', type=int, default=4,
                       help='Number of model partitions (npu)')
    parser.add_argument('--mock', action='store_true',
                       help='Use MockCKKSA (Phase 1: identity mapping)')
    parser.add_argument('--poly-modulus-degree', type=int, default=8192,
                       help='CKKS polynomial modulus degree')
    
    # Other
    parser.add_argument('--cuda', action='store_true',
                       help='Use CUDA')
    parser.add_argument('--seed', type=int, default=42,
                       help='Random seed')
    parser.add_argument('--log-interval', type=int, default=10,
                       help='Logging interval')
    
    args = parser.parse_args()
    
    run_ckksa(args)


if __name__ == '__main__':
    main()

