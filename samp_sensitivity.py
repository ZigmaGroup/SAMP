"""
SAMP (Secure Aggregation with Multi-party Paillier) Sensitivity Experiment

评估在不同客户端规模下，SAMP 协议在系统与密码学层面的开销变化趋势。
只针对 SAMP 方案本身，不涉及模型精度或与其他算法的对比。
"""
import argparse
import os
import torch
import torch.multiprocessing as mp
import random
import numpy as np
import time
import pickle
from collections import defaultdict
import math

from utils.util import logging
from encryption.paillier import PaillierCipher
from encryption.dkg import TPSetup
from main import seed_everything, init_logger, device_init, IPC_init
from utils.util import model_init
from client import params_tolist


class CommunicationTracker:
    """Track communication costs for SAMP protocol"""
    def __init__(self):
        self.client_to_server = defaultdict(int)  # {client_id: bytes}
        self.server_to_client = defaultdict(int)  # {client_id: bytes}
        self.total_bytes = 0
    
    def track_send(self, sender_id, receiver_id, data):
        """Track data sent from sender to receiver"""
        size = self._get_size(data)
        if receiver_id == 'server':
            self.client_to_server[sender_id] += size
        elif sender_id == 'server':
            self.server_to_client[receiver_id] += size
        else:
            # Client to client (shouldn't happen in SAMP, but track anyway)
            pass
        self.total_bytes += size
    
    def _get_size(self, data):
        """Get size of data in bytes"""
        if isinstance(data, bytes):
            return len(data)
        try:
            return len(pickle.dumps(data, protocol=pickle.HIGHEST_PROTOCOL))
        except:
            try:
                # Try to estimate size for complex objects
                if isinstance(data, (list, tuple)):
                    return sum(self._get_size(item) for item in data)
                elif isinstance(data, dict):
                    return sum(self._get_size(k) + self._get_size(v) for k, v in data.items())
                else:
                    return 0
            except:
                return 0
    
    def get_total_mb(self):
        """Get total communication in MB"""
        return self.total_bytes / (1024 * 1024)
    
    def reset(self):
        """Reset counters"""
        self.client_to_server.clear()
        self.server_to_client.clear()
        self.total_bytes = 0


def samp_sensitivity_run(args, kwargs_IPC, device, comm_tracker, dropout_clients=None):
    """
    Run SAMP sensitivity experiment - only aggregation phase
    
    Args:
        args: Experiment arguments
        kwargs_IPC: Inter-process communication objects
        device: Computing device
        comm_tracker: Communication tracker
        dropout_clients: List of client IDs that will dropout (None means no dropout)
    """
    from utils.dataset import load_dataset, load_exist
    
    # Load dataset (minimal - just for model initialization)
    train_file = os.path.join(args.data_dir, args.dataset + '_train')
    if not os.path.exists(train_file):
        client_train_datasets, client_test_datasets, data_info, server_test_sets = load_dataset(args)
    else:
        client_train_datasets, client_test_datasets, data_info, server_test_sets = load_exist(args)
    
    from utils.util import init_prop
    train_weights, test_weights = init_prop(client_train_datasets, client_test_datasets, args.n_clients)
    
    kwargs = {'batch_size': args.batch_size, 'shuffle': True, 'drop_last': True}
    if args.cuda and torch.cuda.is_available():
        kwargs.update({'num_workers': 0, 'pin_memory': True})
    
    model = model_init(args.dataset, device)
    params_list, params_num, layer_shape = params_tolist(model)
    total_sum = sum(params_num.values())
    
    # Initialize Paillier encryption for threshold mode
    if args.enc and args.algorithm == 'paillier' and args.use_threshold:
        # Threshold Paillier setup
        threshold_setup = kwargs_IPC.get('threshold_setup')
        if threshold_setup is None:
            raise ValueError("threshold_setup not found in kwargs_IPC")
        
        # Server-side enc_tools uses the full DKG cipher for simulated threshold combine
        from encryption.paillier import PaillierCipher
        if 'paillier_cipher' in threshold_setup and threshold_setup['paillier_cipher'] is not None:
            cls_paillier = threshold_setup['paillier_cipher']
        elif 'paillier_public_key' in threshold_setup and threshold_setup['paillier_public_key'] is not None:
            cls_paillier = PaillierCipher()
            cls_paillier.set_public_key(threshold_setup['paillier_public_key'])
        else:
            raise ValueError("Cannot find Paillier public key/cipher in threshold setup")
        
        mod = pow(cls_paillier.get_n(), 2)
        
        # Note: In threshold Paillier, we use the threshold setup's public key
        enc_tools = {
            'total_params': total_sum,
            'threshold_setup': threshold_setup,
            'cls_paillier': cls_paillier,
            'mod': mod
        }
        kwargs_IPC['enc_tools'] = enc_tools
    else:
        raise ValueError("SAMP sensitivity experiment requires --enc True --algorithm paillier --use_threshold True")
    
    batch_num = int(np.ceil(total_sum / args.enc_batch_size))
    
    # Add communication tracker to IPC
    kwargs_IPC['comm_tracker'] = comm_tracker
    kwargs_IPC['dropout_clients'] = dropout_clients if dropout_clients else []
    
    # Shared variable for aggregation time (Windows spawn needs explicit shared memory)
    agg_time_shared = mp.Value('d', 0.0)
    kwargs_IPC['agg_time_shared'] = agg_time_shared
    
    # Run only aggregation phase (simulate one round)
    from samp_sensitivity_server import samp_sensitivity_server_process
    from samp_sensitivity_client import samp_sensitivity_client_process
    
    processes = []
    for rank in range(args.n_clients + 1):
        if rank == 0:
            # Server process
            p = mp.Process(target=samp_sensitivity_server_process, args=(
                args, kwargs_IPC, total_sum, batch_num, train_weights, test_weights, kwargs, comm_tracker))
        else:
            # Client process (rank - 1 is the actual client ID)
            client_id = rank - 1
            if dropout_clients and client_id in dropout_clients:
                # Skip this client (simulate dropout)
                continue
            p = mp.Process(target=samp_sensitivity_client_process, args=(
                client_id, args, model, device, kwargs_IPC, train_weights, comm_tracker))
        p.start()
        processes.append(p)
        time.sleep(0.5)  # Stagger process starts on Windows
    
    # Wait for all processes with a generous timeout
    for p in processes:
        p.join(timeout=180)  # Timeout after 180 seconds
    
    # Force terminate any hung processes and collect them
    for p in processes:
        if p.is_alive():
            print(f"Warning: process {p.pid} still alive after join timeout, terminating...")
            p.terminate()
    for p in processes:
        if p.is_alive():
            p.join(timeout=5)
    
    # Wait a moment and ensure no children linger
    time.sleep(2)
    remaining = mp.active_children()
    if remaining:
        print(f"Warning: {len(remaining)} active children remain, terminating...")
        for p in remaining:
            p.terminate()
            p.join(timeout=2)
    
    # Get aggregation time from shared memory
    aggregation_time = agg_time_shared.value
    
    return comm_tracker, aggregation_time


def main():
    """Main function for SAMP sensitivity experiment"""
    mp.set_start_method('spawn', force=True)
    
    # Parse arguments
    parser = argparse.ArgumentParser(description='SAMP Sensitivity Experiment')
    parser.add_argument('--dataset', type=str, default='MNIST',
                       help='Dataset: MNIST, FashionMNIST, CIFAR10, CIFAR100')
    parser.add_argument('--split', type=str, default='iid',
                       help='Data split: iid or noniid')
    parser.add_argument('--noniid_method', type=str, default='dirichlet',
                       help='Non-IID method: dirichlet or pathological')
    parser.add_argument('--n_shards', type=int, default=5,
                       help='Number of shards for pathological non-IID')
    parser.add_argument('--batch-size', type=int, default=64,
                       help='Batch size for training')
    parser.add_argument('--lr', type=float, default=0.001,
                       help='Learning rate')
    parser.add_argument('--algorithm', type=str, default='paillier',
                       help='Encryption algorithm (must be paillier for SAMP)')
    parser.add_argument('--enc', action='store_true', default=True,
                       help='Enable encryption')
    parser.add_argument('--use_threshold', action='store_true', default=True,
                       help='Use threshold encryption (required for SAMP)')
    parser.add_argument('--isBatch', action='store_true', default=True,
                       help='Use batch encryption')
    parser.add_argument('--enc_batch_size', type=int, default=4096,
                       help='Encryption batch size')
    parser.add_argument('--quan_bits', type=int, default=16,
                       help='Quantization bits')
    parser.add_argument('--quan_alpha', type=float, default=5.0,
                       help='Quantization clipping range (default: 5.0)')
    parser.add_argument('--cuda', type=lambda x: x.lower() == 'true', default=True,
                       help='Use CUDA if available')
    parser.add_argument('--mps', action='store_true', default=False,
                       help='Use MPS if available')
    parser.add_argument('--data_dir', type=str, default='data_dir/',
                       help='Data directory')
    parser.add_argument('--log_dir', type=str, default='log',
                       help='Log directory')
    parser.add_argument('--seed', type=int, default=42,
                       help='Random seed')
    parser.add_argument('--n_runs', type=int, default=5,
                       help='Number of runs per configuration')
    parser.add_argument('--client_scales', type=int, nargs='+', default=None,
                       help='List of client scales to test (default: 4 8 16 32)')
    
    args = parser.parse_args()
    
    # Validate arguments for SAMP
    if not args.enc or args.algorithm != 'paillier' or not args.use_threshold:
        raise ValueError("SAMP sensitivity experiment requires --enc True --algorithm paillier --use_threshold True")
    
    seed_everything(args.seed, args.cuda)
    init_logger(args.log_dir, args.dataset, args)
    device = device_init(args.cuda, args.mps)
    
    # Test different client scales
    client_scales = args.client_scales if args.client_scales else [4, 8, 16, 32]
    results = []
    
    print("="*80)
    print("SAMP (Secure Aggregation with Multi-party Paillier) Sensitivity Experiment")
    print("="*80)
    print(f"Dataset: {args.dataset}")
    print(f"Runs per configuration: {args.n_runs}")
    print(f"Dropout model: At most 1 client dropout per round")
    print("="*80)
    
    for n in client_scales:
        args.n_clients = n
        args.threshold = int(math.ceil(n / 3))
        
        print(f"\n{'='*80}")
        print(f"Testing with n={n}, t={args.threshold}")
        print(f"{'='*80}\n")
        
        aggregation_times = []
        communication_costs = []
        
        for run_id in range(args.n_runs):
            print(f"Run {run_id + 1}/{args.n_runs}...")
            
            # Initialize IPC
            kwargs_IPC = IPC_init(args.n_clients)
            
            # Initialize threshold encryption (DKG)
            threshold_setup = TPSetup(
                security_param=128,
                threshold=args.threshold,
                num_clients=args.n_clients,
                data_dir=args.data_dir,
                algorithm=args.algorithm
            )
            kwargs_IPC.update({
                'threshold_setup': threshold_setup,
                'use_threshold': True
            })
            
            # Simulate dropout: at most 1 client dropout per round
            dropout_clients = []
            if random.random() < 0.5:  # 50% chance of dropout
                dropout_id = random.randint(0, n - 1)
                dropout_clients = [dropout_id]
                print(f"  Simulating dropout: Client {dropout_id} will not participate")
            
            # Communication tracker
            comm_tracker = CommunicationTracker()
            
            # Run aggregation phase
            try:
                comm_tracker, aggregation_time = samp_sensitivity_run(
                    args, kwargs_IPC, device, comm_tracker, dropout_clients=dropout_clients
                )
                communication_cost = comm_tracker.get_total_mb()
                
                aggregation_times.append(aggregation_time)
                communication_costs.append(communication_cost)
                
                print(f"  Aggregation time: {aggregation_time:.4f}s")
                print(f"  Communication: {communication_cost:.4f} MB")
            except Exception as e:
                import traceback
                print(f"  Error in run {run_id + 1}: {e}")
                traceback.print_exc()
                continue
        
        if not aggregation_times:
            print(f"  Warning: No successful runs for n={n}")
            continue
        
        avg_time = np.mean(aggregation_times)
        avg_comm = np.mean(communication_costs)
        std_time = np.std(aggregation_times)
        std_comm = np.std(communication_costs)
        
        results.append({
            'n': n,
            't': args.threshold,
            'avg_time': avg_time,
            'std_time': std_time,
            'avg_comm': avg_comm,
            'std_comm': std_comm
        })
        
        print(f"\nResults for n={n}:")
        print(f"  Avg Aggregation Time: {avg_time:.4f}s (±{std_time:.4f}s)")
        print(f"  Avg Communication: {avg_comm:.4f} MB (±{std_comm:.4f} MB)")
    
    # Print results table
    print(f"\n{'='*80}")
    print("SAMP SENSITIVITY EXPERIMENT RESULTS")
    print(f"{'='*80}\n")
    print("LaTeX table format:")
    print("\\begin{table}[t]")
    print("\\centering")
    print("\\small")
    print("\\caption{Sensitivity of SAMP to the number of participating clients $n$.")
    print("The threshold parameter is set to $t=\\lceil n/3 \\rceil$ for all settings.")
    print("We report per-round aggregation overhead under client dropouts.}")
    print("\\label{tab:sensitivity}")
    print("\\begin{tabular}{c|c|c|c}")
    print("\\toprule")
    print("\\textbf{Setting} &")
    print("\\textbf{$n$} &")
    print("\\textbf{Agg. Time (s)} &")
    print("\\textbf{Comm. (MB)} \\\\")
    print("\\midrule")
    print("\\multirow{4}{*}{SAMP}")
    
    for res in results:
        print(f" & {res['n']}  & {res['avg_time']:.4f} & {res['avg_comm']:.4f} \\\\")
    
    print("\\bottomrule")
    print("\\end{tabular}")
    print("\\end{table}")
    
    # Save results to file (append to existing results if any)
    os.makedirs(args.log_dir, exist_ok=True)
    results_file = os.path.join(args.log_dir, 'samp_sensitivity_results.txt')
    
    # Load existing results to merge
    existing_results = {}
    if os.path.exists(results_file):
        try:
            with open(results_file, 'r') as f:
                content = f.read()
            for line in content.splitlines():
                if line.startswith('n='):
                    n_val = int(line.split(',')[0].split('=')[1])
                    existing_results[n_val] = line
        except Exception as e:
            print(f"Warning: could not read existing results: {e}")
    
    # Update existing results with new ones
    for res in results:
        existing_results[res['n']] = f"n={res['n']}, t={res['t']}:\n  Aggregation Time: {res['avg_time']:.4f}s (±{res['std_time']:.4f}s)\n  Communication: {res['avg_comm']:.4f} MB (±{res['std_comm']:.4f} MB)\n"
    
    with open(results_file, 'w') as f:
        f.write("SAMP Sensitivity Experiment Results\n")
        f.write("="*80 + "\n\n")
        f.write(f"Dataset: {args.dataset}\n")
        f.write(f"Runs per configuration: {args.n_runs}\n")
        f.write(f"Dropout model: At most 1 client dropout per round\n\n")
        for n in sorted(existing_results.keys()):
            f.write(existing_results[n] + "\n")
    
    print(f"\nResults saved to {results_file}")


if __name__ == '__main__':
    main()

