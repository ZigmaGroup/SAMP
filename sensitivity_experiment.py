"""
Sensitivity Experiment for SecureAgg
Evaluates aggregation overhead under different client scales
"""
import argparse
import os
import torch
import torch.multiprocessing as mp
import random
import numpy as np
import tenseal as ts
import time
import pickle
from collections import defaultdict

from utils.util import logging
from fed import run
from encryption.paillier import PaillierCipher
from encryption.dkg import TPSetup
from main import seed_everything, init_logger, device_init, IPC_init


class CommunicationTracker:
    """Track communication costs"""
    def __init__(self):
        self.client_to_server = defaultdict(int)  # {client_id: bytes}
        self.server_to_client = defaultdict(int)  # {client_id: bytes}
        self.total_bytes = 0
    
    def track_send(self, sender_id, receiver_id, data):
        """Track data sent from sender to receiver"""
        size = self._get_size(data)
        if receiver_id == 'server':
            self.client_to_server[sender_id] += size
        else:
            self.server_to_client[receiver_id] += size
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


def sensitivity_run(args, kwargs_IPC, device, comm_tracker):
    """
    Run sensitivity experiment - only aggregation phase
    """
    from utils.dataset import load_dataset, load_exist
    from utils.util import init_prop
    from client import params_tolist
    
    # Load dataset (minimal - just for model initialization)
    train_file = os.path.join(args.data_dir, args.dataset + '_train')
    if not os.path.exists(train_file):
        client_train_datasets, client_test_datasets, data_info, server_test_sets = load_dataset(args)
    else:
        client_train_datasets, client_test_datasets, data_info, server_test_sets = load_exist(args)
    
    train_weights, test_weights = init_prop(client_train_datasets, client_test_datasets, args.n_clients)
    
    kwargs = {'batch_size': args.batch_size, 'shuffle': True, 'drop_last': True}
    if args.cuda and torch.cuda.is_available():
        kwargs.update({'num_workers': 0, 'pin_memory': True})
    
    model = model_init(args.dataset, device)
    params_list, params_num, layer_shape = params_tolist(model)
    total_sum = sum(params_num.values())
    
    if args.enc and args.algorithm == 'paillier':
        if 'enc_tools' not in kwargs_IPC:
            from encryption.paillier import PaillierCipher
            enc_tools = {}
            cls_paillier = PaillierCipher()
            cls_paillier.generate_key(n_length=2048)
            mod = pow(cls_paillier.get_n(), 2)
            enc_tools['cls_paillier'] = cls_paillier
            enc_tools['mod'] = mod
            enc_tools['num_bits_per_batch'] = (cls_paillier.get_n() ** 2).bit_length()
            kwargs_IPC['enc_tools'] = enc_tools
            # BatchCrypt: Store public key separately for clients
            public_key = cls_paillier.get_public_key()
            kwargs_IPC['paillier_public_key'] = public_key
        enc_tools = kwargs_IPC['enc_tools']
        enc_tools.update({'total_params': total_sum})
        kwargs_IPC.update({'enc_tools': enc_tools})
    
    batch_num = int(np.ceil(total_sum / args.enc_batch_size))
    
    # Add communication tracker to IPC
    kwargs_IPC['comm_tracker'] = comm_tracker
    
    # Run only aggregation phase (simulate one round)
    from sensitivity_server import sensitivity_server_process
    from sensitivity_client import sensitivity_client_process
    
    processes = []
    for rank in range(args.n_clients + 1):
        if rank == 0:
            p = mp.Process(target=sensitivity_server_process, args=(
                args, kwargs_IPC, total_sum, batch_num, train_weights, test_weights, kwargs, comm_tracker))
        else:
            p = mp.Process(target=sensitivity_client_process, args=(
                rank - 1, args, model, device, kwargs_IPC, train_weights, comm_tracker))
        p.start()
        processes.append(p)
    
    for p in processes:
        p.join()
    
    # Get aggregation time from server
    aggregation_time = kwargs_IPC.get('aggregation_time', 0)
    
    return comm_tracker, aggregation_time


def model_init(dataset, device):
    """Model initialization"""
    from models.model import LeNet_mnist, CNN_fmnist, resnet20, CNN_cifar
    from models.resnet50 import resnet50
    
    if dataset == 'MNIST':
        model = LeNet_mnist().to(device)
    elif dataset == 'FashionMNIST':
        model = CNN_fmnist().to(device)
    elif dataset == 'CIFAR10':
        model = resnet20(in_channels=3, num_classes=10).to(device)
    elif dataset == 'CIFAR100':
        model = resnet50(in_channels=3, num_classes=100).to(device)
    else:
        raise ValueError("Invalid dataset")
    return model


def main():
    """Main function for sensitivity experiment"""
    mp.set_start_method('spawn', force=True)
    
    # Parse arguments
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', type=str, default='MNIST')
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--lr', type=float, default=0.001)
    parser.add_argument('--n_clients', type=int, default=8)
    parser.add_argument('--threshold', type=int, default=None)
    parser.add_argument('--algorithm', type=str, default='ckks')
    parser.add_argument('--enc', action='store_true', default=True)
    parser.add_argument('--use_threshold', action='store_true', default=True)
    parser.add_argument('--isBatch', action='store_true', default=True)
    parser.add_argument('--enc_batch_size', type=int, default=4096)
    parser.add_argument('--cuda', action='store_true', default=True)
    parser.add_argument('--mps', action='store_true', default=False)
    parser.add_argument('--data_dir', type=str, default='data_dir/')
    parser.add_argument('--log_dir', type=str, default='log')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--n_runs', type=int, default=3, help='Number of runs per configuration')
    
    args = parser.parse_args()
    
    seed_everything(args.seed, args.cuda)
    init_logger(args.log_dir, args.dataset, args)
    device = device_init(args.cuda, args.mps)
    
    # Test different client scales
    client_scales = [4, 8, 16, 32]
    results = []
    
    for n in client_scales:
        args.n_clients = n
        args.threshold = int(np.ceil(n / 3))
        
        print(f"\n{'='*60}")
        print(f"Testing with n={n}, t={args.threshold}")
        print(f"{'='*60}\n")
        
        aggregation_times = []
        communication_costs = []
        
        for run_id in range(args.n_runs):
            print(f"Run {run_id + 1}/{args.n_runs}...")
            
            # Initialize IPC
            kwargs_IPC = IPC_init(args.n_clients)
            
            # Initialize encryption
            if args.enc and args.use_threshold:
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
            else:
                kwargs_IPC.update({'use_threshold': False})
            
            # Communication tracker
            comm_tracker = CommunicationTracker()
            
            # Run aggregation phase
            comm_tracker, aggregation_time = sensitivity_run(args, kwargs_IPC, device, comm_tracker)
            communication_cost = comm_tracker.get_total_mb()
            
            aggregation_times.append(aggregation_time)
            communication_costs.append(communication_cost)
            
            print(f"  Aggregation time: {aggregation_time:.4f}s")
            print(f"  Communication: {communication_cost:.4f} MB")
        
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
    print(f"\n{'='*60}")
    print("SENSITIVITY EXPERIMENT RESULTS")
    print(f"{'='*60}\n")
    print("LaTeX table format:")
    print("\\begin{table}[t]")
    print("\\centering")
    print("\\small")
    print("\\caption{Sensitivity of \\name to the number of participating clients $n$.")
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
    print("\\multirow{4}{*}{Threshold scaling}")
    
    for res in results:
        print(f" & {res['n']}  & {res['avg_time']:.4f} & {res['avg_comm']:.4f} \\\\")
    
    print("\\bottomrule")
    print("\\end{tabular}")
    print("\\end{table}")
    
    # Save results to file
    results_file = os.path.join(args.log_dir, 'sensitivity_results.txt')
    with open(results_file, 'w') as f:
        f.write("Sensitivity Experiment Results\n")
        f.write("="*60 + "\n\n")
        for res in results:
            f.write(f"n={res['n']}, t={res['t']}:\n")
            f.write(f"  Aggregation Time: {res['avg_time']:.4f}s (±{res['std_time']:.4f}s)\n")
            f.write(f"  Communication: {res['avg_comm']:.4f} MB (±{res['std_comm']:.4f} MB)\n\n")
    
    print(f"\nResults saved to {results_file}")


if __name__ == '__main__':
    main()

