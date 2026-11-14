"""
BBGLR Simulation

Local simulation of n clients + 1 server with support for random dropout
"""
import argparse
import numpy as np
import time
from typing import List, Dict
from .protocol import BBGLRServer, BBGLRClient
from .crypto import KeyAgreement


def simulate_round(n: int, t: int, dim: int, dropout_round2: int = 0, seed: int = 42):
    """
    Simulate one round of BBGLR protocol
    
    Args:
        n: Number of clients
        t: Threshold (minimum clients needed)
        dim: Dimension of update vectors
        dropout_round2: Number of clients to dropout in Round 2
        seed: Random seed
        
    Returns:
        Dictionary with results
    """
    np.random.seed(seed)
    
    # Initialize server
    server = BBGLRServer(threshold=t, params_dim=dim)
    
    # Generate client IDs and key agreements
    client_ids = list(range(n))
    client_pubkeys = {}
    client_key_agreements = {}  # Store key agreements for clients
    clients = {}
    
    # Initialize key agreements and public keys for all clients
    for client_id in client_ids:
        ka = KeyAgreement()
        pubkey = ka.get_public_key_bytes()
        client_pubkeys[client_id] = pubkey
        client_key_agreements[client_id] = ka
    
    # Register clients with server
    server.register_clients(client_ids, client_pubkeys)
    
    # Create clients with pre-generated key agreements to ensure consistency
    for client_id in client_ids:
        client = BBGLRClient(
            client_id=client_id,
            all_client_ids=client_ids,
            all_client_pubkeys=client_pubkeys,
            params_dim=dim,
            seed=seed + client_id,
            key_agreement=client_key_agreements[client_id]  # Use pre-generated key agreement
        )
        client.setup(threshold=t, seed=seed + client_id)
        clients[client_id] = client
    
    # Generate random updates for each client
    true_updates = {}
    for client_id in client_ids:
        true_updates[client_id] = np.random.randn(dim).astype(np.float64)
    
    # Round 0: Server advertises
    start_time = time.time()
    round0_msg = server.round0_advertise()
    round0_time = time.time() - start_time
    
    # Round 1: Clients upload masked updates
    start_time = time.time()
    round1_payloads = {}
    for client_id in client_ids:
        payload = clients[client_id].round1_upload(
            true_updates[client_id],
            round0_msg['round_id']
        )
        round1_payloads[client_id] = payload
    
    server.round1_collect_ciphertexts(round1_payloads)
    round1_msg = server.round1_broadcast_to_clients()
    round1_time = time.time() - start_time
    
    # Round 2: Select clients to dropout
    online_clients = set(round1_msg['online_clients'])
    if dropout_round2 > 0 and dropout_round2 < len(online_clients):
        dropout_ids = np.random.choice(
            list(online_clients),
            size=dropout_round2,
            replace=False
        )
        round2_responders = online_clients - set(dropout_ids)
    else:
        round2_responders = online_clients
    
    # Round 2: Remaining clients upload unmask shares
    start_time = time.time()
    round2_shares = {}
    for client_id in round2_responders:
        share = clients[client_id].round2_upload(round1_msg)
        round2_shares[client_id] = share
    
    server.round2_collect_unmask_shares(round2_shares)
    round2_time = time.time() - start_time
    
    # Finalize: Server computes aggregated update
    start_time = time.time()
    aggregated = server.finalize()
    finalize_time = time.time() - start_time
    
    # Compute ground truth
    ground_truth = np.zeros(dim, dtype=np.float64)
    for client_id in round2_responders:
        ground_truth += true_updates[client_id]
    
    # Compute error
    error = np.linalg.norm(aggregated - ground_truth)
    max_error = np.max(np.abs(aggregated - ground_truth))
    
    return {
        'aggregated': aggregated,
        'ground_truth': ground_truth,
        'error_l2': error,
        'error_max': max_error,
        'online_clients': len(online_clients),
        'round2_responders': len(round2_responders),
        'dropout_count': len(online_clients) - len(round2_responders),
        'round0_time': round0_time,
        'round1_time': round1_time,
        'round2_time': round2_time,
        'finalize_time': finalize_time,
        'total_time': round0_time + round1_time + round2_time + finalize_time
    }


def main():
    parser = argparse.ArgumentParser(description='BBGLR Secure Aggregation Simulation')
    parser.add_argument('--n', type=int, default=8, help='Number of clients')
    parser.add_argument('--t', type=int, default=3, help='Threshold (minimum clients needed)')
    parser.add_argument('--dim', type=int, default=1000, help='Dimension of update vectors')
    parser.add_argument('--dropout', type=int, default=2, help='Number of clients to dropout in Round 2')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    parser.add_argument('--rounds', type=int, default=1, help='Number of rounds to simulate')
    
    args = parser.parse_args()
    
    print("="*80)
    print("BBGLR Secure Aggregation Simulation")
    print("="*80)
    print(f"Configuration:")
    print(f"  Clients (n): {args.n}")
    print(f"  Threshold (t): {args.t}")
    print(f"  Dimension: {args.dim}")
    print(f"  Dropout in Round 2: {args.dropout}")
    print(f"  Seed: {args.seed}")
    print(f"  Rounds: {args.rounds}")
    print("="*80)
    
    all_errors_l2 = []
    all_errors_max = []
    all_times = []
    
    for round_num in range(args.rounds):
        print(f"\nRound {round_num + 1}/{args.rounds}:")
        result = simulate_round(
            n=args.n,
            t=args.t,
            dim=args.dim,
            dropout_round2=args.dropout,
            seed=args.seed + round_num
        )
        
        print(f"  Online clients: {result['online_clients']}")
        print(f"  Round 2 responders: {result['round2_responders']}")
        print(f"  Dropout count: {result['dropout_count']}")
        print(f"  L2 error: {result['error_l2']:.6e}")
        print(f"  Max error: {result['error_max']:.6e}")
        print(f"  Round 0 time: {result['round0_time']:.4f}s")
        print(f"  Round 1 time: {result['round1_time']:.4f}s")
        print(f"  Round 2 time: {result['round2_time']:.4f}s")
        print(f"  Finalize time: {result['finalize_time']:.4f}s")
        print(f"  Total time: {result['total_time']:.4f}s")
        
        all_errors_l2.append(result['error_l2'])
        all_errors_max.append(result['error_max'])
        all_times.append(result['total_time'])
    
    print("\n" + "="*80)
    print("Summary:")
    print(f"  Average L2 error: {np.mean(all_errors_l2):.6e}")
    print(f"  Average max error: {np.mean(all_errors_max):.6e}")
    print(f"  Average total time: {np.mean(all_times):.4f}s")
    print("="*80)


if __name__ == '__main__':
    main()

