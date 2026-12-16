"""
Server process for SAMP sensitivity experiment - only aggregation phase
"""
import os
import torch
import numpy as np
import time
from threading import Thread
from server import aggregatie_weights, recv_msg, recv_acc
from utils.util import logging
from encryption import samp_utils, samp_verify
import pickle


def samp_sensitivity_server_process(args, kwargs_IPC, total_sum, batch_num, train_weights, test_weights, kwargs, comm_tracker):
    """
    Server process for SAMP sensitivity experiment
    
    Only runs aggregation phase - receives encrypted updates, aggregates, coordinates threshold decryption, and verification
    """
    n_clients = args.n_clients
    rec = {}
    recv_list = [0 for i in range(n_clients)]
    pipe = kwargs_IPC['client_pipes']
    server_pipes = [pipe[idx][1] for idx in range(n_clients)]
    lock = kwargs_IPC['lock']
    flag = kwargs_IPC['flag']
    queues = kwargs_IPC['queues']
    e = kwargs_IPC['e']
    
    use_threshold = kwargs_IPC.get('use_threshold', False)
    if not use_threshold:
        raise ValueError("SAMP requires threshold encryption")
    
    threshold = args.threshold if hasattr(args, 'threshold') and args.threshold else (n_clients // 2 + 1)
    
    # Get dropout clients
    dropout_clients = kwargs_IPC.get('dropout_clients', [])
    if dropout_clients:
        print(f"Server: Simulating dropout - Clients {dropout_clients} will not participate")
    
    # Get Paillier encryption tools
    enc_tools = kwargs_IPC.get('enc_tools', {})
    if not enc_tools:
        raise ValueError("enc_tools not found in kwargs_IPC")
    
    rep_num = [1] * args.n_clients
    weights_client = [weight for weight in train_weights]
    participation_list = [0 for _ in range(n_clients)]
    
    print("Server: Waiting for client uploads...")
    
    # Receive encrypted updates from clients (excluding dropout clients)
    threads = []
    for idx in range(n_clients):
        if idx in dropout_clients:
            # Skip dropout clients
            recv_list[idx] = 1  # Mark as received (but empty)
            continue
        if recv_list[idx] == 0:
            client_pipe = server_pipes[idx]
            thread = Thread(target=recv_msg, args=(idx, client_pipe, lock, recv_list, rec, participation_list))
            threads.append(thread)
            thread.start()
    
    for thread in threads:
        thread.join(timeout=10)
    
    # Wait for all participating clients
    wait_bound = n_clients - len(dropout_clients)
    wait_time = n_clients
    for i in range(args.n_clients):
        wait_time -= recv_list[i]
    while wait_time != wait_bound:
        time.sleep(0.1)
        wait_time = n_clients
        for i in range(args.n_clients):
            wait_time -= recv_list[i]
    
    # Track communication: client -> server (upload phase)
    for c_id, value in rec.items():
        comm_tracker.track_send(int(c_id), 'server', value)
    
    print(f"Server: Received updates from {len(rec)} clients")
    print("Server: Starting aggregation...")
    
    # Start timing aggregation phase
    # From receiving all updates to completing verification
    agg_start = time.perf_counter()
    
    # Aggregate weights using threshold Paillier
    weights, agg_res, shares_for_clients, U_1, _, _ = aggregatie_weights(
        rec, recv_list, weights_client, total_sum, batch_num, [], 
        args, enc_tools, rep_num, use_threshold=True
    )
    
    print(f"Server: Aggregation completed. Participating clients: {U_1}")
    
    # Send to clients: (c, {e_{j,i}}, U_1)
    for client_id in range(n_clients):
        if client_id in dropout_clients:
            # Do not send to clients that are not running
            continue
        if client_id in U_1:
            client_shares = shares_for_clients.get(client_id, {})
            msg = [agg_res, client_shares, U_1]
            queues[client_id].put(msg)
            comm_tracker.track_send('server', client_id, msg)
        else:
            # Not participating
            queues[client_id].put([[], {}, []])
    
    e.set()  # Signal clients to proceed with partial decryption
    
    # Wait for partial decryption shares
    print("Server: Waiting for partial decryption shares...")
    time.sleep(5)
    partial_decrypt_rec = {}
    recv_acc_list = [0 for i in range(n_clients)]
    
    send_pipes = [kwargs_IPC['send_pipes'][i][1] for i in range(n_clients)]
    threads = []
    for idx in range(n_clients):
        if idx in dropout_clients:
            # Skip dropout clients
            recv_acc_list[idx] = 1
            continue
        if recv_acc_list[idx] == 0:
            client_pipe = send_pipes[idx]
            thread = Thread(target=recv_acc, args=(idx, client_pipe, recv_acc_list, partial_decrypt_rec))
            threads.append(thread)
            thread.start()
    
    for thread in threads:
        thread.join(timeout=5)
    
    # Track communication: client -> server (partial decryption phase)
    for c_id, value in partial_decrypt_rec.items():
        comm_tracker.track_send(int(c_id), 'server', value)
    
    # Collect partial decryption shares
    U_2 = []
    partial_shares_list = []
    r_ij_dict_all = {}
    
    for idx, value in partial_decrypt_rec.items():
        c_id = value[0]
        partial_share = value[1]
        r_ij_dict = value[2]
        
        U_2.append(c_id)
        partial_shares_list.append(partial_share)
        r_ij_dict_all[c_id] = r_ij_dict
    
    print(f"Server: Received partial decryption from {len(U_2)} clients")
    
    if len(U_2) < threshold:
        logging(f"Not enough partial decryption shares: {len(U_2)} < {threshold}", args)
        flag.value = True
        if 'agg_time_shared' in kwargs_IPC:
            kwargs_IPC['agg_time_shared'].value = time.perf_counter() - agg_start
        return
    
    # Combine partial decryption shares (simulated: server decrypts the aggregated packed ciphertext once)
    combine_begin = time.perf_counter()
    cls_paillier = enc_tools.get('cls_paillier')
    if cls_paillier is None:
        raise ValueError("Server: Paillier cipher not found for threshold combine")
    combined_weights = samp_utils.samp_decrypt_packed(agg_res, cls_paillier)
    combine_end = time.perf_counter()

    print(f"Server: Combined partial decryption (simulated) time: {combine_end-combine_begin:.4f}s")
    
    # Prepare r_ji for each client
    r_ji_for_clients = {}
    for target_id in U_2:
        r_ji_for_clients[target_id] = {}
        for sender_id in U_2:
            if sender_id != target_id and sender_id in r_ij_dict_all:
                if target_id in r_ij_dict_all[sender_id]:
                    r_ji_for_clients[target_id][sender_id] = r_ij_dict_all[sender_id][target_id]
    
    # Send combined result and r_ji to clients for verification
    e.clear()
    for client_id in range(n_clients):
        if client_id in dropout_clients:
            # Do not send to clients that are not running
            continue
        if client_id in U_2:
            r_ji = r_ji_for_clients.get(client_id, {})
            msg = [combined_weights, r_ji, U_2]
            queues[client_id].put(msg)
            comm_tracker.track_send('server', client_id, msg)
        else:
            queues[client_id].put([[], {}, []])
    
    e.set()  # Signal clients to proceed with verification

    # Post-candidate tags: collect 9 tags from every client in U_2, return sums.
    tag_rec = {}
    recv_tag_list = [0 for _ in range(n_clients)]
    threads = []
    for idx in U_2:
        thread = Thread(target=recv_acc, args=(idx, send_pipes[idx], recv_tag_list, tag_rec))
        threads.append(thread)
        thread.start()
    for thread in threads:
        thread.join(timeout=60)
    for c_id, value in tag_rec.items():
        comm_tracker.track_send(int(c_id), 'server', value)
    tag_vectors = [value[1] for value in tag_rec.values()]
    tag_ids = sorted(value[0] for value in tag_rec.values())
    tag_sums = samp_verify.sum_vectors(tag_vectors) if tag_vectors else None
    for client_id in U_2:
        msg = [tag_sums, tag_ids]
        queues[client_id].put(msg)
        comm_tracker.track_send('server', client_id, msg)

    # Wait for verification to complete (give clients time)
    time.sleep(3)
    
    # End timing (aggregation and verification complete)
    agg_end = time.perf_counter()
    aggregation_time = agg_end - agg_start
    
    print(f"Server: Aggregation completed in {aggregation_time:.4f}s")
    print(f"Server: Total communication: {comm_tracker.get_total_mb():.4f} MB")
    
    # Store aggregation time in shared memory
    if 'agg_time_shared' in kwargs_IPC:
        kwargs_IPC['agg_time_shared'].value = aggregation_time
    
    # Wait a bit for clients to finish verification and see the flag
    time.sleep(2)
    flag.value = True
    e.clear()
    
    # Explicitly close IPC resources to help Windows spawn processes exit cleanly
    try:
        for q in queues:
            q.close()
            q.join_thread()
    except Exception:
        pass

