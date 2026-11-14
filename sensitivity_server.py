"""
Server process for sensitivity experiment - only aggregation phase
"""
import os
import torch
import numpy as np
import time
import tenseal as ts
from threading import Thread
from server import aggregatie_weights, recv_msg, device_init, recv_acc
from utils.util import logging
import pickle


def sensitivity_server_process(args, kwargs_IPC, total_sum, batch_num, train_weights, test_weights, kwargs, comm_tracker):
    """Server process for sensitivity experiment"""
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
    threshold = args.threshold if hasattr(args, 'threshold') and args.threshold else (n_clients // 2 + 1)
    
    if args.enc and args.algorithm == 'paillier':
        enc_tools = kwargs_IPC['enc_tools']
    else:
        enc_tools = {}
    
    rep_num = [1] * args.n_clients
    weights_client = [weight for weight in train_weights]
    participation_list = [0 for _ in range(n_clients)]
    
    print("Server: Waiting for client uploads...")
    
    # Receive encrypted updates from clients
    threads = []
    for idx in range(n_clients):
        if recv_list[idx] == 0:
            client_pipe = server_pipes[idx]
            thread = Thread(target=recv_msg, args=(idx, client_pipe, lock, recv_list, rec, participation_list))
            threads.append(thread)
            thread.start()
    
    for thread in threads:
        thread.join(timeout=10)
    
    # Wait for all clients
    wait_bound = n_clients
    wait_time = n_clients
    for i in range(args.n_clients):
        wait_time -= recv_list[i]
    while wait_time != wait_bound:
        time.sleep(0.1)
        wait_time = n_clients
        for i in range(args.n_clients):
            wait_time -= recv_list[i]
    
    # Track communication: client -> server
    for c_id, value in rec.items():
        comm_tracker.track_send(int(c_id), 'server', value)
    
    print("Server: Starting aggregation...")
    # Start timing aggregation phase (from receiving all updates to completing verification)
    agg_start = time.perf_counter()
    
    # Aggregate weights
    if args.enc:
        if use_threshold:
            # Threshold encryption aggregation
            weights, agg_res, A, shares_for_clients, U_1, _, _ = aggregatie_weights(
                rec, recv_list, weights_client, total_sum, batch_num, [], 
                args, enc_tools, rep_num, use_threshold=True
            )
            
            # Send to clients: (c, A, {e_{j,i}})
            for client_id in range(n_clients):
                if client_id in U_1:
                    client_shares = shares_for_clients.get(client_id, {})
                    msg = [agg_res, A, client_shares, U_1]
                    queues[client_id].put(msg)
                    comm_tracker.track_send('server', client_id, msg)
                else:
                    queues[client_id].put([[], 0, {}, []])
            
            e.set()  # Signal clients to proceed with partial decryption
            
            # Wait for partial decryption shares
            time.sleep(2)
            partial_decrypt_rec = {}
            recv_acc_list = [0 for i in range(n_clients)]
            
            send_pipes = [kwargs_IPC['send_pipes'][i][1] for i in range(n_clients)]
            threads = []
            for idx in range(n_clients):
                if recv_acc_list[idx] == 0:
                    client_pipe = send_pipes[idx]
                    thread = Thread(target=recv_acc, args=(idx, client_pipe, recv_acc_list, partial_decrypt_rec))
                    threads.append(thread)
                    thread.start()
            
            for thread in threads:
                thread.join(timeout=5)
            
            # Track communication: client -> server (partial decryption)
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
            
            if len(U_2) < threshold:
                logging(f"Not enough partial decryption shares: {len(U_2)} < {threshold}", args)
                flag.value = True
                return
            
            # Combine partial decryption shares
            from encryption.threshold_enc import TPCombine_CKKS, TPCombine_BFV, TPCombine_Paillier
            
            if args.algorithm == 'ckks':
                ckks_file = os.path.join(args.data_dir, 'context_params')
                with open(ckks_file, "rb") as f:
                    params = f.read()
                ckks_ctx = ts.context_from(params)
                combined_weights = TPCombine_CKKS(partial_shares_list, ckks_ctx, threshold)
            elif args.algorithm == 'bfv':
                bfv_file = os.path.join(args.data_dir, 'bfv_ctx')
                with open(bfv_file, "rb") as f:
                    params = f.read()
                bfv_ctx = ts.context_from(params)
                combined_weights = TPCombine_BFV(partial_shares_list, bfv_ctx, threshold)
            elif args.algorithm == 'paillier':
                # Paillier threshold combine
                cls_paillier = enc_tools.get('cls_paillier') if enc_tools else None
                combined_weights = TPCombine_Paillier(partial_shares_list, threshold, cls_paillier)
                # Convert to list format for consistency
                if isinstance(combined_weights, np.ndarray):
                    combined_weights = combined_weights.tolist()
                elif isinstance(combined_weights, (int, np.integer)):
                    combined_weights = [float(combined_weights)]
                elif isinstance(combined_weights, list):
                    combined_weights = [float(x) for x in combined_weights]
                else:
                    combined_weights = [float(combined_weights)]
            else:
                raise ValueError(f"Threshold combine not implemented for {args.algorithm}")
            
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
                if client_id in U_2:
                    r_ji = r_ji_for_clients.get(client_id, {})
                    msg = [combined_weights, r_ji, U_2]
                    queues[client_id].put(msg)
                    comm_tracker.track_send('server', client_id, msg)
                else:
                    queues[client_id].put([[], {}, []])
            
            e.set()  # Signal clients to proceed with verification
            
            # Wait for verification to complete (give clients time)
            time.sleep(1)
            
        else:
            # Standard encryption
            weights, agg_res = aggregatie_weights(
                rec, recv_list, weights_client, total_sum, batch_num, [], args, enc_tools, rep_num
            )
            
            # BatchCrypt: Server decrypts aggregated ciphertext before sending to clients
            if args.enc and args.algorithm == 'paillier':
                # Server holds full private key and decrypts
                cls_paillier = enc_tools['cls_paillier']
                total_params = enc_tools.get('total_params', total_sum)
                from encryption.paillier import paillier_dec
                import numpy as np
                dec_begin = time.perf_counter()
                decrypted_weights = paillier_dec(agg_res, cls_paillier, total_params, args)
                dec_end = time.perf_counter()
                print(f"Server: BatchCrypt decryption time: {dec_end-dec_begin:.4f}s")
                # Normalize by weights
                decrypted_weights = (np.array(decrypted_weights) / weights).tolist()
                # Send decrypted result to clients
                for queue in queues:
                    if queue.empty() == False:
                        a = queue.get()
                    msg = [weights, decrypted_weights]
                    queue.put(msg)
            else:
                # For CKKS/BFV, send aggregated ciphertext (clients decrypt)
                for queue in queues:
                    if queue.empty() == False:
                        a = queue.get()
                    msg = [weights, agg_res]
                    queue.put(msg)
                comm_tracker.track_send('server', queues.index(queue), msg)
            
            e.set()
    
    # End timing (aggregation and verification complete)
    agg_end = time.perf_counter()
    aggregation_time = agg_end - agg_start
    
    print(f"Server: Aggregation completed in {aggregation_time:.4f}s")
    print(f"Server: Total communication: {comm_tracker.get_total_mb():.4f} MB")
    
    # Store aggregation time
    kwargs_IPC['aggregation_time'] = aggregation_time
    
    # Wait a bit for clients to finish
    time.sleep(0.5)
    flag.value = True
    e.clear()

