"""
Client process for sensitivity experiment - only aggregation phase

Communication-cost experiment for the threshold CKKS/BFV/BatchCrypt
baselines. These baselines decode to floating-point weights, so there is no
exact integer aggregate for the SAMP projection check
(``encryption.samp_verify``); the former float-scaled placeholder tag and its
check were removed rather than kept as an unsound verification.
"""
import os
import torch
import numpy as np
import time
import random
import tenseal as ts
from client import params_tolist
from encryption.ckks import ckks_enc
from encryption.bfv import bfv_enc
from encryption.threshold_enc import TPPartialDec_CKKS, TPPartialDec_BFV
import pickle


def sensitivity_client_process(rank, args, model, device, kwargs_IPC, train_weights, comm_tracker):
    """Client process for sensitivity experiment"""
    torch.manual_seed(args.seed + rank)
    queue = kwargs_IPC['queues'][rank]
    e = kwargs_IPC['e']
    lock = kwargs_IPC['lock']
    pipe = kwargs_IPC['client_pipes'][rank][0]
    flag = kwargs_IPC['flag']
    acc_pipe = kwargs_IPC['send_pipes'][rank][0]
    self_weight = train_weights[rank]
    
    use_threshold = kwargs_IPC.get('use_threshold', False)
    
    if use_threshold:
        # Initialize threshold encryption setup
        threshold_setup = kwargs_IPC['threshold_setup']
        sk_i_share = threshold_setup['sk_shares'][rank]
        
        # Load full context for partial decryption
        if args.algorithm == 'ckks':
            full_ctx_file = os.path.join(args.data_dir, 'context_params_full')
            with open(full_ctx_file, "rb") as f:
                full_params = f.read()
            full_ctx = ts.context_from(full_params)
            sk_i = full_ctx.secret_key()
        elif args.algorithm == 'bfv':
            full_ctx_file = os.path.join(args.data_dir, 'bfv_ctx_full')
            with open(full_ctx_file, "rb") as f:
                full_params = f.read()
            full_ctx = ts.context_from(full_params)
            sk_i = full_ctx.secret_key()
        else:
            sk_i = None
        
        enc_tools = {}
    else:
        # Standard encryption setup
        if args.enc and args.algorithm == 'paillier':
            # BatchCrypt: Client only gets public key, no private key
            if 'paillier_public_key' in kwargs_IPC:
                from encryption.paillier import PaillierCipher
                public_key = kwargs_IPC['paillier_public_key']
                cls_paillier_client = PaillierCipher()
                cls_paillier_client.set_public_key(public_key)
                enc_tools = {
                    'cls_paillier': cls_paillier_client,  # Only public key, no private key
                    'mod': kwargs_IPC['enc_tools']['mod'],
                    'num_bits_per_batch': kwargs_IPC['enc_tools']['num_bits_per_batch']
                }
            else:
                # Fallback: use full enc_tools (for backward compatibility)
                enc_tools = kwargs_IPC.get('enc_tools', {})
        else:
            enc_tools = {}
        threshold_setup = None
        sk_i = None
    
    # Generate random model parameters (simulate training)
    params_list, params_num, layer_shape = params_tolist(model)
    total_sum = sum(params_num.values())
    
    # Simulate model update with random values
    params_list = [random.uniform(-0.1, 0.1) for _ in range(total_sum)]
    
    if args.enc and args.algorithm == 'paillier':
        enc_tools.update({'total_params': total_sum})
    
    print(f"Client {rank}: Generating encrypted update...")
    
    if args.enc:
        if use_threshold:
            # Threshold encryption protocol: Local Training and Upload Phase
            epoch = 0  # Single round
            
            # 1. Encrypt model update
            if args.algorithm == 'ckks':
                ckks_file = os.path.join(args.data_dir, 'context_params')
                with open(ckks_file, "rb") as f:
                    params = f.read()
                ckks_ctx = ts.context_from(params)
                cipher = ckks_enc(
                    params_list, ckks_ctx, isBatch=args.isBatch, 
                    batch_size=args.enc_batch_size, topk=0.2, round=epoch, 
                    randk_seed=args.seed, is_spars='full'
                )
            elif args.algorithm == 'bfv':
                bfv_file = os.path.join(args.data_dir, 'bfv_ctx')
                with open(bfv_file, "rb") as f:
                    params = f.read()
                bfv_ctx = ts.context_from(params)
                cipher = bfv_enc(params_list, bfv_ctx, args)
            elif args.algorithm == 'paillier':
                # Paillier encryption
                from encryption.paillier import paillier_enc
                cls_paillier = enc_tools['cls_paillier']
                cipher = paillier_enc(params_list, cls_paillier, args)
            
            # Send to server: (c_i, {}); no verification shares for these baselines
            msg = [rank, cipher, {}]
            pipe.send(msg)
            comm_tracker.track_send(rank, 'server', msg)
            
            # Wait for server aggregation
            e.wait()
            global_list = queue.get()
            
            aggregated_cipher = global_list[0]
            
            # Distributed Decryption Phase
            # 1. Compute partial decryption
            partial_shares = []
            for cipher_serial in aggregated_cipher:
                if cipher_serial == 0:
                    partial_shares.append(pickle.dumps([0]))
                else:
                    if args.algorithm == 'ckks':
                        ckks_file = os.path.join(args.data_dir, 'context_params')
                        with open(ckks_file, "rb") as f:
                            params = f.read()
                        ckks_ctx = ts.context_from(params)
                        partial_share = TPPartialDec_CKKS(sk_i, cipher_serial, ckks_ctx)
                        partial_shares.append(partial_share)
                    elif args.algorithm == 'bfv':
                        bfv_file = os.path.join(args.data_dir, 'bfv_ctx')
                        with open(bfv_file, "rb") as f:
                            params = f.read()
                        bfv_ctx = ts.context_from(params)
                        partial_share = TPPartialDec_BFV(sk_i, cipher_serial, bfv_ctx)
                        partial_shares.append(partial_share)
                    elif args.algorithm == 'paillier':
                        # Paillier partial decryption
                        from encryption.threshold_enc import TPPartialDec_Paillier
                        cls_paillier = enc_tools['cls_paillier']
                        partial_share = TPPartialDec_Paillier(sk_i, cipher_serial, cls_paillier, threshold_setup)
                        partial_shares.append(partial_share)
            
            # Send partial decryption to server (no offset shares)
            msg = [rank, partial_shares, {}]
            acc_pipe.send(msg)
            comm_tracker.track_send(rank, 'server', msg)
            
            # Wait for server to combine and send back
            e.wait()
            verification_data = queue.get()
            
            if len(verification_data) >= 3 and rank in verification_data[2]:
                global_weights = verification_data[0]
                print(f"Client {rank}: Received combined result (no SAMP verification for this baseline)")
        else:
            # Standard encryption (simplified)
            from client import enc_params
            cipher = enc_params(params_list, enc_tools, args, epoch=0)
            msg = [rank, cipher]
            pipe.send(msg)
            comm_tracker.track_send(rank, 'server', msg)
            
            e.wait()
            global_list = queue.get()
            
            # BatchCrypt: Server already decrypted for Paillier, client just receives result
            if args.enc and args.algorithm == 'paillier':
                # Server has already decrypted, just use the result
                involved_frac = global_list[0]
                global_weights = global_list[1]
                global_weights = (np.array(global_weights) / involved_frac).tolist()[:total_sum]
                print(f"Client {rank}: Received decrypted weights from server (BatchCrypt)")
            # For CKKS/BFV, decryption would happen here if needed
    else:
        # Plaintext
        msg = [rank, params_list]
        pipe.send(msg)
        comm_tracker.track_send(rank, 'server', msg)
    
    print(f"Client {rank}: Finished")
    
    while not flag.value:
        time.sleep(0.1)

