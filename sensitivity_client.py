"""
Client process for sensitivity experiment - only aggregation phase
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
from encryption.secret_sharing import SShare, SSrecon
from encryption.key_agreement import KeyAgreement
from encryption.authenticated_enc import AEnc_message, AEDec_message
from encryption.prg import PRG_vector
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
        key_agreement = threshold_setup['key_agreements'][rank]
        public_keys = threshold_setup['public_keys']
        alpha = threshold_setup['alpha']
        threshold = threshold_setup['threshold']
        n_clients = threshold_setup['num_clients']
        
        # Pre-compute pairwise keys
        pairwise_keys = {}
        for j in range(n_clients):
            if j != rank:
                k_ij = key_agreement.KAgree(public_keys[j])
                pairwise_keys[j] = k_ij
        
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
        pairwise_keys = {}
        alpha = None
        threshold = None
        n_clients = args.n_clients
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
            
            # 2. Compute masking value: π_i = ⟨r_e, w_i⟩ + β_i
            modulus = 2147483647
            r_e = PRG_vector(alpha, epoch, len(params_list), modulus)
            beta_i = random.randint(0, modulus - 1)
            w_i_mod = np.array([int(p * 1000) % modulus for p in params_list])
            inner_product = int(np.dot(r_e, w_i_mod) % modulus)
            pi_i = (inner_product + beta_i) % modulus
            
            # 3. Secret-share β_i
            beta_shares = SShare(beta_i, threshold, n_clients, modulus)
            
            # 4. Encrypt and send shares
            encrypted_shares = {}
            share_idx = 0
            for j in range(n_clients):
                if j != rank:
                    share_value = beta_shares[share_idx][1]
                    share_data = (rank, j, share_value)
                    k_ij = pairwise_keys[j]
                    e_ij = AEnc_message(k_ij, share_data)
                    encrypted_shares[j] = e_ij
                    share_idx += 1
            
            # Send to server: (c_i, π_i, {e_{i,j}})
            msg = [rank, cipher, pi_i, encrypted_shares]
            pipe.send(msg)
            comm_tracker.track_send(rank, 'server', msg)
            
            # Wait for server aggregation
            e.wait()
            global_list = queue.get()
            
            if len(global_list) >= 3:
                aggregated_cipher = global_list[0]
                A = global_list[1]
                encrypted_shares_from_others = global_list[2]
                U_1 = global_list[3] if len(global_list) > 3 else list(range(n_clients))
            else:
                aggregated_cipher = global_list[0] if global_list else []
                A = 0
                encrypted_shares_from_others = {}
                U_1 = list(range(n_clients))
            
            # Distributed Decryption Phase
            # 1. Compute partial decryption
            partial_shares = []
            for cipher_serial in aggregated_cipher:
                if cipher_serial == 0:
                    import pickle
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
            
            # 2. Decrypt shares from other clients
            beta_shares_received = {}
            for j in U_1:
                if j != rank and j in encrypted_shares_from_others:
                    try:
                        k_ji = pairwise_keys[j]
                        share_data = AEDec_message(k_ji, encrypted_shares_from_others[j])
                        j_id, i_id, beta_ji = share_data
                        beta_shares_received[j] = beta_ji
                    except:
                        pass
            
            # 3. Compute local masked-sum share
            beta_bar_i = sum(beta_shares_received.values()) % 2147483647
            
            # 4. Encrypt and send to other clients
            r_ij_dict = {}
            for j in U_1:
                if j != rank:
                    k_ij = pairwise_keys[j]
                    r_ij = AEnc_message(k_ij, beta_bar_i)
                    r_ij_dict[j] = r_ij
            
            # Send partial decryption and encrypted shares to server
            msg = [rank, partial_shares, r_ij_dict]
            acc_pipe.send(msg)
            comm_tracker.track_send(rank, 'server', msg)
            
            # Wait for server to combine and send back
            e.wait()
            verification_data = queue.get()
            
            if len(verification_data) >= 2:
                global_weights = verification_data[0]
                r_ji_dict = verification_data[1]
                U_2 = verification_data[2] if len(verification_data) > 2 else U_1
                
                # Output Verification Phase
                beta_bars = {}
                for j in U_2:
                    if j != rank and j in r_ji_dict:
                        try:
                            k_ji = pairwise_keys[j]
                            beta_bar_j = AEDec_message(k_ji, r_ji_dict[j])
                            beta_bars[j] = beta_bar_j
                        except:
                            pass
                
                if len(beta_bars) >= threshold - 1:
                    shares_for_recon = [(j+1, beta_bars[j]) for j in beta_bars.keys()]
                    shares_for_recon.append((rank+1, beta_bar_i))
                    beta = SSrecon(shares_for_recon[:threshold], threshold, 2147483647)
                    
                    # Verify: A =? PRG(α||e)·w + β
                    r_e_verify = PRG_vector(alpha, epoch, len(global_weights), 2147483647)
                    w_mod = np.array([int(p * 1000) % 2147483647 for p in global_weights])
                    expected_A = (int(np.dot(r_e_verify, w_mod) % 2147483647) + beta) % 2147483647
                    
                    if A % 2147483647 != expected_A:
                        print(f"Client {rank}: VERIFICATION FAILED!")
                    else:
                        print(f"Client {rank}: Verification passed")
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

