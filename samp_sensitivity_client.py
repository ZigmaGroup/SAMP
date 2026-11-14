"""
Client process for SAMP sensitivity experiment - only aggregation phase
"""
import os
import torch
import numpy as np
import time
import random
import pickle
from client import params_tolist
from encryption.paillier import paillier_enc
from encryption.secret_sharing import SShare, SSrecon
from encryption.key_agreement import KeyAgreement
from encryption.authenticated_enc import AEnc_message, AEDec_message
from encryption.prg import PRG_vector
from encryption import samp_utils


def compute_masking_value(params_list, alpha, epoch, modulus):
    """Compute masking value π_i = ⟨r_e, w_i⟩ + β_i"""
    r_e = PRG_vector(alpha, epoch, len(params_list), modulus)
    beta_i = random.randint(0, modulus - 1)
    w_i_mod = np.array([int(p * 1000) % modulus for p in params_list])
    inner_product = int(np.dot(r_e, w_i_mod) % modulus)
    pi_i = (inner_product + beta_i) % modulus
    return pi_i, beta_i, r_e


def samp_sensitivity_client_process(rank, args, model, device, kwargs_IPC, train_weights, comm_tracker):
    """
    Client process for SAMP sensitivity experiment
    
    Only runs aggregation phase - generates encrypted update and participates in threshold decryption
    """
    torch.manual_seed(args.seed + rank)
    
    # Check if this client should dropout
    dropout_clients = kwargs_IPC.get('dropout_clients', [])
    if rank in dropout_clients:
        print(f"Client {rank}: Simulating dropout - not participating")
        return
    
    queue = kwargs_IPC['queues'][rank]
    e = kwargs_IPC['e']
    lock = kwargs_IPC['lock']
    pipe = kwargs_IPC['client_pipes'][rank][0]
    flag = kwargs_IPC['flag']
    acc_pipe = kwargs_IPC['send_pipes'][rank][0]
    self_weight = train_weights[rank]
    
    use_threshold = kwargs_IPC.get('use_threshold', False)
    if not use_threshold:
        raise ValueError("SAMP requires threshold encryption")
    
    # Initialize threshold encryption setup
    threshold_setup = kwargs_IPC['threshold_setup']
    sk_i_share = threshold_setup['sk_shares'][rank]
    key_agreement_data = threshold_setup['key_agreements'][rank]
    if isinstance(key_agreement_data, dict):
        key_agreement = KeyAgreement.from_private_bytes(key_agreement_data['private_bytes'])
    else:
        key_agreement = key_agreement_data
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
    
    # Get Paillier cipher from threshold setup
    # In threshold Paillier, we use the public key from threshold setup
    from encryption.paillier import PaillierCipher
    cls_paillier = PaillierCipher()
    # Get public key from threshold setup (stored in threshold_setup)
    if 'paillier_public_key' in threshold_setup:
        cls_paillier.set_public_key(threshold_setup['paillier_public_key'])
    elif 'pk' in threshold_setup:
        # Try to get from pk field
        cls_paillier.set_public_key(threshold_setup['pk'])
    else:
        # Fallback: try to get from enc_tools
        enc_tools = kwargs_IPC.get('enc_tools', {})
        if 'cls_paillier' in enc_tools:
            cls_paillier = enc_tools['cls_paillier']
        else:
            # Create a new Paillier cipher and use the public key from threshold setup
            # The public-key entry is required by the encryption interface
            raise ValueError("Cannot find Paillier public key in threshold setup. Please ensure DKG generates Paillier keys.")
    
    # Generate random model parameters (simulate training - no actual training)
    params_list, params_num, layer_shape = params_tolist(model)
    total_sum = sum(params_num.values())
    
    # Simulate model update with random values (weighted by client weight)
    params_list = [random.uniform(-0.1, 0.1) * self_weight for _ in range(total_sum)]
    
    # Update enc_tools
    enc_tools = kwargs_IPC.get('enc_tools', {})
    enc_tools.update({'total_params': total_sum, 'cls_paillier': cls_paillier})
    kwargs_IPC['enc_tools'] = enc_tools
    
    print(f"Client {rank}: Generating encrypted update...")
    
    # Threshold encryption protocol: Local Training and Upload Phase
    epoch = 0  # Single round
    modulus = 2147483647

    # 1. Encrypt model update using Paillier (SAMP batched packing)
    enc_begin = time.time()
    packed_batches, quan_list, elem_bits, batch_size = samp_utils.samp_pack_params(
        params_list, cls_paillier, args
    )
    cipher = samp_utils.samp_encrypt_packed(packed_batches, cls_paillier)
    enc_end = time.time()

    # 2. Compute masking value over packed batches
    beta_i = random.randint(0, modulus - 1)
    pi_i, _ = samp_utils.compute_tag_packed(packed_batches, alpha, epoch, beta_i, modulus)

    # 3. Secret-share β_i into t-out-of-n shares
    beta_shares = SShare(beta_i, threshold, n_clients, modulus)

    # 4. Encrypt and send shares to other clients via server
    encrypted_shares = {}
    own_beta_share_i = None
    for j in range(n_clients):
        share_value = None
        for sid, sval in beta_shares:
            if sid == j + 1:
                share_value = sval
                break
        if share_value is None:
            raise RuntimeError(f"Client {rank}: missing share for client {j}")
        if j == rank:
            own_beta_share_i = share_value
        else:
            share_data = (rank, j, share_value)  # (i, j, β_{i,j})
            k_ij = pairwise_keys[j]
            e_ij = AEnc_message(k_ij, share_data)
            encrypted_shares[j] = e_ij

    # Send to server: (c_i, π_i, {e_{i,j}})
    msg = [rank, cipher, pi_i, encrypted_shares]
    pipe.send(msg)
    comm_tracker.track_send(rank, 'server', msg)
    
    print(f"Client {rank}: Sent encrypted update (encryption time: {enc_end-enc_begin:.4f}s)")
    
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
    # 1. Compute partial decryption (placeholder; real combine is simulated server-side)
    partial_dec_begin = time.time()
    partial_shares = [1] * len(aggregated_cipher)
    partial_dec_end = time.time()
    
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
    beta_bar_i = (own_beta_share_i + sum(beta_shares_received.values())) % 2147483647
    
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
    
    print(f"Client {rank}: Sent partial decryption (partial dec time: {partial_dec_end-partial_dec_begin:.4f}s)")
    
    # Wait for server to combine and send back
    e.wait()
    verification_data = queue.get()
    
    if len(verification_data) >= 2:
        global_weights = verification_data[0]
        r_ji_dict = verification_data[1]
        U_2 = verification_data[2] if len(verification_data) > 2 else U_1
        
        # Output Verification Phase
        verify_begin = time.time()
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

            # Verify over packed sums
            packed_sums = global_weights
            r_e_verify = PRG_vector(alpha, epoch, len(packed_sums), 2147483647)
            p_arr = np.array(packed_sums, dtype=object) % 2147483647
            expected_A = (int(np.dot(r_e_verify, p_arr) % 2147483647) + beta) % 2147483647

            if A % 2147483647 != expected_A:
                print(f"Client {rank}: VERIFICATION FAILED! A={A}, expected={expected_A}")
            else:
                print(f"Client {rank}: Verification passed")
        verify_end = time.time()
        print(f"Client {rank}: Verification time: {verify_end-verify_begin:.4f}s")
    
    print(f"Client {rank}: Finished")
    
    # Wait for server to finish (with timeout to avoid hanging forever)
    for _ in range(600):  # wait up to 60 seconds
        if flag.value:
            break
        time.sleep(0.1)
    
    # Explicitly close IPC resources to help Windows spawn processes exit cleanly
    try:
        queue.close()
        queue.join_thread()
    except Exception:
        pass
    try:
        pipe.close()
    except Exception:
        pass
    try:
        acc_pipe.close()
    except Exception:
        pass

