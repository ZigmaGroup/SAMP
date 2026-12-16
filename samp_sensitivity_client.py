"""
Client process for SAMP sensitivity experiment - only aggregation phase
"""
import os
import torch
import time
import random
import pickle
from client import params_tolist
from encryption.paillier import paillier_enc
from encryption.key_agreement import KeyAgreement
from encryption.authenticated_enc import (
    AEnc_message,
    AEDec_message,
    ShareAuthenticationError,
    share_associated_data,
)
from encryption import samp_utils, samp_verify
from real_threshold.protocol import ProtocolViolation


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
    # 1. Encrypt model update using Paillier (SAMP batched packing)
    enc_begin = time.time()
    packed_batches, quan_list, elem_bits, batch_size = samp_utils.samp_pack_params(
        params_list, cls_paillier, args
    )
    cipher = samp_utils.samp_encrypt_packed(packed_batches, cls_paillier)
    enc_end = time.time()

    # 2. Client-private input and 9 offsets for the post-candidate tags
    own_input = samp_utils.samp_client_input(quan_list, args.quan_bits)
    own_offsets = samp_verify.new_offsets()
    offset_shares = samp_verify.share_offsets(own_offsets, threshold, n_clients)

    # 3. Encrypt and relay the offset shares to other clients via server
    encrypted_shares = {}
    own_offset_share = offset_shares[rank]
    for j in range(n_clients):
        if j != rank:
            encrypted_shares[j] = AEnc_message(
                pairwise_keys[j],
                offset_shares[j],
                share_associated_data("offset-share", epoch, rank, j),
            )

    # Send to server: (c_i, {e_{i,j}}); no tag before the candidate
    msg = [rank, cipher, encrypted_shares]
    pipe.send(msg)
    comm_tracker.track_send(rank, 'server', msg)
    
    print(f"Client {rank}: Sent encrypted update (encryption time: {enc_end-enc_begin:.4f}s)")
    
    # Wait for server aggregation
    e.wait()
    global_list = queue.get()
    
    aggregated_cipher = global_list[0]
    encrypted_shares_from_others = global_list[1]
    U_1 = global_list[2]
    
    # Distributed Decryption Phase
    # 1. Compute partial decryption (placeholder; real combine is simulated server-side)
    partial_dec_begin = time.time()
    partial_shares = [1] * len(aggregated_cipher)
    partial_dec_end = time.time()
    
    # 2. Decrypt shares from other clients
    # A share that is missing or fails the AE check for (round, j, i) rejects.
    beta_shares_received = {}
    share_failures = []
    for j in U_1:
        if j == rank:
            continue
        if j not in encrypted_shares_from_others:
            share_failures.append(j)
            continue
        try:
            beta_shares_received[j] = AEDec_message(
                pairwise_keys[j],
                encrypted_shares_from_others[j],
                share_associated_data("offset-share", epoch, j, rank),
            )
        except ShareAuthenticationError:
            share_failures.append(j)
    
    # 3. Summed offset share (9 values)
    beta_bar_i = samp_verify.sum_vectors([own_offset_share, *beta_shares_received.values()])
    
    # 4. Encrypt and send to other clients
    r_ij_dict = {}
    for j in U_1:
        if j != rank:
            r_ij_dict[j] = AEnc_message(
                pairwise_keys[j],
                beta_bar_i,
                share_associated_data("summed-offset-share", epoch, rank, j),
            )
    
    # Send partial decryption and encrypted shares to server
    msg = [rank, partial_shares, r_ij_dict]
    acc_pipe.send(msg)
    comm_tracker.track_send(rank, 'server', msg)
    
    print(f"Client {rank}: Sent partial decryption (partial dec time: {partial_dec_end-partial_dec_begin:.4f}s)")
    
    # Wait for server to combine and send back
    e.wait()
    verification_data = queue.get()
    
    if len(verification_data) >= 3 and rank in verification_data[2]:
        global_weights = verification_data[0]
        r_ji_dict = verification_data[1]
        U_2 = verification_data[2]
        
        # Output Verification Phase
        verify_begin = time.time()
        beta_bars = {}
        for j in U_2:
            if j != rank and j in r_ji_dict:
                try:
                    beta_bars[j] = AEDec_message(
                        pairwise_keys[j],
                        r_ji_dict[j],
                        share_associated_data("summed-offset-share", epoch, j, rank),
                    )
                except ShareAuthenticationError:
                    share_failures.append(j)
        
        # Fix the unpacked candidate, answer 9 tags, then run the state
        # machine's range and projection check.
        candidate = None
        try:
            candidate = samp_utils.samp_unpack_signed(
                global_weights, elem_bits, batch_size, total_sum, args.quan_bits, len(U_1)
            )
        except ValueError as error:
            print(f"Client {rank}: candidate decoding rejected: {error}")
        challenge = (
            samp_verify.challenge_seed(alpha, epoch, candidate)
            if candidate is not None else bytes(32)
        )
        msg = [rank, samp_verify.client_tags(own_input, challenge, own_offsets)]
        acc_pipe.send(msg)
        comm_tracker.track_send(rank, 'server', msg)
        tag_sums, tag_ids = queue.get()
        summed = dict(beta_bars)
        summed[rank] = beta_bar_i
        try:
            if share_failures:
                raise ProtocolViolation(
                    f"share from {sorted(set(share_failures))} missing or failed the AE check"
                )
            if candidate is None or tag_sums is None or tag_ids != sorted(U_1):
                raise ProtocolViolation("missing candidate or tags")
            samp_verify.verify_candidate(
                candidate,
                contributor_count=len(U_1),
                signed_bits=args.quan_bits,
                seed=challenge,
                offsets=samp_verify.aggregate_offsets(summed, threshold),
                tag_sums=tag_sums,
            )
            print(f"Client {rank}: Verification passed")
        except ProtocolViolation as error:
            print(f"Client {rank}: VERIFICATION FAILED! {error}")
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

