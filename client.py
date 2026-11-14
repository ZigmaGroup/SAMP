import os
import torch
import torch.optim as optim
import torch.nn.functional as F
import numpy as np
from collections import OrderedDict
import time
from utils.util import logging
import random
import tenseal as ts
from threading import Thread
from encryption.paillier import paillier_enc, paillier_dec
from encryption.bfv import bfv_enc, bfv_dec
from encryption.quantize import quantize_signed, unquantize_signed
from encryption.ckks import ckks_enc,ckks_dec
from encryption.secret_sharing import SShare, SSrecon
from encryption.key_agreement import KeyAgreement
from encryption.authenticated_enc import AEnc_message, AEDec_message
from encryption.prg import PRG_vector
from encryption.threshold_enc import TPPartialDec_CKKS, TPCombine_CKKS, TPPartialDec_BFV, TPCombine_BFV
from encryption import samp_utils
from utils.checkpoint import load_client_checkpoint, save_client_checkpoint

import pickle
from multiprocessing import shared_memory


def params_tolist(model):
    """
    Model parameters converted to list

    Args:
        model:
            Model to be converted.
    Returns:
        params_list
            The converted parameter list.
        params_num
            The amount of parameters for each layer.
        layer_shape
            Shape of each layer.
    """
    model.to('cpu')
    local_state = model.state_dict()
    params_list = []
    layer_shape = {}
    params_num = {}
    layer_params = []
    for key in model.state_dict().keys():
        layer_shape[key] = local_state[key].shape
        params_num[key] = int(np.prod(local_state[key].shape))
        layer_params = local_state[key].reshape(params_num[key]).tolist()
        params_list.append(layer_params)
    params_list = [b for a in params_list for b in a]
    return params_list ,params_num ,layer_shape


def params_tomodel(model ,global_list ,params_num ,layer_shape ,args ,params_list):
    """
    Parameter list to model

    Args:
        model:
            The model obtained after parameter conversion.
        global_list
            Global model parameter list.
        params_num
            The amount of parameters for each layer.
        layer_shape
            Shape of each layer.
        args
            Hyper-parameters.
        params_list
            Local parameter list
    Returns:
        None
    """
    update_state = OrderedDict()
    model.to('cpu')
    idx_cnt = 0
    if args.isSpars == 'topk' or args.isSpars == 'randk':
        for idx, key in enumerate(model.state_dict().keys()):
            layer_size = int(params_num[key])
            tmp = global_list[idx_cnt : idx_cnt + layer_size]

            # The part with a value of 0 is replaced by local parameters.
            for idx_tmp in range(len(tmp)):
                if tmp[idx_tmp] == 0 and ( idx_tmp == len(tmp )- 1 or tmp[idx_tmp + 1]== 0 ):
                    tmp[idx_tmp] = params_list[idx_cnt + idx_tmp]
                    # global_list[idx_cnt+idx_tmp] = tmp[idx_tmp]
            update_state[
                key] =  torch.from_numpy(np.array(tmp).reshape(layer_shape[key]))
            idx_cnt += layer_size
    else:
        for idx, key in enumerate(model.state_dict().keys()):
            layer_size = int(params_num[key])
            tmp = global_list[idx_cnt:idx_cnt + layer_size]
            target = model.state_dict()[key]
            if not (target.is_floating_point() or target.is_complex()):
                # Integer buffers such as BatchNorm.num_batches_tracked are
                # local counters, not model weights.  Quantizing/clipping them
                # as floats destroys their semantics; retain the local value.
                tmp = params_list[idx_cnt:idx_cnt + layer_size]
            update_state[
                key] = torch.as_tensor(tmp, dtype=target.dtype).reshape(layer_shape[key])
            idx_cnt += layer_size

    model.load_state_dict(update_state)


# Simulate straggler
def straggler(rank):
    timewait = np.random.randint(10 ,15)
    if rank == 1:
        time.sleep(timewait)
    if rank == 2:
        time.sleep(timewait)

def client_process(rank, args, model, device ,dataset, test_dataset, kwargs ,kwargs_IPC ,train_weights):
    torch.manual_seed(args.seed + rank)
    
    # Validate required IPC objects
    required_keys = ['queues', 'e', 'lock', 'client_pipes', 'flag', 'e_server', 'acc_queue', 'send_pipes']
    for key in required_keys:
        if key not in kwargs_IPC:
            raise KeyError(f"Missing required IPC key: {key}")
    
    if rank >= len(kwargs_IPC['queues']) or rank >= len(kwargs_IPC['client_pipes']) or rank >= len(kwargs_IPC['send_pipes']):
        raise IndexError(f"Client rank {rank} exceeds IPC array size")
    
    if rank >= len(train_weights):
        raise IndexError(f"Client rank {rank} exceeds train_weights size")
    
    queue = kwargs_IPC['queues'][rank]
    e = kwargs_IPC['e']
    lock = kwargs_IPC['lock']
    pipe = kwargs_IPC['client_pipes'][rank][0]
    flag = kwargs_IPC['flag']
    e_server = kwargs_IPC['e_server']
    acc_queue = kwargs_IPC['acc_queue']
    self_weight = train_weights[rank]
    acc_pipe = kwargs_IPC['send_pipes'][rank][0]

    # Check if using threshold encryption
    use_threshold = kwargs_IPC.get('use_threshold', False)
    real_threshold_runtime = kwargs_IPC.get('real_threshold_runtime')
    real_threshold_bfv = bool(real_threshold_runtime) and args.algorithm == 'bfv'
    
    if use_threshold and not real_threshold_bfv:
        # Initialize threshold encryption setup
        if 'threshold_setup' not in kwargs_IPC:
            raise KeyError("threshold_setup not found in kwargs_IPC for threshold mode")
        
        threshold_setup = kwargs_IPC['threshold_setup']
        
        # Validate threshold_setup structure
        required_threshold_keys = ['sk_shares', 'key_agreements', 'public_keys', 'alpha', 'threshold', 'num_clients']
        for key in required_threshold_keys:
            if key not in threshold_setup:
                raise KeyError(f"Missing required threshold_setup key: {key}")
        
        if rank >= len(threshold_setup['sk_shares']) or rank >= len(threshold_setup['key_agreements']):
            raise IndexError(f"Client rank {rank} exceeds threshold_setup array size")
        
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
        
        # Load full context for partial decryption
        sk_i = None
        if args.algorithm == 'ckks':
            full_ctx_file = os.path.join(args.data_dir, 'context_params_full')
            try:
                if not os.path.exists(full_ctx_file):
                    raise FileNotFoundError(f"CKKS context file not found: {full_ctx_file}")
                with open(full_ctx_file, "rb") as f:
                    full_params = f.read()
                full_ctx = ts.context_from(full_params)
                sk_i = full_ctx.secret_key()  # For partial decryption
            except Exception as e:
                raise RuntimeError(f"Failed to load CKKS context: {e}")
        elif args.algorithm == 'bfv':
            full_ctx_file = os.path.join(args.data_dir, 'bfv_ctx_full')
            try:
                if not os.path.exists(full_ctx_file):
                    raise FileNotFoundError(f"BFV context file not found: {full_ctx_file}")
                with open(full_ctx_file, "rb") as f:
                    full_params = f.read()
                full_ctx = ts.context_from(full_params)
                sk_i = full_ctx.secret_key()
            except Exception as e:
                raise RuntimeError(f"Failed to load BFV context: {e}")
        
        # Pre-compute pairwise keys
        pairwise_keys = {}
        for j in range(n_clients):
            if j != rank:
                k_ij = key_agreement.KAgree(public_keys[j])
                pairwise_keys[j] = k_ij

        # Build client-side encryption tools (public key only for Paillier)
        enc_tools = {}
        if args.algorithm == 'paillier':
            from encryption.paillier import PaillierCipher
            cls_paillier_client = PaillierCipher()
            public_key = threshold_setup['paillier_public_key']
            cls_paillier_client.set_public_key(public_key)
            n = public_key.get_n()
            enc_tools = {
                'cls_paillier': cls_paillier_client,
                'mod': n * n,
                'num_bits_per_batch': (n * n).bit_length()
            }
    elif real_threshold_bfv:
        # This FL client receives public BFV material and its signing key only.
        threshold_setup = None
        sk_i = None
        pairwise_keys = {}
        alpha = None
        threshold = int(real_threshold_runtime['key_holder_processes'])
        n_clients = args.n_clients
        enc_tools = {}
    else:
        # Standard encryption setup
        if args.enc and args.algorithm == 'paillier':
            # BatchCrypt: Client only gets public key, no private key
            if 'paillier_public_key' in kwargs_IPC:
                # Create client-only cipher (public key only, cannot decrypt)
                from encryption.paillier import PaillierCipher
                public_key = kwargs_IPC['paillier_public_key']
                cls_paillier_client = PaillierCipher()
                cls_paillier_client.set_public_key(public_key)
                # Client enc_tools only has public key cipher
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

    if args.isSelection:
        random_R = kwargs_IPC['random_R']

    hash_queue = kwargs_IPC['hash_queue']
    train_loader = torch.utils.data.DataLoader(dataset, **kwargs)
    test_loader = torch.utils.data.DataLoader(test_dataset, **kwargs)
    optimizer = optim.Adam(model.parameters(), lr=args.lr)

    start_epoch = getattr(args, 'start_epoch', 0)
    if start_epoch > 0:
        load_client_checkpoint(args, rank, model, optimizer, start_epoch - 1)
        logging(
            "client {} resumed from completed epoch {}".format(rank, start_epoch - 1),
            args,
        )

    if rank == 0:
        spars_list = []
    sum_masks = []
    epoch = start_epoch

    self_flag = True
    acc_list = []

    # NOTE:
    # - Server runs for exactly `args.epochs` rounds (epoch = 0..args.epochs-1)
    # - Previously the client loop only depended on `flag.value`, causing clients
    #   to start an extra local epoch while the server had already finished,
    #   then block forever on `e.wait()`.
    # - We additionally bound the loop by `epoch < args.epochs` to keep the
    #   client and server rounds aligned and ensure clean termination in
    #   plaintext (FedAvg) mode.
    while (not flag.value) and epoch < args.epochs:

        # epoch_begin = time.time()

        train_begin = time.time()
        train_epoch(epoch, args, model, device, train_loader, optimizer ,rank)
        train_end = time.time()
        logging("id:{},train time:{}".format(rank,train_end-train_begin),args)
        print("id:{},train time:{}".format(rank,train_end-train_begin),args)


        params_list ,params_num ,layer_shape = params_tolist(model)
        total_sum = sum(params_num.values())
        if args.enc and args.algorithm == 'paillier':
            enc_tools.update({'total_params' :total_sum})

        # if selected
        if self_flag:
            # if epoch > 0 :
            #     straggler(rank)
            if args.enc:
                if use_threshold:
                    # Threshold encryption protocol: Local Training and Upload Phase
                    if real_threshold_bfv:
                        from real_threshold.legacy_bfv_runtime import encrypt_client_vector

                        weighted_params = (np.asarray(params_list) * self_weight).tolist()
                        quantized_params = quantize_signed(
                            weighted_params,
                            args.quan_bits,
                            alpha=getattr(args, 'quan_alpha', 5.0),
                            aggregation_weight=getattr(args, 'quant_weight_scale', 1.0),
                        ).astype(np.int64).tolist()
                        submission, chunk_lengths, encryption_seconds = encrypt_client_vector(
                            real_threshold_runtime,
                            rank,
                            epoch + 1,
                            quantized_params,
                        )
                        pipe.send([rank, submission, list(chunk_lengths), encryption_seconds])
                        logging(
                            "id:{}, real OpenFHE BFV encryption time:{}".format(
                                rank, encryption_seconds
                            ),
                            args,
                        )
                    else:
                        modulus = 2147483647
                        enc_begin = time.time()

                        if args.algorithm == 'paillier':
                            # SAMP: deterministic quantize + BatchCrypt pack + Paillier encrypt
                            weighted_params = (np.array(params_list) * self_weight).tolist()
                            cls_paillier = enc_tools['cls_paillier']
                            packed_batches, quan_list, slot_bits, batch_size = samp_utils.samp_pack_params(
                                weighted_params, cls_paillier, args
                            )
                            cipher = samp_utils.samp_encrypt_packed(packed_batches, cls_paillier)

                            # Tag is computed over packed batches (linear in the ciphertext domain)
                            beta_i = random.randint(0, modulus - 1)
                            pi_i, _ = samp_utils.compute_tag_packed(
                                packed_batches, alpha, epoch, beta_i, modulus
                            )
                        elif args.algorithm == 'bfv':
                            params_list = (np.array(params_list) * self_weight).tolist()
                            cipher = enc_params(params_list, enc_tools, args, epoch=epoch)
                            quantized_params = quantize_signed(
                                params_list,
                                args.quan_bits,
                                alpha=getattr(args, 'quan_alpha', 5.0),
                                aggregation_weight=getattr(args, 'quant_weight_scale', 1.0),
                            ).tolist()
                            beta_i = random.randint(0, modulus - 1)
                            r_e = PRG_vector(alpha, epoch, len(quantized_params), modulus)
                            q_arr = np.asarray(quantized_params, dtype=object) % modulus
                            pi_i = (int(np.dot(r_e, q_arr) % modulus) + beta_i) % modulus
                        elif args.algorithm == 'ckks':
                            cipher = enc_params(params_list, enc_tools, args, epoch=epoch)
                            pi_i, beta_i, r_e = compute_masking_value(params_list, alpha, epoch, modulus)
                        else:
                            raise ValueError(f"Unsupported threshold algorithm: {args.algorithm}")

                        # 3. Secret-share β_i into t-out-of-n shares
                        beta_shares = SShare(beta_i, threshold, n_clients, modulus)

                        # 4. Encrypt and send shares to other clients via server
                        encrypted_shares = {}
                        own_beta_share_i = None
                        for j in range(n_clients):
                            # Locate the share intended for client j (index j+1)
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
                        enc_end = time.time()
                        pipe.send([rank, cipher, pi_i, encrypted_shares, enc_end - enc_begin])
                        logging("id:{},threshold enc time:{}".format(rank, enc_end-enc_begin), args)

                else:
                    # Standard encryption
                    if args.algorithm == 'paillier':
                        params_list = (np.array(params_list) * self_weight).tolist()
                    if args.algorithm == 'bfv':
                        params_list = (np.array(params_list) * self_weight).tolist()

                    if args.isSpars == 'full':
                        enc_begin = time.time()
                        cipher = enc_params(params_list ,enc_tools ,args ,epoch = epoch)
                        pipe.send([rank ,cipher])
                        enc_end = time.time()
                        logging("id:{},enc time:{}".format(rank,enc_end-enc_begin),args)
                        print("id:{},enc time:{}".format(rank,enc_end-enc_begin),args)

            else:
                pipe.send([rank ,params_list])
            # lock.acquire()
            # logging("client {}, send params {}.".format(rank,params_list[0]),args)
            # lock.release()

        if flag.value:
            break

            # Waiting for server aggregation
        e.wait()

        global_list = queue.get()
        
        if args.enc and use_threshold:
            if real_threshold_bfv:
                dec_begin = time.perf_counter()
                if not isinstance(global_list, (list, tuple)) or len(global_list) < 1:
                    raise RuntimeError("real BFV service returned an invalid aggregate")
                combined_weights = np.asarray(global_list[0], dtype=np.int64)
                global_weights = unquantize_signed(
                    combined_weights,
                    args.quan_bits,
                    alpha=getattr(args, 'quan_alpha', 5.0),
                    aggregation_weight=getattr(args, 'quant_weight_scale', 1.0),
                ).tolist()[:total_sum]
                logging(
                    "id:{}, real BFV service receive/decode time:{}".format(
                        rank, time.perf_counter() - dec_begin
                    ),
                    args,
                )
            else:
                # Threshold encryption protocol: Distributed Decryption Phase
                # Server sends: (c, A, {e_{j,i}})
                if len(global_list) >= 3:
                    aggregated_cipher = global_list[0]  # c
                    A = global_list[1]  # A = Σπ_i
                    encrypted_shares_from_others = global_list[2]  # {e_{j,i}}
                    U_1 = global_list[3] if len(global_list) > 3 else list(range(n_clients))  # Participating clients
                else:
                    # Fallback for compatibility
                    aggregated_cipher = global_list[1] if len(global_list) > 1 else []
                    A = 0
                    encrypted_shares_from_others = {}
                    U_1 = list(range(n_clients))

                # 1. Compute partial decryption (placeholder; real combine is simulated server-side for speed)
                dec_begin = time.time()
                partial_decrypt_share = partial_decrypt_threshold(
                    aggregated_cipher, sk_i, args, threshold_setup, enc_tools
                )

                # 2. Decrypt shares from other clients
                beta_shares_received = {}
                for j in U_1:
                    if j != rank and j in encrypted_shares_from_others:
                        try:
                            k_ji = pairwise_keys[j]
                            share_data = AEDec_message(k_ji, encrypted_shares_from_others[j])
                            j_id, i_id, beta_ji = share_data
                            beta_shares_received[j] = beta_ji
                        except Exception:
                            pass  # Skip if decryption fails

                # 3. Compute local masked-sum share: β̄_i = Σ_{j∈U_1} β_{j,i}
                beta_bar_i = (own_beta_share_i + sum(beta_shares_received.values())) % 2147483647

                # 4. Encrypt and send to other clients
                r_ij_dict = {}
                for j in U_1:
                    if j != rank:
                        k_ij = pairwise_keys[j]
                        r_ij = AEnc_message(k_ij, beta_bar_i)
                        r_ij_dict[j] = r_ij

                # Send partial decryption and encrypted shares to server
                acc_pipe.send([rank, partial_decrypt_share, r_ij_dict])
                logging("id:{}, partial decryption share sent".format(rank), args)

                # Wait for server to combine and send back
                e.wait()  # Wait for server to combine shares
                logging("id:{}, waiting for verification result".format(rank), args)
                verification_data = queue.get()
                logging("id:{}, verification result received".format(rank), args)

                if len(verification_data) >= 2:
                    global_weights = verification_data[0]  # Combined decryption result
                    r_ji_dict = verification_data[1]  # {r_{j,i}} from other clients
                    U_2 = verification_data[2] if len(verification_data) > 2 else U_1

                    # Output Verification Phase
                    # 1. Decrypt shares from other clients
                    beta_bars = {}
                    for j in U_2:
                        if j != rank and j in r_ji_dict:
                            try:
                                k_ji = pairwise_keys[j]
                                beta_bar_j = AEDec_message(k_ji, r_ji_dict[j])
                                beta_bars[j] = beta_bar_j
                            except Exception:
                                pass

                    # 2. Reconstruct β
                    if len(beta_bars) >= threshold - 1:
                        shares_for_recon = [(j + 1, beta_bars[j]) for j in beta_bars.keys()]
                        shares_for_recon.append((rank + 1, beta_bar_i))
                        beta = SSrecon(shares_for_recon[:threshold], threshold, 2147483647)

                        if args.algorithm == 'paillier':
                            # For SAMP the server returned packed sums; verify over packed batches
                            packed_sums = global_weights
                            r_e_verify = PRG_vector(alpha, epoch, len(packed_sums), 2147483647)
                            p_arr = np.array(packed_sums, dtype=object) % 2147483647
                            expected_A = (int(np.dot(r_e_verify, p_arr) % 2147483647) + beta) % 2147483647
                        elif args.algorithm == 'bfv':
                            r_e_verify = PRG_vector(alpha, epoch, len(global_weights), 2147483647)
                            w_mod = np.asarray(global_weights, dtype=object) % 2147483647
                            expected_A = (int(np.dot(r_e_verify, w_mod) % 2147483647) + beta) % 2147483647
                        else:
                            # CKKS fallback (original per-parameter verification)
                            r_e_verify = PRG_vector(alpha, epoch, len(global_weights), 2147483647)
                            w_mod = np.array([int(p * 1000) % 2147483647 for p in global_weights])
                            expected_A = (int(np.dot(r_e_verify, w_mod) % 2147483647) + beta) % 2147483647

                        if A % 2147483647 != expected_A:
                            logging("id:{}, VERIFICATION FAILED! A={}, expected={}".format(rank, A, expected_A), args)
                        else:
                            logging("id:{}, verification passed".format(rank), args)

                    # Convert server result to model weights
                    if args.algorithm == 'paillier':
                        # Unpack BatchCrypt packed sums into float model weights
                        quan_alpha = getattr(args, 'quan_alpha', 5.0)
                        global_weights = samp_utils.samp_unpack_global(
                            global_weights, slot_bits, batch_size, total_sum, args.quan_bits, args.n_clients,
                            alpha=quan_alpha,
                            aggregation_weight=getattr(args, 'quant_weight_scale', 1.0),
                        ).tolist()
                    elif args.algorithm == 'bfv':
                        global_weights = unquantize_signed(
                            global_weights,
                            args.quan_bits,
                            alpha=getattr(args, 'quan_alpha', 5.0),
                            aggregation_weight=getattr(args, 'quant_weight_scale', 1.0),
                        ).tolist()[:total_sum]
                    else:
                        # CKKS fallback
                        global_weights = (np.array(global_weights) / 1000.0).tolist()[:total_sum]
                else:
                    global_weights = global_weights[:total_sum] if isinstance(global_weights, list) else []

                dec_end = time.time()
                logging("id:{},threshold dec time:{}".format(rank, dec_end - dec_begin), args)

        elif args.enc:
            # Standard decryption
            involved_frac = global_list[0]
            global_weights = global_list[1]
            
            # BatchCrypt: Server already decrypted, client just receives result
            if args.algorithm == 'paillier':
                # Server has already decrypted in BatchCrypt mode
                # Client just uses the decrypted result
                global_weights = (np.array(global_weights) / involved_frac).tolist()
                global_weights = global_weights[:total_sum]
            else:
                # For CKKS/BFV, client decrypts
                dec_begin = time.time()
                global_weights = (dec_params(global_weights ,sum_masks, enc_tools ,args) / involved_frac).tolist()
                dec_end = time.time()
                logging("id:{},dec time:{}".format(rank,dec_end-dec_begin),args)
                print("id:{},dec time:{}".format(rank,dec_end-dec_begin),args)
                global_weights = global_weights[:total_sum]
        else:
            # Plaintext
            involved_frac = global_list[0]
            global_weights = global_list[1]
            global_weights = (np.array(global_weights) / involved_frac).tolist()

        # lock.acquire()
        # print('client{},receive{}'.format(rank,global_weights[0]))
        # lock.release()
        params_list ,params_num ,layer_shape = params_tolist(model)

        params_tomodel(model ,global_weights ,params_num ,layer_shape ,args ,params_list)

        if args.enc and not use_threshold:
            client_acc ,client_loss = test_epoch(model, device, test_loader)
            save_client_checkpoint(args, rank, epoch, model, optimizer)
            acc_pipe.send([rank ,client_acc ,client_loss])
            print('client{},acc:{},loss:{}'.format(rank ,client_acc ,client_loss))
        else:
            save_client_checkpoint(args, rank, epoch, model, optimizer)

        epoch += 1

    lock.acquire()
    logging("client {} finished!".format(rank) ,args)
    lock.release()

    # print("client {} finished!".format(rank))
    # print("args = {}".format(args))

    return


def test(args, model, device, dataset, kwargs):
    torch.manual_seed(args.seed)

    test_loader = torch.utils.data.DataLoader(dataset, **kwargs)

    return test_epoch(model, device, test_loader)


def train_epoch(epoch, args, model, device, data_loader, optimizer ,rank):
    model.to(device)
    model.train()
    loss_fn = torch.nn.CrossEntropyLoss()
    for batch_idx, (data, target) in enumerate(data_loader):

        output = model(data.to(device))
        target = target.to(device)
        # loss = F.nll_loss(output, target.to(device))
        # loss = torch.nn.CrossEntropyLoss()(output, target.to(device))
        loss = loss_fn(output, target)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        # if batch_idx == len(data_loader) - 1:
        #     logging('client {}\tTrain Epoch: {} [{}/{} ({:.0f}%)]\tLoss: {:.6f}'.format(
        #         rank, epoch, batch_idx * len(data), len(data_loader.dataset),
        #         100. * batch_idx / len(data_loader), loss.item()))


def test_epoch(model, device, data_loader):
    model.to(device)
    model.eval()
    correct = 0
    test_loss = 0
    with torch.no_grad():
        for data, target in data_loader:
            output = model(data.to(device))
            # test_loss += F.nll_loss(output, target.to(device), reduction='sum').item() # sum up batch loss
            # test_loss += torch.nn.CrossEntropyLoss()(output, target.to(device),reduction='sum')
            test_loss += F.cross_entropy(output, target.to(device), reduction='sum')
            pred = output.max(1)[1] # get the index of the max log-probability
            correct += pred.eq(target.to(device)).sum().item()
    test_loss /= len(data_loader.dataset)
    # print("loss",test_loss)
    # print('\nTest set: Average loss: {:.4f}, Accuracy: {}/{} ({:.0f}%)\n'.format(
    #     test_loss, correct, len(data_loader.dataset),
    #     100. * correct / len(data_loader.dataset)))
    client_acc = correct / len(data_loader.dataset)

    # set the return variable format
    test_loss = round(float(test_loss) ,3)
    client_acc = round(client_acc ,4 ) *100
    return client_acc, test_loss


# Encrypt all parameters of a client
def enc_params(params_list ,enc_tools ,args ,epoch = 0):
    if args.algorithm == 'ckks':
        ckks_file = os.path.join(args.data_dir, 'context_params')
        with open(ckks_file, "rb") as f:
            params = f.read()
        ckks_ctx = ts.context_from(params)
        return ckks_enc(params_list, ckks_ctx, isBatch=args.isBatch, batch_size=args.enc_batch_size,
                        topk=args.topk, round=epoch, randk_seed=args.randk_seed, is_spars=args.isSpars)
    elif args.algorithm =='paillier':
        cls_paillier = enc_tools['cls_paillier']
        return  paillier_enc(params_list ,cls_paillier ,args)
    elif args.algorithm == 'bfv':
        bfv_file = os.path.join(args.data_dir, 'bfv_ctx')
        with open(bfv_file, "rb") as f:
            params = f.read()
        bfv_ctx = ts.context_from(params)
        return bfv_enc(params_list, bfv_ctx, args)
    else:
        raise ValueError("please select valid algorithm")

# Threshold encryption helper functions

def compute_masking_value(params_list, alpha, epoch, modulus=2147483647):
    """
    Compute masking value: π_i = ⟨r_e, w_i⟩ + β_i
    
    Args:
        params_list: Model parameters w_i
        alpha: Public random seed
        epoch: Training round
        modulus: Modulus for computation
    
    Returns:
        (pi_i, beta_i, r_e): Masking value, random mask, and PRG vector
    """
    dimension = len(params_list)
    r_e = PRG_vector(alpha, epoch, dimension, modulus)
    
    # Sample random masking value
    beta_i = random.randint(0, modulus - 1)
    
    # Compute inner product: ⟨r_e, w_i⟩
    # Convert params to integers in modulus
    w_i_mod = np.array([int(p * 1000) % modulus for p in params_list])  # Scale and mod
    inner_product = int(np.dot(r_e, w_i_mod) % modulus)
    
    # Compute π_i = ⟨r_e, w_i⟩ + β_i
    pi_i = (inner_product + beta_i) % modulus
    
    return pi_i, beta_i, r_e


def partial_decrypt_threshold(cipher_list, sk_i, args, threshold_setup, enc_tools=None):
    """
    Partial decryption for threshold scheme
    
    Args:
        cipher_list: Encrypted parameters
        sk_i: Secret key share
        args: Arguments
        threshold_setup: Threshold setup from DKG
        enc_tools: Encryption tools (for Paillier)
    
    Returns:
        Partial decryption share
    """
    if enc_tools is None:
        enc_tools = {}
    
    if args.algorithm == 'ckks':
        ckks_file = os.path.join(args.data_dir, 'context_params')
        with open(ckks_file, "rb") as f:
            params = f.read()
        ckks_ctx = ts.context_from(params)
        
        # Load the full secret context used by this functional decryption path
        full_ctx_file = os.path.join(args.data_dir, 'context_params_full')
        with open(full_ctx_file, "rb") as f:
            full_params = f.read()
        full_ctx = ts.context_from(full_params)
        sk = full_ctx.secret_key()
        
        # Partial decryption (simplified)
        partial_shares = []
        for cipher_serial in cipher_list:
            if cipher_serial == 0:
                partial_shares.append(pickle.dumps([0]))
            else:
                partial_share = TPPartialDec_CKKS(sk, cipher_serial, ckks_ctx)
                partial_shares.append(partial_share)
        return partial_shares
    
    elif args.algorithm == 'bfv':
        # TenSEAL does not expose native threshold-BFV partial decryption.
        # Clients therefore submit lightweight participation shares and the
        # functional simulation decrypts the aggregate once on the server.
        return [1] * len(cipher_list)
    
    elif args.algorithm == 'paillier':
        # Paillier threshold partial decryption is simulated on the server for performance.
        # Clients send a lightweight placeholder share that only proves participation.
        cls_paillier = enc_tools.get('cls_paillier')
        if cls_paillier is None:
            raise ValueError("Paillier cipher not found in enc_tools")
        return [1] * len(cipher_list)
    
    else:
        raise ValueError(f"Threshold decryption not implemented for {args.algorithm}")


# Decrypt all parameters of a client

def dec_params(cipher_list ,sum_masks, enc_tools ,args, randk_list = []):
    if args.algorithm == 'ckks':
        ckks_file = os.path.join(args.data_dir, 'context_params')
        with open(ckks_file, "rb") as f:
            params = f.read()
        ckks_ctx = ts.context_from(params)
        sk = ckks_ctx.secret_key()
        return ckks_dec(cipher_list, ckks_ctx, sk, args.isBatch, randk_list, sum_masks, args.enc_batch_size)
    elif args.algorithm =='paillier':
        cls_paillier = enc_tools['cls_paillier']
        total_params = enc_tools['total_params']
        return paillier_dec(cipher_list, cls_paillier, total_params, args)
    elif args.algorithm == 'bfv':
        bfv_file = os.path.join(args.data_dir, 'bfv_ctx')
        with open(bfv_file, "rb") as f:
            params = f.read()
        bfv_ctx = ts.context_from(params)
        sk = bfv_ctx.secret_key()
        quan_alpha = getattr(args, 'quan_alpha', 5.0)
        return bfv_dec(cipher_list, bfv_ctx, sk, args.isBatch, args.quan_bits, args.n_clients, sum_masks,
                       args.enc_batch_size, alpha=quan_alpha)
    else:
        raise ValueError("please select valid algorithm")
