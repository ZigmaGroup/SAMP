import os
import torch
import torch.optim as optim
import torch.nn.functional as F
import numpy as np
from collections import OrderedDict
import time
from utils.util import logging
import tenseal as ts
from threading import Thread
from encryption.paillier import paillier_enc, paillier_dec
from encryption.bfv import bfv_enc, bfv_dec
from encryption.quantize import quantize_signed, unquantize_signed
from encryption.ckks import ckks_enc,ckks_dec
from encryption.key_agreement import KeyAgreement
from encryption.authenticated_enc import (
    AEnc_message,
    AEDec_message,
    ShareAuthenticationError,
    share_associated_data,
)
from encryption.threshold_enc import TPPartialDec_CKKS, TPCombine_CKKS, TPPartialDec_BFV, TPCombine_BFV
from encryption import samp_utils, samp_verify
from real_threshold.protocol import ProtocolViolation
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
                        enc_begin = time.time()

                        if args.algorithm == 'paillier':
                            # SAMP: deterministic quantize + BatchCrypt pack + Paillier encrypt
                            weighted_params = (np.array(params_list) * self_weight).tolist()
                            cls_paillier = enc_tools['cls_paillier']
                            packed_batches, quan_list, slot_bits, batch_size = samp_utils.samp_pack_params(
                                weighted_params, cls_paillier, args
                            )
                            cipher = samp_utils.samp_encrypt_packed(packed_batches, cls_paillier)
                            # Kept by the client for its post-candidate tags.
                            own_input = samp_utils.samp_client_input(quan_list, args.quan_bits)
                        elif args.algorithm == 'bfv':
                            params_list = (np.array(params_list) * self_weight).tolist()
                            # Quantize before bfv_enc, which pads its input list in place.
                            own_input = [
                                int(value) for value in quantize_signed(
                                    params_list,
                                    args.quan_bits,
                                    alpha=getattr(args, 'quan_alpha', 5.0),
                                    aggregation_weight=getattr(args, 'quant_weight_scale', 1.0),
                                )
                            ]
                            cipher = enc_params(list(params_list), enc_tools, args, epoch=epoch)
                        elif args.algorithm == 'ckks':
                            # Approximate CKKS has no exact integer aggregate, so the
                            # SAMP projection check does not apply.
                            cipher = enc_params(params_list, enc_tools, args, epoch=epoch)
                            own_input = None
                        else:
                            raise ValueError(f"Unsupported threshold algorithm: {args.algorithm}")

                        # 3. t-of-n Shamir shares of 9 fresh offsets beta_{i,h}
                        encrypted_shares = {}
                        own_offset_share = None
                        if own_input is not None:
                            own_offsets = samp_verify.new_offsets()
                            offset_shares = samp_verify.share_offsets(own_offsets, threshold, n_clients)
                            # 4. Encrypt and relay the shares to other clients via server
                            for j in range(n_clients):
                                if j == rank:
                                    own_offset_share = offset_shares[j]
                                else:
                                    # AAD binds (round, sender i, recipient j)
                                    encrypted_shares[j] = AEnc_message(
                                        pairwise_keys[j],
                                        offset_shares[j],
                                        share_associated_data("offset-share", epoch, rank, j),
                                    )

                        # Send to server: (c_i, {e_{i,j}}); no tag before the candidate
                        enc_end = time.time()
                        pipe.send([rank, cipher, encrypted_shares, enc_end - enc_begin])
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
                # Server sends: (c, {e_{j,i}}, U_1)
                aggregated_cipher = global_list[0]  # c
                encrypted_shares_from_others = global_list[1]  # {e_{j,i}}
                U_1 = global_list[2]  # Contributors M_e

                # 1. Compute partial decryption (placeholder; real combine is simulated server-side for speed)
                dec_begin = time.time()
                partial_decrypt_share = partial_decrypt_threshold(
                    aggregated_cipher, sk_i, args, threshold_setup, enc_tools
                )

                # 2. Decrypt shares from other clients. A share that is missing
                # or fails the AE check for (round, j, i) rejects the round.
                beta_shares_received = {}
                share_failures = []
                if own_offset_share is not None:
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
                            share_failures.append(j)  # Skip if decryption fails

                # 3. Summed offset share: beta_bar_i = sum_{j in U_1} beta_{j,i} (9 values)
                beta_bar_i = None
                if own_offset_share is not None:
                    beta_bar_i = samp_verify.sum_vectors(
                        [own_offset_share, *beta_shares_received.values()]
                    )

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
                acc_pipe.send([rank, partial_decrypt_share, r_ij_dict])
                logging("id:{}, partial decryption share sent".format(rank), args)

                # Wait for server to combine and send back
                e.wait()  # Wait for server to combine shares
                logging("id:{}, waiting for verification result".format(rank), args)
                verification_data = queue.get()
                logging("id:{}, verification result received".format(rank), args)

                if len(verification_data) >= 3 and rank in verification_data[2]:
                    global_weights = verification_data[0]  # Combined decryption result
                    r_ji_dict = verification_data[1]  # {r_{j,i}} from other clients
                    U_2 = verification_data[2]

                    # Output Verification Phase
                    # 1. Decrypt shares from other clients
                    # (summed shares of absent holders may be missing: any t suffice)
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

                    verified = None
                    if args.algorithm in ('paillier', 'bfv'):
                        # 2. Fix the candidate x* (unpacked signed aggregate)
                        candidate = None
                        try:
                            if args.algorithm == 'paillier':
                                candidate = samp_utils.samp_unpack_signed(
                                    global_weights, slot_bits, batch_size, total_sum,
                                    args.quan_bits, len(U_1),
                                )
                            else:
                                candidate = [int(value) for value in list(global_weights)[:total_sum]]
                        except ValueError as error:
                            logging("id:{}, candidate decoding rejected: {}".format(rank, error), args)

                        # 3. Post-candidate tags over the client's own input
                        challenge = (
                            samp_verify.challenge_seed(alpha, epoch, candidate)
                            if candidate is not None else bytes(32)
                        )
                        acc_pipe.send([rank, samp_verify.client_tags(own_input, challenge, own_offsets)])
                        tag_sums, tag_ids = queue.get()

                        # 4. Reconstruct the offsets and run the state machine's check
                        verified = False
                        if share_failures:
                            logging("id:{}, VERIFICATION FAILED: share from {} missing or failed the AE check".format(
                                rank, sorted(set(share_failures))), args)
                        elif candidate is not None and tag_sums is not None and tag_ids == sorted(U_1):
                            summed = {j: beta_bars[j] for j in beta_bars}
                            summed[rank] = beta_bar_i
                            try:
                                samp_verify.verify_candidate(
                                    candidate,
                                    contributor_count=len(U_1),
                                    signed_bits=args.quan_bits,
                                    seed=challenge,
                                    offsets=samp_verify.aggregate_offsets(summed, threshold),
                                    tag_sums=tag_sums,
                                )
                                verified = True
                            except ProtocolViolation as error:
                                logging("id:{}, VERIFICATION FAILED: {}".format(rank, error), args)
                        else:
                            logging("id:{}, VERIFICATION FAILED: missing candidate or tags".format(rank), args)
                        if verified:
                            logging("id:{}, verification passed".format(rank), args)

                    # Convert server result to model weights; a rejected
                    # candidate leaves the model unchanged.
                    if verified is False:
                        global_weights = params_tolist(model)[0]
                    elif args.algorithm in ('paillier', 'bfv'):
                        global_weights = samp_utils.samp_dequantize(
                            candidate,
                            args.quan_bits,
                            alpha=getattr(args, 'quan_alpha', 5.0),
                            aggregation_weight=getattr(args, 'quant_weight_scale', 1.0),
                        ).tolist()
                    else:
                        # CKKS fallback
                        global_weights = (np.array(global_weights) / 1000.0).tolist()[:total_sum]
                else:
                    # Not in the decryption set this round: keep the current model.
                    global_weights = params_tolist(model)[0]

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
