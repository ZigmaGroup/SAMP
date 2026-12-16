import os
import torch
import torch.optim as optim
import torch.nn.functional as F
import numpy as np
from collections import OrderedDict
import time
import random
from threading import Thread

from utils.util import logging
import tenseal as ts
import pickle

import time
from functools import reduce
from multiprocessing import Pool, cpu_count

from sklearn.cluster import KMeans
from encryption.paillier import paillier_dec, paillier_enc
from encryption.bfv import bfv_dec
from encryption.quantize import unquantize_signed
from encryption.threshold_enc import TPCombine_CKKS, TPCombine_BFV, TPCombine_Paillier
from encryption import samp_utils, samp_verify

from client import params_tolist, params_tomodel
from utils.util import model_init
from client import test_epoch
from utils.checkpoint import restore_server_state, save_server_checkpoint


#######################################
def chunks_idx(l, n):
    d, r = divmod(len(l), n)
    for i in range(n):
        si = (d + 1) * (i if i < r else r) + d * (0 if i < r else i - r)
        yield si, si + (d + 1 if i < r else d)


def _compress(flatten_array, num_bits):
    res = 0
    l = len(flatten_array)
    for element in flatten_array:
        res <<= num_bits
        res += element

    return res, l


def compress_multi(flatten_array, num_bits):
    l = len(flatten_array)
    MAGIC_N_JOBS = 10
    pool_inputs = []
    sizes = []
    pool = Pool(MAGIC_N_JOBS)

    for begin, end in chunks_idx(range(l), MAGIC_N_JOBS):
        sizes.append(end - begin)

        pool_inputs.append([flatten_array[begin:end], num_bits])

    pool_outputs = pool.starmap(_compress, pool_inputs)
    pool.close()
    pool.join()

    res = 0

    for idx, output in enumerate(pool_outputs):
        res += output[0] << (int(np.sum(sizes[idx + 1:])) * num_bits)

    num_bytes = (num_bits * l - 1) // 8 + 1
    res = res.to_bytes(num_bytes, 'big')
    return res, l


def device_init(args):
    use_cuda = args.cuda and torch.cuda.is_available()
    use_mps = args.mps and torch.backends.mps.is_available()
    if use_cuda:
        device = torch.device("cuda")
    elif use_mps:
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    return device


def recv_msg(idx, pipe, lock, recv_list, rec, participation_list):
    recv_list[idx] = 1
    msg = pipe.recv()
    participation_list[idx] += 1
    # lock.acquire()
    # print("Server receive: client{}".format(idx))
    # lock.release()
    rec[str(idx)] = msg
    recv_list[idx] = 0
    return


def recv_acc(idx, pipe, recv_list, rec):
    recv_list[idx] = 1
    msg = pipe.recv()
    rec[str(idx)] = msg
    recv_list[idx] = 0
    return


def test_epoch1(model, device, data_loaders):
    model.to(device)
    model.eval()
    correct = 0
    total_data = 0
    test_loss = 0
    with torch.no_grad():
        for data_loader in data_loaders:
            for data, target in data_loader:
                output = model(data.to(device))
                # test_loss += F.nll_loss(output, target.to(device), reduction='sum').item() # sum up batch loss
                test_loss += torch.nn.CrossEntropyLoss()(output, target.to(device))
                pred = output.max(1)[1]  # get the index of the max log-probability
                correct += pred.eq(target.to(device)).sum().item()
            total_data += len(data_loader.dataset)
    test_loss /= total_data
    # print("loss",test_loss)
    # print('\nTest set: Average loss: {:.4f}, Accuracy: {}/{} ({:.0f}%)\n'.format(
    #     test_loss, correct, len(data_loader.dataset),
    #     100. * correct / len(data_loader.dataset)))
    client_acc = correct / total_data
    # print(test_loss.item())
    # print(client_acc)
    test_loss = float(test_loss)
    return client_acc, test_loss


def cipher_size(cipher):
    ciphertext_size = 0
    for batch_cipher in cipher:
        compressed_ciphertext_bytes = pickle.dumps(batch_cipher)
        ciphertext_size += len(compressed_ciphertext_bytes)
    return ciphertext_size



def aggregatie_weights(rec ,recv_list ,weights_client ,total_sum ,batch_num ,id_list ,args ,enc_tools = {} ,rep_num = [], use_threshold=False):
    weights = 0
    if args.enc and use_threshold:
        # Threshold encryption: collect (c_i, {e_{i,j}}); tags come after the
        # candidate is fixed (encryption.samp_verify), not with the upload.
        ciphertext_size = 0
        global_cipher = [0] * batch_num
        encrypted_shares_dict = {}  # {client_id: {target_id: e_{i,j}}}
        U_1 = []  # Participating clients
        client_encryption_times = []
        
        for idx, value in enumerate(rec.values()):
            if not isinstance(value, (list, tuple)) or len(value) < 3:
                raise ValueError(f"Invalid message format from client: expected list/tuple of length >= 3, got {type(value)} with length {len(value) if hasattr(value, '__len__') else 'N/A'}")
            
            c_id = value[0]
            if not isinstance(c_id, int) or c_id < 0 or c_id >= len(recv_list):
                raise ValueError(f"Invalid client ID: {c_id}")
            
            if recv_list[c_id] != 0:
                continue
            
            cipher = value[1]
            encrypted_shares = value[2]  # {e_{i,j}}: Shamir shares of 9 offsets
            if len(value) >= 4:
                client_encryption_times.append(float(value[3]))
            
            U_1.append(c_id)
            
            # Store encrypted shares
            encrypted_shares_dict[c_id] = encrypted_shares
            if args.cipher_count:
                ciphertext_size += cipher_size(cipher)
                ciphertext_size += len(
                    pickle.dumps(encrypted_shares, protocol=pickle.HIGHEST_PROTOCOL)
                )
            
            # Aggregate ciphertexts
            if args.algorithm == 'ckks':
                ckks_file = os.path.join(args.data_dir, 'context_params')
                try:
                    if not os.path.exists(ckks_file):
                        raise FileNotFoundError(f"CKKS context file not found: {ckks_file}")
                    with open(ckks_file, "rb") as f:
                        params = f.read()
                    ckks_ctx = ts.context_from(params)
                except Exception as e:
                    raise RuntimeError(f"Failed to load CKKS context: {e}")
                
                for batch in range(len(cipher)):
                    if cipher[batch] == 0:
                        continue
                    add_cipher_batch = ts.CKKSVector.load(ckks_ctx, cipher[batch])
                    if global_cipher[batch]:
                        global_cipher_batch = ts.CKKSVector.load(ckks_ctx, global_cipher[batch])
                        add_cipher_batch += global_cipher_batch
                    global_cipher[batch] = add_cipher_batch.serialize()
            
            elif args.algorithm == 'bfv':
                bfv_file = os.path.join(args.data_dir, 'bfv_ctx')
                try:
                    if not os.path.exists(bfv_file):
                        raise FileNotFoundError(f"BFV context file not found: {bfv_file}")
                    with open(bfv_file, "rb") as f:
                        params = f.read()
                    bfv_ctx = ts.context_from(params)
                except Exception as e:
                    raise RuntimeError(f"Failed to load BFV context: {e}")
                
                for batch in range(len(cipher)):
                    if cipher[batch] == 0:
                        continue
                    add_cipher_batch = ts.BFVVector.load(bfv_ctx, cipher[batch])
                    if global_cipher[batch]:
                        global_cipher_batch = ts.BFVVector.load(bfv_ctx, global_cipher[batch])
                        add_cipher_batch += global_cipher_batch
                    global_cipher[batch] = add_cipher_batch.serialize()
            
            elif args.algorithm == 'paillier':
                # Paillier threshold aggregation
                # Get mod from enc_tools or compute it
                if 'mod' in enc_tools:
                    mod = enc_tools['mod']
                elif 'cls_paillier' in enc_tools:
                    cls_paillier = enc_tools['cls_paillier']
                    mod = pow(cls_paillier.get_n(), 2)
                else:
                    # Try to get from threshold_setup or use default
                    mod = 0  # Will be set if needed
                
                # Aggregate Paillier ciphertexts (multiplicative in Paillier)
                for batch in range(len(cipher)):
                    if cipher[batch] == 0:
                        continue
                    if batch >= len(global_cipher):
                        global_cipher.extend([0] * (batch + 1 - len(global_cipher)))
                    if global_cipher[batch] and mod > 0:
                        # Paillier addition: multiply ciphertexts mod n²
                        global_cipher[batch] = (global_cipher[batch] * cipher[batch]) % mod
                    else:
                        global_cipher[batch] = cipher[batch]
            
            weights += weights_client[c_id]
        
        # Check threshold
        threshold_val = args.threshold if hasattr(args, 'threshold') and args.threshold else len(U_1) // 2 + 1
        if len(U_1) < threshold_val:
            raise ValueError(f"Not enough clients: {len(U_1)} < {threshold_val}")
        
        # Prepare encrypted shares for each client: {e_{j,i}} for client i
        shares_for_clients = {}
        for target_id in U_1:
            shares_for_clients[target_id] = {}
            for sender_id in U_1:
                if sender_id != target_id and sender_id in encrypted_shares_dict:
                    if target_id in encrypted_shares_dict[sender_id]:
                        shares_for_clients[target_id][sender_id] = encrypted_shares_dict[sender_id][target_id]
        
        return (
            weights,
            global_cipher,
            shares_for_clients,
            U_1,
            ciphertext_size,
            client_encryption_times,
        )
    
    elif args.enc:
        ciphertext_size = 0
        # 初始化全局密文缓存。
        # 对于 CKKS/BFV，batch_num 与 cipher 长度一致；
        # 对于 Paillier + BatchCrypt，cipher 长度可能根据实际打包策略调整，
        # 因此后续在使用时会按需扩容 global_cipher。
        global_cipher = [0] * batch_num
        if args.algorithm == 'paillier':
            global_cipher1 = [0] * batch_num
            global_cipher2 = [0] * batch_num
        if args.isSpars == 'topk':
            sum_mask = [0] * batch_num
    else:
        agg_res = np.zeros(total_sum)
    add_count = 0
    for idx ,value in enumerate(rec.values()):
        c_id = value[0]
        if args.enc:
            if recv_list[c_id] != 0:
                continue

            if args.algorithm == 'ckks':
                ckks_file = os.path.join(args.data_dir, 'context_params')
                with open(ckks_file, "rb") as f:
                    params = f.read()
                ckks_ctx = ts.context_from(params)
                frac = ts.ckks_vector(ckks_ctx, [weights_client[c_id]])
                if args.isSpars == 'topk':
                    mask = value[1]
                    cipher = value[2]
                    # print("id:",c_id,"mask:",mask)
                    if args.cipher_count:
                        ciphertext_size += cipher_size(cipher)
                    for batch in range(batch_num):
                        res = 0

                        if mask[batch]:
                            cnt = 0
                            for i in range(batch):
                                if mask[i]:
                                    cnt += 1
                            res = ts.CKKSVector.load(ckks_ctx, cipher[cnt]) * frac
                            sum_mask[batch] += weights_client[c_id]

                            if global_cipher[batch]:
                                res += ts.CKKSVector.load(ckks_ctx, global_cipher[batch])
                            global_cipher[batch] = res.serialize()
                elif args.isSpars == 'randk' or args.isSpars == 'full':
                    cipher = value[1]
                    if args.cipher_count:
                        ciphertext_size += cipher_size(cipher)
                    for batch in range(len(cipher)):
                        add_cipher_batch = ts.CKKSVector.load(ckks_ctx, cipher[batch]) * frac
                        if global_cipher[batch]:
                            global_cipher_batch = ts.CKKSVector.load(ckks_ctx, global_cipher[batch])
                            add_cipher_batch += global_cipher_batch
                        global_cipher[batch] = add_cipher_batch.serialize()
                    weights += weights_client[c_id]

            elif args.algorithm == 'paillier':
                mod = enc_tools['mod']
                num_bits_per_batch = enc_tools['num_bits_per_batch']
                cipher = value[1]
                add_count += 1
                # if args.algorithm == 'paillier' and add_count == 3:
                #     global_cipher1 = global_cipher
                #     global_cipher = global_cipher2
                if args.cipher_count:
                    compressed_ciphertext = compress_multi(
                        np.array(cipher).flatten().astype(object),
                        num_bits_per_batch
                    )
                    ciphertext_size += cipher_size(compressed_ciphertext)

                # 聚合 Paillier 密文。注意：cipher 的长度可能大于初始 batch_num，
                # 因此需要在访问 global_cipher 之前按需扩容。
                for batch in range(len(cipher)):
                    if batch >= len(global_cipher):
                        global_cipher.extend([0] * (batch + 1 - len(global_cipher)))
                    add_cipher_batch = cipher[batch]
                    for i in range(rep_num[idx] - 1):
                        add_cipher_batch = (add_cipher_batch * cipher[batch]) % mod
                    if global_cipher[batch]:
                        add_cipher_batch = (add_cipher_batch * global_cipher[batch]) % mod
                    global_cipher[batch] = add_cipher_batch
                weights += weights_client[c_id]

            elif args.algorithm == 'bfv':
                bfv_file = os.path.join(args.data_dir, 'bfv_ctx')
                with open(bfv_file, "rb") as f:
                    params = f.read()
                bfv_ctx = ts.context_from(params)
                sk = bfv_ctx.secret_key()
                if args.isSpars == 'topk':
                    mask = value[1]
                    cipher = value[2]
                    # tmp_list = bfv_dec(cipher,bfv_ctx,sk,args.isBatch,args.quan_bits,args.n_clients,batch_size = args.enc_batch_size)
                    # print("id:",c_id,tmp_list[0],mask)
                    if args.cipher_count:
                        ciphertext_size += cipher_size(cipher)
                    for batch in range(batch_num):
                        res = 0

                        if mask[batch]:
                            cnt = 0
                            for i in range(batch):
                                if mask[i]:
                                    cnt += 1
                            res = ts.BFVVector.load(bfv_ctx, cipher[cnt])
                            sum_mask[batch] += weights_client[c_id]

                            if global_cipher[batch]:
                                res += ts.BFVVector.load(bfv_ctx, global_cipher[batch])
                            global_cipher[batch] = res.serialize()

                else:
                    cipher = value[1]
                    # sk = bfv_ctx.secret_key()
                    # tmp_plain = bfv_dec(cipher,bfv_ctx,sk,args.isBatch,args.quan_bits,args.n_clients,batch_size = args.enc_batch_size)
                    # print("server dec id:",c_id,tmp_plain[0])
                    if args.cipher_count:
                        ciphertext_size += cipher_size(cipher)
                    for batch in range(len(cipher)):
                        add_cipher_batch = ts.BFVVector.load(bfv_ctx, cipher[batch])
                        if global_cipher[batch]:
                            global_cipher_batch = ts.BFVVector.load(bfv_ctx, global_cipher[batch])
                            add_cipher_batch += global_cipher_batch
                        global_cipher[batch] = add_cipher_batch.serialize()
                    weights += weights_client[c_id]
            else:
                raise ValueError("invalid enc algorithm" ,args.algorithm)
        else:
            value = value[1]
            if recv_list[c_id] == 0:
                add_params = np.array(value ) * weights_client[c_id]
                weights += weights_client[c_id]
                agg_res += add_params
    if args.enc:
        if args.cipher_count:
            logging('server receive: ciphertext size:{} bytes'.format(ciphertext_size) ,args)
            return weights, ciphertext_size, global_cipher
        else:
            return weights ,global_cipher
    else:
        agg_res = agg_res.tolist()
        return weights ,agg_res


def server_process(args, kwargs_IPC, total_sum, batch_num, train_weights, test_weights, server_test_sets, kwargs):
    print("server_peocess")
    n_clients = args.n_clients
    rec = {}
    acc_rec = {}
    n_epochs = args.epochs
    queues = kwargs_IPC['queues']
    acc_queue = kwargs_IPC['acc_queue']
    e = kwargs_IPC['e']
    lock = kwargs_IPC['lock']
    recv_list = [0 for i in range(n_clients)]
    recv_acc_list = [0 for i in range(n_clients)]
    pipe = kwargs_IPC['client_pipes']
    pipes = kwargs_IPC['send_pipes']
    send_pipes = [pipes[idx][1] for idx in range(n_clients)]
    server_pipes = [pipe[idx][1] for idx in range(n_clients)]
    flag = kwargs_IPC['flag']
    e_server = kwargs_IPC['e_server']
    
    use_threshold = kwargs_IPC.get('use_threshold', False)
    real_threshold_runtime = kwargs_IPC.get('real_threshold_runtime')
    real_threshold_bfv = bool(real_threshold_runtime) and args.algorithm == 'bfv'
    threshold = args.threshold if hasattr(args, 'threshold') and args.threshold else (n_clients // 2 + 1)
    real_bfv_coordinator = None
    if real_threshold_bfv:
        from real_threshold.legacy_bfv_runtime import BFVLegacyRoundCoordinator

        real_bfv_coordinator = BFVLegacyRoundCoordinator(real_threshold_runtime)
    
    if args.enc and args.algorithm == 'paillier':
        enc_tools = kwargs_IPC.get('enc_tools', {})
        # Ensure mod is set for Paillier
        if 'mod' not in enc_tools and 'cls_paillier' in enc_tools:
            cls_paillier = enc_tools['cls_paillier']
            enc_tools['mod'] = pow(cls_paillier.get_n(), 2)
    else:
        enc_tools = {}
    rep_num = [1] * args.n_clients
    select_flag = False
    hash_queue = kwargs_IPC['hash_queue']

    participation_list = [0 for _ in range(n_clients)]
    accuracy_list = []
    loss_list = []
    total_ciphertext_size = 0
    cipher_size_list = []
    id_list = [range(n_clients)]
    weights_client = [weight for weight in train_weights]
    time_list = []
    tmp_len_clusters = []
    # The server keeps a global model for evaluation (plaintext and threshold modes)
    device = device_init(args)
    model = model_init(args.dataset, device)
    resume_state = restore_server_state(args, model)
    params_list, params_num, layer_shape = params_tolist(model)
    server_test_sets = torch.utils.data.DataLoader(server_test_sets, **kwargs)
    start_epoch = getattr(args, 'start_epoch', 0)
    if resume_state is not None:
        participation_list = list(resume_state.get('participation_list', participation_list))
        accuracy_list = list(resume_state.get('accuracy_list', []))
        loss_list = list(resume_state.get('loss_list', []))
        total_ciphertext_size = resume_state.get('total_ciphertext_size', 0)
        cipher_size_list = list(resume_state.get('cipher_size_list', []))
        time_list = list(resume_state.get('time_list', []))
        prior_elapsed = float(resume_state.get('elapsed_time', 0.0))
    else:
        prior_elapsed = 0.0
    begin = time.time() - prior_elapsed

    for epoch in range(start_epoch, n_epochs):

        if epoch > 0 and epoch % 10 == 0:
            select_flag = True
        e.clear()

        threads = []
        for idx in range(n_clients):
            # If the previous listening thread ends or there is no listening thread
            if recv_list[idx] == 0:
                client_pipe = server_pipes[idx]
                thread = Thread(target=recv_msg, args=(idx, client_pipe, lock, recv_list, rec, participation_list))
                threads.append(thread)
                thread.start()
        for thread in threads:
            thread.join(timeout=3)


        wait_bound = n_clients
        wait_time = n_clients
        for i in range(args.n_clients):
            wait_time -= recv_list[i]
        while wait_time != wait_bound:
            time.sleep(1)
            wait_time = n_clients
            for i in range(args.n_clients):
                wait_time -= recv_list[i]


        # ================== 聚合开始（这里加 start） ==================
        agg_start = time.perf_counter()

        # average weight
        if not args.weighted:
            weights_client = [1 / n_clients for _ in range(n_clients)]
            train_weights = [1 / n_clients for _ in range(n_clients)]

        # Encryption weight aggregation
        if args.enc:
            if use_threshold:
                if real_threshold_bfv:
                    messages = []
                    for client_id in range(n_clients):
                        message = rec.get(str(client_id))
                        if (
                            not isinstance(message, (list, tuple))
                            or len(message) != 4
                            or int(message[0]) != client_id
                        ):
                            raise RuntimeError(
                                f"invalid real BFV upload from client {client_id}"
                            )
                        messages.append(message)
                    submission_wires = [message[1] for message in messages]
                    layouts = [tuple(int(value) for value in message[2]) for message in messages]
                    if not layouts[0] or any(layout != layouts[0] for layout in layouts):
                        raise RuntimeError("real BFV clients produced different chunk layouts")
                    client_encryption_times = [float(message[3]) for message in messages]
                    homomorphic_start = time.perf_counter()
                    combined_values, service_metadata = real_bfv_coordinator.run_round(
                        epoch + 1,
                        submission_wires,
                        layouts[0],
                    )
                    service_and_aggregation_time = time.perf_counter() - homomorphic_start
                    combined_weights = np.asarray(combined_values, dtype=np.int64)
                    round_uplink_bytes = sum(
                        len(bytes.fromhex(value['ciphertext']))
                        for value in submission_wires
                    )
                    total_ciphertext_size += round_uplink_bytes
                    cipher_size_list.append(round_uplink_bytes)
                    global_weights_float = unquantize_signed(
                        combined_weights,
                        args.quan_bits,
                        alpha=getattr(args, 'quan_alpha', 5.0),
                        aggregation_weight=getattr(args, 'quant_weight_scale', 1.0),
                    )[:total_sum]
                    params_tomodel(
                        model,
                        global_weights_float.tolist(),
                        params_num,
                        layer_shape,
                        args,
                        params_list,
                    )
                    paper_agg_time = max(client_encryption_times, default=0.0) + service_and_aggregation_time
                    logging(
                        f"[Epoch {epoch}] real BFV threshold path: {paper_agg_time:.4f}s "
                        f"(client encryption max: {max(client_encryption_times, default=0.0):.4f}s, "
                        f"certified aggregation/partial/fusion: {service_and_aggregation_time:.4f}s)",
                        args,
                    )
                    logging(
                        f"[Epoch {epoch}] real BFV ciphertext uplink: "
                        f"{round_uplink_bytes} bytes; released parties: "
                        f"{service_metadata['released_parties']}",
                        args,
                    )
                    for queue in queues:
                        if not queue.empty():
                            queue.get()
                        queue.put([combined_weights.tolist(), service_metadata])
                    e.set()
                else:
                    # Threshold encryption aggregation
                    homomorphic_start = time.perf_counter()
                    (
                        weights,
                        agg_res,
                        shares_for_clients,
                        U_1,
                        round_uplink_bytes,
                        client_encryption_times,
                    ) = aggregatie_weights(
                        rec, recv_list, weights_client, total_sum, batch_num, id_list,
                        args, enc_tools, rep_num, use_threshold=True
                    )
                    homomorphic_time = time.perf_counter() - homomorphic_start
                    total_ciphertext_size += round_uplink_bytes
                    cipher_size_list.append(round_uplink_bytes)
                    client_encryption_time = max(client_encryption_times, default=0.0)
                    paper_agg_time = client_encryption_time + homomorphic_time
                    logging(
                        f"[Epoch {epoch}] Paper Agg Time: {paper_agg_time:.4f}s "
                        f"(client encryption max: {client_encryption_time:.4f}s, "
                        f"homomorphic aggregation: {homomorphic_time:.4f}s)",
                        args,
                    )
                    logging(
                        f"[Epoch {epoch}] Client uplink: {round_uplink_bytes} bytes",
                        args,
                    )

                    # Send to clients: (c, {e_{j,i}}, U_1)
                    for client_id in range(n_clients):
                        if client_id in U_1:
                            client_shares = shares_for_clients.get(client_id, {})
                            queues[client_id].put([agg_res, client_shares, U_1])
                        else:
                            queues[client_id].put([[], {}, []])

                    e.set()  # Signal clients to proceed with partial decryption

                    # Wait for partial decryption shares
                    time.sleep(2)  # Give clients time to compute
                    partial_decrypt_rec = {}
                    r_ij_rec = {}

                    threads = []
                    for idx in range(n_clients):
                        if recv_acc_list[idx] == 0:
                            client_pipe = send_pipes[idx]
                            thread = Thread(target=recv_acc, args=(idx, client_pipe, recv_acc_list, partial_decrypt_rec))
                            threads.append(thread)
                            thread.start()
                    for thread in threads:
                        thread.join(timeout=5)

                    # Collect partial decryption shares and r_ij
                    U_2 = []
                    partial_shares_list = []
                    r_ij_dict_all = {}  # {client_id: {target_id: r_{i,j}}}

                    for idx, value in partial_decrypt_rec.items():
                        c_id = value[0]
                        partial_share = value[1]
                        r_ij_dict = value[2]

                        U_2.append(c_id)
                        partial_shares_list.append(partial_share)
                        r_ij_dict_all[c_id] = r_ij_dict

                    if len(U_2) < threshold:
                        logging(f"Not enough partial decryption shares: {len(U_2)} < {threshold}", args)
                        continue

                    # Combine partial decryption shares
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
                        full_ctx_file = os.path.join(args.data_dir, 'bfv_ctx_full')
                        with open(full_ctx_file, "rb") as f:
                            full_params = f.read()
                        full_ctx = ts.context_from(full_params)
                        sk = full_ctx.secret_key()
                        combined_plain = []
                        for cipher_serial in agg_res:
                            if cipher_serial == 0:
                                combined_plain.extend([0] * args.enc_batch_size)
                            else:
                                batch_plain = ts.BFVVector.load(bfv_ctx, cipher_serial).decrypt(sk)
                                # BFV exposes the signed integers in centered form;
                                # keep them signed for the dedicated decoder.
                                combined_plain.extend(batch_plain)
                        combined_weights = np.asarray(combined_plain, dtype=np.int64)
                        logging(
                            "Server: threshold BFV combine uses functional simulated decryption",
                            args,
                        )
                        global_weights_float = unquantize_signed(
                            combined_weights,
                            args.quan_bits,
                            alpha=getattr(args, 'quan_alpha', 5.0),
                            aggregation_weight=getattr(args, 'quant_weight_scale', 1.0),
                        )[:total_sum]
                        params_tomodel(
                            model,
                            global_weights_float.tolist(),
                            params_num,
                            layer_shape,
                            args,
                            params_list,
                        )
                        logging(f"[Epoch {epoch}] BFV aggregate decoded and server model updated", args)
                    elif args.algorithm == 'paillier':
                        # SAMP: simulate threshold combine by decrypting the aggregated packed ciphertext once.
                        cls_paillier = enc_tools.get('cls_paillier') if enc_tools else None
                        if cls_paillier is None:
                            raise ValueError("Server: Paillier cipher not found for threshold combine")
                        combine_begin = time.perf_counter()
                        combined_weights = samp_utils.samp_decrypt_packed(agg_res, cls_paillier)
                        combine_end = time.perf_counter()
                        logging(f"Server: threshold combine (simulated) time: {combine_end-combine_begin:.4f}s", args)

                        # Update server-side model for evaluation
                        _, slot_bits, batch_size = samp_utils.get_batch_config(
                            cls_paillier, args.enc_batch_size, args.quan_bits, args.n_clients
                        )
                        quan_alpha = getattr(args, 'quan_alpha', 5.0)
                        global_weights_float = samp_utils.samp_unpack_global(
                            combined_weights, slot_bits, batch_size, total_sum, args.quan_bits, args.n_clients,
                            alpha=quan_alpha,
                            aggregation_weight=getattr(args, 'quant_weight_scale', 1.0),
                        )
                        params_tomodel(model, global_weights_float.tolist(), params_num, layer_shape, args, params_list)
                    else:
                        raise ValueError(f"Threshold combine not implemented for {args.algorithm}")

                    # Prepare r_ji for each client: {r_{j,i}} for client i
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
                            logging(f"[Epoch {epoch}] sending verification result to client {client_id}", args)
                            queues[client_id].put([combined_weights, r_ji, U_2])
                            logging(f"[Epoch {epoch}] sent verification result to client {client_id}", args)
                        else:
                            queues[client_id].put([[], {}, []])

                    e.set()  # Signal clients to proceed with verification

                    # Post-candidate tags: every client in U_2 answers with 9 tags
                    # over its own input; the server forwards only their sums.
                    if args.algorithm in ('paillier', 'bfv'):
                        tag_rec = {}
                        recv_tag_list = [0 for _ in range(n_clients)]
                        threads = []
                        for idx in U_2:
                            thread = Thread(
                                target=recv_acc,
                                args=(idx, send_pipes[idx], recv_tag_list, tag_rec),
                            )
                            threads.append(thread)
                            thread.start()
                        for thread in threads:
                            thread.join(timeout=60)
                        tag_vectors = [value[1] for value in tag_rec.values()]
                        tag_ids = sorted(value[0] for value in tag_rec.values())
                        tag_sums = samp_verify.sum_vectors(tag_vectors) if tag_vectors else None
                        for client_id in U_2:
                            queues[client_id].put([tag_sums, tag_ids])

            elif args.cipher_count:
                weights, *agg_res = aggregatie_weights(rec, recv_list, weights_client,
                                                       total_sum, batch_num, id_list, args, enc_tools, rep_num)
                total_ciphertext_size += agg_res[0]
                cipher_size_list.append(agg_res[0])
                agg_res = agg_res[1]
            else:
                weights, agg_res = aggregatie_weights(rec, recv_list, weights_client,
                                                      total_sum, batch_num, id_list, args, enc_tools, rep_num)
        else:

            weights, agg_res = aggregatie_weights(rec, recv_list, weights_client,
                                                  total_sum, batch_num, id_list, args)
            global_weights = (np.array(agg_res) / weights).tolist()
            params_list, params_num, layer_shape = params_tolist(model)
            params_tomodel(model, global_weights, params_num, layer_shape, args, params_list)

        # ================== 聚合结束（这里加 end） ==================
        agg_end = time.perf_counter()
        agg_time = agg_end - agg_start
        # 记录每个 epoch 的聚合时间（同时打印到终端和写入日志文件）
        lock.acquire()
        logging(f"[Epoch {epoch}] Aggregation time: {agg_time:.4f}s", args)
        logging('server agg: epoch {}.'.format(epoch), args)
        lock.release()

        # 释放本轮已聚合的客户端密文，防止长时间运行（如 50 epoch）内存线性增长
        rec.clear()
        import gc
        gc.collect()

        # The aggregation is completed
        if epoch > 0 and args.isSelection:
            e_server.clear()

        # send to client (only for non-threshold encryption)
        if not (args.enc and use_threshold):
            # BatchCrypt: Server decrypts aggregated ciphertext before sending to clients
            if args.enc and args.algorithm == 'paillier':
                # Server holds full private key and decrypts
                cls_paillier = enc_tools['cls_paillier']
                total_params = enc_tools.get('total_params', total_sum)
                dec_begin = time.perf_counter()
                decrypted_weights = paillier_dec(agg_res, cls_paillier, total_params, args)
                dec_end = time.perf_counter()
                logging(f"Server: BatchCrypt decryption time: {dec_end-dec_begin:.4f}s", args)
                # Normalize by weights
                decrypted_weights = (np.array(decrypted_weights) / weights).tolist()
                # Send decrypted result to clients
                for queue in queues:
                    if queue.empty() == False:
                        a = queue.get()
                    queue.put([weights, decrypted_weights])
            else:
                # For CKKS/BFV, send aggregated ciphertext (clients decrypt)
                for queue in queues:
                    if queue.empty() == False:
                        a = queue.get()
                    queue.put([weights, agg_res])

            # The aggregated content has been sent and can be read by the client
            e.set()

        if args.enc == True and not use_threshold:
            acc_rec = {}
            threads = []
            for idx in range(n_clients):
                if recv_acc_list[idx] == 0:
                    client_pipe = send_pipes[idx]
                    thread = Thread(target=recv_acc, args=(idx, client_pipe, recv_acc_list, acc_rec))
                    threads.append(thread)
                    thread.start()
            for thread in threads:
                thread.join(timeout=3)

            # wait for client accuracy
            time.sleep(1)
            acc_epoch_list = []
            acc_weights = 0
            epoch_acc = 0
            epoch_loss = 0
            loss_epoch_list = []
            for idx, value in enumerate(acc_rec.values()):
                id_acc = value
                c_id = id_acc[0]
                acc = id_acc[1]
                loss = id_acc[2]

                # lock.acquire()
                # logging('client:{}, accuracy:{}%.'.format(c_id,acc),args)
                # lock.release()

                acc_weights += test_weights[c_id]
                loss_epoch_list.append(loss * test_weights[c_id])
                acc_epoch_list.append(acc * test_weights[c_id])

            # current epoch accuraacy
            epoch_acc = round(np.sum(np.array(acc_epoch_list)) / acc_weights, 2)
            epoch_loss = round(np.sum(np.array(loss_epoch_list)) / acc_weights, 2)

            # save each epoch accuracy
            accuracy_list.append(epoch_acc)
            loss_list.append(epoch_loss)
            lock.acquire()
            logging("***********Server epoch {}, Clients accuracy:{}, loss:{}%***********\n".format(
                epoch, epoch_acc, epoch_loss), args)
            lock.release()
        else:
            server_acc, server_loss = test_epoch(model, device, server_test_sets)
            accuracy_list.append(server_acc)
            loss_list.append(server_loss)
            lock.acquire()
            logging("***********Server epoch {}, Clients accuracy:{}%***********\n".format(epoch, server_acc), args)
            lock.release()
        end = time.time()
        time_cost = round(end - begin, 2)
        # 累积到当前 epoch 的总耗时（用于导出每轮时间曲线）
        lock.acquire()
        logging("time:{}s".format(time_cost), args)
        lock.release()
        time_list.append(time_cost)

        checkpoint_path = save_server_checkpoint(
            args=args,
            completed_epoch=epoch,
            model=model,
            accuracy_list=accuracy_list,
            loss_list=loss_list,
            time_list=time_list,
            participation_list=participation_list,
            total_ciphertext_size=total_ciphertext_size,
            cipher_size_list=cipher_size_list,
            elapsed_time=time_cost,
        )
        if checkpoint_path is not None:
            logging(
                "Checkpoint committed for completed epoch {}: {}".format(
                    epoch, checkpoint_path
                ),
                args,
            )

        if args.isSelection:
            time.sleep(1)
            # wait for client sketch
            weights_clusters = [weight for weight in train_weights]
            weights_client = [weight for weight in train_weights]
            hash_list = []
            id_list = []
            while not hash_queue.empty():
                id_hash = hash_queue.get()
                id_list.append(id_hash[0])
                hash_list.append(id_hash[1])

            hash_list = sorted(hash_list, key=lambda x: id_list[hash_list.index(x)])
            id_list = sorted(id_list)

            e_server.set()

    logging('server end!', args)

    flag.value = True
    e.clear()
    e_server.clear()
    if args.enc and args.cipher_count:
        logging("Total ciphertext size: {} bytes, size list: {}.".format(total_ciphertext_size, cipher_size_list), args)
    logging("Accuracy list: {}%.".format(accuracy_list), args)
    logging("Loss list:{}".format(loss_list), args)
    logging("time list:{}s".format(time_list), args)
    logging("Participate list: {}.".format(participation_list), args)
    logging("tmp_len_clusters:{}".format(tmp_len_clusters), args)

    return
