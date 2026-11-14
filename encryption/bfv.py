import tenseal as ts
import numpy as np
from encryption.quantize import quantize_signed, unquantize_signed
import random
import time


def bfv_enc(plain_list, bfv_ctx, args, return_timing=False):
    encode_start = time.perf_counter()
    isBatch = args.isBatch
    batch_size = args.enc_batch_size
    topk = args.topk
    is_spars = args.isSpars

    quan_bits = args.quan_bits
    quan_alpha = getattr(args, 'quan_alpha', None)
    quant_weight = getattr(args, 'quant_weight_scale', 1.0)
    plain_quan = quantize_signed(
        plain_list, quan_bits, alpha=quan_alpha,
        aggregation_weight=quant_weight,
    ).tolist()
    batch_num = int(np.ceil(len(plain_list) / batch_size))
    if isBatch:
        # padding
        if len(plain_list) % batch_num != 0:
            padding_num = batch_num * batch_size - len(plain_list)
            plain_list.extend([0] * padding_num)
            plain_quan.extend([0] * padding_num)
        encode_time = time.perf_counter() - encode_start
        encrypt_start = time.perf_counter()
        # if is_spars == 'topk':
        #     topk = int(np.ceil(batch_num * topk))
        #     sign = np.sign(np.array(plain_list))
        #     tmp_list = (np.array(plain_list) * sign).tolist()
        #     plain_batchs = [tmp_list[i * batch_size: (i + 1) * batch_size] for i in range(batch_num)]
        #     avg_list = [np.average(np.abs(batch)) for batch in plain_batchs]
        #     max_avg_list = np.sort(avg_list)[::-1][:topk]
        #     mask_list = []
        #     for i in range(len(max_avg_list)):
        #         mask_list.append(avg_list.index(max_avg_list[i]))
        #     mask_list.sort()
        #
        #     res_mask = [0 for i in range(batch_num)]
        #     for i in range(batch_num):
        #         if i in mask_list:
        #             res_mask[i] = 1
        #     # batch for encryption
        #     plain_list = [plain_quan[mask_list[i] * batch_size: (mask_list[i] + 1) * batch_size] for i in
        #                   range(len(mask_list))]
        #
        #     cipher_list = []
        #     for i in range(len(mask_list)):
        #         cipher = ts.bfv_vector(bfv_ctx, plain_list[i])
        #         cipher_list.append(cipher.serialize())
        #     return cipher_list, res_mask
        # else:
        cipher_list = []
        for i in range(batch_num):
            cipher = ts.bfv_vector(bfv_ctx, plain_quan[i * batch_size: (i + 1) * batch_size])
            cipher_list.append(cipher.serialize())
        timing = {'encode_seconds': encode_time, 'encrypt_seconds': time.perf_counter() - encrypt_start}
        return (cipher_list, timing) if return_timing else cipher_list
    else:
        encode_time = time.perf_counter() - encode_start
        encrypt_start = time.perf_counter()
        cipher = [ts.bfv_vector(bfv_ctx, [i]).serialize() for i in plain_quan]
        timing = {'encode_seconds': encode_time, 'encrypt_seconds': time.perf_counter() - encrypt_start}
        return (cipher, timing) if return_timing else cipher


def bfv_dec(cipher_list, bfv_ctx, sk, isBatch, quan_bits, n_clients, sum_masks=[], batch_size=0, alpha=5.0, aggregation_weight=1.0, return_timing=False):
    decrypt_start = time.perf_counter()
    if isBatch:
        quantized = []
        for idx, cipher_serial in enumerate(cipher_list):
            if cipher_serial == 0:
                quantized.extend([0] * batch_size)
            else:
                plain = ts.BFVVector.load(bfv_ctx, cipher_serial).decrypt(sk)
                quantized.extend(plain)
        decrypt_elapsed = time.perf_counter() - decrypt_start
        decode_start = time.perf_counter()
        result = unquantize_signed(
            quantized, quan_bits, alpha=alpha,
            aggregation_weight=aggregation_weight,
        )
        if sum_masks != []:
            decoded_batches = []
            for idx in range(len(cipher_list)):
                begin = idx * batch_size
                end = begin + batch_size
                decoded_batches.extend((np.asarray(result[begin:end]) / sum_masks[idx]).tolist())
            result = np.asarray(decoded_batches)
        timing = {'decrypt_seconds': decrypt_elapsed, 'decode_seconds': time.perf_counter() - decode_start}
        return (result, timing) if return_timing else result
    else:
        plains = [ts.BFVVector.load(bfv_ctx, i).decrypt() for i in cipher_list]
        plains = [plains.squeeze()]
        res = []
        for plain in plains:
            tmp = unquantize_signed(
                plain, quan_bits, alpha=alpha,
                aggregation_weight=aggregation_weight,
            )
            res.append(tmp)
        result = np.array(res)
        timing = {'decrypt_seconds': time.perf_counter() - decrypt_start, 'decode_seconds': 0.0}
        return (result, timing) if return_timing else result


