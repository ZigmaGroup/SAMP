"""
SAMP (threshold Paillier) helpers for consistent batched packing/unpacking
and tag computation.

The functional SAMP path uses public-bias packed integers:
- Each client quantizes its weighted update as signed integers, adds the same
  public offset to every coordinate, packs the nonnegative values, and encrypts
  each batch with Paillier.  The aggregate decoder subtracts ``n`` offsets.
- Verification runs on the unpacked signed aggregate, not on packed batches:
  ``samp_unpack_signed`` recovers x* (with the canonical range check) and
  ``encryption.samp_verify`` applies the state machine's projection check.
"""
import numpy as np
from encryption.quantize import (
    batch_padding,
    decode_paillier_biased_aggregate,
    packed_slot_bits,
    paillier_public_bias,
    quantize_paillier_biased,
    unbatching_padding,
    unquantize_signed,
)


MODULUS = 2147483647  # 2^31 - 1, used for linear tag / secret sharing


def get_batch_config(cls_paillier, enc_batch_size, quan_bits, num_clients):
    """Return (max_bits, elem_bits, batch_size) for BatchCrypt packing."""
    n = cls_paillier.get_n()
    max_bits = getattr(cls_paillier, "key_length", None) or n.bit_length()
    slot_bits = packed_slot_bits(quan_bits, num_clients)
    safety_margin = 64
    if max_bits > safety_margin and slot_bits > 0:
        optimal_batch = (max_bits - safety_margin) // slot_bits
    else:
        optimal_batch = enc_batch_size
    batch_size = min(enc_batch_size, optimal_batch) if optimal_batch > 0 else enc_batch_size
    return max_bits, slot_bits, batch_size


def samp_pack_params(params_list, cls_paillier, args):
    """
    Quantize and BatchCrypt-pack a weighted parameter list.

    Returns:
        packed_batches: list of packed integers (length = batch_num)
        quan_list: quantized integer list (length = total_sum, padded)
        elem_bits: base element bit width used for packing
        batch_size: number of elements packed into one integer
    """
    quan_bits = args.quan_bits
    num_clients = args.n_clients
    enc_batch_size = args.enc_batch_size
    quan_alpha = getattr(args, 'quan_alpha', None)
    max_bits, slot_bits, batch_size = get_batch_config(
        cls_paillier, enc_batch_size, quan_bits, num_clients
    )
    quan_list = quantize_paillier_biased(
        params_list, quan_bits, num_clients, alpha=quan_alpha,
        aggregation_weight=getattr(args, 'quant_weight_scale', 1.0),
    )
    packed_batches = batch_padding(quan_list, max_bits, slot_bits, batch_size=batch_size)
    return packed_batches, quan_list, slot_bits, batch_size


def samp_encrypt_packed(packed_batches, cls_paillier):
    """Encrypt a list of packed integers with Paillier."""
    return [cls_paillier.encrypt(int(v)) for v in packed_batches]


def samp_decrypt_packed(cipher_list, cls_paillier):
    """Decrypt a list of Paillier ciphertexts to packed integers."""
    return [0 if c == 0 else cls_paillier.decrypt(c) for c in cipher_list]


def samp_unpack_signed(packed_sums, slot_bits, batch_size, total_sum, quan_bits, num_clients):
    """Unpack decrypted packed sums into the signed aggregate x* (Python ints).

    Removes the public bias ``num_clients * Delta`` and rejects any coordinate
    outside ``[-num_clients * Delta, num_clients * Delta]``.
    """
    quan_sum = unbatching_padding(np.array(packed_sums, dtype=object), slot_bits, batch_size)
    quan_sum = quan_sum[:total_sum]
    decoded = decode_paillier_biased_aggregate(quan_sum, quan_bits, num_clients)
    return [int(value) for value in decoded]


def samp_client_input(quan_list, quan_bits):
    """A client's signed quantized input x_i from its biased packing list."""
    delta = paillier_public_bias(quan_bits)
    return [int(value) - delta for value in quan_list]


def samp_unpack_global(packed_sums, slot_bits, batch_size, total_sum, quan_bits, num_clients, alpha=5.0, aggregation_weight=1.0):
    """Unpack decrypted packed sums and unquantize to floats."""
    signed = samp_unpack_signed(packed_sums, slot_bits, batch_size, total_sum, quan_bits, num_clients)
    return samp_dequantize(signed, quan_bits, alpha=alpha, aggregation_weight=aggregation_weight)


def samp_dequantize(signed_aggregate, quan_bits, alpha=5.0, aggregation_weight=1.0):
    """Floats from a verified signed aggregate x*."""
    return unquantize_signed(
        np.asarray(signed_aggregate, dtype=np.int64), quan_bits,
        alpha=alpha, aggregation_weight=aggregation_weight,
    )
