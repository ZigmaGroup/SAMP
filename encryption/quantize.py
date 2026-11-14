import numpy as np
from encryption.aciq import ACIQ
from encryption.complement import true2two, two2true

precision = 5
INTEGER_ENCODING_VERSION = 3


def aggregation_padding_bits(num_clients):
    if num_clients < 1:
        raise ValueError('num_clients must be at least 1')
    return int(np.ceil(np.log2(num_clients)))


def encoded_value_bits(quan_bits, num_clients):
    if quan_bits < 2:
        raise ValueError('quan_bits must be at least 2')
    return quan_bits + aggregation_padding_bits(num_clients)


def packed_slot_bits(quan_bits, num_clients):
    return encoded_value_bits(quan_bits, num_clients) + aggregation_padding_bits(num_clients)


def round_half_away_from_zero(values):
    values = np.asarray(values, dtype=np.float64)
    return (np.sign(values) * np.floor(np.abs(values) + 0.5)).astype(np.int64)


# get aciq alpha
def get_alpha_r_max(plains, elements_bits, num_clients):
    list_min = np.min(plains)
    list_max = np.max(plains)
    list_size = len(plains)

    aciq = ACIQ(elements_bits)
    alpha = aciq.get_alpha_gaus(list_min, list_max, list_size)
    r_max = alpha * num_clients
    return alpha, r_max


# quantize and padding  return two_complement - optimized version
def quantize_padding(value, alpha, quan_bits, num_clients, aggregation_weight=1.0):
    """Quantize a *pre-weighted* client vector for additive aggregation.

    ``aggregation_weight`` is the largest FedAvg weight among participating
    clients.  Since callers quantize an already weighted model, its expected
    range is ``alpha * aggregation_weight``.  Sharing this scale between all
    clients keeps homomorphic addition valid while retaining the resolution
    of the original (unweighted) model.  ``num_clients`` controls only carry
    bits in the two's-complement representation.
    """
    if not np.isfinite(alpha) or alpha <= 0:
        raise ValueError("alpha must be a positive finite number")
    if quan_bits < 2:
        raise ValueError("quan_bits must be at least 2 for signed quantization")
    if num_clients < 1:
        raise ValueError("num_clients must be at least 1")
    if not np.isfinite(aggregation_weight) or not (0 < aggregation_weight <= 1):
        raise ValueError("aggregation_weight must be in (0, 1]")

    effective_alpha = alpha * aggregation_weight

    # Ensure numpy array
    value = np.asarray(value, dtype=np.float64)
    
    # clipping - vectorized
    value = np.clip(value, -effective_alpha, effective_alpha)

    # quantizing - vectorized operations
    sign = np.sign(value)
    unsigned_value = np.abs(value)
    scale_factor = ((1 << (quan_bits - 1)) - 1.0) / effective_alpha
    unsigned_value = unsigned_value * scale_factor
    value = unsigned_value * sign

    # deterministic nearest rounding (reproducible across clients/processes)
    value = round_half_away_from_zero(value)

    # add padding bits and show with complement
    padding_bits = aggregation_padding_bits(num_clients)
    
    # Vectorized complement conversion (if possible, otherwise use list comprehension)
    if len(value) > 1000:
        # For large arrays, use vectorized operations where possible
        res_val = [true2two(int(elem), padding_bits, quan_bits) for elem in value]
    else:
        res_val = [true2two(int(elem), padding_bits, quan_bits) for elem in value]
    
    return res_val


# unquantize and return true value
def unquantize_padding(value, alpha, quan_bits, num_clients, aggregation_weight=1.0):
    # NOTE:
    # 解量化阶段不再进行随机四舍五入，避免在还原时再次注入噪声，
    # 这样可以让量化误差完全由编码阶段决定，更稳定、可复现。
    value = np.array(value, dtype=object)
    padding_bits = aggregation_padding_bits(num_clients)
    # alpha *= pow(2,padding_bits)

    # extract 2's complement to true value
    res_value = []
    for elem in value:
        # if elem < 0:
        #     raise ValueError("Overflow {}".format(elem))
        #     # print("Overflow {}".format(elem))
        #     # res_value.append(0)
        #     # continue
        if elem == 0:
            res_value.append(elem)
            continue
        # elem &= ((1 << (quan_bits-1)) - 1)
        elem = two2true(elem, padding_bits, quan_bits)
        res_value.append(elem)
    value = res_value

    # unquantize
    sign = np.sign(value)
    unsigned_value = value * sign
    effective_alpha = alpha * aggregation_weight
    unsigned_value = unsigned_value * effective_alpha / (pow(2, quan_bits - 1) - 1.0)
    value = unsigned_value * sign
    return value


def quan_no_compl(value, quan_bits, num_clients):
    alpha = 1.0
    # clipping
    value = np.clip(value, -alpha, alpha)

    # quantizing
    sign = np.sign(value)
    unsigned_value = value * sign
    unsigned_value = unsigned_value * (pow(2, quan_bits - 1) - 1.0) / (alpha * num_clients)
    value = unsigned_value * sign

    # stochastic round
    size = value.shape
    value = np.floor(value + np.random.random(size)).astype(int)
    value = value.astype(object)

    return value


def unquan_no_compl(value, quan_bits, num_clients):
    alpha = 1.0
    # 解量化阶段不再加入随机扰动
    value = np.array(value, dtype=object)

    # unquantize
    sign = np.sign(value)
    unsigned_value = value * sign
    unsigned_value = unsigned_value * (alpha * num_clients) / (pow(2, quan_bits - 1) - 1.0)
    value = unsigned_value * sign
    return value


def quantize_postive(value, quan_bits, num_clients):
    alpha = 1.0
    # clipping
    value = np.clip(value, -alpha, alpha)

    value = np.add(value, 1.0)
    print(np.max(value))

    # quantizing
    value = value * (pow(2, quan_bits - 1) - 1.0) / (alpha * num_clients)

    # stochastic round
    size = value.shape
    value = np.floor(value + np.random.random(size)).astype(int)
    value = value.astype(object)

    return value


def unquantize_postive(value, quan_bits, num_clients, idx_weights):
    # 解量化阶段不再加入随机扰动
    value = np.array(value, dtype=object)
    alpha = 1.0

    # unquantize
    value = value * (alpha * num_clients) / (pow(2, quan_bits - 1) - 1.0)
    # idx_weights = [0.14,0.35,0.45,0.5]

    offset = np.sum(idx_weights)
    value = np.add(value, -1 * offset)
    return value


# quantize function - 保持与原实现兼容的版本
def quantize(plains, element_bits, num_clients, alpha=None, aggregation_weight=1.0):
    """
    入口保持不变：
        - plains: 实数向量
        - element_bits: 量化位宽（quan_bits）
        - num_clients: 客户端数量（仅用于为聚合和预留进位位）
        - alpha: 量化裁剪范围（默认 5.0，与原实现兼容）

    内部仍然调用原来的 `quantize_padding`，只是解量化阶段已经去掉二次随机扰动，
    以提升数值稳定性和可复现性。
    """
    if alpha is None:
        alpha = 5.0
    plains = np.asarray(plains, dtype=np.float64)
    quantized = quantize_padding(
        plains, alpha, element_bits, num_clients, aggregation_weight=aggregation_weight
    )
    return np.array(quantized, dtype=object)


# unquantize function
def unquantize(plains, element_bits, num_clients, alpha=5.0, aggregation_weight=1.0):
    """
    与原实现保持同样的接口，只是底层的 `unquantize_padding` 已移除多余随机噪声，
    使 decode 过程为确定性线性变换。
    """
    unquantized = unquantize_padding(
        plains, alpha, element_bits, num_clients, aggregation_weight=aggregation_weight
    )
    unquantized = np.array(unquantized)
    return np.round(unquantized, precision)


def quantize_signed(plains, element_bits, alpha=5.0, aggregation_weight=1.0):
    """Quantize pre-weighted values as native signed integers (BFV slots)."""
    if not np.isfinite(alpha) or alpha <= 0:
        raise ValueError("alpha must be a positive finite number")
    if element_bits < 2:
        raise ValueError("element_bits must be at least 2")
    if not np.isfinite(aggregation_weight) or not (0 < aggregation_weight <= 1):
        raise ValueError("aggregation_weight must be in (0, 1]")
    effective_alpha = alpha * aggregation_weight
    values = np.clip(np.asarray(plains, dtype=np.float64), -effective_alpha, effective_alpha)
    scale = ((1 << (element_bits - 1)) - 1.0) / effective_alpha
    return round_half_away_from_zero(values * scale)


def quantization_diagnostics(
    plains, element_bits, alpha=5.0, aggregation_weight=1.0
):
    """Measure clipping and reconstruction error without changing the protocol."""
    if not np.isfinite(alpha) or alpha <= 0:
        raise ValueError("alpha must be a positive finite number")
    if element_bits < 2:
        raise ValueError("element_bits must be at least 2")
    if not np.isfinite(aggregation_weight) or not (0 < aggregation_weight <= 1):
        raise ValueError("aggregation_weight must be in (0, 1]")

    values = np.asarray(plains, dtype=np.float64)
    if not np.all(np.isfinite(values)):
        raise ValueError("quantization diagnostics require finite inputs")
    effective_alpha = float(alpha * aggregation_weight)
    absolute = np.abs(values)
    clipped = absolute > effective_alpha
    total = int(values.size)
    clipped_count = int(np.count_nonzero(clipped))
    quantized = quantize_signed(
        values,
        element_bits,
        alpha=alpha,
        aggregation_weight=aggregation_weight,
    )
    step = effective_alpha / ((1 << (element_bits - 1)) - 1.0)
    reconstructed = np.asarray(quantized, dtype=np.float64) * step
    error = reconstructed - values

    return {
        "total_values": total,
        "clipped_values": clipped_count,
        "clipped_fraction": clipped_count / total if total else 0.0,
        "max_abs_input": float(absolute.max()) if total else 0.0,
        "effective_alpha": effective_alpha,
        "max_abs_over_alpha": (
            float(absolute.max() / effective_alpha) if total else 0.0
        ),
        "quantization_step": float(step),
        "quantization_mae": float(np.mean(np.abs(error))) if total else 0.0,
        "quantization_rmse": (
            float(np.sqrt(np.mean(np.square(error)))) if total else 0.0
        ),
    }


def paillier_public_bias(element_bits):
    """Return the public offset used by SAMP-Paillier signed encoding."""
    if element_bits < 2:
        raise ValueError("element_bits must be at least 2")
    return (1 << (element_bits - 1)) - 1


def encode_paillier_biased(signed_values, element_bits):
    """Encode signed integers with one public bias per client and coordinate.

    If ``delta = 2^(element_bits-1)-1``, every client encodes ``x + delta``.
    Consequently, the raw aggregate slot is ``sum(x) + n*delta`` and leaks no
    sign-count information beyond the aggregate and the public client count.
    """
    delta = paillier_public_bias(element_bits)
    values = np.asarray(signed_values, dtype=object)
    for value in values.flat:
        value = int(value)
        if value < -delta or value > delta:
            raise ValueError(
                "signed value {} is outside [{}, {}]".format(value, -delta, delta)
            )
    return values + delta


def decode_paillier_biased_aggregate(encoded_sums, element_bits, num_clients):
    """Remove the public aggregate bias and enforce the canonical sum range."""
    if num_clients < 1:
        raise ValueError("num_clients must be at least 1")
    delta = paillier_public_bias(element_bits)
    decoded = np.asarray(encoded_sums, dtype=object) - num_clients * delta
    bound = num_clients * delta
    for value in decoded.flat:
        value = int(value)
        if value < -bound or value > bound:
            raise ValueError(
                "aggregate value {} is outside [{}, {}]".format(value, -bound, bound)
            )
    return decoded


def quantize_paillier_biased(
    plains, element_bits, num_clients, alpha=5.0, aggregation_weight=1.0
):
    """Quantize a SAMP-Paillier input and apply the public offset encoding."""
    if num_clients < 1:
        raise ValueError("num_clients must be at least 1")
    if alpha is None:
        alpha = 5.0
    signed = quantize_signed(
        plains,
        element_bits,
        alpha=alpha,
        aggregation_weight=aggregation_weight,
    )
    return encode_paillier_biased(signed, element_bits)


def unquantize_paillier_biased_aggregate(
    encoded_sums,
    element_bits,
    num_clients,
    alpha=5.0,
    aggregation_weight=1.0,
):
    """Decode a SAMP-Paillier aggregate produced by public-offset encoding."""
    signed_sum = decode_paillier_biased_aggregate(
        encoded_sums, element_bits, num_clients
    )
    return unquantize_signed(
        signed_sum,
        element_bits,
        alpha=alpha,
        aggregation_weight=aggregation_weight,
    )


def unquantize_signed(plains, element_bits, alpha=5.0, aggregation_weight=1.0):
    """Decode an additively aggregated vector of native signed integers."""
    effective_alpha = alpha * aggregation_weight
    scale = effective_alpha / ((1 << (element_bits - 1)) - 1.0)
    return np.round(np.asarray(plains, dtype=np.float64) * scale, precision)


# batch elems function - optimized version
def batch_padding(array, max_bits, slot_bits, batch_size):
    array = np.asarray(array, dtype=object)
    
    # Calculate optimal batch size based on max_bits
    # Each element needs elem_bits, so we can pack max_bits // elem_bits elements
    optimal_batch = max_bits // slot_bits if max_bits > 0 else batch_size
    batch_size = min(batch_size, optimal_batch) if optimal_batch > 0 else batch_size
    
    # Padding if needed
    if len(array) % batch_size != 0:
        pad_zero_nums = batch_size - len(array) % batch_size
        array = np.append(array, np.zeros(pad_zero_nums, dtype=object))

    # how many batches is needed
    batch_nums = len(array) // batch_size

    # Optimized batch packing using numpy operations
    batch_list = []
    # Reshape array for vectorized operations
    array_reshaped = array.reshape(batch_nums, batch_size)
    
    # Process batches more efficiently
    for b in range(batch_nums):
        batch_elements = array_reshaped[b]
        # Use reduce for more efficient packing
        tmp = 0
        for elem in batch_elements:
            tmp = (tmp << slot_bits) + int(elem)
        batch_list.append(tmp)

    return np.array(batch_list, dtype=object)


def unbatching_padding(array, slot_bits, batch_size):
    res = []
    mask = (1 << slot_bits) - 1  # Use bit shift instead of pow

    array = np.asarray(array, dtype=object)
    
    for item in array:
        item = int(item)
        if item == 0:
            # Use numpy for faster zero padding
            res.extend([0] * batch_size)
            continue
        
        # Optimized unpacking
        tmp = []
        for i in range(batch_size):
            num = item & mask
            item >>= slot_bits
            tmp.append(int(num))
        tmp.reverse()
        res.extend(tmp)
    
    return np.array(res, dtype=object)
