
# true value trans to 2's complement
def true2two(value, padding_bits, quan_bits):
    total_bits = padding_bits + quan_bits
    modulus = 1 << total_bits
    min_value = -(1 << (total_bits - 1))
    max_value = (1 << (total_bits - 1)) - 1
    if value < min_value or value > max_value:
        raise ValueError("value {} does not fit in {} signed bits".format(value, total_bits))
    if value >= 0:
        return int(value)
    else:
        # Sign-extend into the full aggregation domain.  The extra bits are
        # essential: summing q-bit negative codewords and only zero-padding
        # them corrupts the result once several clients are aggregated.
        return modulus + int(value)

# 2's complement trans to true value
def two2true(value, padding_bits, quan_bits):
    # if isinstance(value, str):
    #     value = value.replace('0b', '').replace('b', '')  # sanitize the string
    #     value = int(value, 2)

    total_bits = padding_bits + quan_bits
    modulus = 1 << total_bits
    value = int(value) % modulus
    sign_bit = 1 << (total_bits - 1)
    return value - modulus if value & sign_bit else value
