import math
import numpy as np
import random
import time
from encryption import gmpy_math
from multiprocessing import cpu_count, Pool
# from encrypt import Encrypt

# Note: quantize functions are imported locally in functions to avoid circular imports

N_JOBS = min(cpu_count(), 4)


def _static_encrypt(value, n):
    pubkey = PaillierPublicKey(n)
    return pubkey.encrypt(value)


def _static_decrypt(value, n, p, q):
    pubkey = PaillierPublicKey(n)
    prikey = PaillierPrivateKey(pubkey, p, q)
    return prikey.decrypt(value)


class PaillierPublicKey(object):
    def __init__(self, n):
        self.g = n + 1
        self.n = n
        self.nsquare = n * n
        self.max_int = n // 3 - 1

    def get_n(self):
        return self.n

    def __repr__(self):
        hashcode = hex(hash(self))[2:]
        return "<PaillierPublicKey {}>".format(hashcode[:10])

    def __eq__(self, other):
        return self.n == other.n

    def __hash__(self):
        return hash(self.n)

    def apply_obfuscator(self, ciphertext):
        r = random.SystemRandom().randrange(1, self.n)
        obfuscator = gmpy_math.powmod(r, self.n, self.nsquare)

        return (ciphertext * obfuscator) % self.nsquare

    def encrypt(self, plaintext):
        if plaintext >= (self.n - self.max_int) and plaintext < self.n:
            # Very large plaintext, take a sneaky shortcut using inverses
            neg_plaintext = self.n - plaintext  # = abs(plaintext - nsquare)
            neg_ciphertext = (self.n * neg_plaintext + 1) % self.nsquare
            ciphertext = gmpy_math.invert(neg_ciphertext, self.nsquare)
        else:
            ciphertext = (self.n * plaintext + 1) % self.nsquare

        ciphertext = self.apply_obfuscator(ciphertext)
        return ciphertext


class PaillierPrivateKey(object):
    def __init__(self, public_key, p, q):
        if not p * q == public_key.n:
            raise ValueError("given public key does not match the given p and q")
        if p == q:
            raise ValueError("p and q have to be different")
        self.public_key = public_key
        if q < p:
            self.p = q
            self.q = p
        else:
            self.p = p
            self.q = q
        self.psquare = self.p * self.p
        self.qsquare = self.q * self.q
        self.q_inverse = gmpy_math.invert(self.q, self.p)
        self.hp = self.h_func(self.p, self.psquare)
        self.hq = self.h_func(self.q, self.qsquare)

    def __eq__(self, other):
        return self.p == other.p and self.q == other.q

    def __hash__(self):
        return hash((self.p, self.q))

    def __repr__(self):
        hashcode = hex(hash(self))[2:]

        return "<PaillierPrivateKey {}>".format(hashcode[:10])

    def h_func(self, x, xsquare):
        return gmpy_math.invert(self.l_func(gmpy_math.powmod(self.public_key.g,
                                                             x - 1, xsquare), x), x)

    def l_func(self, x, p):
        return (x - 1) // p

    def crt(self, mp, mq):
        u = (mp - mq) * self.q_inverse % self.p
        x = (mq + (u * self.q)) % self.public_key.n

        return x

    def decrypt(self, ciphertext):
        mp = self.l_func(gmpy_math.powmod(ciphertext,
                                          self.p - 1, self.psquare),
                         self.p) * self.hp % self.p
        mq = self.l_func(gmpy_math.powmod(ciphertext,
                                          self.q - 1, self.qsquare),
                         self.q) * self.hq % self.q

        plaintext = self.crt(mp, mq)

        return plaintext

    def get_p_q(self):
        return self.p, self.q


class PaillierKeypair(object):
    def __init__(self):
        pass

    @staticmethod
    def generate_keypair(n_length=1024):
        p = q = n = None
        n_len = 0

        while n_len != n_length:
            p = gmpy_math.getprimeover(n_length // 2)
            q = p
            while q == p:
                q = gmpy_math.getprimeover(n_length // 2)
            n = p * q
            n_len = n.bit_length()

        public_key = PaillierPublicKey(n)
        private_key = PaillierPrivateKey(public_key, p, q)

        return public_key, private_key


class PaillierCipher(object):
    def __init__(self):
        super(PaillierCipher, self).__init__()
        self.uuid = None
        self.exchanged_keys = None
        self.n = None
        self.key_length = None


    def set_n(self, n):  # for all (arbiter is necessary, while host and guest is optional since they dont add)
        self.n = n

    def get_n(self):
        return self.n

    def set_self_uuid(self, uuid):
        self.uuid = uuid

    def set_exchanged_keys(self, keys):
        self.exchanged_keys = keys

    def generate_key(self, n_length=2048):
        self.key_length = n_length
        self.public_key, self.privacy_key = \
            PaillierKeypair.generate_keypair(n_length=n_length)
        self.set_n(self.public_key.n)

    def get_key_pair(self):
        return self.public_key, self.privacy_key

    def set_public_key(self, public_key):
        self.public_key = public_key
        # for host
        self.set_n(public_key.n)

    def get_public_key(self):
        return self.public_key

    def set_privacy_key(self, privacy_key):
        self.privacy_key = privacy_key

    def get_privacy_key(self):
        return self.privacy_key

    def _dynamic_encrypt(self, value):
        return self.public_key.encrypt(value)

    def _multiprocessing_encrypt(self, value):
        shape = value.shape
        value_flatten = value.flatten()
        n = self.public_key.get_n()

        pool_inputs = []
        for i in range(len(value_flatten)):
            pool_inputs.append([value_flatten[i], n])

        pool = Pool(N_JOBS)
        ret = pool.starmap(_static_encrypt, pool_inputs)
        pool.close()
        pool.join()

        ret = np.array(ret)
        return ret.reshape(shape)

    def encrypt(self, value):
        if self.public_key is not None:
            if not isinstance(value, np.ndarray):
                return self._dynamic_encrypt(value)
            else:
                return self._multiprocessing_encrypt(value)
        else:
            return None

    def _dynamic_decrypt(self, value):
        return self.privacy_key.decrypt(value)

    def _multiprocessing_decrypt(self, value):
        shape = value.shape
        value_flatten = value.flatten()
        n = self.public_key.get_n()
        p, q = self.privacy_key.get_p_q()

        pool_inputs = []
        for i in range(len(value_flatten)):
            pool_inputs.append(
                [value_flatten[i], n, p, q]
            )

        pool = Pool(N_JOBS)
        ret = pool.starmap(_static_decrypt, pool_inputs)
        pool.close()
        pool.join()

        ret = np.array(ret)
        return ret.reshape(shape)

    def decrypt(self, value):
        if self.privacy_key is not None:
            if not isinstance(value, np.ndarray):
                return self._dynamic_decrypt(value)
            else:
                return self._multiprocessing_decrypt(value)
        else:
            return None


def paillier_enc(plain_list, cls_paillier, args, return_timing=False):
    """
    BatchCrypt Paillier encryption: quantize, pack, then encrypt sequentially
    """
    from encryption.quantize import batch_padding, packed_slot_bits, quantize
    
    quan_bits = args.quan_bits
    quan_alpha = getattr(args, 'quan_alpha', None)
    isBatch = args.isBatch
    isSpars = args.isSpars
    num_clients = args.n_clients
    batch_size = args.enc_batch_size
    slot_bits = packed_slot_bits(quan_bits, num_clients)

    encode_start = time.perf_counter()
    # Optimized quantization (vectorized)
    quan_list = quantize(
        plain_list, quan_bits, num_clients, alpha=quan_alpha,
        aggregation_weight=getattr(args, 'quant_weight_scale', 1.0),
    )
    plain_shape = len(plain_list)

    if isBatch:
        # Optimized batch processing with optimal batch size calculation
        # Some older PaillierCipher implementations may not have `key_length` set,
        # so we fall back to the bit length of the modulus n.
        max_bits = getattr(cls_paillier, "key_length", None)
        if max_bits is None:
            n = cls_paillier.public_key.get_n()
            max_bits = n.bit_length()

        # Reserve a full no-carry slot for every packed quantized value.
        # The same slot width is used by encryption and decryption.
        safety_margin = 64  # Safety margin for overflow
        optimal_batch = (max_bits - safety_margin) // slot_bits if max_bits > safety_margin else batch_size
        batch_size = min(batch_size, optimal_batch) if optimal_batch > 0 else batch_size
        
        quan_list = batch_padding(quan_list, max_bits, slot_bits, batch_size=batch_size)

    encode_time = time.perf_counter() - encode_start
    encrypt_start = time.perf_counter()
    # Sequential encryption with the same per-ciphertext call as SAMP-Paillier
    # (encryption.samp_utils.samp_encrypt_packed): one process, no worker pool,
    # so both Paillier baselines are timed under the same execution model.
    cipher_list = [cls_paillier.encrypt(int(longint)) for longint in quan_list]

    timing = {
        'encode_seconds': encode_time,
        'encrypt_seconds': time.perf_counter() - encrypt_start,
    }
    return (cipher_list, timing) if return_timing else cipher_list


def paillier_dec(cipher_list, cls_paillier, plain_shape, args, return_timing=False):
    """
    BatchCrypt Paillier decryption: sequential, precomputed private key
    """
    from encryption.quantize import packed_slot_bits, unbatching_padding, unquantize
    
    quan_bits = args.quan_bits
    quan_alpha = getattr(args, 'quan_alpha', 5.0)
    num_clients = args.n_clients
    isBatch = args.isBatch
    slot_bits = packed_slot_bits(quan_bits, num_clients)
    # Use the same batch size computation as paillier_enc to ensure matching
    max_bits = getattr(cls_paillier, "key_length", None)
    if max_bits is None:
        n = cls_paillier.public_key.get_n()
        max_bits = n.bit_length()
    if isBatch and max_bits > 64:
        optimal_batch = (max_bits - 64) // slot_bits
        batch_size = min(args.enc_batch_size, optimal_batch) if optimal_batch > 0 else args.enc_batch_size
    else:
        batch_size = args.enc_batch_size
    
    decrypt_start = time.perf_counter()
    # Sequential decryption with the cipher's precomputed private key, the same
    # call as SAMP-Paillier (encryption.samp_utils.samp_decrypt_packed): one
    # process, no worker pool, no per-ciphertext key reconstruction.
    decrypted_m = [0 if c == 0 else cls_paillier.decrypt(c) for c in cipher_list]
    
    decrypt_time = time.perf_counter() - decrypt_start
    decode_start = time.perf_counter()
    quantized_sum = decrypted_m

    if isBatch:
        # Optimized unbatching
        unbatch_plaintext = unbatching_padding(
            np.array(decrypted_m, dtype=object), 
            slot_bits, 
            batch_size
        )
        # Handle shape properly - plain_shape can be int (length) or array shape
        if isinstance(plain_shape, (list, tuple, np.ndarray)):
            total_size = int(np.prod(plain_shape))
        elif isinstance(plain_shape, (int, np.integer)):
            total_size = int(plain_shape)
        else:
            # Fallback: use length of decrypted_m as estimate
            total_size = len(unbatch_plaintext)
        
        if len(unbatch_plaintext) > total_size:
            unbatch_plaintext = unbatch_plaintext[:total_size]
        quantized_sum = unbatch_plaintext
    else:
        quantized_sum = decrypted_m

    # Optimized unquantization
    unquan_plaintext = unquantize(
        quantized_sum, quan_bits, num_clients, alpha=quan_alpha,
        aggregation_weight=getattr(args, 'quant_weight_scale', 1.0),
    )
    
    timing = {
        'decrypt_seconds': decrypt_time,
        'decode_seconds': time.perf_counter() - decode_start,
    }
    return (unquan_plaintext, timing) if return_timing else unquan_plaintext
