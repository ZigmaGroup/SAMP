"""BLS12-381 G1 arithmetic and a Pedersen vector commitment over it.

Pure Python reference implementation for the split client commitments
(input commitment D^x, offset commitment D^f) and the fallback check
``prod_{i in M_e} D^x_i = Com(x*; W)``. It is correct but not constant time:
use it only on public data (commitments, candidates, reconstructed openings)
or in tests. Clients that commit to secret inputs need a constant-time
library.

Curve: y^2 = x^3 + 4 over F_p, prime-order subgroup of order ``R`` (the
scalar field q_zk). Points use Jacobian coordinates internally and the
ZCash/IETF 48-byte compressed encoding on the wire; decoding checks
canonicity, the curve equation, and subgroup membership.

Pedersen generators are derived by try-and-increment hashing to the curve
followed by cofactor clearing (nothing-up-my-sleeve, not RFC 9380); nobody
knows discrete-log relations between them. The input and offset commitments
hash under different domain labels, so their generator sets are independent
of each other as well.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from functools import lru_cache
from typing import Iterable, Sequence

from real_threshold.protocol import ProtocolViolation

P = int(
    "1a0111ea397fe69a4b1ba7b6434bacd764774b84f38512bf6730d2a0f6b0f6241eabfffe"
    "b153ffffb9feffffffffaaab",
    16,
)
R = int("73eda753299d7d483339d80809a1d80553bda402fffe5bfeffffffff00000001", 16)
B = 4
COFACTOR = int("396c8c005555e1568c00aaab0000aaab", 16)
GENERATOR_X = int(
    "17f1d3a73197d7942695638c4fa9ac0fc3688c4f9774b905a14e3a3f171bac586c55e83f"
    "f97a1aeffb3af00adb22c6bb",
    16,
)
GENERATOR_Y = int(
    "08b3f481e3aaa0f1a09e30ed741d8ae4fcf5e095d5d00af600db18cb2c04b3edd03cc744"
    "a2888ae40caa232946c5e7e1",
    16,
)
POINT_BYTES = 48
SCALAR_BYTES = 32
INPUT_PEDERSEN_DOMAIN = b"SAMP-PEDERSEN-INPUT-BLS12-381-G1-V2"
OFFSET_PEDERSEN_DOMAIN = b"SAMP-PEDERSEN-OFFSET-BLS12-381-G1-V2"

_SQRT_EXPONENT = (P + 1) // 4  # P = 3 (mod 4)


@dataclass(frozen=True)
class G1:
    """A G1 point in Jacobian coordinates; ``z == 0`` is the identity."""

    x: int
    y: int
    z: int

    @classmethod
    def identity(cls) -> "G1":
        return cls(1, 1, 0)

    @classmethod
    def generator(cls) -> "G1":
        return cls(GENERATOR_X, GENERATOR_Y, 1)

    @property
    def is_identity(self) -> bool:
        return self.z % P == 0

    def affine(self) -> tuple[int, int] | None:
        if self.is_identity:
            return None
        z_inv = pow(self.z, -1, P)
        z_inv2 = z_inv * z_inv % P
        return self.x * z_inv2 % P, self.y * z_inv2 * z_inv % P

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, G1):
            return NotImplemented
        if self.is_identity or other.is_identity:
            return self.is_identity and other.is_identity
        z1z1 = self.z * self.z % P
        z2z2 = other.z * other.z % P
        return (
            self.x * z2z2 % P == other.x * z1z1 % P
            and self.y * z2z2 * other.z % P == other.y * z1z1 * self.z % P
        )

    def __hash__(self) -> int:
        return hash(self.affine())

    def __neg__(self) -> "G1":
        return G1(self.x, (-self.y) % P, self.z)

    def double(self) -> "G1":
        if self.is_identity or self.y % P == 0:
            return G1.identity()
        # dbl-2009-l (a = 0)
        a = self.x * self.x % P
        b = self.y * self.y % P
        c = b * b % P
        d = 2 * ((self.x + b) * (self.x + b) - a - c) % P
        e = 3 * a % P
        f = e * e % P
        x3 = (f - 2 * d) % P
        y3 = (e * (d - x3) - 8 * c) % P
        z3 = 2 * self.y * self.z % P
        return G1(x3, y3, z3)

    def __add__(self, other: "G1") -> "G1":
        if self.is_identity:
            return other
        if other.is_identity:
            return self
        # add-2007-bl
        z1z1 = self.z * self.z % P
        z2z2 = other.z * other.z % P
        u1 = self.x * z2z2 % P
        u2 = other.x * z1z1 % P
        s1 = self.y * other.z * z2z2 % P
        s2 = other.y * self.z * z1z1 % P
        h = (u2 - u1) % P
        r = 2 * (s2 - s1) % P
        if h == 0:
            return self.double() if r == 0 else G1.identity()
        i = 4 * h * h % P
        j = h * i % P
        v = u1 * i % P
        x3 = (r * r - j - 2 * v) % P
        y3 = (r * (v - x3) - 2 * s1 * j) % P
        z3 = ((self.z + other.z) ** 2 - z1z1 - z2z2) * h % P
        return G1(x3, y3, z3)

    def __sub__(self, other: "G1") -> "G1":
        return self + (-other)

    def __mul__(self, scalar: int) -> "G1":
        """Scalar multiplication by an integer (not reduced mod R)."""

        if not isinstance(scalar, int) or isinstance(scalar, bool):
            raise TypeError("scalar must be an int")
        if scalar < 0:
            return (-self) * (-scalar)
        result = G1.identity()
        addend = self
        while scalar:
            if scalar & 1:
                result = result + addend
            addend = addend.double()
            scalar >>= 1
        return result

    __rmul__ = __mul__

    def in_subgroup(self) -> bool:
        return (self * R).is_identity

    def encode(self) -> bytes:
        """48-byte compressed encoding (ZCash flags: compressed, infinity, sign)."""

        point = self.affine()
        if point is None:
            return bytes([0xC0]) + bytes(POINT_BYTES - 1)
        x, y = point
        flags = 0x80 | (0x20 if y > (P - 1) // 2 else 0)
        encoded = bytearray(x.to_bytes(POINT_BYTES, "big"))
        encoded[0] |= flags
        return bytes(encoded)

    @classmethod
    def decode(cls, data: bytes) -> "G1":
        """Decode a compressed point; rejects noncanonical and non-subgroup input."""

        if not isinstance(data, bytes) or len(data) != POINT_BYTES:
            raise ProtocolViolation("G1 point must be 48 bytes")
        flags = data[0] & 0xE0
        if not flags & 0x80:
            raise ProtocolViolation("G1 point must use compressed encoding")
        body = bytes([data[0] & 0x1F]) + data[1:]
        x = int.from_bytes(body, "big")
        if flags & 0x40:
            if flags != 0xC0 or x != 0:
                raise ProtocolViolation("noncanonical G1 identity encoding")
            return cls.identity()
        if x >= P:
            raise ProtocolViolation("G1 x coordinate is not canonical")
        rhs = (x * x * x + B) % P
        y = pow(rhs, _SQRT_EXPONENT, P)
        if y * y % P != rhs:
            raise ProtocolViolation("G1 point is not on the curve")
        if (y > (P - 1) // 2) != bool(flags & 0x20):
            y = P - y
        point = cls(x, y, 1)
        if not point.in_subgroup():
            raise ProtocolViolation("G1 point is not in the prime-order subgroup")
        return point


def encode_scalar(value: int) -> bytes:
    if not isinstance(value, int) or isinstance(value, bool) or not 0 <= value < R:
        raise ProtocolViolation("scalar must be a canonical element of Z_R")
    return value.to_bytes(SCALAR_BYTES, "big")


def decode_scalar(data: bytes) -> int:
    if not isinstance(data, bytes) or len(data) != SCALAR_BYTES:
        raise ProtocolViolation("scalar must be 32 bytes")
    value = int.from_bytes(data, "big")
    if value >= R:
        raise ProtocolViolation("scalar is not a canonical element of Z_R")
    return value


def hash_to_g1(domain: bytes, index: int) -> G1:
    """Try-and-increment hash to the prime-order subgroup (public data only)."""

    counter = 0
    while True:
        digest = hashlib.sha512(
            domain + b"\x00" + index.to_bytes(8, "big") + counter.to_bytes(4, "big")
        ).digest()
        x = int.from_bytes(digest, "big") % P
        rhs = (x * x * x + B) % P
        y = pow(rhs, _SQRT_EXPONENT, P)
        if y * y % P == rhs:
            if y > (P - 1) // 2:
                y = P - y
            point = G1(x, y, 1) * COFACTOR
            if not point.is_identity:
                return point
        counter += 1


@dataclass(frozen=True)
class PedersenParameters:
    """Generators for Com(v; r) = r G_0 + sum_l v_l G_l."""

    label: bytes
    generators: tuple[G1, ...]
    blinding_generator: G1

    @property
    def size(self) -> int:
        return len(self.generators)

    def commit(self, values: Sequence[int], blinding: int) -> G1:
        if len(values) != self.size:
            raise ProtocolViolation("Pedersen vector length mismatch")
        result = self.blinding_generator * (blinding % R)
        for generator, value in zip(self.generators, values):
            # Centered representative: a small negative x_l costs |x_l|
            # doublings on -G_l instead of a ~255-bit scalar (same point).
            scalar = value % R
            if scalar > R // 2:
                scalar -= R
            result = result + generator * scalar
        return result


def _pedersen(label: bytes, size: int) -> PedersenParameters:
    points = [hash_to_g1(label, index) for index in range(size + 1)]
    return PedersenParameters(label, tuple(points[1:]), points[0])


@lru_cache(maxsize=8)
def input_pedersen(dimension: int) -> PedersenParameters:
    """g_0, g_1..g_d for D^x_i = g_0^{omega_i} prod_l g_l^{x_{i,l}}."""

    if dimension < 1:
        raise ProtocolViolation("input commitment needs a positive dimension")
    return _pedersen(INPUT_PEDERSEN_DOMAIN + b"|" + str(dimension).encode(), dimension)


@lru_cache(maxsize=8)
def offset_pedersen(projections: int, threshold: int) -> PedersenParameters:
    """Independent generators for D^f_i over the s * t offset coefficients."""

    if projections < 1 or threshold < 1:
        raise ProtocolViolation("offset commitment needs positive sizes")
    label = (
        OFFSET_PEDERSEN_DOMAIN
        + b"|" + str(projections).encode()
        + b"|" + str(threshold).encode()
    )
    return _pedersen(label, projections * threshold)


def sum_points(points: Iterable[G1]) -> G1:
    total = G1.identity()
    for point in points:
        total = total + point
    return total
