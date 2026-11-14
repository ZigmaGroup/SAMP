"""Serialization and deterministic aggregation adapters for real threshold backends."""

from __future__ import annotations

from typing import Any, Sequence

from openfhe import BINARY, DeserializeCiphertextString, Serialize
from tno.mpc.encryption_schemes.paillier import PaillierCiphertext


class TnoPaillierAdapter:
    def __init__(self, scheme: Any):
        self.scheme = scheme
        self.modulus = int(scheme.public_key.n)
        self.width = (self.modulus.bit_length() * 2 + 7) // 8

    def serialize(self, ciphertext: PaillierCiphertext) -> bytes:
        return int(ciphertext.peek_value()).to_bytes(self.width, "big")

    def deserialize(self, payload: bytes) -> PaillierCiphertext:
        if len(payload) != self.width:
            raise ValueError("non-canonical Paillier ciphertext length")
        value = int.from_bytes(payload, "big")
        if not 0 < value < self.modulus * self.modulus:
            raise ValueError("Paillier ciphertext outside Z_(N^2)")
        return PaillierCiphertext(value, self.scheme, fresh=False)

    def aggregate_serialized(self, ciphertexts: Sequence[bytes]) -> bytes:
        value = 1
        modulus_square = self.modulus * self.modulus
        for payload in ciphertexts:
            value = value * int.from_bytes(payload, "big") % modulus_square
        return value.to_bytes(self.width, "big")


class OpenFHEBFVAdapter:
    def __init__(self, context: Any):
        self.context = context

    @staticmethod
    def serialize(ciphertext: Any) -> bytes:
        return bytes(Serialize(ciphertext, BINARY))

    @staticmethod
    def deserialize(payload: bytes) -> Any:
        return DeserializeCiphertextString(payload, BINARY)

    def aggregate_serialized(self, ciphertexts: Sequence[bytes]) -> bytes:
        if not ciphertexts:
            raise ValueError("cannot aggregate an empty ciphertext list")
        aggregate = self.deserialize(ciphertexts[0])
        for payload in ciphertexts[1:]:
            aggregate = self.context.EvalAdd(aggregate, self.deserialize(payload))
        return self.serialize(aggregate)