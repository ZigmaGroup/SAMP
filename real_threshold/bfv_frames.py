"""Canonical framing and batch operations for serialized OpenFHE BFV ciphertexts."""

from __future__ import annotations

import struct
from collections.abc import Sequence
from typing import Any

from openfhe import BINARY, DeserializeCiphertextString, Serialize


MAGIC = b"SAMPBFV1"
HEADER = struct.Struct(">8sI")
LENGTH = struct.Struct(">Q")


def pack_frames(frames: Sequence[bytes]) -> bytes:
    if not frames:
        raise ValueError("a BFV container must contain at least one ciphertext")
    encoded = bytearray(HEADER.pack(MAGIC, len(frames)))
    for frame in frames:
        payload = bytes(frame)
        if not payload:
            raise ValueError("a BFV ciphertext frame cannot be empty")
        encoded.extend(LENGTH.pack(len(payload)))
        encoded.extend(payload)
    return bytes(encoded)


def unpack_frames(payload: bytes) -> tuple[bytes, ...]:
    value = memoryview(payload)
    if len(value) < HEADER.size:
        raise ValueError("truncated BFV container header")
    magic, count = HEADER.unpack(value[: HEADER.size])
    if magic != MAGIC or count == 0:
        raise ValueError("invalid BFV container header")
    offset = HEADER.size
    frames: list[bytes] = []
    for _ in range(count):
        if len(value) - offset < LENGTH.size:
            raise ValueError("truncated BFV frame length")
        (size,) = LENGTH.unpack(value[offset : offset + LENGTH.size])
        offset += LENGTH.size
        if size == 0 or size > len(value) - offset:
            raise ValueError("invalid BFV frame length")
        frames.append(bytes(value[offset : offset + size]))
        offset += size
    if offset != len(value):
        raise ValueError("trailing bytes in BFV container")
    return tuple(frames)


class OpenFHEBFVBatchAdapter:
    """Public aggregation plus party-local partial decryption for BFV batches."""

    def __init__(self, context: Any):
        self.context = context

    @staticmethod
    def serialize_ciphertext(ciphertext: Any) -> bytes:
        return bytes(Serialize(ciphertext, BINARY))

    @staticmethod
    def deserialize_ciphertext(payload: bytes) -> Any:
        return DeserializeCiphertextString(payload, BINARY)

    def encrypt_vector(
        self, public_key: Any, values: Sequence[int], batch_size: int
    ) -> tuple[bytes, tuple[int, ...]]:
        if batch_size < 1:
            raise ValueError("batch size must be positive")
        if not values:
            raise ValueError("cannot encrypt an empty vector")
        frames: list[bytes] = []
        lengths: list[int] = []
        for start in range(0, len(values), batch_size):
            chunk = [int(value) for value in values[start : start + batch_size]]
            ciphertext = self.context.Encrypt(
                public_key, self.context.MakePackedPlaintext(chunk)
            )
            frames.append(self.serialize_ciphertext(ciphertext))
            lengths.append(len(chunk))
        return pack_frames(frames), tuple(lengths)

    def aggregate_serialized(self, submissions: Sequence[bytes]) -> bytes:
        if not submissions:
            raise ValueError("cannot aggregate an empty BFV submission set")
        batches = [unpack_frames(item) for item in submissions]
        count = len(batches[0])
        if any(len(batch) != count for batch in batches):
            raise ValueError("BFV submissions use different chunk counts")
        aggregate_frames: list[bytes] = []
        for index in range(count):
            aggregate = self.deserialize_ciphertext(batches[0][index])
            for batch in batches[1:]:
                aggregate = self.context.EvalAdd(
                    aggregate, self.deserialize_ciphertext(batch[index])
                )
            aggregate_frames.append(self.serialize_ciphertext(aggregate))
        return pack_frames(aggregate_frames)

    def partial_decrypt(self, candidate: bytes, secret_key: Any, lead: bool) -> bytes:
        partials: list[bytes] = []
        for frame in unpack_frames(candidate):
            ciphertext = self.deserialize_ciphertext(frame)
            if lead:
                partial = self.context.MultipartyDecryptLead([ciphertext], secret_key)[0]
            else:
                partial = self.context.MultipartyDecryptMain([ciphertext], secret_key)[0]
            partials.append(self.serialize_ciphertext(partial))
        return pack_frames(partials)

    def fuse(
        self, partial_containers: Sequence[bytes], chunk_lengths: Sequence[int]
    ) -> list[int]:
        if not partial_containers:
            raise ValueError("cannot fuse an empty partial-decryption set")
        batches = [unpack_frames(item) for item in partial_containers]
        if len(chunk_lengths) != len(batches[0]):
            raise ValueError("chunk-length metadata does not match partial decryptions")
        if any(len(batch) != len(chunk_lengths) for batch in batches):
            raise ValueError("partial-decryption chunk counts differ")
        result: list[int] = []
        for index, length in enumerate(chunk_lengths):
            if length < 1:
                raise ValueError("chunk lengths must be positive")
            partials = [self.deserialize_ciphertext(batch[index]) for batch in batches]
            plaintext = self.context.MultipartyDecryptFusion(partials)
            plaintext.SetLength(int(length))
            result.extend(int(value) for value in plaintext.GetPackedValue()[: int(length)])
        return result
