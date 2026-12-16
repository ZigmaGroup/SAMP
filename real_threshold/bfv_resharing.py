"""Key-holder resharing for t-of-n BFV: holder registry, sealed shares, coordinator.

After the chained n-of-n key generation every holder i Shamir-shares its
additive secret s_i (``bfv_shamir.share_key``) at the points 1..n and seals the
share for holder j with AES-256-GCM under a pairwise key derived from static
X25519 keys provisioned in the holder registry. The associated data binds the
crypto context, the joint public key, the threshold, the holder count, and the
pair (i, j). The coordinator only relays sealed shares: it never sees a share
in the clear and cannot redirect one to another pair or key epoch. Holder j
sums its n shares into s_j and keeps only that share.

The holder registry is static deployment configuration (like the client and
witness registries): ``{name: {"index": i, "x25519_public_key": hex}}``.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Awaitable, Callable, Mapping, Sequence

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey, X25519PublicKey
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.hkdf import HKDF

from real_threshold.protocol import ProtocolViolation, canonical_json

PAIR_KEY_INFO = b"SAMP-BFV-RESHARE-KEY-V1"
AEAD_DOMAIN = b"SAMP-BFV-RESHARE-AEAD-V1"
NONCE_BYTES = 12


@dataclass(frozen=True)
class HolderEntry:
    name: str
    index: int
    x25519_public_key: bytes

    @property
    def point(self) -> int:
        return self.index + 1


def load_holder_registry(path: Path) -> dict[str, HolderEntry]:
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(value, dict) or not value:
        raise ValueError(f"empty or invalid holder registry: {path}")
    result: dict[str, HolderEntry] = {}
    for name, entry in value.items():
        if not isinstance(entry, dict) or set(entry) != {"index", "x25519_public_key"}:
            raise ValueError(f"invalid holder registry entry for {name}")
        index = entry["index"]
        if not isinstance(index, int) or isinstance(index, bool) or index < 0:
            raise ValueError(f"invalid holder index for {name}")
        key = bytes.fromhex(str(entry["x25519_public_key"]))
        if len(key) != 32:
            raise ValueError(f"holder {name} has a non-X25519 public key")
        result[str(name)] = HolderEntry(str(name), index, key)
    indices = sorted(entry.index for entry in result.values())
    if indices != list(range(len(result))):
        raise ValueError("holder indices must be exactly 0..n-1")
    return result


def ordered_holders(registry: Mapping[str, HolderEntry]) -> list[HolderEntry]:
    return sorted(registry.values(), key=lambda entry: entry.index)


def write_holder_keys(directory: Path, names: Sequence[str]) -> tuple[Path, dict[str, Path]]:
    """Provision X25519 keys and the public holder registry (deployment step)."""

    directory.mkdir(parents=True, exist_ok=True)
    os.chmod(directory, 0o700)
    registry: dict[str, Any] = {}
    key_files: dict[str, Path] = {}
    for index, name in enumerate(names):
        private = X25519PrivateKey.generate()
        path = directory / f"{name}.x25519"
        path.write_bytes(
            private.private_bytes(
                serialization.Encoding.Raw,
                serialization.PrivateFormat.Raw,
                serialization.NoEncryption(),
            )
        )
        os.chmod(path, 0o600)
        key_files[name] = path
        registry[name] = {
            "index": index,
            "x25519_public_key": private.public_key()
            .public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw)
            .hex(),
        }
    registry_path = directory.parent / "holder-registry.json"
    registry_path.write_text(json.dumps(registry, sort_keys=True) + "\n", encoding="utf-8")
    return registry_path, key_files


def load_x25519_private_key(path: Path) -> X25519PrivateKey:
    raw = Path(path).read_bytes()
    if len(raw) != 32:
        raise ValueError("holder X25519 private key must be 32 raw bytes")
    return X25519PrivateKey.from_private_bytes(raw)


def public_bytes(private: X25519PrivateKey) -> bytes:
    return private.public_key().public_bytes(
        serialization.Encoding.Raw, serialization.PublicFormat.Raw
    )


def pair_key(private: X25519PrivateKey, own: str, peer: HolderEntry) -> bytes:
    shared = private.exchange(X25519PublicKey.from_public_bytes(peer.x25519_public_key))
    names = "|".join(sorted((own, peer.name))).encode("utf-8")
    return HKDF(algorithm=hashes.SHA256(), length=32, salt=None, info=PAIR_KEY_INFO + b"|" + names).derive(
        shared
    )


@dataclass(frozen=True)
class ReshareContext:
    """Everything a sealed share is bound to besides the (sender, recipient) pair."""

    context_digest: str
    joint_public_key_digest: str
    threshold: int
    holders: int

    @classmethod
    def create(cls, context: bytes, joint_public_key: bytes, threshold: int, holders: int):
        return cls(
            hashlib.sha256(context).hexdigest(),
            hashlib.sha256(joint_public_key).hexdigest(),
            threshold,
            holders,
        )

    def associated_data(self, sender: str, recipient: str) -> bytes:
        return AEAD_DOMAIN + b"\x00" + canonical_json(
            {
                "context": self.context_digest,
                "joint_public_key": self.joint_public_key_digest,
                "threshold": self.threshold,
                "holders": self.holders,
                "sender": sender,
                "recipient": recipient,
            }
        )


def seal_share(key: bytes, share: bytes, context: ReshareContext, sender: str, recipient: str) -> bytes:
    nonce = os.urandom(NONCE_BYTES)
    return nonce + AESGCM(key).encrypt(nonce, share, context.associated_data(sender, recipient))


def open_share(key: bytes, sealed: bytes, context: ReshareContext, sender: str, recipient: str) -> bytes:
    if len(sealed) <= NONCE_BYTES:
        raise ProtocolViolation("sealed key share is truncated")
    try:
        return AESGCM(key).decrypt(
            sealed[:NONCE_BYTES], sealed[NONCE_BYTES:], context.associated_data(sender, recipient)
        )
    except InvalidTag as error:
        raise ProtocolViolation(
            f"key share from {sender} failed authenticated decryption"
        ) from error


# ----------------------------------------------------------------------------
# Coordinator: chained key generation, then resharing (relay only)
# ----------------------------------------------------------------------------

Post = Callable[[str, str, Any], Awaitable[tuple[int, Any]]]


async def keygen_chain(post: Post, urls: Sequence[str], context_bytes: bytes) -> list[bytes]:
    """Chained n-of-n key generation; returns the public key after each holder."""

    history: list[bytes] = []
    for index, url in enumerate(urls):
        request = {"context": context_bytes.hex()}
        if index:
            request["previous_public_key"] = history[-1].hex()
        status, body = await post(url, "/keygen", request)
        if status != 200:
            raise RuntimeError(f"BFV key holder {index} keygen failed: {body}")
        history.append(bytes.fromhex(body["public_key"]))
    return history


async def reshare(post: Post, urls: Sequence[str], joint_public_key: bytes) -> list[str]:
    """Collect every holder's sealed shares and relay them; returns holder names."""

    outgoing: dict[str, dict[str, str]] = {}
    names: list[str] = []
    for index, url in enumerate(urls):
        status, body = await post(url, "/reshare-out", {"joint_public_key": joint_public_key.hex()})
        if status != 200:
            raise RuntimeError(f"BFV key holder {index} resharing failed: {body}")
        outgoing[body["holder"]] = body["shares"]
        names.append(body["holder"])
    for url, recipient in zip(urls, names):
        relayed = {
            sender: shares[recipient] for sender, shares in outgoing.items() if sender != recipient
        }
        status, body = await post(
            url, "/reshare-in", {"joint_public_key": joint_public_key.hex(), "shares": relayed}
        )
        if status != 200:
            raise RuntimeError(f"BFV key holder {recipient} could not combine its share: {body}")
    return names


async def provision_holders(
    post: Post, urls: Sequence[str], context_bytes: bytes
) -> tuple[bytes, dict[str, float]]:
    """Key generation then resharing. Returns the joint public key and timings.

    ``post(url, path, payload)`` returns ``(status, body)``.
    """

    started = time.perf_counter()
    joined = (await keygen_chain(post, urls, context_bytes))[-1]
    keygen_seconds = time.perf_counter() - started
    started = time.perf_counter()
    await reshare(post, urls, joined)
    return joined, {
        "keygen_seconds": keygen_seconds,
        "reshare_seconds": time.perf_counter() - started,
    }
