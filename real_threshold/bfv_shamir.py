"""t-of-n BFV decryption shares: Shamir resharing and Lagrange scaling.

Thin wrapper over the ``samp_bfv_shamir`` C++ extension
(``real_threshold/cpp/samp_bfv_shamir.cpp``; build it with
``real_threshold/cpp/build_shamir.sh``). Keys travel as binary-serialized
OpenFHE private keys (``openfhe.Serialize(key, BINARY)``).

After the n-of-n additive key generation (joint secret s = sum_i s_i), every
holder i Shamir-shares s_i at the points 1..n; holder j sums what it received
into s_j = sum_i f_i(j), a share of s. To decrypt for a fixed set S, each
j in S multiplies s_j by lambda_j^S and calls the stock
``MultipartyDecryptLead`` (smallest member of S) or ``MultipartyDecryptMain``;
the flooding noise is added after the multiplication, so the partial is
lambda_j^S s_j c_1 + e, and ``MultipartyDecryptFusion`` of the |S| partials
decrypts because sum_{j in S} lambda_j^S s_j = s.

A holder with index ``i`` (0-based) uses the evaluation point ``i + 1``.
"""

from __future__ import annotations

import importlib.machinery
import importlib.util
import os
from functools import lru_cache
from pathlib import Path
from typing import Iterable, Sequence

from real_threshold.protocol import ProtocolViolation

DEFAULT_BUILD_DIR = Path(__file__).resolve().parent / "cpp" / "build"
BUILD_HINT = "build it with real_threshold/cpp/build_shamir.sh"


class ExtensionUnavailable(ImportError):
    pass


@lru_cache(maxsize=1)
def extension():
    directory = Path(os.environ.get("SAMP_BFV_SHAMIR_DIR", DEFAULT_BUILD_DIR))
    suffixes = importlib.machinery.EXTENSION_SUFFIXES
    for suffix in suffixes:
        candidate = directory / f"samp_bfv_shamir{suffix}"
        if candidate.exists():
            spec = importlib.util.spec_from_file_location("samp_bfv_shamir", candidate)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            return module
    raise ExtensionUnavailable(f"samp_bfv_shamir extension not found in {directory}; {BUILD_HINT}")


def holder_point(index: int) -> int:
    if not isinstance(index, int) or isinstance(index, bool) or index < 0:
        raise ProtocolViolation("holder index must be a non-negative integer")
    return index + 1


def _call(function, *args):
    try:
        return function(*args)
    except ValueError as error:
        raise ProtocolViolation(str(error)) from error


def share_key(key: bytes, points: Sequence[int], threshold: int) -> dict[int, bytes]:
    """Shamir shares of ``key`` at ``points`` (t-of-n, any 1 <= t <= n)."""

    return dict(_call(extension().share, bytes(key), list(points), int(threshold)))


def add_keys(keys: Iterable[bytes]) -> bytes:
    return _call(extension().add, [bytes(item) for item in keys])


def lagrange_scale(key: bytes, point: int, decryption_points: Sequence[int]) -> bytes:
    """lambda_point^S * key for S = ``decryption_points`` (evaluation at 0)."""

    return _call(extension().lagrange_scale, bytes(key), int(point), list(decryption_points))


def lagrange_coefficients(key: bytes, point: int, decryption_points: Sequence[int]) -> list[int]:
    values = _call(extension().lagrange_coefficients, bytes(key), int(point), list(decryption_points))
    return [int(value) for value in values]


def moduli(key: bytes) -> list[int]:
    return [int(value) for value in _call(extension().moduli, bytes(key))]
