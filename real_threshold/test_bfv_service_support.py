"""Fast unit tests for BFV framing and process-level runtime isolation."""

import struct

import pytest

from real_threshold.bfv_frames import HEADER, LENGTH, MAGIC, pack_frames, unpack_frames
from real_threshold.legacy_bfv_runtime import split_process_runtime


def test_bfv_frame_round_trip_is_canonical():
    encoded = pack_frames([b"ciphertext-one", b"ciphertext-two"])
    assert unpack_frames(encoded) == (b"ciphertext-one", b"ciphertext-two")
    assert encoded[: HEADER.size] == HEADER.pack(MAGIC, 2)


@pytest.mark.parametrize(
    "payload",
    [
        b"",
        HEADER.pack(b"WRONGMAG", 1) + LENGTH.pack(1) + b"x",
        HEADER.pack(MAGIC, 0),
        HEADER.pack(MAGIC, 1),
        HEADER.pack(MAGIC, 1) + LENGTH.pack(2) + b"x",
        pack_frames([b"x"]) + b"trailing",
    ],
)
def test_bfv_frame_parser_rejects_malformed_containers(payload):
    with pytest.raises(ValueError):
        unpack_frames(payload)


def test_bfv_frame_encoder_rejects_empty_inputs():
    with pytest.raises(ValueError):
        pack_frames([])
    with pytest.raises(ValueError):
        pack_frames([b""])


def test_server_and_clients_receive_disjoint_private_configuration():
    launcher = {
        "context_file": "/public/context.bin",
        "public_key_file": "/public/joint.bin",
        "client_key_files": ["/private/c0.key", "/private/c1.key"],
    }
    server, clients = split_process_runtime(launcher, 2)

    assert "client_key_files" not in server
    assert "client_key_file" not in server
    assert tuple(item["client_key_file"] for item in clients) == (
        "/private/c0.key",
        "/private/c1.key",
    )
    assert all("client_key_files" not in item for item in clients)
    assert clients[0]["client_key_file"] != clients[1]["client_key_file"]


def test_runtime_split_rejects_missing_client_key_assignments():
    with pytest.raises(ValueError):
        split_process_runtime({"client_key_files": ["only-one"]}, 2)
