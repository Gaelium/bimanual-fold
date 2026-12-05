"""The camera service's binary message layout (real/camera/wire.py, PROTOCOL.md)."""

from __future__ import annotations

import json
import struct

import cv2
import numpy as np
import pytest

from real.camera import wire


def test_arrays_round_trip_with_dtype_shape_and_values() -> None:
    rng = np.random.default_rng(0)
    grid = rng.random((2, 136, 168)).astype(np.float32)
    grid[1, 3, 4] = np.nan
    n = rng.integers(0, 99, (136, 168)).astype(np.int32)
    img = rng.integers(0, 255, (7, 9, 3)).astype(np.uint8)
    flag = rng.random((5, 5)) > 0.5
    msg = wire.pack({"type": "observation", "reqId": 3}, [("grid", grid, {}), ("n", n, {}), ("img", img, {}),
                                                         ("flag", flag, {})])
    header, blobs = wire.unpack(msg)
    assert header["type"] == "observation" and header["reqId"] == 3
    np.testing.assert_array_equal(blobs["grid"], grid)  # NaN compares equal here
    assert blobs["grid"].dtype == np.float32 and blobs["n"].dtype == np.int32
    np.testing.assert_array_equal(blobs["n"], n)
    np.testing.assert_array_equal(blobs["img"], img)
    np.testing.assert_array_equal(blobs["flag"], flag.astype(np.uint8))
    assert [e["dtype"] for e in header["blobs"]] == ["float32", "int32", "uint8", "uint8"]


def test_layout_is_magic_length_header_then_aligned_blobs() -> None:
    a = np.arange(3, dtype=np.float32)
    msg = wire.pack({"k": "v" * 5}, [("a", a, {}), ("b", np.arange(5, dtype=np.uint8), {}), ("c", a, {})])
    assert msg[:4] == b"BFC1"
    (n,) = struct.unpack("<I", msg[4:8])
    header = json.loads(msg[8:8 + n])
    for e in header["blobs"]:
        assert e["offset"] % 8 == 0 and e["offset"] >= 8 + n
    c = header["blobs"][2]
    # a browser views a raw float32 blob in place: little-endian, C order, at its offset
    assert np.frombuffer(msg, dtype="<f4", count=3, offset=c["offset"]).tolist() == [0.0, 1.0, 2.0]
    assert len(msg) % 8 == 0


def test_encoded_images_keep_their_bytes_and_declared_shape() -> None:
    img = np.zeros((10, 12, 3), np.uint8)
    ok, buf = cv2.imencode(".png", img)
    msg = wire.pack({}, [("left", buf.tobytes(), {"dtype": "uint8", "shape": [10, 12, 3], "encoding": "png"})])
    header, blobs = wire.unpack(msg)
    assert blobs["left"] == buf.tobytes()
    assert header["blobs"][0]["shape"] == [10, 12, 3] and header["blobs"][0]["encoding"] == "png"


@pytest.mark.parametrize("bad", [b"", b"XXXX\x00\x00\x00\x00", b"BFC1\xff\xff\xff\x00{}"])
def test_malformed_messages_are_refused(bad: bytes) -> None:
    with pytest.raises(ValueError):
        wire.unpack(bad)


def test_a_blob_that_points_outside_the_message_is_refused() -> None:
    msg = bytearray(wire.pack({}, [("a", np.arange(4, dtype=np.float32), {})]))
    (n,) = struct.unpack("<I", msg[4:8])
    header = json.loads(msg[8:8 + n])
    header["blobs"][0]["nbytes"] = 4096
    hb = json.dumps(header, separators=(",", ":")).encode()
    forged = b"BFC1" + struct.pack("<I", len(hb)) + hb
    with pytest.raises(ValueError):
        wire.unpack(forged + b"\0" * 16)


def test_unsupported_dtypes_are_refused() -> None:
    with pytest.raises(ValueError, match="dtype"):
        wire.pack({}, [("x", np.zeros(3, np.float64), {})])
