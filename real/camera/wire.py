"""Binary messages of the camera service: one JSON header and its arrays in one WebSocket frame (PROTOCOL.md).

    bytes 0..3   magic b"BFC1"
    bytes 4..7   header length N, uint32 little-endian
    bytes 8..    the header, N bytes of UTF-8 JSON
    then zero padding to a multiple of 8; then each blob at the 8-byte-aligned offset its header entry gives

A header entry of a blob: {name, dtype, shape, offset, nbytes, encoding}. dtype is one of DTYPES (little-endian, C
order); encoding is "raw" (the array's bytes) or "jpeg" / "png" (an encoded image; dtype and shape then describe the
decoded image). Offsets count from the start of the message, so a browser can view a raw float32 blob in place
(`new Float32Array(buf, offset, nbytes / 4)`). Control messages and errors are JSON text frames, never binary.
"""

from __future__ import annotations

import json
import struct

import numpy as np

MAGIC = b"BFC1"
ALIGN = 8
DTYPES = ("uint8", "int32", "float32")
ENCODINGS = ("raw", "jpeg", "png")
MAX_HEADER_BYTES = 1 << 20


def _pad(n: int) -> int:
    return (-n) % ALIGN


def pack(header: dict, blobs: list[tuple[str, np.ndarray | bytes, dict]]) -> bytes:
    """header (JSON-able, without 'blobs') and blobs [(name, array or encoded bytes, {dtype, shape, encoding})]."""
    entries = []
    payloads = []
    for name, data, meta in blobs:
        enc = meta.get("encoding", "raw")
        if enc not in ENCODINGS:
            raise ValueError(f"unknown encoding {enc!r}")
        if enc == "raw":
            a = np.ascontiguousarray(data)
            dt = a.dtype.name if a.dtype != np.bool_ else "uint8"
            if dt not in DTYPES:
                raise ValueError(f"blob {name}: dtype {a.dtype} is not one of {DTYPES}")
            b = a.astype(a.dtype.newbyteorder("<"), copy=False).tobytes() if a.dtype != np.bool_ else a.astype(np.uint8).tobytes()
            entries.append({"name": name, "dtype": dt, "shape": list(a.shape), "nbytes": len(b), "encoding": "raw"})
        else:
            b = bytes(data)
            entries.append({"name": name, "dtype": meta["dtype"], "shape": list(meta["shape"]), "nbytes": len(b),
                            "encoding": enc})
        payloads.append(b)
    # The header holds the offsets, whose values depend on the header's length: settle it by iterating (it converges in
    # a couple of rounds, since the offsets' digits only grow).
    offs = [0] * len(entries)
    for _ in range(8):
        for e, o in zip(entries, offs):
            e["offset"] = o
        hb = json.dumps({**header, "blobs": entries}, separators=(",", ":")).encode("utf-8")
        pos = 8 + len(hb) + _pad(8 + len(hb))
        new = []
        for p in payloads:
            new.append(pos)
            pos += len(p) + _pad(len(p))
        if new == offs:
            break
        offs = new
    else:  # pragma: no cover - the loop converges well before 8 rounds
        raise RuntimeError("header offsets did not settle")
    if len(hb) > MAX_HEADER_BYTES:
        raise ValueError("header too large")
    out = bytearray(MAGIC + struct.pack("<I", len(hb)) + hb)
    out += b"\0" * _pad(len(out))
    for p, o in zip(payloads, offs):
        assert len(out) == o
        out += p
        out += b"\0" * _pad(len(p))
    return bytes(out)


def unpack(msg: bytes) -> tuple[dict, dict[str, np.ndarray | bytes]]:
    """A binary message -> (header, {name: array (raw) or bytes (encoded)}). Arrays are copies, safe to keep."""
    if len(msg) < 8 or msg[:4] != MAGIC:
        raise ValueError("not a camera-service binary message")
    (n,) = struct.unpack("<I", msg[4:8])
    if n > MAX_HEADER_BYTES or 8 + n > len(msg):
        raise ValueError("bad header length")
    header = json.loads(msg[8:8 + n].decode("utf-8"))
    out: dict[str, np.ndarray | bytes] = {}
    for e in header.get("blobs", []):
        o, nb = int(e["offset"]), int(e["nbytes"])
        if o % ALIGN or o < 8 + n or o + nb > len(msg):
            raise ValueError(f"blob {e.get('name')} out of bounds")
        raw = msg[o:o + nb]
        if e["encoding"] == "raw":
            if e["dtype"] not in DTYPES:
                raise ValueError(f"blob dtype {e['dtype']!r}")
            dt = np.dtype(e["dtype"]).newbyteorder("<")
            shape = tuple(int(s) for s in e["shape"])
            if int(np.prod(shape, dtype=np.int64)) * dt.itemsize != nb:
                raise ValueError(f"blob {e['name']}: {nb} bytes for shape {shape} {e['dtype']}")
            out[e["name"]] = np.frombuffer(raw, dtype=dt).reshape(shape).astype(dt.newbyteorder("="))
        else:
            out[e["name"]] = bytes(raw)
    return header, out
