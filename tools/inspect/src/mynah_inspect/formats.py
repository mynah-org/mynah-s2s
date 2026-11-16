"""Checkpoint metadata parsers. Only headers are read: never tensor data.

Every parser takes a ``read_at(offset, size) -> bytes`` callable, so the same code works on a local file, over SSH
(the remote probe imports this module) and over HTTP range requests.
"""
from __future__ import annotations

import hashlib
import json
import struct

SAFETENSORS_DTYPE_BYTES = {
    "BOOL": 1, "U8": 1, "I8": 1, "F8_E4M3": 1, "F8_E5M2": 1, "F8_E8M0": 1, "F4": 0.5, "F6_E2M3": 0.75,
    "F6_E3M2": 0.75, "I16": 2, "U16": 2, "F16": 2, "BF16": 2, "I32": 4, "U32": 4, "F32": 4, "I64": 8, "U64": 8,
    "F64": 8,
}

MAX_SAFETENSORS_HEADER = 100 * 1024 * 1024  # the format's own limit


def read_safetensors_header(read_at):
    """Return (tensors, metadata, header_sha256). tensors: list of {name, shape, dtype, nbytes}."""
    (n,) = struct.unpack("<Q", read_at(0, 8))
    if n <= 0 or n > MAX_SAFETENSORS_HEADER:
        raise ValueError(f"implausible safetensors header length {n}")
    raw = read_at(8, n)
    head = json.loads(raw.decode("utf-8"))
    meta = head.pop("__metadata__", {}) or {}
    tensors = []
    for name, info in head.items():
        start, end = info["data_offsets"]
        tensors.append({"name": name, "shape": list(info["shape"]), "dtype": info["dtype"], "nbytes": end - start})
    tensors.sort(key=lambda t: t["name"])
    return tensors, meta, hashlib.sha256(raw).hexdigest()


# --- GGUF ---------------------------------------------------------------------------------------------------------
GGUF_VALUE_FMT = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q",
                  12: "<d"}
GGML_TYPES = {0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1", 8: "Q8_0", 9: "Q8_1", 10: "Q2_K",
              11: "Q3_K", 12: "Q4_K", 13: "Q5_K", 14: "Q6_K", 15: "Q8_K", 16: "IQ2_XXS", 17: "IQ2_XS",
              18: "IQ3_XXS", 19: "IQ1_S", 20: "IQ4_NL", 21: "IQ3_S", 22: "IQ2_S", 23: "IQ4_XS", 24: "I8", 25: "I16",
              26: "I32", 27: "I64", 28: "F64", 29: "IQ1_M", 30: "BF16", 34: "TQ1_0", 35: "TQ2_0", 39: "MXFP4"}
# (block elements, block bytes) for size estimates
GGML_BLOCK = {"F32": (1, 4), "F16": (1, 2), "BF16": (1, 2), "F64": (1, 8), "I8": (1, 1), "I16": (1, 2),
              "I32": (1, 4), "I64": (1, 8), "Q4_0": (32, 18), "Q4_1": (32, 20), "Q5_0": (32, 22), "Q5_1": (32, 24),
              "Q8_0": (32, 34), "Q8_1": (32, 36), "Q2_K": (256, 84), "Q3_K": (256, 110), "Q4_K": (256, 144),
              "Q5_K": (256, 176), "Q6_K": (256, 210), "Q8_K": (256, 292), "MXFP4": (32, 17)}


class _Cursor:
    def __init__(self, read_at, chunk=1 << 20):
        self.read_at, self.chunk, self.pos = read_at, chunk, 0
        self.buf, self.buf_start = b"", 0

    def take(self, n):
        end = self.pos + n
        if not (self.buf_start <= self.pos and end <= self.buf_start + len(self.buf)):
            self.buf = self.read_at(self.pos, max(n, self.chunk))
            self.buf_start = self.pos
            if len(self.buf) < n:
                raise ValueError("truncated GGUF header")
        off = self.pos - self.buf_start
        self.pos = end
        return self.buf[off:off + n]

    def unpack(self, fmt):
        return struct.unpack(fmt, self.take(struct.calcsize(fmt)))[0]

    def string(self):
        return self.take(self.unpack("<Q")).decode("utf-8", "replace")


def _gguf_value(cur, vtype, keep_array):
    if vtype == 8:
        return cur.string()
    if vtype == 9:
        etype, count = cur.unpack("<I"), cur.unpack("<Q")
        items = [_gguf_value(cur, etype, False) for _ in range(count)]
        if keep_array and count <= 64:
            return items
        return {"array_len": count, "elem_type": etype}
    return cur.unpack(GGUF_VALUE_FMT[vtype])


def read_gguf_header(read_at):
    """Return (tensors, metadata). Large arrays (vocabularies) are summarised by length only."""
    cur = _Cursor(read_at)
    if cur.take(4) != b"GGUF":
        raise ValueError("not a GGUF file")
    version = cur.unpack("<I")
    n_tensors, n_kv = cur.unpack("<Q"), cur.unpack("<Q")
    meta = {"gguf.version": version}
    for _ in range(n_kv):
        key = cur.string()
        meta[key] = _gguf_value(cur, cur.unpack("<I"), keep_array=True)
    tensors = []
    for _ in range(n_tensors):
        name = cur.string()
        dims = [cur.unpack("<Q") for _ in range(cur.unpack("<I"))]
        gtype = GGML_TYPES.get(cur.unpack("<I"), "UNKNOWN")
        cur.unpack("<Q")  # offset
        numel = 1
        for d in dims:
            numel *= d
        be, bb = GGML_BLOCK.get(gtype, (0, 0))
        # GGUF stores dims fastest-first; report them PyTorch-style (reversed) for comparability
        tensors.append({"name": name, "shape": list(reversed(dims)), "dtype": gtype,
                        "nbytes": (numel // be) * bb if be else None})
    tensors.sort(key=lambda t: t["name"])
    return tensors, meta


def numel(shape):
    n = 1
    for d in shape:
        n *= d
    return n
