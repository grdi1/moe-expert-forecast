"""Read and write SECCF2, the flat file the C++/CUDA engine loads.

Layout (little-endian): magic, version, feature version, SHA-256 of the feature description, 13 sizes and switches,
5 controller numbers, an option mask (version 2), then named tensors, each with its own SHA-256.
"""
import hashlib
import struct
from dataclasses import dataclass, field

import numpy as np

MAGIC = b"SECCF2\x00\x00"
FEATURE_VERSION = 1
OPT_FILM = 1
_DTYPES = {0: np.float32, 1: np.float16, 2: np.int32, 3: np.uint8}


@dataclass
class ModelFile:
    n_layers: int
    n_expert: int
    ctx_dim: int
    embed_dim: int
    topic_half_lives: tuple
    half_life_range: tuple
    controller: dict                      # {"w": .., "theta_ms": .., "miss_ms": ..}
    tensors: dict = field(repr=False)
    feature_sha: bytes = field(default=b"\0" * 32, repr=False)

    @property
    def n_pairs(self):
        return self.n_layers * self.n_expert


class _Reader:
    def __init__(self, data):
        self.data, self.pos = data, 0

    def take(self, n):
        if self.pos + n > len(self.data):
            raise ValueError("model file is cut off")
        out = self.data[self.pos:self.pos + n]
        self.pos += n
        return out

    def unpack(self, fmt):
        return struct.unpack("<" + fmt, self.take(struct.calcsize("<" + fmt)))


def read_model(path):
    with open(path, "rb") as f:
        r = _Reader(f.read())
    if r.take(8) != MAGIC:
        raise ValueError(f"{path}: not a SECCF2 file")
    version, feature_version = r.unpack("II")
    if version not in (1, 2) or feature_version != FEATURE_VERSION:
        raise ValueError(f"{path}: version {version}, feature version {feature_version} not supported")
    feature_sha = r.take(32)
    (n_layers, n_expert, ctx_dim, embed_dim, _d_feat, _n_ranges, _width_in, n_topic, hist_ctx, score_in, req_meta,
     learn_decay, _base) = r.unpack("13i")
    hl_min, hl_max, w, theta, miss_ms = r.unpack("5f")
    options = r.unpack("I")[0] if version == 2 else 0
    if options != OPT_FILM or hist_ctx or not (score_in and req_meta and learn_decay and n_topic):
        raise ValueError(f"{path}: this reader supports the final architecture only (options {options})")
    tensors = {}
    for _ in range(r.unpack("I")[0]):
        name = r.take(r.unpack("H")[0]).decode()
        dtype, ndim = r.unpack("BB")
        shape = r.unpack(f"{ndim}i")
        n_bytes, = r.unpack("Q")
        sha = r.take(32)
        raw = r.take(n_bytes)
        if hashlib.sha256(raw).digest() != sha:
            raise ValueError(f"{path}: tensor {name} is damaged")
        tensors[name] = np.frombuffer(raw, np.dtype(_DTYPES[dtype]).newbyteorder("<")).reshape(shape)
    return ModelFile(n_layers, n_expert, ctx_dim, embed_dim, tuple(float(x) for x in tensors["topic_hls"]),
                     (hl_min, hl_max), dict(w=w, theta_ms=theta, miss_ms=miss_ms), tensors, feature_sha)


def write_model(path, m):
    t = m.tensors
    n_in = t["mlp.0.weight"].shape[1]
    n_topic = len(m.topic_half_lives)
    with open(path, "wb") as f:
        f.write(MAGIC + struct.pack("<II", 2, FEATURE_VERSION) + m.feature_sha)
        f.write(struct.pack("<13i", m.n_layers, m.n_expert, m.ctx_dim, m.embed_dim, n_in - 4 - n_topic - 2,
                            t["mlp.4.weight"].shape[0], n_in, n_topic, 0, 1, 1, 1, n_in - n_topic - 2))
        f.write(struct.pack("<5f", *m.half_life_range, m.controller["w"], m.controller["theta_ms"],
                            m.controller["miss_ms"]))
        f.write(struct.pack("<II", OPT_FILM, len(t)))
        for name, a in t.items():
            raw = np.ascontiguousarray(a, "<f4").tobytes()
            f.write(struct.pack("<H", len(name)) + name.encode() + struct.pack("<BB", 0, a.ndim))
            f.write(struct.pack(f"<{a.ndim}i", *a.shape) + struct.pack("<Q", len(raw)))
            f.write(hashlib.sha256(raw).digest() + raw)
