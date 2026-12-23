"""Recorded expert use, one entry per verify window."""
import json
import os
from dataclasses import dataclass

import numpy as np

_ARRAYS = ("ptr", "ids", "counts", "rows", "new_request", "has_hidden", "hidden")


@dataclass
class Window:
    used: np.ndarray            # the pairs used, each once, ascending
    counts: np.ndarray          # how many rows used each of them
    rows: int                   # rows (tokens) in the window, rejected drafts included
    hidden: np.ndarray          # the model's final hidden state after the last accepted token, or None
    new_request: bool


class Trace:
    """A trace in memory or memory-mapped.

    ptr [n + 1]      window i owns ids[ptr[i]:ptr[i + 1]]
    ids uint16       pair ids; counts uint8 beside them
    rows, new_request, has_hidden [n]; hidden float16 [n, ctx_dim]
    """

    def __init__(self, n_layers, n_expert, ptr, ids, counts, rows, new_request, has_hidden, hidden):
        if n_layers * n_expert > 1 << 15:
            raise ValueError("pair ids are stored in 16 bits: at most 32,768 pairs")
        self.n_layers, self.n_expert = int(n_layers), int(n_expert)
        self.ptr, self.ids, self.counts = np.asarray(ptr, np.int64), ids, counts
        self.rows, self.new_request, self.has_hidden, self.hidden = rows, new_request, has_hidden, hidden

    @property
    def n_pairs(self):
        return self.n_layers * self.n_expert

    @property
    def n_windows(self):
        return len(self.ptr) - 1

    def window(self, i):
        a, b = self.ptr[i], self.ptr[i + 1]
        return Window(np.asarray(self.ids[a:b], np.int64), np.asarray(self.counts[a:b]), int(self.rows[i]),
                      np.asarray(self.hidden[i]) if self.has_hidden[i] else None, bool(self.new_request[i]))

    def requests(self):
        """[(first window, last window + 1)] per request."""
        starts = np.flatnonzero(np.asarray(self.new_request)).tolist()
        if not starts or starts[0] != 0:
            starts = [0] + starts
        return list(zip(starts, starts[1:] + [self.n_windows]))

    def select(self, spans):
        """A new trace made of the given (first, last + 1) window spans, each starting a new request."""
        pick = np.concatenate([np.arange(a, b) for a, b in spans])
        parts = [slice(self.ptr[a], self.ptr[b]) for a, b in spans]
        new_request = np.asarray(self.new_request)[pick].copy()
        new_request[np.cumsum([0] + [b - a for a, b in spans[:-1]])] = True
        return Trace(self.n_layers, self.n_expert, np.concatenate([[0], np.cumsum(np.diff(self.ptr)[pick])]),
                     np.concatenate([self.ids[p] for p in parts]), np.concatenate([self.counts[p] for p in parts]),
                     np.asarray(self.rows)[pick], new_request, np.asarray(self.has_hidden)[pick], self.hidden[pick])

    # ---- files: a directory of .npy files (memory-mapped, for training), or one compressed .npz (small samples)
    def save(self, path):
        arrays = {k: np.asarray(getattr(self, k)) for k in _ARRAYS}
        if str(path).endswith(".npz"):
            np.savez_compressed(path, shape=np.array([self.n_layers, self.n_expert]), **arrays)
            return
        os.makedirs(path, exist_ok=True)
        for k, a in arrays.items():
            np.save(os.path.join(path, k + ".npy"), a)
        with open(os.path.join(path, "shape.json"), "w") as f:
            json.dump(dict(n_layers=self.n_layers, n_expert=self.n_expert), f)

    @classmethod
    def load(cls, path):
        path = str(path)
        if path.endswith(".npz"):
            with np.load(path) as z:
                return cls(*(int(x) for x in z["shape"]), **{k: z[k] for k in _ARRAYS})
        with open(os.path.join(path, "shape.json")) as f:
            shape = json.load(f)
        return cls(**shape, **{k: np.load(os.path.join(path, k + ".npy"), mmap_mode="r") for k in _ARRAYS})


def read_ranking(path, n_expert):
    """The engine's expert-profile.bin (most used experts first) as pair ids."""
    with open(path, "rb") as f:
        head = f.read(24)
    if head[:4] != b"STRP":
        raise ValueError(f"{path}: not an expert profile")
    n = int(np.frombuffer(head[20:24], "<u4")[0])
    layer_expert = np.fromfile(path, "<u2", offset=24, count=2 * n).reshape(-1, 2).astype(np.int64)
    return layer_expert[:, 0] * n_expert + layer_expert[:, 1]
