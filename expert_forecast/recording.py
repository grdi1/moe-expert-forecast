"""Turn an engine recording into a Trace.

The engine writes three files with --dump-routing NAME --dump-hidden:
    NAME            per layer and token: int32 layer, int32 k, k expert ids (int32), k weights (float32)
    NAME.windows    per verify window: number, position, rows, accepted rows, times, tokens
    NAME.hidden     per verify window: the final hidden state (and more that is not needed here)

    python -m expert_forecast.recording NAME OUT_DIR
"""
import argparse
import os
import struct

import numpy as np

from .trace import Trace


def read_windows(path):
    """[(number, position, rows, accepted rows)] per window. A record cut off at the end of the file is dropped."""
    out = []
    with open(path, "rb") as f:
        data = f.read()
    if data[:8] != b"SECCWIDX":
        raise ValueError(f"{path}: not a window file")
    pos = 20
    while pos + 40 <= len(data):
        number, position, rows, accepted, _t0, _t1 = struct.unpack_from("<qqiiqq", data, pos)
        pos += 40 + 8 * rows + 8 * max(rows - 1, 0)
        if pos > len(data):
            break
        out.append((number, position, rows, accepted))
    return out


def read_routing(path):
    """(passes, ids): the rows of each forward pass through all layers, and where it starts in ids [records, k]."""
    raw = np.memmap(path, "<i4", mode="r")
    k = int(raw[1])
    raw = raw[:len(raw) // (2 + 2 * k) * (2 + 2 * k)].reshape(-1, 2 + 2 * k)
    layer = np.asarray(raw[:, 0])
    n_layers = int(layer.max()) + 1
    starts = np.concatenate([[0], np.flatnonzero(np.diff(layer)) + 1])
    rows = np.diff(np.concatenate([starts, [len(layer)]]))
    n = len(starts) // n_layers * n_layers                       # a last, incomplete pass is dropped
    order = layer[starts[:n]].reshape(-1, n_layers)
    rows = rows[:n].reshape(-1, n_layers)
    if (order != np.arange(n_layers)).any() or (rows != rows[:, :1]).any():
        raise ValueError(f"{path}: the layers of a pass are not in order")
    return n_layers, rows[:, 0], starts[:n:n_layers], raw[:, 2:2 + k]


def match_windows(pass_rows, window_rows):
    """The pass of each window. Passes without a window (abandoned drafts) are skipped; order is kept."""
    out, p = [], 0
    for rows in window_rows:
        while p < len(pass_rows) and pass_rows[p] != rows:
            p += 1
        if p == len(pass_rows):
            break                                                  # the recording stops here
        out.append(p)
        p += 1
    return out


def hidden_states(path, wanted):
    """Yield (window number, hidden state) for the recorded windows."""
    size = os.path.getsize(path)
    with open(path, "rb") as f:
        if f.read(8) != b"SECCHID1":
            raise ValueError(f"{path}: not a hidden-state file")
        _version, n_layers, _n_expert, dim, mtp_dim, top_k = struct.unpack("<6i", f.read(24))
        yield dim
        while f.tell() + 12 + 2 * dim <= size:
            number, rows = struct.unpack("<qi", f.read(12))
            hidden = np.frombuffer(f.read(2 * dim), np.float16)
            for _ in range(rows):
                has_mtp = f.read(6)[5:] == b"\x01"
                f.seek(4 * n_layers * top_k + (2 * mtp_dim if has_mtp else 0), 1)
            if f.tell() > size:
                return
            if number in wanted:
                yield number, hidden


def convert(path, n_expert=512):
    windows = read_windows(path + ".windows")
    n_layers, pass_rows, pass_start, ids = read_routing(path)
    passes = match_windows(pass_rows.tolist(), [w[2] for w in windows])
    windows = windows[:len(passes)]
    index = {w[0]: i for i, w in enumerate(windows)}
    states = hidden_states(path + ".hidden", index)
    hidden = np.zeros((len(windows), next(states)), np.float16)
    has_hidden = np.zeros(len(windows), bool)
    for number, state in states:
        hidden[index[number]], has_hidden[index[number]] = state, True

    offsets = np.arange(n_layers)[:, None, None] * n_expert
    all_ids, all_counts, ptr, new_request, last = [], [], [0], [], None
    for (number, position, rows, accepted), p in zip(windows, passes):
        block = np.asarray(ids[pass_start[p]:pass_start[p] + n_layers * rows], np.int64).reshape(n_layers, rows, -1)
        used, counts = np.unique((block + offsets)[(block >= 0) & (block < n_expert)], return_counts=True)
        all_ids.append(used.astype(np.uint16))
        all_counts.append(np.minimum(counts, 255).astype(np.uint8))
        ptr.append(ptr[-1] + len(used))
        new_request.append(last is None or number != last[0] + 1 or abs(position - last[1]) > 1)
        last = (number, position + accepted)
    return Trace(n_layers, n_expert, ptr, np.concatenate(all_ids), np.concatenate(all_counts),
                 np.array([w[2] for w in windows], np.int32), np.array(new_request), has_hidden, hidden)


def main():
    ap = argparse.ArgumentParser(description="Turn an engine recording into a trace directory.")
    ap.add_argument("recording", help="the file given to --dump-routing")
    ap.add_argument("out", help="a directory, or a .npz file")
    ap.add_argument("--experts", type=int, default=512, help="experts per layer")
    a = ap.parse_args()
    trace = convert(a.recording, a.experts)
    trace.save(a.out)
    print(f"{trace.n_windows} windows, {len(trace.requests())} requests -> {a.out}")


if __name__ == "__main__":
    main()
