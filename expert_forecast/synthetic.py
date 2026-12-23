"""An invented workload for tests and the training demo. It says nothing about real models.

A text wanders between topics. Every topic has its own favourite experts, and the hidden state hints at the topic a few
windows before the experts follow. A policy that only counts past use reacts late; one that reads the hidden state can
be on time.
"""
import numpy as np

from .trace import Trace


def make_trace(n_windows, n_layers=4, n_expert=32, ctx_dim=32, n_topics=6, favourites=7, lead=6, stay=60, seed=0,
               world_seed=0):
    world = np.random.default_rng(world_seed)
    taste = np.stack([[world.choice(n_expert, favourites, replace=False) for _ in range(n_layers)]
                      for _ in range(n_topics)])                                 # [topic, layer, favourites]
    signature = world.standard_normal((n_topics, ctx_dim))
    rng = np.random.default_rng(seed)
    topics, new_request = [], []
    while len(topics) < n_windows + lead:
        length = int(rng.integers(stay // 2, 2 * stay))
        new_request += [rng.random() < 0.3 or not topics] + [False] * (length - 1)
        topics += [int(rng.integers(n_topics))] * length
    ids, counts, ptr = [], [], [0]
    rows = rng.integers(1, 5, n_windows)
    hidden = np.empty((n_windows, ctx_dim), np.float16)
    for i in range(n_windows):
        used = []
        for layer in range(n_layers):
            liked = taste[topics[i], layer]
            for _ in range(rows[i]):
                pick = np.where(rng.random(3) < 0.85, rng.choice(liked, 3, replace=False), rng.integers(0, n_expert, 3))
                used += (layer * n_expert + np.unique(pick)).tolist()
        u, c = np.unique(used, return_counts=True)
        ids.append(u.astype(np.uint16))
        counts.append(c.astype(np.uint8))
        ptr.append(ptr[-1] + len(u))
        hidden[i] = signature[topics[i + lead]] + 0.6 * rng.standard_normal(ctx_dim)
    return Trace(n_layers, n_expert, ptr, np.concatenate(ids), np.concatenate(counts), rows.astype(np.int32),
                 np.array(new_request[:n_windows]), np.ones(n_windows, bool), hidden)


def popularity(trace):
    """Pair ids by total use, most used first."""
    total = np.bincount(np.asarray(trace.ids, np.int64), weights=trace.counts, minlength=trace.n_pairs)
    return np.argsort(-total, kind="stable")
