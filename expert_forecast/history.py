"""The inputs of the forecaster, computed one window at a time from the past only.

Per pair (9 numbers):
    0-4  how often the pair was used, as exponential moving averages with five half-lives (learned per layer)
    5    log1p(windows since the last use), capped; pairs never used get the cap
    6    1 if the pair was never used
    7    share of the last window's rows that used the pair
    8    log1p(rank of the pair in a fixed popularity list)
Shared by all pairs:
    the model's final hidden state after the last accepted token, standardized
    how far that state is from its own running averages (3 half-lives): a signal for a change of topic
    whether a new request just started, and how long ago the current one did
"""
import numpy as np

USE_HALF_LIVES = (1.0, 4.0, 16.0, 64.0, 256.0)   # where the learned half-lives start
N_EMA = len(USE_HALF_LIVES)
N_PAIR_FEATURES = N_EMA + 4
AGE_CAP = 4096
REQUEST_AGE_CAP = 65536


def ema_step(half_life):
    return 1.0 - 0.5 ** (1.0 / np.asarray(half_life, np.float64))


def standardize(x):
    """Zero mean and unit variance over the vector."""
    x = np.asarray(x, np.float16).astype(np.float32)
    return (x - x.mean()) / max(float(x.std()), 1e-6)


def rank_feature(ranked_pairs, n_pairs):
    """log1p(rank) for every pair id in `ranked_pairs` (most popular first); all others get log1p(list length)."""
    out = np.full(n_pairs, np.log1p(float(len(ranked_pairs))), np.float32)
    out[np.asarray(ranked_pairs, np.int64)] = np.log1p(np.arange(len(ranked_pairs), dtype=np.float32))
    return out


class PairHistory:
    """The nine per-pair numbers. `alpha` [n_pairs, 5] are the moving-average steps."""

    def __init__(self, alpha, rank_log):
        self.alpha = np.ascontiguousarray(alpha, np.float32)
        self.rank_log = np.asarray(rank_log, np.float32)
        n = len(self.rank_log)
        self.ema = np.zeros((n, N_EMA), np.float32)
        self.last_use = np.full(n, -1, np.int64)
        self.share = np.zeros(n, np.float32)
        self.t = -1

    def update(self, used, counts, rows):
        self.t += 1
        used = np.asarray(used, np.int64)
        self.ema -= self.alpha * self.ema
        self.ema[used] += self.alpha[used]
        self.last_use[used] = self.t
        self.share[:] = 0.0
        if rows > 0:
            self.share[used] = np.asarray(counts, np.float32) / float(rows)

    def features(self):
        age = np.where(self.last_use >= 0, np.minimum(self.t - self.last_use, AGE_CAP), AGE_CAP)
        return np.concatenate([self.ema,
                               np.log1p(age).astype(np.float32)[:, None],
                               (self.last_use < 0).astype(np.float32)[:, None],
                               self.share[:, None],
                               self.rank_log[:, None]], axis=1)


class ContextHistory:
    """The inputs shared by all pairs."""

    def __init__(self, dim, topic_half_lives):
        self.steps = ema_step(topic_half_lives).astype(np.float32)
        self.averages = np.zeros((len(self.steps), dim), np.float32)
        self.context = np.zeros(dim, np.float32)
        self.topic_shift = np.zeros(len(self.steps), np.float32)
        self.new_request = False
        self.request_age = -1

    def update(self, hidden, new_request):
        self.request_age = 0 if new_request or self.request_age < 0 else self.request_age + 1
        self.new_request = bool(new_request)
        self.topic_shift = np.zeros(len(self.steps), np.float32)
        if hidden is None:
            self.context = np.zeros_like(self.context)
            return
        x = self.context = standardize(hidden)
        norms = np.linalg.norm(self.averages, axis=1) * np.linalg.norm(x)
        known = norms > 1e-12
        self.topic_shift[known] = 1.0 - (self.averages[known] @ x) / norms[known]
        self.averages += self.steps[:, None] * (x[None] - self.averages)

    def features(self):
        age = np.log1p(np.float32(min(self.request_age, REQUEST_AGE_CAP)))
        return np.concatenate([self.topic_shift, [np.float32(self.new_request), age]]).astype(np.float32)
