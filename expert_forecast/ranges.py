"""What a forecast is.

The decoder works in *verify windows*: one pass of the model over the last accepted token plus a few drafted ones.
After window t the forecaster predicts, for every (layer, expert) pair, in how many of the coming windows the pair
will be used. It does so for four ranges of the future:

    R1  t+1            1 window
    R2  t+2  .. t+4    3 windows
    R3  t+5  .. t+16   12 windows
    R4  t+17 .. t+64   48 windows

A forecast is a float32 array [n_pairs, 4] with values between 0 and the length of the range. The pair id is
layer * n_expert + expert.
"""
import numpy as np

RANGE_START = (1, 2, 5, 17)      # first window of each range, counted from t
RANGE_LEN = (1, 3, 12, 48)       # number of windows in each range
N_RANGES = 4
HORIZON = 64                     # the furthest window any range reads


def used_in_ranges(ptr, ids, t, n_pairs, end=None):
    """The true answer at window t: how many windows of each range used each pair.

    `ids[ptr[i]:ptr[i + 1]]` are the unique pairs of window i. Windows from `end` on are treated as unknown.
    Returns (counts [n_pairs, 4] float32, complete [4] bool); a range that runs past `end` is cut off and not complete.
    """
    end = len(ptr) - 1 if end is None else min(int(end), len(ptr) - 1)
    counts = np.zeros((n_pairs, N_RANGES), np.float32)
    complete = np.zeros(N_RANGES, bool)
    for r in range(N_RANGES):
        lo = t + RANGE_START[r]
        hi = lo + RANGE_LEN[r]
        complete[r] = hi <= end
        hi = min(hi, end)
        if lo < hi:
            counts[:, r] = np.bincount(ids[ptr[lo]:ptr[hi]], minlength=n_pairs)
    return counts, complete
