"""From a forecast to swaps: which experts to bring onto the GPU and which to give up for them."""
import numpy as np


def expert_values(forecast, w, miss_ms, near=0.0):
    """Decode time (ms) an expert is expected to save if it is on the GPU: its uses in R3, plus w times those in R4.

    `near` adds R2. A perfect forecast gains a lot from it; the learned one gained nothing measurable, so it is off.
    R1 is never used: a swap chosen now lands after it.
    """
    return (miss_ms * (near * forecast[:, 1] + forecast[:, 2] + w * forecast[:, 3])).astype(np.float32)


def choose_swaps(value, resident, groups, theta_ms, budget):
    """Pair the best expert that is not on the GPU with the worst one that is, while the gain exceeds theta_ms.

    `groups` are the (first, last + 1) pair ranges within which experts may replace each other: one range per GPU
    ("card mode"), or one per layer. Returns (swap_in, swap_out) pair ids, best first, at most `budget`.
    """
    gains, ins, outs = [], [], []
    for lo, hi in groups:
        here = resident[lo:hi]
        v = value[lo:hi]
        cand, vict = np.flatnonzero(~here), np.flatnonzero(here)
        cand = cand[np.argsort(-v[cand], kind="stable")[:len(vict)]]
        vict = vict[np.argsort(v[vict], kind="stable")[:len(cand)]]
        gain = v[cand] - v[vict]                       # falls from pair to pair, so the good ones come first
        n = int(np.searchsorted(-gain, -theta_ms, side="left"))
        gains.append(gain[:n])
        ins.append(lo + cand[:n])
        outs.append(lo + vict[:n])
    gains = np.concatenate(gains)
    order = np.argsort(-gains, kind="stable")[:budget]
    return np.concatenate(ins)[order], np.concatenate(outs)[order]


def card_groups(cards, n_expert):
    return [(lo * n_expert, hi * n_expert) for lo, hi, _slots in cards]


def layer_groups(n_layers, n_expert):
    return [(l * n_expert, (l + 1) * n_expert) for l in range(n_layers)]
