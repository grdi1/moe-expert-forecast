"""Replay a recorded trace against a model of the engine's expert cache.

The replay counts what a policy misses. It does not predict tokens per second: in this project it ranked forecasters
well, but it could not price the copies, so every speed claim comes from the real engine.
"""
from dataclasses import dataclass

import numpy as np

from .controller import choose_swaps, expert_values
from .ranges import used_in_ranges


@dataclass
class Result:
    windows: int
    uses: int              # expert uses, counted per row
    hits: int              # ... served from the GPU
    misses: int            # different experts missing, summed over windows: what costs decode time
    swaps: int

    @property
    def hit_rate(self):
        return self.hits / max(1, self.uses)

    @property
    def misses_per_window(self):
        return self.misses / max(1, self.windows)


class ExpertCache:
    """Which experts are on the GPUs.

    cards       (first layer, last layer + 1, slots) per GPU; each GPU holds experts of its own layers only
    ranking     pair ids, most popular first: the initial fill
    every       windows between two rounds of swaps
    land_after  a new expert is usable this many windows after the choice; its victim is gone at once
    """

    def __init__(self, n_layers, n_expert, cards, ranking, every=1, land_after=1):
        self.cards = [tuple(c) for c in cards]
        self.resident = np.zeros(n_layers * n_expert, bool)
        for lo, hi, slots in self.cards:
            mine = ranking[(ranking >= lo * n_expert) & (ranking < hi * n_expert)]
            self.resident[mine[:slots]] = True
        self.every, self.land_after = every, land_after
        self.landing = None                             # (window, pair ids) of the round in flight
        self.last_round = -(1 << 30)
        self.t = 0

    def boundary(self, policy):
        """Between two windows: finish the round in flight, then maybe start one. Returns the number of swaps."""
        self.t += 1
        if self.landing is not None:
            due, pairs = self.landing
            if self.t < due:
                return 0
            self.resident[pairs] = True
            self.landing = None
        if self.t - self.last_round < self.every:
            return 0
        self.last_round = self.t
        swap_in, swap_out = policy.choose(self.resident)
        self.resident[swap_out] = False
        if len(swap_in):
            self.landing = (self.t + self.land_after, swap_in)
        return len(swap_in)


def replay(trace, cache, policy, start=0, stop=None):
    """Run windows [0, stop) through the cache; count from window `start` on (the ones before warm it up)."""
    stop = trace.n_windows if stop is None else min(stop, trace.n_windows)
    out = Result(0, 0, 0, 0, 0)
    for i in range(stop):
        w = trace.window(i)
        here = cache.resident[w.used]
        if i >= start:
            out.windows += 1
            out.uses += int(w.counts.sum(dtype=np.int64))
            out.hits += int(w.counts[here].sum(dtype=np.int64))
            out.misses += int((~here).sum())
        policy.observe(w)
        n = cache.boundary(policy)
        out.swaps += n if i >= start else 0
    return out


class FixedPolicy:
    """Never swap: the initial fill stays."""

    def observe(self, window):
        pass

    def choose(self, resident):
        return np.zeros(0, np.int64), np.zeros(0, np.int64)


class UsagePolicy:
    """The engine's own policy: swap in, layer by layer, what was used most lately.

    The counts fade by `decay` per round, so the same value means a shorter memory when rounds come more often.
    The defaults are the engine's. For a round every window, decay 0.97 and min_gain 0.25 did best in simulation.
    """

    def __init__(self, n_layers, n_expert, decay=0.7, floor=2.0, min_gain=1.5, budget=96):
        self.usage = np.zeros(n_layers * n_expert)
        self.n_layers, self.n_expert = n_layers, n_expert
        self.decay, self.floor, self.min_gain, self.budget = decay, floor, min_gain, budget

    def observe(self, window):
        self.usage[window.used] += window.counts

    def choose(self, resident):
        swaps = []
        for layer in range(self.n_layers):
            lo = layer * self.n_expert
            here, u = resident[lo:lo + self.n_expert], self.usage[lo:lo + self.n_expert]
            cand, vict = np.flatnonzero(~here & (u >= self.floor)), np.flatnonzero(here)
            cand = cand[np.argsort(-u[cand], kind="stable")][:len(vict)]
            vict = vict[np.argsort(u[vict], kind="stable")][:len(cand)]
            for c, v in zip(cand, vict):
                if u[c] < u[v] + self.min_gain:
                    break
                swaps.append((u[c] - u[v], lo + c, lo + v))
        self.usage *= self.decay
        swaps.sort(key=lambda s: -s[0])
        swaps = np.array([s[1:] for s in swaps[:self.budget]], np.int64).reshape(-1, 2)
        return swaps[:, 0], swaps[:, 1]


class ForecastPolicy:
    """Swap by the learned forecast."""

    def __init__(self, forecaster, groups, w, theta_ms, miss_ms, budget=96, near=0.0):
        self.forecaster, self.groups, self.budget = forecaster, groups, budget
        self.w, self.theta_ms, self.miss_ms, self.near = w, theta_ms, miss_ms, near

    def observe(self, window):
        self.forecaster.update(window)

    def choose(self, resident):
        value = expert_values(self.forecaster.forecast(), self.w, self.miss_ms, self.near)
        return choose_swaps(value, resident, self.groups, self.theta_ms, self.budget)


class PerfectForecast:
    """Stands in for a forecaster and reads the future from the trace: shows how much a better forecast could gain."""

    def __init__(self, trace):
        self.trace, self.t = trace, -1

    def update(self, window):
        self.t += 1

    def forecast(self):
        return used_in_ranges(self.trace.ptr, self.trace.ids, self.t, self.trace.n_pairs)[0]
