"""Compare swap policies on a recorded trace.

    python -m expert_forecast.simulate                      the bundled sample and the trained forecaster
    python -m expert_forecast.simulate --trace DIR --model FILE --cards 0-21:4108,21-48:3600

Needs only NumPy. It counts missing experts; it does not predict tokens per second (see cache.py).
"""
import argparse
import os
import time

import numpy as np

from .cache import ExpertCache, FixedPolicy, ForecastPolicy, PerfectForecast, UsagePolicy, replay
from .controller import card_groups
from .forecaster import Forecaster
from .trace import Trace

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SAMPLE = os.path.join(ROOT, "data", "sample_trace.npz")
MODEL = os.path.join(ROOT, "models", "qwen3.8-flash-next-q6_k_xl.seccf2.bin")


def parse_cards(text):
    """'0-21:4108,21-48:3600' -> [(first layer, last layer + 1, slots)]"""
    out = []
    for part in text.split(","):
        layers, slots = part.split(":")
        lo, hi = layers.split("-")
        out.append((int(lo), int(hi), int(slots)))
    return out


def compare(trace, load_forecaster, cards, ranking, budget=96, warm=0):
    """{policy name: Result}. `load_forecaster` returns a fresh forecaster."""
    shape = (trace.n_layers, trace.n_expert)
    groups = card_groups(cards, trace.n_expert)
    forecaster = load_forecaster()
    settings = dict(forecaster.model.controller, budget=budget)
    policies = {
        "no swaps": (FixedPolicy(), 1),
        "recent use, every 4 windows": (UsagePolicy(*shape, budget=budget), 4),
        "recent use, every window": (UsagePolicy(*shape, budget=budget), 1),
        "recent use, longer memory": (UsagePolicy(*shape, decay=0.97, min_gain=0.25, budget=budget), 1),
        "learned forecast, every window": (ForecastPolicy(forecaster, groups, **settings), 1),
        "perfect forecast, every window": (ForecastPolicy(PerfectForecast(trace), groups, near=1.0, **settings), 1),
    }
    return {name: replay(trace, ExpertCache(*shape, cards, ranking, every=every), policy, start=warm)
            for name, (policy, every) in policies.items()}


def print_table(results):
    print(f"{'policy':<32}{'hit rate':>10}{'missing per window':>20}{'swaps per window':>18}")
    for name, r in results.items():
        print(f"{name:<32}{100 * r.hit_rate:>9.1f}%{r.misses_per_window:>20.1f}{r.swaps / r.windows:>18.1f}")


def main():
    ap = argparse.ArgumentParser(description="Compare swap policies on a recorded trace.")
    ap.add_argument("--trace", default=SAMPLE)
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--cards", type=parse_cards, default="0-21:4162,21-48:3682",
                    help="GPU slots as first-last:slots,... (default: a 24 GB pair at 32K context)")
    ap.add_argument("--budget", type=int, default=96, help="most swaps per round")
    ap.add_argument("--warm", type=int, default=0, help="windows to run before counting starts")
    a = ap.parse_args()
    trace = Trace.load(a.trace)
    # the forecaster's rank input also gives the initial fill: most popular first
    rank_log = Forecaster.load(a.model).model.tensors["rank_log"]
    ranking = np.argsort(rank_log, kind="stable")
    t0 = time.time()
    print(f"{trace.n_windows} windows, {len(trace.requests())} requests, {trace.n_pairs} experts, "
          f"{sum(c[2] for c in a.cards)} GPU slots\n")
    print_table(compare(trace, lambda: Forecaster.load(a.model), a.cards, ranking, a.budget, a.warm))
    print(f"\n({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
