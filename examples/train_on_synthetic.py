"""Train a small forecaster on an invented workload and compare it with counting past use. About a minute on a laptop.

    python examples/train_on_synthetic.py
"""
import os
import sys
import tempfile

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from expert_forecast.export import to_model_file  # noqa: E402
from expert_forecast.forecaster import Forecaster  # noqa: E402
from expert_forecast.history import rank_feature  # noqa: E402
from expert_forecast.modelfile import write_model  # noqa: E402
from expert_forecast.net import ForecastNet  # noqa: E402
from expert_forecast.simulate import compare, print_table  # noqa: E402
from expert_forecast.synthetic import make_trace, popularity  # noqa: E402
from expert_forecast.train import train  # noqa: E402


def main(steps=400):
    seen, unseen = make_trace(12000, seed=1), make_trace(3000, seed=2)
    ranking = popularity(seen)
    rank_log = rank_feature(ranking, seen.n_pairs)
    torch.manual_seed(0)
    net = ForecastNet(seen.n_layers, seen.n_expert, seen.hidden.shape[1], embed_dim=16, width=32)
    with tempfile.TemporaryDirectory() as tmp:
        train([("synthetic", seen, 0, seen.n_windows, 10800)], rank_log, tmp, steps=steps, streams=32, warm=128,
              warmup=50, lr=3e-3, eval_every=steps // 4, device="cpu", net=net)
        best = torch.load(os.path.join(tmp, "best.pt"), weights_only=True)
        path = os.path.join(tmp, "small.seccf2.bin")
        write_model(path, to_model_file(best["config"], best["state"], rank_log))
        print("\nInvented workload, 3000 new windows, 128 experts, 40 GPU slots:\n")
        results = compare(unseen, lambda: Forecaster.load(path), [(0, 2, 20), (2, 4, 20)], ranking, budget=4, warm=200)
        print_table(results)
    return results


if __name__ == "__main__":
    main()
