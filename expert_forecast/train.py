"""Train a forecaster on recorded traces.

    python -m expert_forecast.train TRACE[@first:last[:validation_from]] ... --profile expert-profile.bin --out DIR

The last tenth of each trace (or the windows from `validation_from`, counted from `first`) is kept for validation.
"""
import argparse
import json
import math
import os
import time

import numpy as np
import torch

from .data import StreamHistories, TraceTable, TrainingStreams, validate, validation_plan
from .history import rank_feature
from .net import ForecastNet, range_losses
from .trace import Trace, read_ranking


def parse_trace(spec):
    path, _, window_range = spec.partition("@")
    trace = Trace.load(path)
    numbers = [int(x) for x in window_range.split(":")] if window_range else [0, trace.n_windows]
    lo, hi = numbers[0], min(numbers[1], trace.n_windows)
    split = numbers[2] if len(numbers) > 2 else round(0.9 * (hi - lo))
    return os.path.basename(os.path.normpath(path)), trace, lo, hi, split


def lr_factor(step, steps, warmup, lr, lr_min):
    """Linear warm-up, then a cosine from lr down to lr_min."""
    if step < warmup:
        return (step + 1) / warmup
    x = min(1.0, (step - warmup) / max(1, steps - warmup))
    return (lr_min + 0.5 * (lr - lr_min) * (1.0 + math.cos(math.pi * x))) / lr


def weighted_loss(sums, counts, weights):
    """The mean loss of each range that has data, averaged with the range weights."""
    if isinstance(sums, torch.Tensor):
        w = weights * (counts > 0)
        return (w * sums / counts.clamp(min=1)).sum() / w.sum().clamp(min=1e-12)
    w = weights * (counts > 0)
    return float((w * sums / np.maximum(counts, 1)).sum() / max(w.sum(), 1e-12))


def group_losses(per_trace, groups, weights):
    """The validation loss of each workload. Selection uses their plain mean, so no workload dominates."""
    out = {}
    for name, members in groups.items():
        found = [per_trace[m] for m in members if m in per_trace]
        if found:
            out[name] = weighted_loss(sum(s for s, _ in found), sum(c for _, c in found), weights)
    return out


def train(parts, rank_log, out_dir, groups=None, steps=34000, streams=128, warm=512, decide_every=4, lr=1e-3,
          lr_min=1e-5, warmup=1000, range_weights=(0.25, 0.25, 1.0, 1.0), alpha=0.75, floor=None, eval_every=1000,
          val_step=16, val_chunk=500, on_host=False, device="cuda", seed=0, net=None, log=print):
    torch.manual_seed(seed)
    first = parts[0][1]
    if net is None:
        net = ForecastNet(first.n_layers, first.n_expert, first.hidden.shape[1])
    net = net.to(device)
    table = TraceTable(parts, rank_log, device, on_host)
    hist = StreamHistories(table, streams, net.config["topic_half_lives"], track_grad=True)
    hist.set_alpha(net.pair_alpha())
    data = TrainingStreams(table, streams, hist, warm, decide_every, alpha, floor, seed + 1)
    plan = validation_plan(table, warm, val_step, val_chunk)
    groups = groups or {t["name"]: [t["name"]] for t in table.traces}
    # weight decay would pull every log half-life towards 0, that is, towards one window
    opt = torch.optim.AdamW([{"params": [p for n, p in net.named_parameters() if n != "theta"]},
                             {"params": [net.theta], "weight_decay": 0.0}], lr=lr)
    schedule = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: lr_factor(s, steps, warmup, lr, lr_min))
    weights = torch.tensor(range_weights, device=device)
    os.makedirs(out_dir, exist_ok=True)
    best, curve, t0 = float("inf"), [], time.time()
    for step in range(steps):
        hist.set_alpha(net.pair_alpha())
        t, usable, known_end = data.step()
        y, valid = table.targets(t, known_end)
        logits = net(hist.features(), table.context(t), table.shared_inputs(t, hist.topic_shift), hist.ema_grad)
        loss = weighted_loss(*range_losses(logits, y, valid & usable[:, None]), weights)
        opt.zero_grad()
        loss.backward()
        opt.step()
        schedule.step()
        if (step + 1) % eval_every == 0 or step + 1 == steps:
            by_group = group_losses(validate(net, table, plan, range_losses, val_step), groups, np.array(range_weights))
            score = float(np.mean(list(by_group.values())))
            curve.append(dict(step=step + 1, train=loss.item(), validation=score, groups=by_group))
            log(f"step {step + 1}: train {loss.item():.4f}, validation {score:.4f}  "
                + " ".join(f"{k} {v:.4f}" for k, v in by_group.items()) + f"  ({time.time() - t0:.0f} s)")
            if score < best:
                best = score
                torch.save(dict(config=net.config, state=net.state_dict(), step=step + 1, validation=score),
                           os.path.join(out_dir, "best.pt"))
            with open(os.path.join(out_dir, "curve.json"), "w") as f:
                json.dump(curve, f, indent=1)
    return net, curve


def main():
    ap = argparse.ArgumentParser(description="Train a forecaster on recorded traces.")
    ap.add_argument("traces", nargs="+", metavar="TRACE[@first:last[:validation_from]]")
    ap.add_argument("--profile", required=True, help="the engine's expert-profile.bin")
    ap.add_argument("--out", required=True)
    ap.add_argument("--groups", default="", help="workloads for the validation score: 'code=a,b;prose=c'")
    ap.add_argument("--floor", default="", help="NAMES:SHARE, e.g. a,b:0.15")
    ap.add_argument("--steps", type=int, default=34000)
    ap.add_argument("--streams", type=int, default=128)
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--on-host", action="store_true", help="keep the large tables in RAM")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    parts = [parse_trace(s) for s in a.traces]
    groups = {k: v.split(",") for k, v in (g.split("=") for g in a.groups.split(";") if g)}
    floor = None
    if a.floor:
        names, share = a.floor.rsplit(":", 1)
        floor = (names.split(","), float(share))
    first = parts[0][1]
    rank_log = rank_feature(read_ranking(a.profile, first.n_expert), first.n_pairs)
    train(parts, rank_log, a.out, groups, a.steps, a.streams, floor=floor, eval_every=a.eval_every,
          on_host=a.on_host, device=a.device, seed=a.seed)


if __name__ == "__main__":
    main()
