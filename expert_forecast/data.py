"""Training data on the GPU.

Every training decision needs the full history before it, so S random segments of the traces are streamed in
parallel: each is warmed up, then gives one decision every few windows. The histories of all streams are kept and
updated on the device, which made training about as fast as the network itself.
"""
import numpy as np
import torch

from .history import AGE_CAP, N_EMA, N_PAIR_FEATURES, REQUEST_AGE_CAP, ema_step
from .ranges import HORIZON, N_RANGES, RANGE_LEN, RANGE_START


class TraceTable:
    """Several traces joined into one table of windows. `on_host` keeps the two large tables in RAM.

    parts: [(name, Trace, first window, last window + 1, first validation window)], windows counted in the trace.
    """

    def __init__(self, parts, rank_log, device="cpu", on_host=False):
        self.device = torch.device(device)
        first = parts[0][1]
        self.n_pairs = first.n_pairs
        store = torch.device("cpu") if on_host else self.device
        pin = on_host and self.device.type == "cuda"
        n = [hi - lo for _, _, lo, hi, _ in parts]
        nnz = [int(t.ptr[hi] - t.ptr[lo]) for _, t, lo, hi, _ in parts]
        self.n_windows, self.nnz = sum(n), sum(nnz)

        def table(shape, dtype):
            return torch.zeros(shape, dtype=dtype, device=store, pin_memory=pin)

        self.hidden = table((self.n_windows, first.hidden.shape[1]), torch.float16)
        self.ids = table((max(self.nnz, 1),), torch.int16)
        self.counts = table((max(self.nnz, 1),), torch.uint8)
        ptr, rows, has_hidden, new_request, start, end, req_start = ([] for _ in range(7))
        self.traces, off, base = [], 0, 0
        self.max_window_nnz = self.max_span_nnz = 1
        for (name, t, lo, hi, split), nw, nz in zip(parts, n, nnz):
            p = np.asarray(t.ptr[lo:hi + 1]) - t.ptr[lo]
            a, b = int(t.ptr[lo]), int(t.ptr[hi])
            has = np.asarray(t.has_hidden[lo:hi], bool)
            for c in range(0, nw, 8192):                          # in pieces: the traces can be larger than RAM
                self.hidden[off + c:off + min(nw, c + 8192)] = torch.from_numpy(
                    np.where(has[c:c + 8192, None], t.hidden[lo + c:min(hi, lo + c + 8192)], np.float16(0)))
            for c in range(a, b, 1 << 24):
                d = min(b, c + (1 << 24))
                self.ids[base + c - a:base + d - a] = torch.from_numpy(np.array(t.ids[c:d]).astype(np.int16))
                self.counts[base + c - a:base + d - a] = torch.from_numpy(np.array(t.counts[c:d]))
            new = np.asarray(t.new_request[lo:hi], bool)
            i = np.arange(nw)
            ptr.append(p[:-1] + base)
            rows.append(np.asarray(t.rows[lo:hi], np.int64))
            has_hidden.append(has)
            new_request.append(new)
            start.append(np.full(nw, off))
            end.append(np.full(nw, off + nw))
            req_start.append(off + np.maximum.accumulate(np.where(new, i, 0)))
            self.max_window_nnz = max(self.max_window_nnz, int(np.diff(p).max()))
            self.max_span_nnz = max(self.max_span_nnz,
                                    int((p[np.minimum(i + 1 + HORIZON, nw)] - p[np.minimum(i + 1, nw)]).max()))
            self.traces.append(dict(name=name, off=off, n=nw, split=split))
            off, base = off + nw, base + nz

        def joined(arrays):
            return torch.from_numpy(np.concatenate(arrays)).to(self.device)

        self.ptr = joined(ptr + [np.array([self.nnz])])
        self.rows, self.has_hidden, self.new_request = joined(rows), joined(has_hidden), joined(new_request)
        self.end, self.req_start = joined(end), joined(req_start)
        self.rank_log = torch.as_tensor(np.asarray(rank_log, np.float32)).to(self.device)
        self.range_len = torch.tensor(RANGE_LEN, dtype=torch.float32, device=self.device)
        self.range_end = torch.tensor([s + n_ for s, n_ in zip(RANGE_START, RANGE_LEN)], device=self.device)
        self.range_of = torch.repeat_interleave(torch.arange(N_RANGES), torch.tensor(RANGE_LEN)).to(self.device)

    def spans(self, table, first, length):
        """Rows [first[s], first[s] + length) of `table` for every stream, as [S, length]; past the end: the last."""
        if table.device == first.device:
            pos = first[:, None] + torch.arange(length, device=first.device)
            return table[pos.clamp(max=len(table) - 1)]
        out = torch.zeros((len(first), length), dtype=table.dtype, pin_memory=self.device.type == "cuda")
        for s, a in enumerate(first.tolist()):
            piece = table[a:a + length]
            out[s, :len(piece)] = piece
            out[s, len(piece):] = table[-1]
        return out.to(self.device)

    def context(self, t):
        """Standardized hidden states of windows t [S] -> [S, C]; zeros where there is none."""
        x = self.hidden[t.to(self.hidden.device)].to(self.device).float()
        x = (x - x.mean(-1, keepdim=True)) / x.std(-1, keepdim=True, correction=0).clamp(min=1e-6)
        return x * self.has_hidden[t][:, None]

    def shared_inputs(self, t, topic_shift):
        age = (t - self.req_start[t]).clamp(max=REQUEST_AGE_CAP).float()
        return torch.cat([topic_shift, self.new_request[t].float()[:, None], torch.log1p(age)[:, None]], -1)

    def targets(self, t, known_end):
        """(share of each range's windows that used each pair [S, P, 4], range complete [S, 4]) after windows t."""
        S = len(t)
        known_end = torch.minimum(known_end, self.end[t])
        valid = t[:, None] + self.range_end <= known_end[:, None]
        edges = (t[:, None] + 1 + torch.arange(HORIZON + 1, device=self.device)).clamp(max=self.n_windows)
        edges = self.ptr[edges].contiguous()
        pos = edges[:, :1] + torch.arange(self.max_span_nnz, device=self.device)
        r = self.range_of[(torch.searchsorted(edges, pos, right=True) - 1).clamp(0, HORIZON - 1)]
        keep = (pos < edges[:, -1:]) & torch.gather(valid, 1, r)
        ids = self.spans(self.ids, edges[:, 0], self.max_span_nnz).long()
        flat = (torch.arange(S, device=self.device)[:, None] * self.n_pairs + ids) * N_RANGES + r
        counts = torch.zeros(S * self.n_pairs * N_RANGES, device=self.device)
        counts.index_add_(0, flat.view(-1), keep.float().view(-1))
        return counts.view(S, self.n_pairs, N_RANGES) / self.range_len, valid


class StreamHistories:
    """The features of history.py for S streams at once."""

    def __init__(self, table, n_streams, topic_half_lives, track_grad=False):
        S, P, dev = n_streams, table.n_pairs, table.device
        self.table, self.S = table, S
        self.alpha = None                                       # [P, 5]; set by set_alpha before the first window
        self.ema = torch.zeros((S, P, N_EMA), device=dev)
        self.ema_grad = torch.zeros((S, P, N_EMA), device=dev) if track_grad else None
        self.last_use = torch.full((S, P), -1, device=dev)
        self.share = torch.zeros((S, P), device=dev)
        self.clock = torch.full((S,), -1, device=dev)
        self.topic_step = torch.from_numpy(ema_step(topic_half_lives).astype(np.float32)).to(dev)
        self.averages = torch.zeros((S, len(topic_half_lives), table.hidden.shape[1]), device=dev)
        self.topic_shift = torch.zeros((S, len(topic_half_lives)), device=dev)
        self.log_age = torch.from_numpy(np.log1p(np.arange(AGE_CAP + 1.0)).astype(np.float32)).to(dev)

    def set_alpha(self, alpha):
        self.alpha = alpha.detach().contiguous()

    def reset(self, streams):
        for x in (self.ema, self.ema_grad, self.averages):
            if x is not None:
                x.masked_fill_(streams[:, None, None], 0.0)
        self.share.masked_fill_(streams[:, None], 0.0)
        self.topic_shift.masked_fill_(streams[:, None], 0.0)
        self.last_use.masked_fill_(streams[:, None], -1)
        self.clock.masked_fill_(streams, -1)

    def update(self, t, active):
        """Take window t[s] into every active stream s."""
        d, on = self.table, active.float()
        step = self.alpha * on[:, None, None]
        if self.ema_grad is not None:                           # g <- (1 - a) g + (used - ema)
            self.ema_grad.mul_(1.0 - step).sub_(self.ema * on[:, None, None])
        self.ema.sub_(self.ema * step)
        t_ = t.clamp(0, d.n_windows - 1)
        first = d.ptr[t_]
        mask = torch.arange(d.max_window_nnz, device=d.device) < ((d.ptr[t_ + 1] - first) * active)[:, None]
        ids = d.spans(d.ids, first, d.max_window_nnz).long()
        flat = (torch.arange(self.S, device=d.device)[:, None] * d.n_pairs + ids).view(-1)
        m = mask.view(-1, 1).to(self.ema.dtype)
        self.ema.view(-1, N_EMA).index_add_(0, flat, m * self.alpha[ids.view(-1)])
        if self.ema_grad is not None:
            self.ema_grad.view(-1, N_EMA).index_add_(0, flat, m.expand(-1, N_EMA))
        self.last_use.view(-1).scatter_reduce_(0, flat, torch.where(mask, t[:, None], -1).view(-1), reduce="amax")
        rows = d.rows[t_]
        share = d.spans(d.counts, first, d.max_window_nnz).float() / rows.clamp(min=1)[:, None]
        self.share.mul_(1.0 - on[:, None])
        self.share.view(-1).index_add_(0, flat, (share * (mask & (rows > 0)[:, None])).view(-1))
        self.clock = torch.where(active, t, self.clock)
        self._update_topic(d.context(t_), active, active & d.has_hidden[t_])

    def _update_topic(self, x, active, has_hidden):
        norms = self.averages.norm(dim=-1) * x.norm(dim=-1, keepdim=True)
        known = has_hidden[:, None] & (norms > 1e-12)
        cos = torch.einsum("skc,sc->sk", self.averages, x) / norms.clamp_min(1e-12)
        self.topic_shift = torch.where(active[:, None], torch.where(known, 1.0 - cos, 0.0), self.topic_shift)
        self.averages.add_(self.topic_step[:, None] * (x[:, None] - self.averages) * has_hidden[:, None, None])

    def features(self):
        out = torch.empty((self.S, self.table.n_pairs, N_PAIR_FEATURES), device=self.table.device)
        used = self.last_use >= 0
        age = torch.where(used, (self.clock[:, None] - self.last_use).clamp(0, AGE_CAP), AGE_CAP)
        out[..., :N_EMA] = self.ema
        out[..., N_EMA] = self.log_age[age]
        out[..., N_EMA + 1] = (~used).float()
        out[..., N_EMA + 2] = self.share
        out[..., N_EMA + 3] = self.table.rank_log
        return out


class TrainingStreams:
    """Random segments of the training part of every trace, streamed in parallel.

    A trace is drawn with probability ~ size^alpha, so that long recordings do not drown short ones. `floor` =
    (names, share) lifts some traces together to at least `share` of the segments.
    """

    def __init__(self, table, n_streams, histories, warm=512, decide_every=4, alpha=0.75, floor=None, seed=1):
        self.table, self.S, self.hist = table, n_streams, histories
        self.warm, self.decide_every = warm, decide_every
        self.length = warm + max(4 * decide_every + HORIZON + 16, 1024)
        self.pool = [t for t in table.traces if t["split"] > self.length]
        if not self.pool:
            raise ValueError(f"every trace needs more than {self.length} training windows")
        p = np.array([t["split"] - self.length for t in self.pool], np.float64) ** alpha
        p /= p.sum()
        if floor:
            names, share = floor
            named = np.array([t["name"] in names for t in self.pool])
            if 0 < p[named].sum() < share < 1:
                p = np.where(named, p * share / p[named].sum(), p * (1 - share) / p[~named].sum())
        self.p = p
        self.rng = np.random.default_rng(seed)
        self.start, self.next, self.stop, self.known_end = (np.zeros(n_streams, np.int64) for _ in range(4))

    def _dev(self, x):
        return torch.from_numpy(np.array(x)).to(self.table.device)

    def _refill(self):
        ended = np.flatnonzero(self.next >= self.stop)
        if not len(ended):
            return
        for s in ended:
            t = self.pool[int(self.rng.choice(len(self.pool), p=self.p))]
            self.start[s] = t["off"] + int(self.rng.integers(0, t["split"] - self.length))
            self.stop[s] = self.start[s] + self.length
            self.known_end[s] = t["off"] + t["split"]             # no training target looks into the validation part
        mask = np.zeros(self.S, bool)
        mask[ended] = True
        mask, start = self._dev(mask), self._dev(self.start)
        self.hist.reset(mask)
        for j in range(self.warm):
            self.hist.update(start + j, mask)
        self.next[ended] = self.start[ended] + self.warm

    def step(self):
        """Advance every stream to its next decision. Returns (window [S], usable [S], known_end [S])."""
        self._refill()
        for j in range(self.decide_every):
            self.hist.update(self._dev(self.next + j), self._dev(self.next + j < self.stop))
        new = np.minimum(self.next + self.decide_every, self.stop)
        usable = (new > self.next) & (new - self.start > self.warm)
        self.next = new
        return self._dev(new - 1), self._dev(usable), self._dev(self.known_end)


def validation_plan(table, warm=512, step=16, chunk=500):
    """Decisions in the validation part of each trace, every `step` windows, in chunks that run as parallel streams."""
    plan = []
    for t in table.traces:
        first = (t["split"] + step) // step * step - 1
        decisions = np.arange(first, t["n"], step)
        lead = first - max(0, t["split"] - warm) if len(decisions) else 0
        for c in range(0, len(decisions), chunk):
            ts = decisions[c:c + chunk]
            plan.append(dict(name=t["name"], start=t["off"] + max(0, ts[0] - lead), decisions=t["off"] + ts,
                             end=t["off"] + t["n"]))
    return sorted(plan, key=lambda p: -len(p["decisions"]))


@torch.no_grad()
def validate(net, table, plan, loss_fn, step=16):
    """{trace name: (loss sums [4], counts [4])} over the validation plan."""
    dev, S = table.device, len(plan)
    hist = StreamHistories(table, S, net.config["topic_half_lives"])
    hist.set_alpha(net.pair_alpha())
    n_dec = np.array([len(p["decisions"]) for p in plan])
    at = torch.from_numpy(np.stack([np.pad(p["decisions"], (0, n_dec[0] - len(p["decisions"])), "edge")
                                    for p in plan])).to(dev)
    start = torch.tensor([p["start"] for p in plan], device=dev)
    end = torch.tensor([p["end"] for p in plan], device=dev)
    left = torch.from_numpy(n_dec).to(dev)
    for j in range(int((at[:, 0] - start).max()) + 1):
        hist.update(start + j, start + j <= at[:, 0])
    out = {p["name"]: (np.zeros(4), np.zeros(4)) for p in plan}
    for k in range(int(n_dec[0])):
        if k:
            for j in range(step):
                hist.update(at[:, k - 1] + 1 + j, k < left)
        n = int((n_dec > k).sum())                                # the streams still running come first
        t = at[:n, k]
        y, valid = table.targets(t, end[:n])
        logits = net(hist.features()[:n], table.context(t), table.shared_inputs(t, hist.topic_shift[:n]))
        for i in range(n):
            total, count = loss_fn(logits[i:i + 1], y[i:i + 1], valid[i:i + 1])
            sums = out[plan[i]["name"]]
            sums[0][:] += total.double().cpu().numpy()
            sums[1][:] += count.double().cpu().numpy()
    return out
