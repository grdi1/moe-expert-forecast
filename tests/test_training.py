import numpy as np
import pytest

torch = pytest.importorskip("torch")

from expert_forecast.data import StreamHistories, TraceTable, TrainingStreams, validate, validation_plan  # noqa: E402
from expert_forecast.export import to_model_file  # noqa: E402
from expert_forecast.forecaster import Forecaster  # noqa: E402
from expert_forecast.modelfile import write_model  # noqa: E402
from expert_forecast.net import ForecastNet, range_losses  # noqa: E402
from expert_forecast.ranges import RANGE_LEN, used_in_ranges  # noqa: E402
from expert_forecast.synthetic import make_trace  # noqa: E402


def small_net(seed=0):
    torch.manual_seed(seed)
    net = ForecastNet(4, 32, 32, embed_dim=8, width=16)
    with torch.no_grad():                                          # switch every part on, so none can be missing
        for p in (net.film_c2.weight, net.film_c2.bias, net.mlp[0].weight):
            p.normal_(0, 0.3)
        net.theta.add_(0.3 * torch.randn_like(net.theta))
    return net


@pytest.fixture(scope="module")
def world():
    trace = make_trace(1500)
    trace.has_hidden[40:45] = False
    rank_log = np.random.default_rng(0).random(trace.n_pairs).astype(np.float32)
    return trace, rank_log


@pytest.mark.parametrize("on_host", [False, True])
def test_batched_path_equals_the_numpy_forecaster(world, tmp_path, on_host):
    """Histories, shared inputs, network and file format: training and deployment must compute the same thing."""
    trace, rank_log = world
    net = small_net()
    write_model(tmp_path / "m", to_model_file(net.config, net.state_dict(), rank_log))
    table = TraceTable([("a", trace, 0, 700, 600), ("b", trace, 700, 1500, 1400)], rank_log, on_host=on_host)
    hist = StreamHistories(table, 2, net.config["topic_half_lives"])
    hist.set_alpha(net.pair_alpha())
    singles = [Forecaster.load(tmp_path / "m") for _ in range(2)]
    offsets = [0, 700]
    for i in range(120):
        hist.update(torch.tensor(offsets) + i, torch.tensor([True, True]))
        for s, f in enumerate(singles):
            w = trace.window(offsets[s] + i)
            w.new_request = w.new_request or i == 0
            f.update(w)
        if i % 20 == 19 or 38 < i < 47:
            t = torch.tensor(offsets) + i
            with torch.no_grad():
                batch = net(hist.features(), table.context(t), table.shared_inputs(t, hist.topic_shift)).numpy()
            for s, f in enumerate(singles):
                np.testing.assert_allclose(batch[s], f.logits(), atol=2e-4)


def test_targets_equal_a_direct_count_and_stop_at_the_known_end(world):
    trace, rank_log = world
    table = TraceTable([("a", trace, 0, 700, 600), ("b", trace, 700, 1500, 700)], rank_log)
    t, end = torch.tensor([100, 540, 1300, 1499]), torch.tensor([600, 600, 1400, 1500])
    y, valid = table.targets(t, end)
    for s in range(4):
        counts, complete = used_in_ranges(trace.ptr, trace.ids, int(t[s]), trace.n_pairs, int(end[s]))
        assert valid[s].tolist() == complete.tolist()
        np.testing.assert_allclose(y[s].numpy(), np.where(complete, counts / RANGE_LEN, 0), atol=1e-6)


def test_gradient_reaches_the_half_lives(world):
    """The tracked d(ema)/d(alpha) must agree with a finite difference through the whole history."""
    trace, rank_log = world
    table = TraceTable([("a", trace, 0, 700, 600)], rank_log)
    net = small_net().double()

    def loss(net, grad):
        hist = StreamHistories(table, 1, net.config["topic_half_lives"], track_grad=True)
        hist.ema, hist.ema_grad = hist.ema.double(), hist.ema_grad.double()
        hist.set_alpha(net.pair_alpha())
        for i in range(60):
            hist.update(torch.tensor([i]), torch.tensor([True]))
        t = torch.tensor([59])
        h = hist.features().double()
        h[..., :5] = hist.ema
        logits = net(h, table.context(t).double(), table.shared_inputs(t, hist.topic_shift).double(),
                     hist.ema_grad if grad else None)
        y, valid = table.targets(t, torch.tensor([600]))
        total, count = range_losses(logits, y.double(), valid)
        return (total / count).sum()

    loss(net, True).backward()
    where, eps = (2, 1), 1e-4
    with torch.no_grad():
        net.theta[where] += eps
        up = loss(net, False)
        net.theta[where] -= 2 * eps
        down = loss(net, False)
    assert net.theta.grad[where] != 0
    assert float(net.theta.grad[where]) == pytest.approx(float((up - down) / (2 * eps)), rel=1e-3)


def test_streams_stay_inside_the_training_part(world):
    trace, rank_log = world
    big = make_trace(3000, seed=1)
    table = TraceTable([("a", trace, 0, 1500, 1200), ("b", big, 0, 3000, 2700)], rank_log)
    net = small_net()
    hist = StreamHistories(table, 4, net.config["topic_half_lives"])
    hist.set_alpha(net.pair_alpha())
    streams = TrainingStreams(table, 4, hist, warm=16, floor=(["a"], 0.6))
    assert streams.p.tolist() == pytest.approx([0.6, 0.4])
    for _ in range(300):
        t, usable, known_end = streams.step()
        off = torch.where(t < 1500, 0, 1500)
        assert ((t - off) < torch.where(t < 1500, 1200, 2700)).all() and (known_end > t).all() and usable.any()


def test_validation_in_chunks_covers_every_decision_once(world):
    trace, rank_log = world
    table = TraceTable([("a", trace, 0, 1500, 1200)], rank_log)
    whole, chunks = (validation_plan(table, warm=64, chunk=c) for c in (500, 5))
    a, b = (np.sort(np.concatenate([p["decisions"] for p in plan])) for plan in (whole, chunks))
    assert np.array_equal(a, b) and a[0] >= 1200 and len(chunks) == 4
    total, count = validate(small_net(), table, chunks, range_losses)["a"]
    assert (count[:3] > 0).all() and np.isfinite(total).all()
