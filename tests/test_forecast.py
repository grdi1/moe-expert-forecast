import os
import struct

import numpy as np
import pytest

from expert_forecast import recording
from expert_forecast.cache import ExpertCache, FixedPolicy, ForecastPolicy, PerfectForecast, UsagePolicy, replay
from expert_forecast.controller import card_groups, choose_swaps, layer_groups
from expert_forecast.forecaster import Forecaster
from expert_forecast.modelfile import read_model, write_model
from expert_forecast.ranges import RANGE_LEN, used_in_ranges
from expert_forecast.simulate import MODEL, SAMPLE
from expert_forecast.synthetic import make_trace, popularity
from expert_forecast.trace import Trace


def test_ranges_count_windows_and_mark_cut_off_ones():
    ptr, ids = np.arange(101), np.tile([3, 5], 50)                # pair 3 in even windows, pair 5 in odd ones
    counts, complete = used_in_ranges(ptr, ids, 9, 8)
    assert counts[3].tolist() == [1, 1, 6, 24] and counts[5].tolist() == [0, 2, 6, 24] and complete.all()
    counts, complete = used_in_ranges(ptr, ids, 60, 8)
    assert complete.tolist() == [True, True, True, False]
    _, complete = used_in_ranges(ptr, ids, 9, 8, end=26)
    assert complete.tolist() == [True, True, True, False]


def test_swaps_take_the_best_gains_first_and_stop_at_the_threshold():
    value = np.array([5.0, 1.0, 4.0, 2.0, 9.0, 0.0])
    resident = np.array([False, True, False, True, False, True])
    swap_in, swap_out = choose_swaps(value, resident, [(0, 6)], theta_ms=0.0, budget=9)
    assert list(zip(swap_in, swap_out)) == [(4, 5), (0, 1), (2, 3)]
    swap_in, _ = choose_swaps(value, resident, [(0, 6)], theta_ms=3.0, budget=9)
    assert swap_in.tolist() == [4, 0]
    swap_in, swap_out = choose_swaps(value, resident, layer_groups(3, 2), theta_ms=0.0, budget=2)
    assert list(zip(swap_in, swap_out)) == [(4, 5), (0, 1)]


def test_cache_keeps_its_size_and_new_experts_arrive_one_window_later():
    trace = make_trace(300)
    cards = [(0, 2, 20), (2, 4, 20)]
    cache = ExpertCache(4, 32, cards, popularity(trace), every=1)
    policy = UsagePolicy(4, 32, budget=5)
    for i in range(300):
        policy.observe(trace.window(i))
        n = cache.boundary(policy)
        arriving = 0 if cache.landing is None else len(cache.landing[1])
        assert arriving == n and cache.resident.sum() + arriving == 40
        assert cache.resident[:64].sum() <= 20 and cache.resident[64:].sum() <= 20
        if n:
            assert not cache.resident[cache.landing[1]].any()


def test_a_perfect_forecast_beats_counting_and_counting_beats_nothing():
    trace = make_trace(2000)
    cards, rank = [(0, 2, 20), (2, 4, 20)], popularity(trace)
    perfect = ForecastPolicy(PerfectForecast(trace), card_groups(cards, 32), 0.0, 0.0, 0.1, budget=8, near=1.0)
    misses = [replay(trace, ExpertCache(4, 32, cards, rank), p, start=100).misses
              for p in (perfect, UsagePolicy(4, 32, budget=8), FixedPolicy())]
    assert misses[0] < misses[1] < misses[2]


def test_trace_files_and_selection(tmp_path):
    trace = make_trace(200)
    for name in ("t.npz", "t"):
        trace.save(str(tmp_path / name))
        again = Trace.load(tmp_path / name)
        for i in (0, 57, 199):
            a, b = trace.window(i), again.window(i)
            assert np.array_equal(a.used, b.used) and np.array_equal(a.hidden, b.hidden) and a.rows == b.rows
    part = trace.select([(10, 20), (50, 80)])
    assert part.n_windows == 40 and part.window(10).new_request and np.array_equal(part.window(12).used,
                                                                                   trace.window(52).used)


def test_recording_is_read_back(tmp_path):
    """Write the engine's three files by hand, with one abandoned pass and a torn last record."""
    rng = np.random.default_rng(0)
    L, k, dim, top = 3, 2, 4, 2
    rows = [2, 1, 3, 2]
    blocks = [rng.integers(0, 16, (L, r, k)) for r in rows]
    hidden = rng.standard_normal((4, dim)).astype(np.float16)
    path = str(tmp_path / "r")
    with open(path, "wb") as f:
        for i, b in enumerate(blocks):
            for block in ([rng.integers(0, 16, (L, 5, k))] if i == 2 else []) + [b]:
                for layer in range(L):
                    for row in block[layer]:
                        f.write(struct.pack("<ii", layer, k) + row.astype("<i4").tobytes() + bytes(4 * k))
    with open(path + ".windows", "wb") as f:
        f.write(b"SECCWIDX" + struct.pack("<iii", 1, 4, L))
        for i, r in enumerate(rows):
            f.write(struct.pack("<qqiiqq", i, 100 * (i == 3) + i, r, 1, 0, 0) + bytes(8 * r + 8 * (r - 1)))
        f.write(b"torn")
    with open(path + ".hidden", "wb") as f:
        f.write(b"SECCHID1" + struct.pack("<6i", 1, L, 16, dim, dim, top))
        for i in (0, 1, 3):
            f.write(struct.pack("<qi", i, rows[i]) + hidden[i].tobytes())
            for j in range(rows[i]):
                f.write(struct.pack("<iBB", 7, 1, j % 2) + bytes(2 * dim * (j % 2)) + bytes(4 * L * top))
    t = recording.convert(path, n_expert=16)
    assert t.n_windows == 4 and t.new_request.tolist() == [True, False, False, True]
    assert t.has_hidden.tolist() == [True, True, False, True] and np.array_equal(t.window(3).hidden, hidden[3])
    for i, b in enumerate(blocks):
        want = np.unique(b + 16 * np.arange(L)[:, None, None], return_counts=True)
        assert np.array_equal(t.window(i).used, want[0]) and np.array_equal(t.window(i).counts, want[1])


@pytest.mark.skipif(not os.path.exists(MODEL), reason="trained model not present")
def test_trained_model_loads_forecasts_and_survives_a_round_trip(tmp_path):
    model = read_model(MODEL)
    write_model(tmp_path / "again", model)
    assert (tmp_path / "again").read_bytes() == open(MODEL, "rb").read()
    damaged = bytearray((tmp_path / "again").read_bytes())
    damaged[-1] ^= 1
    (tmp_path / "damaged").write_bytes(damaged)
    with pytest.raises(ValueError, match="damaged"):
        read_model(tmp_path / "damaged")


@pytest.mark.skipif(not (os.path.exists(MODEL) and os.path.exists(SAMPLE)), reason="model or sample not present")
def test_trained_model_ranks_the_experts_of_a_real_trace():
    trace, forecaster = Trace.load(SAMPLE), Forecaster.load(MODEL)
    for i in range(200):
        forecaster.update(trace.window(i))
    forecast = forecaster.forecast()
    assert forecast.shape == (trace.n_pairs, 4) and (forecast >= 0).all() and (forecast <= RANGE_LEN).all()
    truth, _ = used_in_ranges(trace.ptr, trace.ids, 199, trace.n_pairs)
    top = np.argsort(-forecast[:, 2])[:1000]                      # the 1000 pairs forecast for R3
    assert truth[top, 2].mean() > 5 * truth[:, 2].mean()
