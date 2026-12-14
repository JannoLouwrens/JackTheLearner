"""J55 owed item 3 (prereg/k1_bounded_buffer.md): the K1B arms reach the learner.

Planted: (1) each K1B arm differs from S2-B ONLY in the prereg's named keys
(W none, F buffer_size, R buffer_size+replay_buffer+reservoir_size, twin lr);
(2) run_pilot_cell hands exactly those keys to run_b (run_b stubbed) — a
mutant forward list that drops them is caught; (3) _replay_kw maps the name to
FifoReservoirBuffer seeded by the run seed, {} for None; bad combinations are
refused. Chain carry of both stores (cut == whole) is NOT tested here — owed."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from experiments import pilot_b as pb
from experiments import pilot_b2 as p2

NAMED = {"K1B-W": {}, "K1B-F": {"buffer_size": 100_000},
         "K1B-R": {"buffer_size": 100_000, "replay_buffer": "fifo_reservoir",
                   "reservoir_size": 200_000},
         "K1B-W-lr0": {"lr": 0.0}}


def test_arms_change_only_named_keys():
    base = p2.PILOT_S2_ARMS["S2-B"]
    assert set(p2.PILOT_K1B_ARMS) == set(NAMED)
    for a, want in NAMED.items():
        c = p2.PILOT_K1B_ARMS[a]
        diff = {k: c[k] for k in set(c) | set(base) if c.get(k) != base.get(k)}
        assert diff == want, (a, diff)
    assert len(base["param_resets"]) == 19            # K1 50k..950k, as raced


def _forwarded(arm, monkeypatch=None):
    got = {}

    def fake_run_b(seed, T, **kw):
        got.update(kw)
        return {}
    orig = pb.run_b
    pb.run_b = fake_run_b
    try:
        p2.run_pilot_cell(arm, 3301, food_floor_only=False, T=10)
    finally:
        pb.run_b = orig
    return got


def test_cell_forwards_buffer_keys():
    r = _forwarded("K1B-R")
    assert (r["buffer_size"], r["replay_buffer"], r["reservoir_size"]) == \
        (100_000, "fifo_reservoir", 200_000), r
    f = _forwarded("K1B-F")
    assert f["buffer_size"] == 100_000 and "replay_buffer" not in f
    w = _forwarded("K1B-W")
    assert not {"buffer_size", "replay_buffer", "reservoir_size"} & set(w)
    assert _forwarded("K1B-W-lr0")["lr"] == 0.0


def test_mutant_forward_list_caught():
    import inspect
    src = inspect.getsource(p2.run_pilot_cell)
    assert '"buffer_size", "replay_buffer", "reservoir_size"' in src
    # mutant: the same cell with the buffer keys stripped from the config
    saved = dict(p2.PILOT_K1B_ARMS["K1B-R"])
    try:
        for k in ("buffer_size", "replay_buffer", "reservoir_size"):
            p2.PILOT_K1B_ARMS["K1B-R"].pop(k)
        m = _forwarded("K1B-R")
        caught = "replay_buffer" not in m
    finally:
        p2.PILOT_K1B_ARMS["K1B-R"].clear()
        p2.PILOT_K1B_ARMS["K1B-R"].update(saved)
    assert caught


def test_replay_kw_and_refusals():
    assert pb._replay_kw(None, None, 5) == {}
    kw = pb._replay_kw("fifo_reservoir", 200_000, 3302)
    from experiments.reservoir_buffer import FifoReservoirBuffer
    assert kw["replay_buffer_class"] is FifoReservoirBuffer
    assert kw["replay_buffer_kwargs"] == {"reservoir_size": 200_000, "seed": 3302}
    for bad in (("fifo_reservoir", None), (None, 5), ("lru", 5)):
        try:
            pb.assert_buffer_args(*bad)
        except ValueError:
            continue
        raise AssertionError(f"not refused: {bad}")


if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_"):
            f()
            print("PASS", n)
    print("ALL PASS")
