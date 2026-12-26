"""prereg/keep_swap.md: the five stores hold and draw what the page says; the judge can say each thing.

    PYTHONPATH=. nice -n 19 /data/venvs/jack-std/bin/python tests/test_keep_swap.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from gymnasium.spaces import Box                                    # noqa: E402
from stable_baselines3.common.buffers import ReplayBuffer           # noqa: E402

from experiments.forge import keep_swap as K                        # noqa: E402

BOX, SMALL = Box(-1e9, 1e9, (1,), np.float32), dict(lived=4500, keep=3000, run=10, fifo=1000, cycle=500)


def add(b, i):
    x = np.full((1, 1), i, np.float32)
    b.add(x, x + 1, x, np.full(1, i, np.float32), np.zeros(1), [{"TimeLimit.truncated": False}])


def life(n=4700):
    b = ReplayBuffer(6000, BOX, BOX, "cpu")
    for i in range(n):
        add(b, i)
    return b


SRC = life()
STORES = {a: K.store(a, SRC, 1461, **SMALL) for a in K.ARMS}


def drawn(b, n=60_000, seed=1):
    np.random.seed(seed)
    s = b.sample(n)
    o = s.observations.numpy()[:, 0]
    assert (s.next_observations.numpy()[:, 0] == o + 1).all() and (s.actions.numpy()[:, 0] == o).all() and (s.rewards.numpy()[:, 0] == o).all(), \
        "a row came back with another row's parts"
    return o


def test_what_each_store_holds():
    old = {a: STORES[a].old.observations[:, 0, 0].astype(int) for a in ("ALL", "EVEN", "RUNS")}
    assert (old["ALL"] == np.arange(4500)).all()
    follow = {}
    for a in ("EVEN", "RUNS"):
        assert len(set(old[a])) == 3000 and old[a].max() < 4500, a
        thirds = np.histogram(old[a], 3, (0, 4500))[0] / 3000
        assert (abs(thirds - 1 / 3) < 0.06).all(), (a, thirds)
        follow[a] = np.isin(old[a] + 1, old[a]).mean()
    assert follow["RUNS"] > 0.95 and 0.6 < follow["EVEN"] < 0.73, follow
    for a, n in (("K1R", 2000), ("HALF", 4500)):
        b = STORES[a]
        assert sorted(b.observations[:, 0, 0]) == list(range(3500, 4500)) and b.res_filled == n and b.n_seen == 4500
        assert len(set(b.reservoir.observations[:n, 0, 0])) == n


def test_no_row_after_the_mark_leaks_in():
    assert all(drawn(b).max() < 4500 for b in STORES.values()), "the life's later rows are in a store"


def test_draws():
    recent = {a: (drawn(b) >= 3500).mean() for a, b in STORES.items()}
    assert all(abs(recent[a] - 1000 / 4500) < 0.02 for a in ("ALL", "EVEN", "RUNS")), recent
    assert all(abs(recent[a] - (0.5 + 0.5 * 1000 / 4500)) < 0.03 for a in ("K1R", "HALF")), recent


def test_new_rows_are_drawn_alike_and_kept():
    b = {a: K.store(a, SRC, 1461, **SMALL) for a in K.ARMS}
    for s in b.values():
        for i in range(10_000, 10_500):
            add(s, i)
    new = {a: (drawn(s) >= 10_000).mean() for a, s in b.items()}
    assert all(abs(new[a] - 0.1) < 0.006 for a in ("ALL", "EVEN", "RUNS")), new
    assert new["K1R"] > 0.25 and new["HALF"] > 0.25, new
    assert b["HALF"].res_filled == 5000 and b["K1R"].res_filled == 2000


def test_real_sizes_agree_with_the_buffers_they_copy():
    from experiments import pilot_b2 as p2
    k, w = p2.arm_cfg("R4-K1R"), p2.arm_cfg("R4-W50")
    assert (k["buffer_size"], k["reservoir_size"]) == (K.FIFO, K.KEEP - K.FIFO) and w["reservoir_size"] == K.LIVED + K.CYCLE
    marks = p2.arm_cfg("R3-BK1")["param_resets"]
    assert K.LIVED in marks and K.LIVED + K.CYCLE in marks and tuple(p2.R3_SEEDS) == K.SEEDS


def test_short_replay_refused():
    try:
        K.store("ALL", life(4400), 1, **SMALL)
    except SystemExit as e:
        assert "does not hold" in str(e)
    else:
        raise AssertionError("a short life was accepted")


def test_judge():
    n = np.random.default_rng(2).normal(0, 0.1, (5, 10))
    say = lambda *m: K.judge({a: 3.5 * x + n[i] for i, (a, x) in enumerate(zip(K.ARMS, m))})
    assert set(say(1, .5, 1, 1, 1)) == {"own", "gate", "gate_gap"} and not say(1, .5, 1, 1, 1)["gate"], "read without K1-R's loss coming back"
    j = say(1, .7, 1, .6, .7)
    assert [j[q]["says"] for q in ("ROWS", "CHAINS", "MIX")] == ["costs him", "helps him", "costs him"], j
    assert not K.judge({**{a: 3.5 + n[i] for i, a in enumerate(K.ARMS)}, "K1R": 5 + n[3]})["gate"], "K1-R above ALL opened the gate"
    own, r = K.own_rates(), {a: 3.5 * x + n[i] for i, (a, x) in enumerate(zip(K.ARMS, (1, .7, 1, .6, .7)))}
    assert len(own) == 10 and 3.3 < np.mean(own) < 3.5, own
    assert "ROWS" in K.judge(r, own) and "ROWS" not in K.judge({a: v - 1.2 for a, v in r.items()}, own), "a broken harness was read"
    j = say(1, 1, 1, .6, 1)
    assert all(j[q]["says"] == "not shown" for q in K.QUESTIONS), j


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f()
            print("ok", k, flush=True)
    print("ALL PASS")
