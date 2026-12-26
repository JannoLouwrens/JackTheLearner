"""experiments/hungry_world.py: food balances, dice agree with the steady flow, the plan is the best one, the known answers come out.

    PYTHONPATH=. nice -n 19 /data/venvs/jack-std/bin/python tests/test_hungry_world.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from experiments.hungry_world import World, fit_stuck, matters, yoshida   # noqa: E402


def dice(w, go, T, seed=0, herd=2000):
    """The same rules written again, one herd of one-need lives, plain dice. -> deaths, meals per step, share walking."""
    rng = np.random.default_rng(seed)
    low = int(np.flatnonzero(w.birth)[0])
    born = lambda k: rng.integers(low, w.g + 1, k)
    e, stuck, dead, meals, walks = born(herd), np.zeros(herd, bool), 0, 0, 0
    hit = w.acts[1][2][0]
    for _ in range(T):
        walk = go[e + stuck * w.K] > 0
        walks += walk.sum()
        e = e - np.where(walk, w.burn, 1)
        fed = walk & ~stuck & (rng.random(herd) < hit)
        gone = e <= 0
        fed &= ~gone
        meals += fed.sum()
        e = e + fed * w.meal
        if w.room is None:
            e = np.minimum(e, w.g)
        gone |= e > w.top
        stuck = np.where(stuck, rng.random(herd) >= w.p_out, walk & (rng.random(herd) < w.p_stuck))
        dead += gone.sum()
        e, stuck = np.where(gone, born(herd), e), stuck & ~gone
    return dead / herd / T, meals / herd / T, walks / herd / T


def test_dice_agree():
    for kw, pay in ((dict(stuck=3e-4), "flat"), (dict(stuck=3e-4, room=0.5, burn=2), "need"), (dict(stuck=3e-4, room=0.5), "flat")):
        w = World(**kw)
        go = w.plan(pay)[0]
        r, (d, m, k) = w.lives(go), dice(w, go, 4000)
        d, m = d * 1e5 / w.u, m * 1e3 / w.u
        n = d * w.u / 1e5 * 2000 * 4000                      # deaths counted
        assert r["settled"] and abs(d - r["dead"]) < 5 * r["dead"] / np.sqrt(max(n, 1)) + 0.01 * r["dead"], (kw, pay, d, r)
        assert abs(m - r["meals_1k"]) < 0.02 * r["meals_1k"] and abs(k - r["walks"]) < 0.01, (kw, pay, m, k, r)


def test_food_balances():
    """Where nothing spills and nobody dies, what is eaten is what is burned."""
    w = yoshida(100)
    r = w.lives(w.plan("need")[0])
    assert r["dead"] < 1e-3 and abs(r["meals_1k"] * 0.1 - 0.15) < 0.001, r


def test_no_simple_plan_beats_it():
    w = World(room=0.5, burn=2, stuck=2e-4)
    for pay in ("flat", "absorbed", "need"):
        go, V = w.plan(pay)
        A = w.build(pay)
        for below in range(0, w.top + 1, 15):
            rule = np.tile((np.arange(w.n) < below).astype(int), 2)
            v = np.zeros(2 * w.K)
            for _ in range(200):
                v = np.choose(rule, [a[1] + w.gamma * (a[0] @ v) for a in A])
            assert (v <= V + 1e-3).all(), (pay, below, (v - V).max())


def test_two_needs_are_two():
    """The fed need rises, the other falls; and swapping the two names changes nothing."""
    w = World(needs=2, room=1.0, stuck=2e-4)
    V = w.plan("need")[1][:w.K].reshape(w.n, w.n)
    assert np.allclose(V, V.T, atol=1e-5)
    A = w.build("flat")
    i = 50 * w.n + 80
    got = {(j // w.n, j % w.n) for j in A[1][0][i].indices if j < w.K}
    assert got == {(49, 79), (80, 79), (49, 110)}, got


def test_known_answers():
    for find in (50, 100):
        w = yoshida(find)
        flat, need = (w.lives(w.plan(p)[0]) for p in ("flat", "need"))
        assert flat["over"] > 100 * flat["hunger"] and 1e5 / flat["dead"] < 5000 and need["dead"] * 5 < flat["dead"], (flat, need)


def test_today_is_a_no_and_the_rule_can_say_yes():
    w = World(stuck=fit_stuck(2000.))
    flat, need = (w.lives(w.plan(p)[0]) for p in ("flat", "need"))
    assert abs(flat["dead"] - 2.27) < 0.02, flat
    ok = lambda d, k=1.0: dict(dead=d, walks=k)
    assert matters(ok(9), ok(1)) == (True, "need alone lives longer") and matters(ok(1), ok(9))[1].startswith("flat")
    assert not matters(ok(.4), ok(0))[0] and not matters(ok(2), ok(2.5))[0] and not matters(ok(90), ok(9))[0] and not matters(ok(9), ok(1, .05))[0]


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f()
            print("PASS", k, flush=True)
