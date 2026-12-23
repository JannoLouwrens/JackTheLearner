"""The toy behind "no room of this kind pays for planning": it must be able to show a gain, and its planner must not be the limit.

    PYTHONPATH=. nice -n 19 /data/venvs/jack-std/bin/python tests/test_venue_planning_toy.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from experiments import stage2_venue_planner as L      # noqa: E402
from experiments import venue_planning_toy as T        # noqa: E402


def lay(n, side, s):
    h = side / 2 - 1.0
    return np.random.RandomState(9000 + s).uniform(-h, h, (n, 2))


def plan(xy, w, rg, depth=5, n=8000):
    return max(T.live(T.Plan(xy, w, rg, g, T.SPEED, depth), xy, w, rg, n=n, hold=True)[0] for g in T.GAMMAS)


def rich(n, worth, slow):
    w, rg = np.ones(n), np.full(n, T.REGROW)
    w[0], rg[0] = worth, T.REGROW * slow
    return w, rg


def test_same_first_choice_as_the_planner_that_flew():
    r = np.random.RandomState(0)
    for _ in range(40):
        xy, me, up = r.uniform(-8, 8, (3, 2)), r.uniform(-8, 8, 2), r.uniform(-200, 250, 3).clip(0)
        a = L.best_first(me, xy, list(up), T.REGROW, T.SPEED)
        b = T.Plan(xy, *rich(3, 1, 1), 0.995, T.SPEED)(np.linalg.norm(xy - me, axis=1) / T.SPEED, up, None)
        assert a == b


def test_known_positive_some_layout_beats_every_rule():
    w, rg = rich(5, 3, 1)
    best = max(T.live(f, lay(5, 27, 12), w, rg, n=8000)[0] for f in T.RULES.values())
    assert plan(lay(5, 27, 12), w, rg) >= 1.25 * best


def test_looking_further_ahead_adds_nothing():
    for n, side, worth, slow, deep in ((3, 18, 3, 1, 7), (3, 27, 6, 3, 7), (5, 18, 3, 1, 6)):
        w, rg = rich(n, worth, slow)
        a, b = (sum(plan(lay(n, side, s), w, rg, d, 4000) for s in range(3)) for d in (5, deep))
        assert b <= 1.02 * a, (n, side, a, b)


def test_supply_bounds_every_score():
    """One food beside him: a meal per regrowth and no more, whoever eats."""
    xy, w, rg = np.zeros((1, 2)), np.ones(1), np.full(1, T.REGROW)
    for f in T.RULES.values():
        assert T.live(f, xy, w, rg, n=5020)[1] in (20, 21)
    assert T.live(T.Plan(xy, w, rg, 0.995, T.SPEED), xy, w, rg, n=5020, hold=True)[1] in (20, 21)


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f()
            print("ok", k)
