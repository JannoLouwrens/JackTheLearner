"""lab_own_choice.py: his lessons say which thing fed him, a net learns it from them and the twin's do not teach it, the judge can say no."""
import math

import numpy as np

from experiments import lab_own_choice as C


def _life(arm, n=3000, seed=0):
    """Planted: he stands still between a food (forward) and an obstacle (left), walks up to one, then the other. The food pays, unless he bears a fresh mark on it."""
    J, g = C.Jack(arm, seed), np.random.default_rng(seed)
    t = 0
    while t < n:
        to, fresh = int(g.integers(2)), bool(g.integers(2))                    # 0 the food, 1 the obstacle
        x = np.zeros(2)
        for s in range(20):
            step = np.array([[1.0, 0], [0, 1.0]])[to]
            look, mark = np.zeros((5, 16)), np.zeros(16)
            for kind, at in ((0, np.array([3.6, 0])), (2, np.array([0, 3.6]))):
                p = at - x
                b = round(math.atan2(p[1], p[0]) / (math.pi / 8)) % 16
                look[kind, b] = 1 - np.hypot(*p) / 8
                if kind == 0:
                    mark[b] = .95 if fresh else 0
            J.past.look.append(look.ravel().astype(np.float32)); J.past.v.append(tuple(step)); J.past.turn.append(0.0); J.past.push.append(step); J.past.life.append(0)
            J.marks.append(mark.astype(np.float32)); J.trip.append((0, 0, 0)); J.fed.append(s == 19 and to == 0 and not fresh)
            x = x + step * .2 * (s < 18)
        J.past.v[-20:] = [tuple(step)] * 18 + [(0.0, 0.0)] * 2
        J.past.v[-20] = (0.0, 0.0)
        J.n_life = 0
        J.past.life[-20:] = [t] * 20                                           # each walk is a stretch of its own
        t += 20
    return J


def _says(arm, seed=0):
    J = _life(arm, seed=seed)
    for _ in range(4):
        J.choice.learn(*J.lessons())
    look = np.zeros((3, 80), np.float32)
    look[:2, 0], look[2, 2 * 16 + 4] = .55, .55
    mark = np.zeros((3, 16), np.float32)
    mark[1, 0] = .95
    return J.choice.score(C.seen_as(look, np.zeros((3, 2)), mark, np.array([0, 0, 2]), np.array([0, 0, 4])))


def test_the_lessons_name_the_thing_that_fed_him():
    x, y = _life("M").lessons()
    k = x[:, :5].argmax(1)
    assert (y > 0).any() and (y[k == 2] == 0).all() and (y[x[:, -1] > .5] == 0).all()


def test_he_learns_what_pays_and_that_an_emptied_one_does_not():
    ripe, eaten, thing = _says("M")
    assert ripe > eaten + 2 and ripe > thing + 2


def test_the_twin_learns_no_such_thing():
    gap = [r - max(e, t) for r, e, t in (_says("S", s) for s in range(3))]
    assert max(gap) < 2, gap


def test_a_goal_is_kept_as_he_moves_and_turns():
    J = C.Jack("C", 0)
    J.what, J.goal = 0, np.array([4.0, 0.0])
    ring = np.zeros((5, 16))
    ring[0, 14] = 1 - 3.9 / 8                                                  # he turned 45 degrees left: it now stands to the right
    assert J.on_the_way(ring, math.pi / 4, np.array([.5, 0.0])) == 14
    assert J.on_the_way(np.zeros((5, 16)), 0.0, np.zeros(2)) is None


def test_the_judge():
    m = dict(C=[20] * 8, M=[25] * 8, S=[10] * 8, N=[8] * 8, O=[18] * 8)
    r = C.judge(m)
    assert r["says"] == "LEARNED" and r["better_than_our_rule"] and r["the_mark_helps"]
    assert C.judge(dict(m, S=[19] * 8))["says"] == "DEAD"
    assert C.judge(dict(m, N=[15] * 8))["says"] == "VOID"
    assert C.judge(dict(m, S=[21, 21] + [8] * 6))["says"] == "THIN"
