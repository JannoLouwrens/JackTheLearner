"""lab_own_way.py: the lessons are true, a net learns them, the twin's do not teach, the judge can say no."""
import math

import numpy as np

from experiments import lab_own_way as W


def _past(n=1500, seed=0, spin=0.0):
    """A body whose speed is its push, turning by `spin` a decision in an empty room (turns planted: no eye here)."""
    P, g = W.Past(), np.random.default_rng(seed)
    u = np.zeros(2)
    for t in range(n):
        if t % 12 == 0:
            a = g.uniform(0, 2 * math.pi)
            u = np.array([math.cos(a), math.sin(a)])
        P.look.append(np.zeros(80, np.float32)); P.v.append(tuple(u)); P.turn.append(spin); P.push.append(u.astype(np.float32)); P.life.append(0)
    return P


def test_the_place_is_felt_right():
    P = _past(60)
    P.v, P.turn = [(1.0, 0.0)] * 60, [math.pi / 20] * 60                       # a circle: forward 1 m/s, 9 degrees a decision
    way, yaw, life, n = P.lessons()
    g = W.spin2(way[20] - way[0], -yaw[0])                                       # half a turn on: the far side of the circle
    r = 1.0 * W.DT / (math.pi / 20)
    assert abs(g[0]) < .1 and abs(g[1] - 2 * r) < .1


def test_he_learns_to_push_at_it_and_the_twin_does_not():
    said = {}
    for wrong in (False, True):
        r = []
        for s in (3, 4, 5):
            w = W.Way(s, wrong)
            for _ in range(4):
                w.learn(_past(seed=s))
            o = np.zeros(122)
            r += [w.push(o, 2.0 * np.array([math.cos(a), math.sin(a)])) @ [math.cos(a), math.sin(a)] for a in W.AZ]
        said[wrong] = np.mean(r)
    assert said[False] > .65 and abs(said[True]) < .3, said


def test_the_judge():
    m = dict(O=[20] * 8, X=[8] * 8, H=[20] * 8, R=[7] * 8)
    assert W.judge(m)["says"] == "ALIVE"
    assert W.judge(dict(m, X=[20] * 8))["says"] == "DEAD"
    assert W.judge(dict(m, R=[15] * 8))["says"] == "VOID"
    assert W.judge(dict(m, X=[21, 21] + [8] * 6))["says"] == "THIN"
