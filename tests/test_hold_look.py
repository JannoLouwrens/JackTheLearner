"""J73 (1): the held hand rule and its reader. Run: /data/venvs/jack-std/bin/python tests/test_hold_look.py"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from experiments import hold_look as L
from experiments.j24_bins_forager import BinsForager


def test_held():
    looks = np.random.default_rng(0).random((200, 122)) * (np.random.default_rng(1).random((200, 1)) < .7)
    plain = BinsForager(5)
    free = [plain.act(o) for o in looks]
    for h in L.HOLDS:
        F = L.Held(BinsForager(5), h)
        got = [F.act(o) for o in looks]
        assert all(np.array_equal(g, free[i - i % h]) for i, g in enumerate(got)), h
    F = L.Held(BinsForager(5), 4)
    F.act(looks[0]), F.act(looks[1])
    F.new_life()
    G = BinsForager(5)
    G.act(looks[0]), G.act(looks[1])
    G.new_life()
    assert np.array_equal(F.act(looks[2]), G.act(looks[2])), "a new life starts a new hold"


def table(meals, starved=None):
    starved = starved or {}
    return [dict(hold=h, world=w, n=L.N, meals=meals[h], starved=starved.get(h, 0), deaths=0) for h in L.HOLDS for w in L.WORLDS]


def test_read():
    m = {1: 20, 2: 19, 4: 16, 8: 12, 16: 5}
    r = L.read(table(m))
    assert r["K"] == 4 and r["twin_16_loses"]
    assert L.read(table({**m, 4: 15}))["K"] == 2
    assert L.read(table(m, {4: 1}))["K"] == 2, "starving more is not kept"
    assert L.read(table({1: 20, 2: 10, 4: 10, 8: 1, 16: 16}))["K"] is None
    assert not L.read(table({1: 20, 2: 10, 4: 10, 8: 1, 16: 16}))["twin_16_loses"]
    for bad in (table(m)[1:], table(m) + table(m)[:1]):
        try:
            L.read(bad)
        except ValueError:
            continue
        raise AssertionError("a wrong set of cells was read")


def test_read2():
    t = lambda m: [dict(hold=h, world=w, n=L.N, meals=m[h], starved=0) for h in L.HOLDS2 for w in L.WORLDS2]
    assert L.read2(t({1: 20, 32: 15, 64: 3}))["X_32_stands"] and not L.read2(t({1: 20, 32: 16, 64: 3}))["X_32_stands"]


if __name__ == "__main__":
    test_held(), test_read(), test_read2()
    print("PASS test_hold_look")
