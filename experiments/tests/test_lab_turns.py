"""lab_turns.py: the coin gives a quarter of the turns, whole turns at a time, and the reader can say each thing."""
import numpy as np

from experiments import lab_turns as T


class _Way:
    def __init__(self): self.past, self.seen = self, 0
    def _fresh(self): pass
    def add(self, o, u): self.seen += 1
    def act(self, o): self.seen += 1; return np.ones(8)


class _B:
    def act(self, o): return np.zeros(8)


def test_the_wheel_changes_hands_by_whole_turns():
    w = T.Shared(_B(), _Way(), 32, np.random.default_rng(0))
    who = np.array([w.act(None)[0] for _ in range(32 * 400)]).reshape(400, 32)
    assert (who.std(1) == 0).all() and .19 < who.mean() < .31 and w.way.seen == who.size and w.drove == who.sum()


def _rows(t32, t128):
    old = {(1, s, "W"): dict(brain=1, seed=s, of="W", arm="WB", end="energy") for s in range(15)}
    n = dict(T32=t32, T128=t128, X128=0)
    return [dict(brain=1, seed=s, of="W", arm=a, coin=c, n=100, dry=0, drove=25, end="ate" if s < n[a] else "energy") for s in range(15) for a in T.ARMS for c in range(T.COINS)], old


def test_the_reader():
    r = T.read(*_rows(2, 10))
    assert r["turns"] == "LONGER" and r["rescues"] == dict(T32=False, T128=True)
    assert T.read(*_rows(8, 9))["turns"] == "SHORT IS ENOUGH"
    r = T.read(*_rows(2, 3))
    assert r["turns"] == "CANNOT TELL" and not any(r["rescues"].values())
