"""lab_slide.py: the reflex on planted walls, and its judge. Run: python tests/test_lab_slide.py (jack-std)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np

from experiments import lab_slide as L


class Push:
    def __init__(self, j):
        self.j = j

    def act(self, o):
        a = np.zeros(8, np.float32)
        a[6:8] = np.cos(self.j * L.PITCH), np.sin(self.j * L.PITCH)
        return a


def look(near=(), kind=3, v=0.0):
    o = np.zeros(122)
    for j in near:
        o[kind * 16 + j % 16] = .95
    o[L.FWD] = v
    return o


def way(a):
    return np.arctan2(a[7], a[6]) / L.PITCH


def test_ring_turns_along():
    L.RING[0] = np.eye(16, dtype=bool)[0]
    S = L.Slide(Push(1), "ring", 0)
    u = [way(S.act(look(v=.5))) for _ in range(10)]
    assert np.allclose(u, 3.5, atol=1e-5), u                       # the short way round, and it stays on it
    S = L.Slide(Push(8), "ring", 0)
    assert np.isclose(abs(way(S.act(look()))), 8)                    # pushing away from the block: left alone
    L.RING[0] = np.zeros(16, bool)


def test_rays_need_slow():
    S = L.Slide(Push(0), "rays", 0)
    assert abs(way(S.act(look([0], v=.5)))) < 1e-6                 # moving: a wall in sight is no block
    u = [way(S.act(look([0]))) for _ in range(5)]
    assert abs(u[0]) < 1e-6 and np.isclose(abs(u[-1]), 3.5, atol=1e-5), u
    S = L.Slide(Push(0), "rays", 0)
    u = [way(S.act(look())) for _ in range(5)]                     # nothing in the eye: the way he pushed is the block
    assert abs(u[-1]) >= 3.49, u


def test_food_never_blocks():
    L.RING[0] = np.eye(16, dtype=bool)[0]
    for s in ("rays", "ring"):
        S = L.Slide(Push(0), s, 0)
        o = look([0], kind=0)
        if s == "rays":
            o[3 * 16 + 5] = .95                                     # something else is near, off to the side
        S.act(o)
        assert not S.blocked(o[:80].reshape(5, 16))[0], s
    L.RING[0] = np.zeros(16, bool)


def test_corner_and_box():
    S = L.Slide(Push(1), "ring", 0)
    L.RING[0] = np.isin(np.arange(16), (0, 4))
    u = way(S.act(look())) % 16
    assert all(L.gap(j, u) >= L.CLEAR for j in (0, 4)), u
    L.RING[0] = np.ones(16, bool)
    assert np.isclose(way(L.Slide(Push(1), "ring", 0).act(look())), 1)
    L.RING[0] = np.zeros(16, bool)


def rows(fed):
    old = {(b, s, "W"): dict(end="energy", n=900, dry=100) for b in (1, 2) for s in range(12)}
    out = [dict(brain=b, seed=s, of=o, arm=a, end="ate" if i < fed[a] else "energy", n=900, dry=100, **{q: 0 for q in L.LOOKS})
           for i, (b, s, o) in enumerate(old) for a in L.WANT]
    return out, old


def test_judge_dry():
    f = {a: 0 for a in L.WANT}
    R, old = rows(dict(f, **{"B-rays": 14}))
    assert L.judge_dry(R, old)["stuck"] == "STUCK STARVES HIM"
    R, old = rows(dict(f, **{"B-rays": 14, "B-deal": 13}))
    assert L.judge_dry(R, old)["stuck"] == "BETWEEN"                # the twin feeds too: no yes
    R, old = rows(dict(f, **{"B-rays": 8}))
    assert L.judge_dry(R, old)["stuck"] == "NOT WHY"
    R, old = rows(dict(f, **{"B-none": 1}))
    assert L.judge_dry(R, old)["stuck"] == "VOID"
    for full, blind, says in ((14, 0, "TOO SOFT A PUSH"), (14, 13, "BETWEEN"), (14, 14, "NOT WHY"), (8, 0, "NOT WHY"), (11, 0, "BETWEEN")):
        R, old = rows(dict(f, **{"B-full": full, "B-blind": blind}))
        assert L.judge_dry(R, old)["soft"] == says, (full, blind)
    try:
        L.judge_dry(R[:-1], old)
        raise SystemExit("a missing life was read")
    except ValueError:
        pass


def test_judge_lives():
    m = dict(none=[10] * 8, rays=[13] * 8, ring=[14] * 7 + [13], deal=[10] * 8)
    v = L.judge_lives(m)
    assert v["pays"] == dict(rays=True, ring=True) and v["ring_over_rays"] == 7
    assert not L.judge_lives(dict(m, deal=[14] * 8))["pays"]["ring"]
    assert not L.judge_lives(dict(m, rays=[11] * 8))["pays"]["rays"]


def test_full_and_blind():
    class Soft(Push):
        def act(self, o):
            return super().act(o) * .5
    a = L.Slide(Soft(3), "full", 0).act(look())
    assert np.isclose(np.hypot(a[6], a[7]), 1) and np.isclose(way(a), 3) and np.isclose(np.hypot(*Soft(3).act(0)[6:8]), .5)
    S = L.Slide(Soft(3), "blind", 0)
    u = [round(float(way(S.act(look()))), 4) for _ in range(64)]
    assert len(set(u[:32])) == 1 == len(set(u[32:])) and u[0] != u[40]


def test_judge_whole():
    z = dict(none=[1] * 8, full=[1] * 8)
    assert L.judge_whole(dict(none=[5] * 8, full=[7] * 8), z)["says"].startswith("FULL")
    assert L.judge_whole(dict(none=[5] * 8, full=[7] * 8), dict(none=[1] * 8, full=[2] * 8))["says"] == "not shown"
    assert L.judge_whole(dict(none=[7] * 8, full=[5] * 8), z)["says"] == "COST HIM"


if __name__ == "__main__":
    for k, t in list(globals().items()):
        if k.startswith("test_"):
            t()
            print("ok", k)
