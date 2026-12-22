"""J63 (prereg/stage2_venue.md): the world option, the foragers' memory and the gate, planted.

  world    V0 == the race's own `pilot_world("S2-B")` step for step; V1 differs from V0 ONLY in
           vision, and there only by hiding hits beyond 2.5 m; the state never moves
  memory   M finds food again behind him from one look; M-x (places scrambled) does not head there;
           a place just eaten at is walked past while R stands on it
  gate     each clause can fail alone; V0 passing breaks the gate; V3 is never a venue; 3 of 5 fails
  reader   a missing / short / errored cell refuses; P or W moved by sight refuses; once; frozen

    PYTHONPATH=. /data/venvs/jack-std/bin/python tests/test_stage2_venue.py
"""
import json
import math
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from experiments import stage2_venue as V   # noqa: E402

NV = 80


def refused(fn, word=""):
    try:
        fn()
    except V.Refused as e:
        assert word in str(e), str(e)
        return True
    return False


def test_worlds():
    from experiments.pilot_b2 import PILOT_RULE as R, pilot_world
    race = pilot_world("S2-B", R["food_floor_only"], R["eye_frame"], R["motor_frame"],
                       R["native_substep"])(4497)
    v0, v1 = V.make_env("V0", 4497), V.make_env("V1", 4497)
    o = [e.reset(seed=4497)[0] for e in (race, v0, v1)]
    rng, hidden, shown = np.random.RandomState(0), 0, 0
    for i in range(400):
        assert np.array_equal(o[0], o[1]), f"V0 is not the race's world at step {i}"
        a, b = o[1], o[2]
        assert np.array_equal(a[NV:], b[NV:]), f"sight_range moved another sense at step {i}"
        # bins hold closeness = 1 - d/8 (float32); a hit nearer than 2.5 m must be untouched
        near = a[:NV] >= 1 - 2.5 / 8 + 1e-6
        assert np.array_equal(a[:NV][near], b[:NV][near]), "a near look changed"
        assert np.all(b[:NV][~near] == 0.0), "a far look survived"
        hidden += int(((a[:NV] > 0) & ~near).sum())
        shown += int(near.sum())
        act = rng.uniform(-1, 1, v0.action_space.shape[0])
        step = [e.step(act) for e in (race, v0, v1)]
        assert step[1][1:4] == step[2][1:4]
        assert np.array_equal(v0.w.data.qpos, v1.w.data.qpos)
        o = [s[0] for s in step]
    assert hidden > 100 and shown > 100, (hidden, shown)
    assert v0.sight_range is None and "_sight_range" not in v0.w.__dict__
    from experiments.jack_env import JackEnv
    for kw in ({"sight_range": 2.5}, {"sight_range": 9.0, "eye": "row128"}):
        try:
            JackEnv(seed=1, **kw)
        except ValueError:
            continue
        raise AssertionError(kw)


class _W:
    rover_bid = 0

    def __init__(self):
        self.data = type("D", (), {"xpos": np.zeros((1, 3))})()

    def legal_spawns(self):
        return np.array([[50.0, 50.0], [60.0, -50.0], [-50.0, 60.0]])


class _E:
    difficulty = 0.75

    def __init__(self):
        self.w, self.m = _W(), 0

    def _meals(self):
        return self.m


def _heading(a):
    return math.atan2(a[7], a[6])


def _look(bin_=None, r=2.0):
    o = np.zeros(NV)
    if bin_ is not None:
        o[bin_] = 1 - r / 8
    return o


def test_memory():
    from experiments import fast_sim
    keep, fast_sim.body_yaw = fast_sim.body_yaw, lambda w: 0.0
    try:
        for scramble in (False, True):
            e = _E()
            m = V.MemoryForager(e, 1, scramble)
            assert m.regrow == 251
            m.act(_look(4))                               # food 2 m to his left (+y), once
            assert abs(m.table[0]["xy"][1] - 2.0) < 1e-6 and len(m.table) == 1
            e.w.data.xpos[0, :2] = (3.0, 2.0)             # he drifts; nothing in sight
            h = _heading(m.act(_look()))
            assert (abs(abs(h) - math.pi) < 1e-6) == (not scramble), (scramble, h)
            assert m.recalls == 1
        # eaten: M leaves the look alone for one regrowth, R (his parent) stands on it
        e = _E()
        m, r = V.MemoryForager(e, 1), V.BinsForager(1)
        m.act(_look(0, 0.4)); r.act(_look(0, 0.4))
        e.m = 1
        m.act(_look(0, 0.4)); r.act(_look(0, 0.4))
        assert m.wander_left > 0 and r.wander_left == 0
        for _ in range(m.regrow - 1):
            m.act(_look())
        m.wander_left = 0
        assert abs(_heading(m.act(_look(0, 0.4)))) < 1e-6, "ripe again: he goes back"
        # shoved: looks 0.5 m apart are ONE place that follows its food, not a trail
        e = _E()
        m = V.MemoryForager(e, 1)
        for x in (1.0, 1.5, 2.0, 2.5):
            m.act(_look(0, x))
        assert len(m.table) == 1 and abs(m.table[0]["use"][0] - 2.5) < 1e-6
        # a remembered place that turns out bare is forgotten
        e = _E()
        m = V.MemoryForager(e, 1)
        m.act(_look(4))
        e.w.data.xpos[0, :2] = (0.0, 2.0)
        m.act(_look())
        assert m.goal is None and m.table == []
    finally:
        fast_sim.body_yaw = keep


BASE = {"P": 6.0, "R": 1.0, "M": 2.0, "M-x": 1.0, "W": 0.4}      # passes every clause
TODAY = {"P": 6.0, "R": 4.0, "M": 4.0, "M-x": 4.0, "W": 1.0}      # V0-like: no headroom


def _cells(**worlds):
    out = {}
    for w in V.WORLDS:
        d = {**(TODAY if w == "V0" else BASE), **worlds.get(w, {})}
        for f in V.FORAGERS:
            x = d[f]
            for i, s in enumerate(V.SEEDS):
                out[(w, f, s)] = x[i] if isinstance(x, tuple) else x
    return out


def test_gate():
    g = V.judge(_cells())
    assert g["venues"] == ["V1", "V2"] and not g["gate_broken"]
    assert g["worlds"]["V3"]["passes"] is None and g["worlds"]["V3"]["a"]
    for clause, bad in (("a", {"P": 2.9}), ("b", {"M": 1.4}), ("b", {"M-x": 1.2}),
                        ("c", {"W": 0.6}), ("a", {"P": (6, 6, 6, 2, 2)}),
                        ("b", {"M": (2, 2, 2, 1, 1)})):
        w = V.judge(_cells(V1=bad))
        assert w["venues"] == ["V2"], bad
        assert [k for k in "abc" if not w["worlds"]["V1"][k]] == [clause], bad
    assert V.judge(_cells(V1={"P": (6, 6, 6, 6, 1)}))["venues"] == ["V1", "V2"]   # 4 of 5 is enough
    dead = V.judge(_cells(V1=dict.fromkeys(V.FORAGERS, 0.0)))["worlds"]["V1"]
    assert not (dead["a"] or dead["b"] or dead["c"]), "a world where nobody eats passes nothing"
    b = V.judge(_cells(V0=BASE))
    assert b["gate_broken"] and b["venues"] == []


def test_reader():
    good = {"|".join(map(str, k)): {"world": k[0], "forager": k[1], "seed": k[2],
                                    "decisions": V.N_DEC, "per_1k": x} for k, x in _cells(
        V0={"W": 0.4}).items()}
    with tempfile.TemporaryDirectory() as t:
        d, pre = Path(t), Path(t) / "p.md"
        pre.write_text("**STATUS: FROZEN x**\n")

        def put(**edit):
            c = {k: dict(v) for k, v in good.items()}
            for k, v in edit.items():
                key = k.replace("__x", "-x").replace("_", "|")
                c[key] = None if v is None else {**c[key], **v}
            (d / V.SUMMARY).write_text(json.dumps({"cells": {k: v for k, v in c.items() if v}}))
        for v in (None, {"decisions": 39_999}, {"error": "x"}, {"seed": 1}):
            put(V2_M_4403=v)
            assert refused(lambda: V.read(d, pre), "1 of 100")
        put(V1_P_4401={"per_1k": 5.9})
        assert refused(lambda: V.read(d, pre), "does not look")
        put()
        pre.write_text("**STATUS: DRAFT**\n")
        assert refused(lambda: V.read(d, pre), "not FROZEN") and not (d / "read.json").exists()
        pre.write_text("**STATUS: FROZEN x**\n")
        assert V.read(d, pre)["venues"] == ["V1", "V2"]
        assert refused(lambda: V.read(d, pre), "already read")
    assert len(V.all_cells()) == len(set(V.all_cells())) == 100


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f()
            print("PASS", k, flush=True)
