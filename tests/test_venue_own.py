"""J63: the hand memory on his own senses, and the candidate's repeat (prereg/stage2_venue_own.md).

    PYTHONPATH=. nice -n 19 /data/venvs/jack-std/bin/python tests/test_venue_own.py
"""
import json
import math
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from experiments import stage2_venue as V          # noqa: E402
from experiments import stage2_venue_own as O      # noqa: E402
from experiments import stage2_venue_repeat as P   # noqa: E402
from experiments import stage2_venue_v6 as V6      # noqa: E402


def make(seed=4497):
    with V6.world("V6", V6.V6):
        return V.make_env("V6", seed)


class Told(O.OwnForager):
    """Known answer: belief IS the truth (in his birth frame), so he must do exactly what M does."""
    def feel(self, o):
        super().feel(o)
        x, y, yaw = O.true_pose(self.env)
        self.felt.x, self.felt.y = map(float, O.to_birth((x, y), self.born))
        self.felt.yaw = yaw - self.born[2]
        self.felt._show()


def test_truth_gives_back_M():
    env = make()
    o, info = env.reset(seed=4497)
    m, t = V.make_forager("M", env, 4497), Told("Mt", env, 4497)
    m.new_life(), t.new_life()
    recalls = 0
    for i in range(8000):                       # at least 1,500; the laptop's lives differ, there it takes longer
        a, b = m.act(o), t.act(o)
        assert np.allclose(a, b, atol=1e-6), (i, a, b)
        o, _, term, _, info = env.step(a)
        recalls = max(recalls, m.recalls)
        if i >= 1499 and recalls >= 2 and info["meals"] >= 3 and not term:
            break
        if term:
            o, info = env.reset()
            m.new_life(), t.new_life()
    assert recalls >= 2 and info["meals"] >= 3, "the walk must use the memory"
    seen = t.felt.meals
    t.feel(o)                                   # the last look: a meal on the last step (the laptop's walk) is felt in it
    assert t.felt.meals == info["meals"] and t.felt.meals - seen <= 1, ("felt meals are the meals", seen, t.felt.meals, info["meals"])


def test_he_cannot_peek():
    """Move the world under him with his senses held: Mo's push must not change."""
    env = make()
    o, _ = env.reset(seed=4497)
    f = O.OwnForager("Mo", env, 4497)
    f.new_life()
    held = [v for k, v in vars(f.felt).items() if v is env or v is env.w]
    assert not held and f.pol.env is f.felt
    f.act(o)
    before = (f.felt.x, f.felt.y, f.felt.yaw)
    o[O.FWD] = o[O.LEFT] = 0.0
    f.felt.last = (0.0, 0.0)
    env.w.data.xpos[env.w.rover_bid][:2] += 3.0
    f.act(o)
    assert (f.felt.x, f.felt.y, f.felt.yaw) == before


def walk(speed, ears, n):
    f = O.Felt(0.75)
    o = np.zeros(40)
    for k in range(n):
        o[O.FWD], o[O.LEFT] = speed(k)
        f.feel(o, ears(k))
    return f.x, f.y


def test_adding_up():
    dt = V.DECISION_S
    assert np.allclose(walk(lambda k: (1, 0), lambda k: 0.0, 11), (2.0, 0.0))
    assert np.allclose(walk(lambda k: (0, 1), lambda k: 0.0, 11), (0.0, 2.0))        # left is +y
    assert np.allclose(walk(lambda k: (1, 0), lambda k: math.pi / 2, 11), (0.0, 2.0))
    n = 101                                                   # one full circle ends where it began
    x, y = walk(lambda k: (1, 0), lambda k: 2 * math.pi * k / (n - 1), n)
    assert math.hypot(x, y) < 1e-6
    assert np.allclose(walk(lambda k: (k * dt, 0), lambda k: 0.0, 11), (2.0, 0.0))   # speeding up


class Spun:
    """A body turned by known hands, for the balance sense: spin is body-frame, up is felt exactly."""
    def __init__(self):
        self.R, self.rover_bid, self.ix = np.eye(3), 0, {"root_dofadr": 0}
        self.w = self.data = self
        self.qvel = np.zeros(6)

    @property
    def xmat(self):
        return (self.R.reshape(-1),)

    def turn(self, spin, steps):
        self.qvel[3:6] = spin
        self.R = self.R @ O.twist(np.asarray(spin, float) * V.DECISION_S / steps)


def test_balance_sense():
    b, ear = Spun(), O.Balance()
    ear.birth(b)
    ear.heading(b)
    for spin in ((0, 0, .5), (1.2, 0, 0), (0, .8, 0), (.3, .4, -.5)):
        b.qvel[3:6] = spin
        ear.spin = np.array(spin, float)                      # the reading of a steady turn
        for _ in range(8):
            b.turn(spin, 1)
            h = ear.heading(b)
            true = math.atan2(b.R[1, 0], b.R[0, 0])
            assert abs(O.turned(h, true)) < 1e-6, (spin, h, true)
    ear.q = O.twist((0.3, -0.2, 0.0)) @ ear.q                 # tipped belief: gravity puts it back
    ear.heading(b)
    assert np.allclose(ear.q @ b.R[2], (0, 0, 1), atol=1e-9)


def test_drift_order():
    """In his world the ears rank as they must, and the ceiling ear stays near the truth."""
    r = O.drift(4497, 600)
    assert r["Mt"]["heading_off_deg_median"] < 0.1 and r["Mt"]["median_m"] < 1.5
    assert r["Mt"]["median_m"] < r["Mg"]["median_m"] and r["Mt"]["median_m"] < r["Mo"]["median_m"]
    assert r["looks_where_felt_meal_is_wrong"] == 0


def test_scrambled_twin():
    env = make()
    o, _ = env.reset(seed=4497)
    f = O.OwnForager("Mt-x", env, 4497)
    f.new_life()
    back = lambda p: (math.cos(f.born[2]) * p[0] - math.sin(f.born[2]) * p[1] + f.born[0],
                      math.sin(f.born[2]) * p[0] + math.cos(f.born[2]) * p[1] + f.born[1])
    legal = env.w.legal_spawns()
    for k in range(20):
        e = f.pol._entry((3.0 * k, 0.0))
        assert min(math.dist(back(e["use"]), q) for q in legal) < 1e-6, "a place of the room, in his frame"
        assert math.dist(e["use"], e["xy"]) > 1e-6
    assert O.OwnForager("Mt", env, 4497).pol.scramble is None


GOOD = {"P": 5.4, "R": 1.5, "M": 4.4, "M-x": 1.2, "W": .55, "Mo": 1.3, "Mo-x": 1.3, "Mg": 1.6, "Mg-x": 1.2,
        "Mt": 3.9, "Mt-x": 1.2}


def planted(world="V6", **move):
    v = dict(GOOD, **{k.replace("_", "-"): x for k, x in move.items()})
    return {"world": world, "cells": {f"{f}|{s}": {"world": world, "forager": f, "seed": s,
            "decisions": V.N_DEC, "per_1k": v[f]} for f, s in P.cells()}}


def refused(fn, word):
    try:
        fn()
    except V.Refused as e:
        assert word in str(e), e
        return
    raise AssertionError("not refused: " + word)


def test_reads():
    def table(d, **m):
        return {(k.split("|")[0], int(k.split("|")[1])): c["per_1k"] for k, c in planted(**m)["cells"].items()}
    own = lambda **m: P.judge_own(table(0, **m))["says"]
    assert own().startswith("THE PUBLISHED BALANCE SENSE IS NOT ENOUGH")
    assert own(Mg=3.0).startswith("HE NEEDS THE BALANCE SENSE")
    assert own(Mg=3.0, Mo=3.0).startswith("TODAY'S SENSES")
    assert own(Mo=3.0, Mo_x=2.9).startswith("THE PUBLISHED")            # its scrambled twin eats too
    assert own(Mt=2.0).startswith("ADDING UP")
    assert own(M=2.0, Mo=3.0).startswith("NOT ANSWERED")
    near = table(0)                                                     # ruling 256 (4): Mg on the bar, 3 of 5
    near.update({("Mg", s): 1.5 * near[("R", s)] for s in P.SEEDS[:3]})
    r = P.judge_own(near)
    assert r["says"].startswith("THE PUBLISHED") and r["Mg_note"].startswith("did not reach the bar, close")
    assert r["ratio_to_R"]["Mg"][:3] == [1.5] * 3 and len(r["ratio_to_R"]["Mg"]) == 5
    assert "close" not in P.judge_own(table(0))["Mg_note"] and "close" not in P.judge_own(table(0, Mg=3.0))["Mg_note"]
    assert P.judge_own(table(0, R=0.0))["ratio_to_R"]["M"] == [None] * 5   # a seed where R ate nothing
    for w, ok, n in (("V6", True, 0), ("V6s", True, 1), ("V6", False, 1), ("V6s", False, 2)):
        assert len(P.scope({}, w, ok)["scope"]) == n
    assert P.judge_venue(table(0))["passes"]
    for m in ({"R": 1.9}, {"M": 2.2}, {"M_x": 1.9}, {"W": .8}, {"P": 4.4}):
        assert not P.judge_venue(table(0, **m))["passes"], m
    for lost, ok in ((1, True), (2, False)):
        t = table(0)
        t.update({("M", s): 1.0 for s in P.SEEDS[:lost]})
        assert P.judge_venue(t)["passes"] is ok


def test_same_judge_as_the_gate():
    """The repeat's clauses are the frozen gate's, on 300 random tables."""
    rng = np.random.RandomState(0)
    seen = set()
    for _ in range(300):
        c = {(w, f, s): float(GOOD[f] * rng.uniform(.6, 1.4)) for w in V6.GATE for f in V.FORAGERS for s in V6.SEEDS}
        gate = V6.judge(c)["worlds"]["V6"]
        mine = P.judge_venue({(f, s): c[("V6", f, s)] for f in V.FORAGERS for s in V6.SEEDS}, V6.SEEDS)
        assert all(gate[k] == mine[k] for k in ("seeds", "a", "b", "c", "passes"))
        seen.add((mine["a"], mine["b"], mine["c"]))
    assert len(seen) >= 4, seen


def test_door():
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        first, out = d / "first", d / "out"
        first.mkdir(), out.mkdir()
        ok, draft = d / "ok.md", d / "draft.md"
        ok.write_text("**STATUS: FROZEN x**\n"), draft.write_text("**STATUS: DRAFT.** FROZEN\n")
        rd = lambda w, p=ok: P.read(w, out, first, p)
        refused(lambda: rd("venue"), "has not been read")
        say = lambda v: (first / "read.json").write_text(json.dumps({"venues": v}))
        say([]), refused(lambda: rd("venue"), "no candidate")
        say(["V6s"])
        assert P.candidate(first) == "V6s"
        say(["V6", "V6s"])
        assert P.candidate(first) == "V6"
        refused(lambda: rd("venue"), "not home")
        put = lambda t: (out / P.SUMMARY).write_text(json.dumps(t))
        put(planted("V6s")), refused(lambda: rd("venue"), "the candidate is V6")
        t = planted()
        t["cells"].pop("Mg|4513")
        put(t)
        refused(lambda: rd("own"), "the venue is read first")
        refused(lambda: rd("venue", draft), "not FROZEN")
        assert rd("venue")["passes"], "a lost own-sense cell must not hold up the venue"
        refused(lambda: rd("venue"), "already read once")
        refused(lambda: rd("own"), "1 of 55 cells not whole")
        put(planted())
        refused(lambda: rd("own", draft), "not FROZEN")
        r = rd("own")
        assert r["told_M"]["holds"] and r["scope"] == [] and len(r["ratio_to_R"]) == 7
        refused(lambda: rd("own"), "already read once")


def test_runner():
    assert len(P.cells()) == len(set(P.cells())) == 55 and len(P.cells(own=False)) == 25
    assert not set(P.SEEDS) & {4497, 4498, 4499, *V.SEEDS, *V6.SEEDS}
    with tempfile.TemporaryDirectory() as d:
        r = P.run(d, 2, "V6s", todo=[("Mg", 4497), ("R", 4497), ("nobody", 4497)], n_dec=60)
        assert r["Mg|4497"]["decisions"] == r["R|4497"]["decisions"] == 60
        assert r["Mg|4497"]["world"] == r["R|4497"]["world"] == "V6s" and r["Mg|4497"]["sight"] == 1.5
        assert "error" in r["nobody|4497"]
        assert json.loads((Path(d) / P.SUMMARY).read_text())["world"] == "V6s"
    assert V.make_forager.__module__ == V.__name__ and set(V.WORLDS) == {"V0", "V1", "V2", "V3"}


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f()
            print("ok", k, flush=True)
