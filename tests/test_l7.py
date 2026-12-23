"""J68 L7: the arrow is M's and only M's, nothing else moves, the reader finds every line, the door opens once.

    PYTHONPATH=. nice -n 19 /data/venvs/jack-std/bin/python tests/test_l7.py [learn]     learn: + short lives of brain B in all four arms
"""
import json
import math
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments import l7 as L, pilot_b2 as P, stage2_venue as V, stage2_venue_v6 as V6, told_place as TP  # noqa: E402
from experiments.j67_own import ROOM   # noqa: E402

RULE = [P.PILOT_RULE[k] for k in ("food_floor_only", "eye_frame", "motor_frame", "native_substep")]


def world(arm, seed=4498):
    return P.pilot_world(arm, *RULE)(seed)


def test_arms():
    base = dict(P.PILOT_S2_ARMS["S2-B"], param_resets=list(range(50_000, 300_000, 50_000)), room=ROOM)
    want = {"L7-B": {}, "L7-BT": {"told": "M"}, "L7-BTx": {"told": "M-x"}, "L7-Z": {"blind": True}}
    assert P.L7_ROOM == ROOM and P.PILOT_L7_ARMS == {a: {**base, **x} for a, x in want.items()}
    assert (P.L7_T, P.L7_SEEDS, tuple(P.PILOT_L7_ARMS)) == (L.T, L.SEEDS, L.ARMS)


def test_same_world_same_looks(n=1900):
    """The gate's room, B, and B's part of BT / BTx: byte for byte, through deaths; M steers, so foods are met."""
    with V6.world("V7", ROOM):
        gate = V.make_env("V7", 4498)
    envs = {"gate": gate, "B": world("L7-B"), "BT": world("L7-BT"), "BTx": world("L7-BTx")}
    looks = {k: e.reset(seed=4498)[0] for k, e in envs.items()}
    pol, deaths = V.make_forager("M", gate, 4498), 0
    pol.new_life()
    same_as_m, recalls = 0, 0
    for t in range(n):
        w = looks["B"].size
        assert looks["BT"].size == looks["BTx"].size == w + TP.N_EXTRA and looks["BT"].dtype == np.float32
        assert all(looks[k][:w].tobytes() == looks["B"].tobytes() for k in ("gate", "BT", "BTx")), t
        a = pol.act(looks["gate"])
        if pol.goal is not None:              # M itself is walking to a remembered place: BT's arrow is that place
            recalls += 1
            env = gate
            x, y = env.w.data.xpos[env.w.rover_bid][:2]
            same_as_m += abs(looks["BT"][-2] * TP.DIST_M - math.dist(pol.goal["use"], (x, y))) < 1e-3
        if t == 1400:                         # M lives long: starve all four at the same moment
            for e in envs.values():
                e.w.drives.state.e = 1e-4
        out = {k: e.step(a) for k, e in envs.items()}
        assert len({(o[1], o[2], o[3]) for o in out.values()}) == 1
        looks = {k: o[0] for k, o in out.items()}
        if out["B"][2]:
            deaths += 1
            looks = {k: e.reset()[0] for k, e in envs.items()}
            pol.new_life()
    assert deaths >= 1 and recalls >= 30, (deaths, recalls)     # enough looks to compare (445 on the box, 67 on the laptop: other lives)
    assert same_as_m > 0.9 * recalls, (same_as_m, recalls)      # M may call a place "stuck"; the arrow never does
    return {k: envs[k].told for k in ("BT", "BTx")}


def share(t):
    return t["recall_true"] / t["recall"]


def test_arrow_true_and_false(told):
    print("arrow", told)
    assert share(told["BT"]) >= L.TRUE_ARROW and share(told["BTx"]) <= L.FALSE_ARROW
    # mutant: a BTx handed the true places. The reader must refuse the cell.
    good, cheat = rec("L7-BTx", 5201, 1.0, told=told["BTx"]), rec("L7-BTx", 5201, 1.0, told=told["BT"])
    assert L.fault(good, "L7-BTx", 5201) is None and "arrow is not" in L.fault(cheat, "L7-BTx", 5201)
    assert "arrow is not" in L.fault(rec("L7-BT", 5201, 1.0, told=told["BTx"]), "L7-BT", 5201)
    never = {"looks": 300_000, "sight": 0, "recall": 0, "recall_true": 0}
    assert L.fault(rec("L7-BT", 5201, 0.0, told=never), "L7-BT", 5201) is None, "a learner that never met food is a result, not a fault"


def test_arrow_points_at_food_in_sight():
    e = world("L7-BTx")           # it knows no eaten food, so it points at food in sight far more often than BT
    o, _ = e.reset(seed=4499)
    w, seen = e.env.w, 0
    pol = V.make_forager("M", e.env, 4499)
    pol.new_life()
    for _ in range(800):
        sight0 = e.told["sight"]
        o, _, term, _, _ = e.step(pol.act(o[:-4]))
        if term:
            o, _ = e.reset()
            pol.new_life()
        elif e.told["sight"] > sight0:
            from experiments.fast_sim import body_yaw
            x, y = w.data.xpos[w.rover_bid][:2]
            az, r = math.atan2(o[-3], o[-4]) + body_yaw(w), o[-2] * TP.DIST_M
            p = (x + r * math.cos(az), y + r * math.sin(az))
            seen += 1
            assert o[-1] == 1.0 and min(math.dist(p, w.data.xpos[w.model.body(f).id][:2]) for f in e.env.floor_foods) < 1.0
    assert seen > 20, seen


def rec(arm, seed, per_1k, late=None, told=None, **over):
    """30 lives of 10,000; `late` (default the same) per 1k from 150,000 on."""
    c = P.PILOT_L7_ARMS[arm]
    lives = [{"decisions": 10_000, "cause": "starved", "floor_meals": 10 * (per_1k if i < 15 else per_1k if late is None else late),
              "apples": 0} for i in range(30)]
    r = {"pilot_arm": arm, "seed": seed, "T": L.T, "decisions": L.T, "rc": 0, "lives": lives, "room": c["room"], "blind": bool(c.get("blind"))}
    if c.get("told"):
        r["told"] = dict(told or {"recall": 100, "recall_true": 100 if c["told"] == "M" else 3}, arrow=c["told"])
    return {**r, **over}


def planted(b=1.0, bt=2.0, bx=1.0, z=0.3, few=None):
    lv = dict(zip(L.ARMS, (b, bt, bx, z)))
    raw = {f"{a}|{s}": rec(a, s, 0.0, late=lv[a]) for a, s in L.cells()}
    for a, (x, n) in (few or {}).items():
        for s in L.SEEDS[:n]:
            raw[f"{a}|{s}"] = rec(a, s, 9.0, late=x)            # early meals must not count
    return raw


def refused(fn, word):
    try:
        fn()
    except L.Refused as e:
        assert word in str(e), e
        return
    raise AssertionError("not refused: " + word)


def test_reader():
    says = lambda **k: (lambda r: (r["eats"], r["told_pays"]))(L.judge(planted(**k)))
    assert says() == (True, True)
    assert says(bt=1.4) == (True, False)
    assert says(bx=1.3) == (True, False), "wrong arrows that help sink it"
    assert says(z=0.6) == (False, True) and says(z=0.6, bt=1.0) == (False, False)
    assert says(b=0.0, bt=0.0, bx=0.0, z=0.0) == (False, False), "nobody eats: nothing pays"
    assert says(few={"L7-BT": (1.0, 1)}) == (True, True) and says(few={"L7-BT": (1.0, 2)}) == (True, False)
    assert says(few={"L7-B": (0.4, 1)}) == (True, True) and says(few={"L7-B": (0.4, 2)})[0] is False
    r = L.judge(planted(bx=1.3))
    assert "wrong arrows help too" in r["says"] and r["BTx_over_B_summed"] == 1.3
    # a life across 150,000 and an unfinished last life are both prorated
    x = [{"decisions": 100_000, "floor_meals": 0, "apples": 0}, {"decisions": 100_000, "floor_meals": 90, "apples": 10},
         {"decisions": 100_000, "floor_meals": 100, "apples": 0, "cause": "unfinished"}]
    assert abs(L.rate(x, 150_000, 300_000) - 1.0) < 1e-9
    k = "L7-B|5203"
    for spoil, word in ((lambda c: c.pop(k), "missing"), (lambda c: c[k].update(rc=1), "error"), (lambda c: c[k].update(decisions=299_999), "whole run"),
                        (lambda c: c[k]["lives"].pop(), "whole run"), (lambda c: c[k].update(room={}), "settings"),
                        (lambda c: c["L7-Z|5203"].update(blind=False), "settings"), (lambda c: c["L7-BT|5203"].pop("told"), "settings")):
        c = planted()
        spoil(c)
        refused(lambda: L.judge(c), word)


def test_door_and_goes_on():
    with tempfile.TemporaryDirectory() as d:
        d, flown = Path(d), []
        pre = d / "p.md"
        fly = lambda a, s, out, n: flown.append((a, s)) or planted()[f"{a}|{s}"]
        pre.write_text("**STATUS: DRAFT**\n")
        refused(lambda: L.run(d, 1, pre, flyer=fly), "FROZEN")
        refused(lambda: L.read(d, pre), "FROZEN")
        pre.write_text("**STATUS: FROZEN x**\n")
        assert L.run(d, 2, pre, todo=L.cells()[:3], flyer=fly) == 1 and len(flown) == 3
        refused(lambda: L.read(d, pre), "17 of 20")
        assert L.run(d, 2, pre, flyer=fly) == 0 and sorted(flown) == sorted(L.cells()), "a whole cell is never flown twice"
        assert L.read(d, pre)["told_pays"]
        refused(lambda: L.read(d, pre), "already read")


def test_learn(n=576):
    """Brain B really lives in each arm, short; a BTx life cut and carried on is the unbroken one, arrow's memory included."""
    from experiments import j24_chain as jc, pilot_b as pb
    pb.WARMUP, pb.TRACE_EVERY = 150, 64
    go = lambda a, d, **kw: jc.run_cell_carried(a, 951, n, carry_dir=str(Path(d) / a), chunk=192, **kw)
    with tempfile.TemporaryDirectory() as d:
        whole = {a: go(a, d) for a in L.ARMS}
        for a, r in whole.items():
            assert L.fault(dict(r, rc=0), a, 951, n) is None, L.fault(dict(r, rc=0), a, 951, n)
            assert "memfloor" not in r and r["eye_blackout"] and r["terminal_obs"] == "dying"
        assert go("L7-BTx", d, max_chunks=1)["cut"]
        r = go("L7-BTx", d)
        u = whole["L7-BTx"]
        assert len(r["segments"]) == 2 and (r["lives"], r["trace"], r["told"]) == (u["lives"], u["trace"], u["told"])
        assert whole["L7-B"]["trace"] != whole["L7-BT"]["trace"], "the arrow must reach the learner"
        print("learn", {a: x.get("told") for a, x in whole.items()}, flush=True)


if __name__ == "__main__":
    test_arms()
    test_reader()
    test_door_and_goes_on()
    test_arrow_true_and_false(test_same_world_same_looks())
    test_arrow_points_at_food_in_sight()
    if "learn" in sys.argv:
        test_learn()
    print("test_l7: ALL PASS")
