"""L7's cleaner pair: R and Rx are lit at the same looks and differ only in the place; the reader finds every line.

    PYTHONPATH=. nice -n 19 /data/venvs/jack-std/bin/python tests/test_l7r.py [learn]
"""
import json
import pickle
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments import j24_chain as jc, j24_launch as jl, l7r_read as L, pilot_b2 as P, stage2_venue as V  # noqa: E402

RULE = [P.PILOT_RULE[k] for k in ("food_floor_only", "eye_frame", "motor_frame", "native_substep")]


def test_pair(n=1900):
    e = {a: P.pilot_world(a, *RULE)(4498) for a in ("L7-B", "L7-BT", "L7-R", "L7-Rx")}
    o = {a: x.reset(seed=4498)[0] for a, x in e.items()}
    pol = V.make_forager("M", e["L7-B"], 4498)
    pol.new_life()
    lit = differ = sight = 0
    for t in range(n):
        w = o["L7-B"].size
        assert all(x[:w].tobytes() == o["L7-B"].tobytes() for x in o.values())
        r, x, bt = o["L7-R"], o["L7-Rx"], o["L7-BT"]
        assert r[-1] == x[-1], "the twin must be lit at the same moments"
        if r[-1]:
            assert r[-4:].tobytes() == bt[-4:].tobytes(), "R's arrow is BT's remembered place"
            lit += 1
            differ += abs(r[-2] - x[-2]) > 1e-3 or abs(r[-3] - x[-3]) > 1e-3
        elif bt[-1]:
            sight += 1                                            # BT pointed at food in sight; R says nothing
        else:
            assert not r[-4:].any() and not x[-4:].any()
        a = pol.act(o["L7-B"])
        if t == 1400:
            for y in e.values():
                y.w.drives.state.e = 1e-4
        out = {k: y.step(a) for k, y in e.items()}
        o = {k: y[0] for k, y in out.items()}
        if out["L7-B"][2]:
            o = {k: y.reset()[0] for k, y in e.items()}
            pol.new_life()
    told = {a: e[a].told for a in ("L7-R", "L7-Rx")}
    print("lit", lit, "differ", differ, "BT at food in sight", sight, told)
    assert lit > 30 and sight > 5 and differ > 0.95 * lit
    assert told["L7-R"]["sight"] == told["L7-Rx"]["sight"] == 0 and told["L7-R"]["recall"] == told["L7-Rx"]["recall"]
    assert L.fault(rec("L7-R", 5221, 1, told["L7-R"])) is None and L.fault(rec("L7-Rx", 5221, 1, told["L7-Rx"])) is None
    assert "arrow" in L.fault(rec("L7-Rx", 5221, 1, told["L7-R"])), "a twin handed the true places"
    assert "arrow" in L.fault(rec("L7-R", 5221, 1, dict(told["L7-R"], sight=1))), "an arrow at food in sight"


def test_a_lie_is_never_true():
    """Timing seed 979: one lie fell beside a food and pointed at it for a life. Legal spots here: every food's own place, and one clear."""
    import numpy as np
    e = P.pilot_world("L7-Rx", *RULE)(4498)
    e.reset(seed=4498)
    w = e.w
    foods = np.array([w.data.xpos[w.model.body(n).id][:2] for n in e.floor_foods])
    legal = np.asarray(w.legal_spawns())[:, :2]
    clear = legal[np.linalg.norm(legal[:, None] - foods[None], axis=-1).min(1) > 3.0][0]
    w._legal = np.vstack([foods, foods + 0.9 / 2 ** 0.5, clear[None]])
    for _ in range(40):                                    # 40 new places in his table, 40 lies
        e.m.where = lambda o: (tuple(foods[0]), "recall")
        e.m.goal = {"use": tuple(foods[0])}
        e._arrow(None)
        assert np.allclose(e.m.goal["shown"], clear)
    assert e.told["recall"] >= 40 and e.told["recall_true"] == 0


def test_lies_survive_a_carry():
    """The world is pickled between segments: the false places held, and the ones still to be drawn, must come back the same."""
    from experiments.forge.r1_run import carried_lives_cls         # what a chain's carry really pickles
    e = carried_lives_cls()(P.pilot_world("L7-Rx", *RULE)(4498), partial_path=None)
    o, _ = e.reset(seed=4498)
    pol = V.make_forager("M", e.env, 4498)
    pol.new_life()
    acts, twin, after, lit, before = [], None, [], 0, 0
    for t in range(1900):
        a = pol.act(o[:-4])
        o = e.step(a)[0]
        if twin is None:
            before += o[-1] == 1.0
            if before == 60:
                twin = pickle.loads(pickle.dumps(e))
        else:
            acts.append(a)
            after.append(o[-4:].copy())
            lit += o[-1] == 1.0
    places = {tuple(x["shown"]) for x in twin.env.m.table if "shown" in x}
    assert places and lit > 30 and e.env.told["recall_true"] == 0
    for a, want in zip(acts, after):
        assert twin.step(a)[0][-4:].tobytes() == want.tobytes()
    assert twin.env.told == e.env.told
    print("carry: lit after", lit, "lies held at the cut", len(places), "at the end", len({tuple(x["shown"]) for x in twin.env.m.table if "shown" in x}))


def rec(arm, seed, per_1k, told=None):
    c = P.arm_cfg(arm)
    r = {"pilot_arm": arm, "seed": seed, "T": L.T, "decisions": L.T, "rc": 0, "room": c["room"],
         "lives": [{"decisions": 10_000, "cause": "energy", "floor_meals": 10 * per_1k, "apples": 0}] * 30}
    if c.get("told"):
        r["told"] = dict(told or {"sight": 0, "recall": 100, "recall_true": 100 if c["told"] == "R" else 3}, arrow=c["told"])
    return r


def says(b, r, x):
    f = lambda v, i: v[i % len(v)] if isinstance(v, tuple) else v
    return L.judge({(a, s): rec(a, s, f(v, i)) for a, v in zip(L.ARMS, (b, r, x)) for i, s in enumerate(L.SEEDS)})


def test_judge():
    assert abs(L.flip_p([1.0] * 10) - 1 / 1024) < 1e-12 and L.flip_p([0.0] * 10) == 1.0
    assert says(1, 3, 1)["told_pays"]
    assert not says(3, 3, 1)["told_pays"], "a false arrow that only hurts must not pass"
    assert not says(1, 3, 3)["told_pays"], "any arrow helping must not pass"
    assert not says(1, 1.2, 1)["told_pays"], "sure but small"
    small, enough = says(1, 1.2, 0.5), says(1, 1.4, 0.5)          # both sure, both far over the twin: only the size over B differs
    assert small["p"]["R over B"] <= L.P_MAX and small["R_over_B_summed"] == 1.2 and not small["told_pays"], "ruling 270: sure over B, but small"
    assert "true place beats a false one" in small["says"] and enough["told_pays"]
    assert not says(1, (2, 0), 1)["told_pays"], "a coin of the same mean"
    assert says(1, (6, 0), 1)["told_pays"], "said on the page: the rule speaks of the average, five seeds may lose"
    assert not says(0, 0, 0)["told_pays"]


def test_door_and_pack():
    jl.set_variant("l7r")
    try:
        assert len(jl.SEEDS) == 5 and jl.RUN_T == L.T and jl.OUT == L.BASE / "chains"
        flat = [c for u in jl.SEEDS for c in jl.cells(u)]
        assert sorted(flat) == sorted((a, s) for a in L.ARMS for s in L.SEEDS)
        assert jl.VENUE == "kaggle-gpu" and all(len(jl.cells(u)) == len(jl.timing_cells("kaggle-gpu")) == 6 for u in jl.SEEDS)
        assert all(sorted(a for a, s in jl.cells(u) if s == sd) == sorted(L.ARMS) for u in jl.SEEDS for sd in {s for _, s in jl.cells(u)})
        compile(jl.timing_body("0" * 40, venue="kaggle-gpu"), "timing", "exec")
        assert jl._whole(rec("L7-R", 5221, 1)) and not jl._whole(dict(rec("L7-R", 5221, 1), cut=True))
        with tempfile.TemporaryDirectory() as d:
            d, pre = Path(d), Path(d) / "p.md"
            (d / "chains").mkdir()
            def refused(word):
                try:
                    L.read(d, pre)
                except L.Refused as e:
                    assert word in str(e), e
                    return
                raise AssertionError(word)
            pre.write_text("**STATUS: DRAFT**\n")
            refused("FROZEN")
            pre.write_text("**STATUS: FROZEN**\n")
            for u in jl.SEEDS:
                refused("not home")
                (d / "chains" / f"l7r_s{u}.json").write_text(json.dumps({"pin": "p", "cells": {
                    f"{a}|{s}": rec(a, s, 3 if a == "L7-R" else 1) for a, s in jl.cells(u)}}))
            assert L.read(d, pre)["told_pays"]
            refused("already read")
    finally:
        jl.set_variant("j24")


def test_learn(n=576):
    """Brain B lives in both; an Rx life cut and carried on is the unbroken one (no arrow is lit this early: see the test above)."""
    from experiments import pilot_b as pb
    pb.WARMUP, pb.TRACE_EVERY = 150, 64
    go = lambda a, d, **kw: jc.run_cell_carried(a, 951, n, carry_dir=str(Path(d) / a), chunk=192, **kw)
    with tempfile.TemporaryDirectory() as d, tempfile.TemporaryDirectory() as d2:
        whole = {a: go(a, d) for a in L.ARMS}
        assert go("L7-Rx", d2, max_chunks=1)["cut"]
        r, u = go("L7-Rx", d2), whole["L7-Rx"]
        assert len(r["segments"]) == 2 and (r["lives"], r["trace"], r["told"]) == (u["lives"], u["trace"], u["told"])
        print("learn", {a: x.get("told") for a, x in whole.items()})


if __name__ == "__main__":
    test_judge()
    test_door_and_pack()
    test_a_lie_is_never_true()
    test_pair()
    test_lies_survive_a_carry()
    if "learn" in sys.argv:
        test_learn()
    print("test_l7r: ALL PASS")
