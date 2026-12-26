"""prereg/keep_swap.md, the Kaggle side: no judged replay on a draft, only the receipt's life is lived on, a broken cell is seen, the read happens once.

    PYTHONPATH=. nice -n 19 /data/venvs/jack-std/bin/python tests/test_keep_swap_job.py
"""
import copy
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
from experiments import j24_launch as jl             # noqa: E402
from experiments.forge import keep_swap as K         # noqa: E402
from experiments.forge import keep_swap_job as J     # noqa: E402

PIN = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True).stdout.strip()


def refused(f, words):
    try:
        f()
    except Exception as e:             # noqa: BLE001
        assert words in str(e), e
    else:
        raise AssertionError(f"not refused: {words}")


def test_every_replay_has_one_kernel_and_the_timing_life_is_not_judged():
    plans = [J.plan(s) for s in K.SEEDS]
    assert len({p["kernel"] for p in plans}) == 10 and all(p["decisions"] >= K.LIVED and p["life"] == "R3-BK1" for p in plans)
    assert sum(len(p["cells"]) for p in plans) == 80 and all(len(set(p["cells"])) == 8 for p in plans)
    t = J.plan("timing")
    assert t["life"].endswith("-lr0") and t["cycle"] < K.CYCLE and [a for a, _ in t["cells"]] == list(J.STORES)
    refused(lambda: J.plan(1471), "not one of")
    refused(lambda: J.source("R3-BK1", 9999), "no kernel on file")


def test_a_draft_flies_only_the_timing_cell():
    real = jl.frozen
    try:
        jl.frozen = lambda text: False
        refused(lambda: J.body(1461, PIN), "not FROZEN")
        compile(J.body("timing", PIN), "timing", "exec")
        jl.frozen = lambda text: True
        for s in K.SEEDS:
            b = J.body(s, PIN)
            compile(b, str(s), "exec")
            assert "__P" not in b and f"'seed': {s}" in b
    finally:
        jl.frozen = real
    refused(lambda: J.body("timing", PIN[:10]), "40-hex")


def test_kernel_refuses_another_life_and_reports_a_broken_cell():
    from experiments import j24_chain as jc
    from experiments.forge import r1_run as rr
    p = dict(J.plan("timing"), cells=[("ALL", 0)])
    with tempfile.TemporaryDirectory(dir="/data/tmp") as d:
        c = Path(d, "in", "slug", "carry", jc.carry_name(p["life"], p["seed"]))
        refused(lambda: J.in_kernel(p, d, root=Path(d, "in")), "0 whole carries")
        c.mkdir(parents=True)
        for n in rr.CARRY_NEEDS:
            (c / n).write_text("x")
        meta = {"j24_arm": p["life"], "seed": p["seed"], "decisions": p["decisions"] - 20_000}
        (c / "carry.json").write_text(json.dumps(meta))
        refused(lambda: J.in_kernel(p, d, root=Path(d, "in")), "stale or foreign")
        assert not Path(d, "swap.json").exists()
        (c / "carry.json").write_text(json.dumps(dict(meta, decisions=p["decisions"])))
        r = J.in_kernel(p, d, root=Path(d, "in"))[J.key(p, "ALL", 0)]
        assert r["rc"] != 0 and "Error" in r["error"], r
        assert J.not_whole(json.loads(Path(d, "swap.json").read_text()), p) == [J.key(p, "ALL", 0)]


def unit(seed, rate, hunger=2):
    """A whole planted file: every life 500 decisions, `rate[store]` meals per 1k, `hunger` of the lives starved."""
    p = J.plan(seed)
    lives = lambda a: [{"decisions": 500, "floor_meals": rate[a] / 2, "apples": 0, "cause": "energy" if i < hunger else "cold"} for i in range(p["cycle"] // 500)] + [
        {"decisions": J.lived(p["cycle"]) - p["cycle"], "floor_meals": 0, "apples": 0, "cause": "unfinished"}]
    return {"plan": p, "cells": {J.key(p, a, n): dict(store=a, seed=seed, net=n, life=p["life"], decisions=J.lived(p["cycle"]), life_cut_at=p["decisions"], rc=0,
                                                      world={"w": 1}, lives=lives(a)) for a, n in p["cells"]}}


def test_not_whole():
    p, u = J.plan(1461), unit(1461, dict.fromkeys(J.STORES, 3.0))
    assert J.not_whole(u, p) == []
    k = J.key(p, "RUNS", 1)
    for f, v in (("rc", 1), ("error", "x"), ("decisions", 50_000), ("decisions", 40_000), ("life_cut_at", 1), ("life", "R3-BK1-lr0"), ("lives", [])):
        x = copy.deepcopy(u)
        x["cells"][k][f] = v
        assert J.not_whole(x, p) == [k], f
    x = copy.deepcopy(u)
    del x["cells"][k]
    assert J.not_whole(x, p) == [k]
    x = copy.deepcopy(u)
    x["cells"][k]["world"] = {"w": 2}
    assert J.not_whole(x, p) == ["two worlds in one replay"]


def test_the_reader_accepts_the_real_timing_kernel():
    assert J.lived(10_000) == 10_016 and J.lived(K.CYCLE) == 50_016
    f = Path("/data/jack-logs/forge/r4/swap/swap_timing.json")
    if f.exists():
        assert J.not_whole(json.loads(f.read_text()), J.plan("timing")) == []


def test_read_once_and_only_whole_and_only_frozen():
    real, out = jl.frozen, J.OUT
    n = np.random.default_rng(4).normal(0, .05, 10)
    with tempfile.TemporaryDirectory(dir="/data/tmp") as d:
        try:
            J.OUT = Path(d)
            jl.frozen = lambda text: False
            refused(J.read, "not FROZEN")
            jl.frozen = lambda text: True
            refused(J.read, "not home")
            own = K.own_rates()
            for i, s in enumerate(K.SEEDS):
                b = own[i] + .2
                J.home(s).write_text(json.dumps(unit(s, {"ALL": b, "EVEN": .7 * b + n[i], "RUNS": b + n[i], "K1R": .6 * b})))
            r = J.read()
            assert (r["judge"]["ROWS"]["says"], r["judge"]["CHAINS"]["says"]) == ("costs him", "helps him") and "MIX" not in r["judge"], r["headline"]
            assert "beside, deciding nothing" in r["headline"]
            refused(J.read, "already read once")
            Path(d, "read.json").unlink()
            x = json.loads(J.home(1465).read_text())
            x["cells"]["ALL|1465|0"]["rc"] = 1
            J.home(1465).write_text(json.dumps(x))
            refused(J.read, "not whole")
        finally:
            jl.frozen, J.OUT = real, out


def test_starvations_can_only_take_an_answer_away_and_nothing_gets_easier():
    n = np.random.default_rng(2).normal(0, .1, (4, 10))
    r = {a: 3.5 * m + n[i] for i, (a, m) in enumerate(zip(J.STORES, (1, .7, 1, .6)))}
    flat = {a: np.full(10, 20.) for a in J.STORES}
    says = lambda h: [K.judge(r, None, h)[q]["says"] for q in ("ROWS", "CHAINS")]
    assert says(None) == says(flat) == ["costs him", "helps him"]
    assert says(dict(flat, EVEN=np.full(10, 30.))) == ["costs him", "helps him"], "both point the same way"
    assert says(dict(flat, EVEN=np.full(10, 10.))) == ["not shown", "not shown"], "he eats less there but starves less"
    rng = np.random.default_rng(5)                     # Holm's divisors are three questions', with HALF or without it
    for _ in range(200):
        x = {a: 3.5 + rng.normal(0, .4, 10) for a in J.STORES}
        x["K1R"] = x["K1R"] - 2
        j = K.judge(x)
        ps = sorted(j[q]["p"] for q in ("ROWS", "CHAINS"))
        assert (min(ps) <= .05 / 3) == any(j[q]["says"] != "not shown" for q in ("ROWS", "CHAINS"))


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f()
            print("ok", k, flush=True)
    print("ALL PASS")
