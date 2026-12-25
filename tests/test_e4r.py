"""J61's repeat of E4-D and J64's rerun: the two launcher variants and e4r_read, on planted cells. No learner runs.
    PYTHONPATH=. /data/venvs/jack-std/bin/python tests/test_e4r.py"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
from experiments import e4r_read as X      # noqa: E402
from experiments import j24_chain as jc    # noqa: E402
from experiments import j24_launch as jl   # noqa: E402

HEAD = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
OK = {"D": 12, "D-N": 2, "Z": 2, "H": 6}


def refused(fn, match):
    try:
        fn()
    except (X.Refused, jl.rr.Refused) as e:
        assert match in str(e), e
        return
    raise AssertionError(f"not refused: {match}")


def body(u, text):
    real, jl.prereg_at = jl.prereg_at, lambda pin: text
    try:
        return jl.job_body(u, HEAD)
    finally:
        jl.prereg_at = real


def rec(arm, s, m):
    life = lambda n, k, c="starved": {"decisions": n, "cause": c, "floor_meals": k, "apples": 0}
    lives = [life(150_000, 99), life(100_000, m), life(50_000, 50, "unfinished")]
    if m is None:                                             # no finished late life
        lives = [life(150_000, 99), life(150_000, 50, "unfinished")]
    return {"pilot_arm": arm, "seed": s, "T": 300_000, "decisions": 300_000, "rc": 0, "lives": lives}


def units(base, meals, pin=lambda u: "p"):
    """meals(arm, seed) -> planted late meals a life; through the variant's own pack and file names."""
    (base / "chains").mkdir(exist_ok=True)
    jl.set_variant("e4r")
    try:
        for u in jl.SEEDS:
            c = {f"{a}_s{s}": rec(a, s, meals(jc.S2_READER_ARM[a], s)) for a, s in jl.cells(u)}
            (base / "chains" / jl.raw_file(u).name).write_text(json.dumps({"pin": pin(u), "cells": c}))
    finally:
        jl.set_variant("j24")


def verdict(meals):
    with tempfile.TemporaryDirectory() as t:
        units(Path(t), meals)
        return X.judge(X.load(Path(t) / "chains"))


def test_e4r_variant():
    jl.set_variant("e4r")
    try:
        flat = [c for u in jl.SEEDS for c in jl.cells(u)]
        assert len(flat) == len(set(flat)) == 20 and {s for _, s in flat} == set(X.SEEDS) == set(range(3111, 3116))
        assert all(len({s for _, s in jl.cells(u)}) == 1 for u in jl.SEEDS), "a seed's four cells share a machine"
        assert set(jc.E4R_ARMS) <= set(jc.CARRIED_ARMS) and {jc.S2_READER_ARM[a] for a in jc.E4R_ARMS} == set(X.ARMS)
        assert (jl.RUN_T, jl.VENUE, jl.MAX_SEGS) == (300_000, "kaggle-gpu", 2)
        assert not {s for v in jl.VENUES for _, s in jl.timing_cells(v)} & set(X.SEEDS)
        compile(jl.timing_body(HEAD, venue="kaggle-gpu"), "timing", "exec")
        refused(lambda: body(1, b"**STATUS: DRAFT x**\n"), "not FROZEN")
        for u in jl.SEEDS:
            b = body(u, b"**STATUS: FROZEN x**\n")
            compile(b, f"e4r_{u}", "exec")
            assert "JACK_REQUIRE_GPU" in b and all(a in b for a, _ in jl.cells(u))
    finally:
        jl.set_variant("j24")


def test_r4r_variant():
    spec = json.loads((REPO / "experiments/forge/rounds/r4/spec.json").read_text())["rerun"]
    jl.set_variant("r4r")
    try:
        flat = [c for u in jl.SEEDS for c in jl.cells(u)]
        assert len(jl.SEEDS) == 14 and jl.RUN_T == spec["decisions"] and jl.VENUE == "kaggle-cpu"
        assert len(flat) == 40 and set(flat) == {(a, s) for a in ("R4-BK1", "R4-P6") for s in spec["seeds"]}
        compile(jl.job_body(1, HEAD), "r4r", "exec")          # the real spec, frozen
        assert jl.raw_file(1) == Path("/data/jack-logs/forge/r4/rerun/chains/r4r_s1.json")   # where r4_read looks
        assert sum(v["out"] == jl.OUT for v in jl.VARIANTS.values()) == 1
    finally:
        jl.set_variant("j24")


def test_clauses_one_at_a_time():
    base = lambda a, s: OK[a]
    assert verdict(base)["repeats"]
    miss = lambda k, **kw: (lambda a, s: kw.get(a.replace("-", "_"), OK[a]) if s < 3111 + k else OK[a])
    assert verdict(miss(1, D=4))["repeats"], "4 of 5 is enough (4 is not > 2 x 2)"
    assert not verdict(miss(2, D=4))["repeats"], "3 of 5 is not"
    r = verdict(miss(2, D_N=6))
    assert r["seeds_of_5"] == dict(r["seeds_of_5"], eats=5, sees=3, twin_eats=2) and not r["repeats"]   # `sees` alone
    r = verdict(miss(3, D_N=5))
    assert r["seeds_of_5"]["sees"] == 5 and r["seeds_of_5"]["twin_eats"] == 3 and not r["repeats"]      # `twin eats` alone
    r = verdict(miss(2, D=None))
    assert len(r["named"]) == 2 and not r["repeats"], "no late life wins nothing"
    assert verdict(miss(5, H=99))["seeds_of_5"]["D_over_H"] == 0 and verdict(miss(5, H=99))["repeats"], "H decides nothing"
    need, X.NEED = X.NEED, 3
    try:
        assert verdict(miss(2, D=4))["repeats"], "mutant NEED 3 not visible"
    finally:
        X.NEED = need


def test_read_once():
    with tempfile.TemporaryDirectory() as t:
        t = Path(t)
        page = t / "p.md"
        units(t, lambda a, s: OK[a])
        page.write_text("**STATUS: DRAFT x**\n")
        refused(lambda: X.read(t, page), "not FROZEN")
        page.write_text("**STATUS: FROZEN x**\n")
        units(t, lambda a, s: OK[a], pin=str)
        refused(lambda: X.read(t, page), "pins")
        units(t, lambda a, s: OK[a])
        gone = t / "chains/e4r_s2.json"
        gone.rename(t / "x")
        refused(lambda: X.read(t, page), "not home")
        (t / "x").rename(gone)
        assert X.read(t, page)["per_seed"][3111]["per_1k"]["D"] > 0
        refused(lambda: X.read(t, page), "already read once")


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f()
            print("ok", k)
    print("ALL PASS")
