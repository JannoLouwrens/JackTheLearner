"""J61's 1M page (prereg/e4_d_1m.md): the launcher variant and e41m_read on planted cells. No learner runs.
    PYTHONPATH=. /data/venvs/jack-std/bin/python tests/test_e41m.py"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
from experiments import e41m_read as X     # noqa: E402
from experiments import j24_chain as jc    # noqa: E402
from experiments import j24_launch as jl   # noqa: E402
from experiments.pilot_b2 import arm_cfg   # noqa: E402

HEAD = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
WOBBLE = [0, 2, 4, 1, 3, 2, 0, 3, 1, 4]      # so no two seeds are alike


def refused(fn, match):
    try:
        fn()
    except (X.Refused, jl.rr.Refused) as e:
        assert match in str(e), e
        return
    raise AssertionError(f"not refused: {match}")


def rec(arm, s, m, starve=10):
    """Late = ten finished lives of 50k from 500k on; 99 early meals must never count."""
    life = lambda n, k, c="energy": {"decisions": n, "cause": c, "floor_meals": k, "apples": 0}
    return {"pilot_arm": arm, "seed": s, "T": 1_000_000, "decisions": 1_000_000, "rc": 0, "lives": [life(500_000, 99)] + [life(50_000, m, "energy" if i < starve else "integrity") for i in range(10)]}


def plant(t, m, pin=lambda u: "p", spoil=None, starve=lambda a, s: 10):
    """m(reader arm, seed) -> meals a late life; the page's files through the variant's own pack and names."""
    t = Path(t)
    (t / "chains").mkdir(exist_ok=True), (t / "home").mkdir(exist_ok=True)
    jl.set_variant("e41m")
    try:
        for u in jl.SEEDS:
            c = {f"{a}_s{s}": rec(a, s, m(jc.S2_READER_ARM[a], s), starve(jc.S2_READER_ARM[a], s)) for a, s in jl.cells(u)}
            if spoil and spoil[0] == u:
                next(iter(c.values())).update(spoil[1])
            (t / "chains" / jl.raw_file(u).name).write_text(json.dumps({"pin": pin(u), "cells": c}))
    finally:
        jl.set_variant("j24")
    for u, s in enumerate(X.HOME, 1):
        c = {f"H1M-{a}_s{s}": rec(f"H1M-{a}", s, m(a, s), starve(a, s)) for a in "HZ"}
        (t / "home" / f"h1m_s{u}.json").write_text(json.dumps({"pin": "old", "cells": c}))
    return t


def verdict(m, **kw):
    with tempfile.TemporaryDirectory() as t:
        t = plant(t, m, **kw)
        return X.judge(X.load(t / "chains", t / "home"))


def meals(d=30, h=20, z=5):
    f = dict(D=d, H=h, Z=z)
    return lambda a, s: (f[a](s) if callable(f[a]) else f[a]) + (WOBBLE[X.SEEDS.index(s)] if a == "D" else 0)


def test_variant():
    assert arm_cfg("E41M-D") == arm_cfg("E4-D")
    r = rec("E4-D", 1, 1)
    assert (jc.s2_cell(r)["late_from"], jc.s2_cell(dict(r, pilot_arm="E41M-D"))["late_from"]) == (150_000, 500_000), "why D needs its own name"
    jl.set_variant("e41m")
    try:
        flat = [c for u in jl.SEEDS for c in jl.cells(u)]
        assert len(flat) == len(set(flat)) == 15 and jl.RUN_T == X.T and jl.VENUE == "kaggle-cpu"
        assert set(flat) == {("E41M-D", s) for s in X.SEEDS} | {("H1M-H", s) for s in X.FRESH}
        assert all(sum(a == "E41M-D" for a, _ in jl.cells(u)) == 1 for u in jl.SEEDS), "two D replays pass 19 GB"
        assert not {s for _, s in jl.timing_cells()} & set(X.SEEDS)
        real, text = jl.prereg_at, [b"**STATUS: DRAFT x**\n"]
        jl.prereg_at = lambda pin: text[0]
        try:
            refused(lambda: jl.job_body(1, HEAD), "not FROZEN")
            text[0] = b"**STATUS: FROZEN x**\n"
            for u in jl.SEEDS:
                compile(jl.job_body(u, HEAD), f"e41m_{u}", "exec")
        finally:
            jl.prereg_at = real
    finally:
        jl.set_variant("j24")


def test_each_rule_alone():
    r = verdict(meals())
    assert r["says"] == "D BEATS H at 1M" and r["D_eats_of_5"] == 5 and r["p"]["D over H"] == 1 / 1024
    assert verdict(meals(d=10, h=20, z=2))["says"] == "H BEATS D at 1M"
    one = lambda k, low: (lambda s: low if s in X.HOME[:k] else 30)
    assert verdict(meals(d=one(1, 5)))["D_eats_of_5"] == 4
    r = verdict(meals(d=one(2, 5), h=1))                      # far above H on every seed, but not twice the blind on two
    assert r["D_eats_of_5"] == 3 and "NOT RELIABLE" in r["says"] and "p" not in r
    r = verdict(meals(d=lambda s: 30 if s % 2 else 11, h=20, z=2))
    assert r["says"].startswith("NOT TOLD APART"), r["says"]
    r = verdict(meals(d=lambda s: 60 if s in X.HOME else 17, h=20))
    assert "OPPOSITE" in r["says"], r


def test_more_food_must_not_come_with_more_starving():
    few = lambda who, k=1: (lambda a, s: 10 - k * (a == who and s == 3121))      # one starvation fewer on one seed decides
    lose = meals(d=10, h=20, z=2)
    r = verdict(meals(), starve=few("H"))
    assert r["says"].startswith("D EATS MORE BUT STARVES MORE") and r["late_starvations"] == {"D": 100, "H": 99} and r["p"]["D over H"] <= .05
    assert verdict(meals(), starve=few("D"))["says"] == "D BEATS H at 1M"
    assert verdict(lose, starve=few("D"))["says"].startswith("H EATS MORE BUT STARVES MORE")
    assert verdict(lose, starve=few("H"))["says"] == "H BEATS D at 1M"
    same = meals(d=lambda s: 30 if s % 2 else 11, h=20, z=2)
    assert verdict(same, starve=few("D", 9))["says"].startswith("NOT TOLD APART")      # it can only take a win away, never give one


def test_no_meal_is_named_and_early_meals_do_not_count():
    r = verdict(lambda a, s: 0 if (a, s) == ("H", 3121) else dict(D=30, H=20, Z=5)[a])
    assert r["named"] == ["H s3121: no late meal, counted as half of one"] and r["D_over_H"][3121] == 600.0
    assert r["per_1k"]["D"][3122] == 0.6


def test_refusals():
    for spoil, why in (((3, {"error": "boom"}), "not whole"), ((3, {"rc": 1}), "not whole"), ((3, {"cut": True}), "not whole"),
                       ((3, {"T": 300_000}), "not whole"), ((3, {"seed": 3122}), "twice"), ((3, {"pilot_arm": "E4-D"}), "not whole")):
        refused(lambda: verdict(meals(), spoil=spoil), why)
    refused(lambda: verdict(meals(), pin=lambda u: "pq"[u == 2]), "2 pins")
    with tempfile.TemporaryDirectory() as t:
        t = plant(t, meals())
        page = t / "p.md"
        page.write_text("**STATUS: DRAFT x**\n")
        refused(lambda: X.read(t, page, t / "home"), "not FROZEN")
        page.write_text("**STATUS: FROZEN x**\n")
        assert X.read(t, page, t / "home")["says"] == "D BEATS H at 1M"
        refused(lambda: X.read(t, page, t / "home"), "already read")
        (t / "read.json").unlink()
        (t / "home/h1m_s2.json").unlink()
        refused(lambda: X.read(t, page, t / "home"), "not home")


def test_home_rows_read_as_their_page_says():
    if not X.h1m_read.CHAINS.exists():
        return print("SKIP home rows: not on this machine")
    old, bad = X._take(sorted(X.h1m_read.CHAINS.glob("h1m_s*.json")), {(a, s) for a in "HZ" for s in X.HOME})
    assert not bad and [round(old[("H", s)]["rate"], 2) for s in X.HOME] == [3.55, 2.51, 2.87, 3.30, 2.58]
    assert [round(old[("Z", s)]["late"], 2) for s in X.HOME] == [11.01, 8.04, 5.51, 7.20, 13.80]


if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_"):
            f()
            print("ok", n)
