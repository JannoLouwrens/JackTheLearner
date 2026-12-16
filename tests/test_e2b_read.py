"""e2b_read on planted cells only (J53): each ruler, refusals, e2c's credit rule,
frozen + read-once, mutants of the bar caught, and the seam the real read crosses
(`j24_launch --variant e2b export` -> `jc.s2_cell` late >= 150k -> `stage2_read.load`)."""
import json
import tempfile
from pathlib import Path

from experiments import e2b_read as E
from experiments import j24_chain as jc
from experiments import j24_launch as jl
from experiments import stage2_read as R


def _cells(variant, vals, over=None):
    """vals: {arm: (v3101, v3102, v3103)} including "Z"."""
    over = over or {}
    c = {}
    for arm, vs in vals.items():
        c[arm] = {s: {"late_meals_per_life": v, "late_lives": 9, "complete": True, "T": E.T,
                      "late_from": E.LATE_FROM, **over.get((arm, s), {})}
                  for s, v in zip(E.SEEDS, vs)}
    return c


def _raises(fn, match):
    try:
        fn()
    except R.Refused as e:
        assert match in str(e), str(e)
        return
    raise AssertionError(f"did not refuse ({match})")


Z = (5.0, 9.0, 12.0)


def test_rulers_e2b():
    out = E.judge(_cells("e2b", {"Z": Z, "N": (1, 1, 12), "NB": (11, 19, 1),
                                 "S": (6, 9, 12)}), "e2b")
    a = out["arms"]
    assert a["N"]["verdict"] == "harms" and a["N"]["harms"] == 2
    assert a["NB"]["verdict"] == "eats" and a["NB"]["eats"] == 2
    assert a["S"]["verdict"] == "neither" and a["S"]["eats"] == 0 and a["S"]["harms"] == 0
    # exactly 2 x is not "eats"; exactly 0.5 x is not "harms" (strict, as written)
    a = E.judge(_cells("e2b", {"Z": Z, "N": (2.5, 4.5, 6), "NB": (10, 18, 24),
                               "S": (10.01, 18.01, 1)}), "e2b")["arms"]
    assert a["N"]["verdict"] == "neither" and a["NB"]["verdict"] == "neither"
    assert a["S"]["verdict"] == "eats"
    # Z zero: anything above zero eats, nothing can harm
    a = E.judge(_cells("e2b", {"Z": (0, 0, 0), "N": (0, 0, 0), "NB": (1, 1, 0),
                               "S": (0, 0, 0)}), "e2b")["arms"]
    assert a["NB"]["verdict"] == "eats" and a["N"]["verdict"] == "neither"


def test_refusals_count_as_neither():
    # Z refused on a seed -> every arm's seed refused there
    c = _cells("e2b", {"Z": Z, "N": (1, 1, 1), "NB": (30, 30, 1), "S": (6, 9, 12)},
               {("Z", 3101): {"late_meals_per_life": float("nan")}})
    out = E.judge(c, "e2b")
    assert out["arms"]["NB"]["verdict"] == "neither" and out["arms"]["NB"]["eats"] == 1
    assert out["arms"]["N"]["verdict"] == "harms"          # 3102 + 3103 still clear
    assert any("Z s3101" in r and "S21" in r for r in out["refused"])
    for o, m in (({"complete": False}, "not whole"), ({"T": 1_000_000}, "T 1000000"),
                 ({"late_from": 500_000}, "late counted from 500000"),
                 ({"late_lives": 0}, "S21")):
        c = _cells("e2b", {"Z": Z, "N": Z, "NB": Z, "S": Z}, {("S", 3102): o})
        out = E.judge(c, "e2b")
        assert out["arms"]["S"]["per_seed"][3102]["call"] == "refused", o
        assert any(m in r for r in out["refused"]), (o, out["refused"])
    c = _cells("e2b", {"Z": Z, "N": Z, "NB": Z, "S": Z}); del c["NB"][3103]
    assert any("NB s3103: missing" in r for r in E.judge(c, "e2b")["refused"])


def test_refuses_wrong_arms_and_seeds():
    c = _cells("e2b", {"Z": Z, "N": Z, "NB": Z, "S": Z, "H": Z})
    _raises(lambda: E.judge(c, "e2b"), "unknown arms")
    c = _cells("e2c", {"Z": Z, "H": Z, "HY": Z, "S": Z})
    _raises(lambda: E.judge(c, "e2c"), "unknown arms")
    c = _cells("e2b", {"Z": Z, "N": Z, "NB": Z, "S": Z}); c["S"][3001] = c["S"][3101]
    _raises(lambda: E.judge(c, "e2b"), "outside 3101-3103")


def test_e2c_credit_rule():
    out = E.judge(_cells("e2c", {"Z": Z, "H": (20, 20, 20), "HY": (5, 9, 12)}), "e2c")
    assert out["arms"]["H"]["verdict"] == "eats" and out["H_credited"] is True
    out = E.judge(_cells("e2c", {"Z": Z, "H": (20, 20, 20), "HY": (20, 20, 1)}), "e2c")
    assert out["arms"]["HY"]["verdict"] == "eats" and out["H_credited"] is False
    out = E.judge(_cells("e2c", {"Z": Z, "H": (6, 9, 12), "HY": Z}), "e2c")
    assert out["H_credited"] is False


def test_mutants_of_the_bar_are_caught():
    c = _cells("e2b", {"Z": Z, "N": (2.6, 4.6, 6.1), "NB": (10.5, 18.5, 1), "S": Z})
    base = E.judge(c, "e2b")["arms"]
    assert base["NB"]["verdict"] == "eats" and base["N"]["verdict"] == "neither"
    for name, val, arm, want in (("EATS_MULT", 2.2, "NB", "eats"),
                                 ("HARMS_MULT", 0.6, "N", "neither"),
                                 ("NEED", 3, "NB", "eats")):
        old = getattr(E, name)
        try:
            setattr(E, name, val)
            got = E.judge(c, "e2b")["arms"][arm]["verdict"]
            assert got != want, f"mutant {name}={val} not caught"
        finally:
            setattr(E, name, old)


def test_read_once_and_frozen_only():
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        pre = d / "p.md"
        pre.write_text("# x\n**STATUS: DRAFT 2026-12-14** frozen later\n")
        cd = d / "cells"; cd.mkdir()
        for arm, vs in (("Z", Z), ("N", Z), ("NB", (30, 30, 30)), ("S", Z)):
            for s, v in zip(E.SEEDS, vs):
                (cd / f"s2_{arm}_s{s}.json").write_text(json.dumps(
                    {"arm": arm, "seed": s, "late_meals_per_life": v, "late_lives": 4,
                     "complete": True, "T": E.T, "late_from": E.LATE_FROM}))
        reads = d / "reads.jsonl"
        _raises(lambda: E.read("e2b", cd, pre, reads), "not FROZEN")
        assert not reads.exists()
        pre.write_text("# x\n**STATUS: FROZEN 2026-12-15 (`abc`)**\n")
        out = E.read("e2b", cd, pre, reads)
        assert out["arms"]["NB"]["verdict"] == "eats" and reads.exists()
        _raises(lambda: E.read("e2b", cd, pre, reads), "already read once")
        _raises(lambda: E.read("e2x", cd, pre, reads), "unknown variant")
    # the real families: both came home and were read ONCE on 12-15 (e2b 14:38, e2c
    # 20:22) -> a second real read refuses "already read once" and the once-file is
    # untouched. (Before 12-15 this asserted "not home"; the state moved, not the rule.)
    # Read against a COPY of the once-file, so a broken guard cannot append to the real one.
    for v, spec in E.VARIANTS.items():
        assert spec["reads"].exists() and spec["reads"].read_text().strip(), f"{v}: once-file gone"
        with tempfile.TemporaryDirectory() as td:
            once = Path(td) / "reads.jsonl"
            once.write_bytes(spec["reads"].read_bytes())
            _raises(lambda: E.read(v, reads=once), "already read once")
            assert once.read_bytes() == spec["reads"].read_bytes(), f"{v}: refused read wrote"
    with tempfile.TemporaryDirectory() as td:
        reads = Path(td) / "reads.jsonl"
        pre = Path(td) / "pre.md"
        pre.write_text("# x\n**STATUS: FROZEN 2026-12-15 (`abc`)**\n")
        _raises(lambda: E.read("e2b", Path(td) / "empty", pre, reads), "not home")
        assert not reads.exists(), "a read of an absent family wrote the once-file"


def _rec(arm, seed, lives):
    """lives: [(decisions, meals)], the last one unfinished."""
    out = [{"decisions": n, "cause": "starved", "floor_meals": m, "apples": 0}
           for n, m in lives]
    out[-1]["cause"] = "unfinished"
    return {"pilot_arm": arm, "seed": seed, "T": sum(n for n, _ in lives),
            "decisions": sum(n for n, _ in lives), "lives": out}


def test_export_seam_late_from_150k():
    """The seam the real read crosses. A life starting at 149,999 is NOT late; one at
    150,000 is; the unfinished life never counts. S2 arms keep 500k (unchanged)."""
    r = _rec("E2B-NB", 3101, [(149_999, 50), (1, 0), (100_000, 7), (49_999, 3), (50_001, 1)])
    c = jc.s2_cell(r)
    assert c["complete"] and c["arm"] == "NB" and c["late_from"] == 150_000
    assert c["late_lives"] == 2 and c["late_meals_per_life"] == 5.0, c
    r0 = _rec("E2B-NB", 3101, [(149_999, 50), (150_001, 1)])
    assert jc.s2_cell(r0)["late_lives"] == 0                # 149,999 start: not late
    s2 = _rec("S2-B", 3001, [(500_000, 1), (200_000, 3), (300_000, 1)])
    assert jc.s2_cell(s2)["late_from"] == 500_000 and jc.s2_cell(s2)["late_meals_per_life"] == 3.0
    for arm in jc.E2CM_ONLY:
        assert jc.s2_cell(_rec(arm, 3101, [(150_000, 1), (100_000, 4), (50_000, 1)]))[
            "late_from"] == 150_000
    j24 = (jl.PREREG, jl.ARMS, jl.OUT, jl.SEGS, jl.TAG, jl.SEEDS, jl.PACK, jl.RUN_T)
    with tempfile.TemporaryDirectory() as td:
        try:
            for variant in ("e2b", "e2c"):
                jl.set_variant(variant)
                jl.OUT = Path(td) / variant
                vals = {}
                for u in jl.SEEDS:
                    cl = {}
                    for a, sd in jl.cells(u):
                        m = 4 if a.endswith("-Z") else 20
                        cl[f"{a}_s{sd}"] = _rec(a, sd, [(150_000, 1), (100_000, m), (50_000, 0)])
                        vals.setdefault(jc.S2_READER_ARM[a], []).append(m)
                    jl.raw_file(u).parent.mkdir(parents=True, exist_ok=True)
                    jl.raw_file(u).write_text(json.dumps({"cells": cl, "pin": "x",
                                                          "kernel": {"job_id": "k"}}))
                wrote = jl.export_s2()
                assert len(wrote) == 3 * len(jl.cells(jl.SEEDS[0])), wrote
                assert jl.export_s2() == [], "a cell is written once"
                out = E.judge(R.load(jl.OUT / "cells"), variant)
                assert out["refused"] == [], out["refused"]
                assert all(a["verdict"] == "eats" for a in out["arms"].values()), out
        finally:
            jl.set_variant("j24")
    assert (jl.PREREG, jl.ARMS, jl.OUT, jl.SEGS, jl.TAG, jl.SEEDS, jl.PACK, jl.RUN_T) == j24


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f()
    print("ALL PASS")
