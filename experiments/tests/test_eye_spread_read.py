"""Planted reads for experiments/eye_spread_read.py — synthetic cells only."""
import json
import tempfile
from pathlib import Path

from experiments import eye_spread_read as SR

H = SR.H_SEEDS


def cell(r, meals=100, reloc=None, complete=True):
    return {"late_rate": r, "meals": meals, "meal_steps_alive": meals,
            "relocations": meals if reloc is None else reloc, "complete": complete}


def probe(hs=(2.0, 2.2, 1.8, 2.1, 1.9), f=0.3):
    return {"H-bins16": {s: cell(r) for s, r in zip(H, hs)}, "F-blind": {3291: cell(f)}}


def test_runnable_when_holder_clears_2F_on_5():
    v = SR.judge(probe())
    assert v["outcome"] == "RUNNABLE_500K" and v["learnability"]["above_2F_of_5"] == 5


def test_take_1m_when_only_3_clear():
    v = SR.judge(probe(hs=(2.0, 2.0, 2.0, 0.5, 0.4), f=0.3))
    assert v["outcome"] == "TAKE_1M_OR_RETURN" and v["learnability"]["above_2F_of_5"] == 3
    assert v["learnability"]["above_F_of_5"] == 5


def test_lost_holder_counts_against():
    w = probe(hs=(2.0, 2.0, 2.0, 2.0, 0.1))
    w["H-bins16"][3292]["complete"] = False   # 4 clear 2F, one is not whole -> 3
    v = SR.judge(w)
    assert v["outcome"] == "TAKE_1M_OR_RETURN" and "H-bins16/s3292" in v["lost"]
    assert v["spread"]["holder_n"] == 4


def test_world_broken_first():
    w = probe()
    w["H-bins16"][3293]["relocations"] = 99
    assert SR.judge(w)["outcome"] == "WORLD_BROKEN"


def test_f_zero_is_vacuous_and_rates_printed():
    v = SR.judge(probe(f=0.0))
    assert v["learnability"]["vacuous_2F"] and "s3291 2.000" in v["learnability"]["note"]


def test_floor_lost():
    w = probe()
    del w["F-blind"][3291]
    assert SR.judge(w)["outcome"] == "NO_FLOOR"


def test_cv_interval_matches_prereg_factors():
    lo, hi = SR.cv_interval(1.0, 1.0, 4)
    assert abs(lo - 0.65) < 0.01 and abs(hi - 2.37) < 0.01
    v = SR.judge(probe())
    s = v["spread"]
    assert s["n_at_cv"] == SR.n_race(s["cv"]) and s["n_at_cv_upper"] > s["n_at_cv"]
    assert SR.n_race(0.25) == 16   # 15.7 x 1 -> 16


def test_refuses_race_seed_and_unknown_arm():
    for bad in ({"H-bins16": {3201: cell(1.0)}}, {"F-blind": {3292: cell(1.0)}},
                {"C-hind": {3291: cell(1.0)}}):
        try:
            SR.judge(bad)
        except SR.Refused:
            continue
        raise AssertionError(f"not refused: {bad}")


def test_read_refuses_draft_and_second_read():
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        cells = d / "cells"
        cells.mkdir()
        for arm, cs in probe().items():
            for s, c in cs.items():
                (cells / f"er_{arm}_s{s}.json").write_text(json.dumps(c))
        draft = d / "p.md"
        draft.write_text("# x\n\n**STATUS: DRAFT\n")
        try:
            SR.read(cells, prereg=draft)
            raise AssertionError("draft read")
        except SR.Refused:
            pass
        frozen = d / "f.md"
        frozen.write_text("# x\n\n**STATUS: FROZEN test\n")
        assert SR.read(cells, prereg=frozen)["outcome"] == "RUNNABLE_500K"
        assert (d / "spread_read.json").exists()
        try:
            SR.read(cells, prereg=frozen)
            raise AssertionError("second read allowed")
        except SR.Refused:
            pass


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok", name)
    print("PASS")
