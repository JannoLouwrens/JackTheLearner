"""e2_read on planted cells only: each branch, refusals, and mutants of the bar caught."""
import json
import tempfile
from pathlib import Path

from experiments import e2_read as E
from experiments import stage2_read as R


def _cells(pairs, over=None):
    over = over or {}
    c = {"B": {}, "F-blind": {}}
    for s, (b, f) in zip(E.SEEDS, pairs):
        for arm, v in (("B", b), ("F-blind", f)):
            c[arm][s] = {"late_meals_per_life": v, "late_lives": 50, "complete": True,
                         "T": E.T, **over.get((arm, s), {})}
    return c


def _raises(fn, match):
    try:
        fn()
    except R.Refused as e:
        assert match in str(e), str(e)
        return
    raise AssertionError("did not refuse")


def test_branches():
    assert E.judge(_cells([(1, 5), (1, 9), (1, 12)]))["verdict"] == "falls"
    assert E.judge(_cells([(30, 5), (30, 9), (1, 12)]))["verdict"] == "eats"
    # exactly 2 x is "falls" (<=), not "eats"
    assert E.judge(_cells([(10, 5), (10, 5), (10, 5)]))["verdict"] == "falls"
    assert E.judge(_cells([(10.01, 5), (10.01, 5), (1, 5)]))["verdict"] == "eats"


def test_refusal_counts_as_neither():
    c = _cells([(30, 5), (1, 9), (1, 12)], {("B", 3103): {"late_meals_per_life": float("nan")}})
    out = E.judge(c)
    assert out["verdict"] == "neither clear" and out["falls"] == 1 and out["eats"] == 1
    assert any("S21" in r for r in out["refused"])
    c = _cells([(1, 5), (1, 9), (1, 12)], {("F-blind", 3102): {"complete": False}})
    out = E.judge(c)
    assert out["verdict"] == "falls" and out["falls"] == 2   # 2 of 3 still clears
    c = _cells([(1, 5), (1, 9), (1, 12)], {("B", 3101): {"T": 500_000}})
    assert any("T 500000" in r for r in E.judge(c)["refused"])
    c = _cells([(1, 5), (1, 9), (1, 12)]); del c["B"][3102]
    assert any("missing" in r for r in E.judge(c)["refused"])


def test_refuses_wrong_arms_and_seeds():
    c = _cells([(1, 5), (1, 9), (1, 12)]); c["A"] = {}
    _raises(lambda: E.judge(c), "unknown arms")
    c = _cells([(1, 5), (1, 9), (1, 12)]); c["B"][3001] = c["B"][3101]
    _raises(lambda: E.judge(c), "outside 3101-3103")


def test_read_once_and_frozen_only():
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        cells = d / "cells"; cells.mkdir()
        for arm, runs in _cells([(1, 5), (1, 9), (1, 12)]).items():
            for s, rec in runs.items():
                (cells / f"s2_{arm}_s{s}.json").write_text(json.dumps(dict(rec, arm=arm, seed=s)))
        draft = d / "draft.md"; draft.write_text("**STATUS: DRAFT**\n")
        _raises(lambda: E.read(cells, draft, d / "r.jsonl"), "not FROZEN")
        frozen = d / "frozen.md"; frozen.write_text("**STATUS: FROZEN 2026-12-09**\n")
        assert E.read(cells, frozen, d / "r.jsonl")["verdict"] == "falls"
        _raises(lambda: E.read(cells, frozen, d / "r.jsonl"), "already read once")


def test_mutants_caught():
    at_bar = _cells([(10, 5), (10, 5), (30, 5)])    # 2 x exactly on two seeds -> falls
    one_falls = _cells([(1, 5), (30, 5), (30, 5)])  # 1 falls, 2 eats -> eats
    for planted, want, name, val in ((at_bar, "falls", "BAR_MULT", 1.9),
                                     (one_falls, "eats", "NEED", 1)):
        assert E.judge(planted)["verdict"] == want
        old = getattr(E, name)
        setattr(E, name, val)
        try:
            assert E.judge(planted)["verdict"] != want, f"mutant {name}={val} not caught"
        finally:
            setattr(E, name, old)


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f(); print("PASS", k)
    print("ALL PASS")
