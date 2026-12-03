"""Planted tests for round 1-L's LATE reader (ORDERS J18 step 2, ruling 153)
on SYNTHETIC lives only — no tranche-2 byte is opened. Expected verdicts are
worked from the frozen rule (prereg r1L_late.md, computed there with the
locked boschloo_p): 10/0 and 6/1 pass at alpha 0.025; 7/2 (p 0.0414) and a
null do not; K1 LOWER with a small p is NOT SHOWN (sign); a crashed run
reads 0.0 and is counted, never dropped; a tranche-1 file or seed, another
arm, an unfrozen prereg and a missing run all refuse.
Run: /data/venvs/jackthelearner/bin/python -m tests.test_forge_r1L_late_read
"""
import json

from experiments.forge import Refused
from experiments.forge import r1L_late_read as LR
from experiments.forge import r1L_read as R
from experiments.forge.metric import metric_hash

SPEC = json.loads((R.ROUND / "spec.json").read_text())
SHA, PIN = "s" * 64, "b" * 40
T = SPEC["rungs"]["L"]["decisions"]
FROZEN = "# x\n\n**STATUS: FROZEN 2026-12-03 UTC (ruling 153)**\n"
DRAFT = "# x\n\n**STATUS: DRAFT 2026-12-02 UTC — NOT FROZEN**\n"


def life(cause, intake=0.0, drain=1.0):
    return {"decisions": 9000, "floor_meals": 6 if intake else 0, "apples": 0,
            "cause": cause, "intake": intake, "basal_drain": drain}


FED, STARVED = life("capped", 3.0, 1.5), life("starved")
N = T // 9000 + 1


def rec(arm, seed, fed, crash=False):
    r = {"arm": arm, "seed": seed, "T": T, "decisions": T + 8000, "rc": 0,
         "world": {k: SPEC["world"][k] for k in R._WORLD},
         "forge": {"rung": "L", "code_head": PIN, "settings": R.rule_settings(SPEC, arm)},
         "lives": [FED if fed else STARVED] * N}
    if crash:
        r["rc"] = 1
    return r


def folder(k1_keep, ef_keep, crash=(), drop=None, prefix="L_g2-", seeds=LR.SEEDS, arms=("K1", "E-food")):
    """k1_keep/ef_keep = how many of the arm's seeds (the first ones) keep eating."""
    keep = {"K1": k1_keep, "E-food": ef_keep}
    cells = [(a, s) for a in arms for s in seeds if (a, s) != drop]
    mk = lambda a, s: rec(a, s, seeds.index(s) < keep.get(a, 0), (a, s) in crash)  # noqa: E731
    return {f"{prefix}{j // 4}.json": {"round": "r1L", "rung": "L", "pin": PIN, "spec_sha256": SHA,
                                        "cells": {f"{a}_s{s}": mk(a, s) for a, s in cells[j:j + 4]}}
            for j in range(0, len(cells), 4)}


def go(files, prereg=FROZEN, **kw):
    args = dict(prereg_text=prereg, spec_sha=SHA, freeze_sha=SHA, code_hash=metric_hash())
    args.update(kw)
    return LR.read_late(SPEC, files, **args)


def refused(fn, text):
    try:
        fn()
    except Refused as e:
        assert text in str(e), e
        return
    raise AssertionError(f"not refused ({text})")


def test_planted_winner_10_0_differs():
    out = go(folder(10, 0))
    t = out["late"]
    assert t["decision"] == "A_DIFFERS_LATE" and t["keep"] == (10, 0) and t["p"] < 1e-5, t
    assert out["rates"]["K1"] == [1.0] * 10 and out["rates"]["E-food"] == [0.0] * 10
    assert t["baseline_reproduced_forgetting"] is True


def test_6_1_passes_7_2_does_not():
    t = go(folder(6, 1))["late"]
    assert t["decision"] == "A_DIFFERS_LATE" and abs(t["p"] - 0.0228) < 5e-4, t
    t = go(folder(7, 2))["late"]
    assert t["decision"] == "NOT SHOWN LATE" and abs(t["p"] - 0.0414) < 5e-4, t


def test_null_copies_not_shown_and_sanity_fires():
    t = go(folder(5, 5))["late"]
    assert t["decision"] == "NOT SHOWN LATE" and t["p"] > 0.5, t
    assert t["baseline_reproduced_forgetting"] is False      # 5 of 10 baseline keepers >= 3


def test_sign_k1_lower_is_not_shown():
    t = go(folder(0, 10))["late"]
    assert t["p"] < 1e-5 and t["decision"] == "NOT SHOWN LATE", t


def test_crash_counts_zero_never_dropped():
    out = go(folder(7, 1, crash={("K1", 1431)}))   # one of K1's 7 eaters crashed
    assert len(out["rates"]["K1"]) == 10 and out["rates"]["K1"][0] == 0.0, out["rates"]
    assert out["late"]["keep"] == (6, 1) and out["not_ok"] == {"K1_s1431": "crash"}, out


def test_keep_cut_is_at_least_half():
    t = LR.late_verdict({"K1": [0.5] * 6 + [0.49] * 4, "E-food": [0.49] * 9 + [0.5]})
    assert t["keep"] == (6, 1) and t["decision"] == "A_DIFFERS_LATE", t


def test_refusals():
    refused(lambda: go(folder(10, 0), prereg=DRAFT), "not FROZEN")
    refused(lambda: go(folder(10, 0, prefix="L_g1-")), "not a tranche-2 file")
    refused(lambda: go(folder(10, 0, seeds=(1421,) + LR.SEEDS[1:])), "seeds 1431-1440")
    refused(lambda: go(folder(10, 0, arms=("K1", "E-food", "K2"))), "K1/E-food")
    refused(lambda: go(folder(10, 0, drop=("E-food", 1437))), "missing")
    refused(lambda: go(folder(10, 0), spec_sha="x" * 64), "differs from the freeze")
    refused(lambda: go(folder(10, 0), code_hash="0" * 64), "metric code")


def test_real_prereg_is_frozen():
    assert LR.prereg_frozen(LR.PREREG.read_text())
    assert not LR.prereg_frozen(DRAFT)


if __name__ == "__main__":
    import sys
    fails = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print("PASS", name)
            except Exception as exc:
                fails += 1
                print("FAIL", name, repr(exc))
    sys.exit(1 if fails else 0)
