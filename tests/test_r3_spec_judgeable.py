"""FORGE / J52 round 3: the DRAFT spec must be readable by the ladder's own
judge before it is frozen (r2's lesson: a judge clause that cannot fire).

Rung M is judged by the locked `forge.climb(spec, rows, "M")`, which (a) takes
its entrants from rung S's climbers and (b) needs a control to compare with —
above S that is the yardstick, the best control of the rung below (C5). So the
draft carries r2's rung S unchanged and rebuilds its rows from r2's REAL raw
files with r2's own reader; nothing is re-read for a verdict.

(1) the draft passes validate_spec, the metric on disk is its frozen hash, and
its S rung / candidates are r2's frozen ones; (2) on r2's real rows, rung S
names P2 and P6 (as r2 look 1 did) and the yardstick at M is C5; (3) planted M
rows at the spec's seeds: the rule names ONE climber (k = 1 before L), withholds
an arm under plain variation, and the round stays under its kernel-h line at
the priced unit hours; (4) MUTANT — J52's arm list without C5: nobody climbs;
(5) M seeds are fresh (no seed of r1/r1L/r2).
"""
import glob
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from experiments import forge  # noqa: E402
from experiments.forge.metric import metric_hash  # noqa: E402
from experiments.forge.r2_read import rows_from_units  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DRAFT = os.path.join(ROOT, "experiments/forge/drafts/r3_spec.json")
R2 = os.path.join(ROOT, "experiments/forge/rounds/r2/spec.json")
R2_RAW = "/data/jack-logs/forge/r2/chains"
UNIT_H = 14.88                      # the spec's priced 1M unit (J32's slowest)


def _spec():
    return json.load(open(DRAFT))


def _s_rows(spec):
    files = sorted(glob.glob(os.path.join(R2_RAW, "r2_s*.json")))
    assert len(files) == 10, files
    return rows_from_units(files, spec["outcome"]["metric_sha256"])


def _m_rows(spec, scores):
    M = spec["rungs"]["M"]
    out = []
    for arm, sc in scores.items():
        for s in M["seeds"]:
            out.append({"arm": arm, "rung": "M", "seed": s, "score": sc,
                        "tiebreak": 30.0, "core_hours": 0.0,
                        "kernel_hours": UNIT_H / 3,
                        "metric_sha256": spec["outcome"]["metric_sha256"]})
    return out


SCORES = {"B+K1": 0.79, "B+K1-lr0": 0.0, "P2": 0.86, "P6": 0.82, "C5": 0.78}


def test_draft_validates_and_carries_r2s_frozen_rung_s():
    spec, r2 = _spec(), json.load(open(R2))
    forge.validate_spec(spec)
    assert metric_hash() == spec["outcome"]["metric_sha256"] == r2["outcome"]["metric_sha256"]
    assert spec["outcome"]["requires_eating"] is True
    assert spec["rungs"]["S"]["seeds"] == r2["rungs"]["S"]["seeds"]
    assert spec["rungs"]["S"]["decisions"] == r2["rungs"]["S"]["decisions"]
    strip = lambda c: {k: v for k, v in c.items() if k not in ("ready", "authors_vs_ours", "settings")}  # noqa: E731
    assert [strip(c) for c in spec["candidates"]] == [strip(c) for c in r2["candidates"]]
    assert spec["baseline"] == r2["baseline"] and spec["twins"] == r2["twins"]
    assert not spec["status"].startswith("FROZEN")


def test_real_r2_rows_name_p2_p6_and_yardstick_c5():
    spec = _spec()
    rows = _s_rows(spec)
    c = forge.climb(spec, rows, "S")
    assert c.climbers == ["P2", "P6"], c.reasons
    assert forge.yardstick(spec, rows, "M") == "C5"
    assert sorted(spec["rungs"]["M"]["arms"]) == sorted(["B+K1", *c.climbers, "C5"])
    assert abs(c.spent["kernel_hours"] - 40.23) < 0.05          # the spec's S actual


def test_planted_m_rows_name_one_climber_under_budget():
    spec = _spec()
    rows = _s_rows(spec) + _m_rows(spec, SCORES)
    c = forge.climb(spec, rows, "M")
    assert c.status == "OK", c.reasons
    assert c.entrants == ["P2", "P6"] and c.yardstick == "C5"
    assert c.climbers == ["P2"], c.reasons                       # k = 1 before L
    assert "top third" in c.reasons["P6"]
    assert c.spent["kernel_hours"] <= spec["budget"]["kernel_hours"]
    m_h = UNIT_H / 3 * spec["rungs"]["M"]["cells"]
    assert m_h <= 300                                            # J52's cut line, rung M alone
    # above the base but not above plain variation -> withheld
    c2 = forge.climb(spec, _s_rows(spec) + _m_rows(spec, dict(SCORES, C5=0.90)), "M")
    assert c2.climbers == [] and c2.reasons["P2"].startswith("does not beat plain variation"), c2.reasons


def test_mutant_without_c5_names_nobody():
    spec = _spec()
    sc = {k: v for k, v in SCORES.items() if k != "C5"}
    c = forge.climb(spec, _s_rows(spec) + _m_rows(spec, sc), "M")
    assert c.climbers == []
    assert c.reasons["P2"].startswith("INCOMPLETE: no complete control"), c.reasons


def test_m_seeds_are_fresh_and_twin_on_every_seed():
    spec = _spec()
    M = spec["rungs"]["M"]
    assert M["twin"]["B+K1-lr0"] == M["seeds"]
    lived = set(range(1401, 1416)) | set(range(1421, 1441)) | set(range(1451, 1456))
    assert not lived & set(M["seeds"])
    assert M["cells"] == 10 * (len(M["arms"]) + 1) == 50


if __name__ == "__main__":
    fails = 0
    for n, f in list(globals().items()):
        if n.startswith("test_") and callable(f):
            try:
                f()
                print("PASS", n)
            except Exception as e:  # noqa: BLE001
                fails += 1
                print("FAIL", n, repr(e)[:300])
    print("ALL PASS" if not fails else f"{fails} FAILED")
    sys.exit(1 if fails else 0)
