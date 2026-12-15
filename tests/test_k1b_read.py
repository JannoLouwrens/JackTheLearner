"""Planted tests for experiments/k1b_read.py (J55): both gates both ways, the
gates independent of each other, HOLDS/FALLS/DEGRADES, W = 0, refusals, once."""
import json
import math
import tempfile
from pathlib import Path

from experiments import k1b_read as K


def _s(w=(0.5, 0.5, 0.5), f=(0.5, 0.5, 0.5), r=(0.5, 0.5, 0.5), twin=0.02):
    d = {("K1B-W-lr0", 3301): twin}
    for arm, vs in (("K1B-W", w), ("K1B-F", f), ("K1B-R", r)):
        d.update({(arm, s): v for s, v in zip(K.SEEDS, vs)})
    return d


def _raises(fn, match):
    try:
        fn()
    except K.Refused as e:
        assert match in str(e), e
        return
    raise AssertionError(f"did not refuse ({match})")


def _rec(arm, seed, lives, **kw):
    return {"pilot_arm": arm, "seed": seed, "T": K.T, "decisions": K.T, "rc": 0,
            "lives": lives, **kw}


def _lives(sustained):   # ten 100k lives; the late five capped and fed iff sustained
    return [{"decisions": 100_000, "cause": "capped" if (i >= 5 and sustained) else "starved",
             "intake": 2.0 if sustained else 0.0, "basal_drain": 1.0, "meals": 0}
            for i in range(10)]


def main():
    j = K.judge(_s())
    assert not j["VOID"] and not j["NOT_JUDGED"]
    assert j["arms"]["K1B-F"]["verdict"] == "HOLDS"
    # the order's branch: F FALLS, R HOLDS
    j = K.judge(_s(f=(0.1, 0.2, 0.5), r=(0.45, 0.4, 0.1)))
    assert j["arms"]["K1B-F"]["verdict"] == "FALLS", j
    assert j["arms"]["K1B-R"]["verdict"] == "HOLDS", j          # 0.9, 0.8 >= 0.8
    j = K.judge(_s(f=(0.3, 0.3, 0.5)))                          # r 0.6, 0.6, 1.0
    assert j["arms"]["K1B-F"]["verdict"] == "DEGRADES" and abs(j["arms"]["K1B-F"]["mean_r"] - 0.7333) < 1e-3
    # boundaries: r exactly 0.80 holds, exactly 0.50 does not fall
    assert K.judge(_s(f=(0.4, 0.4, 0.0)))["arms"]["K1B-F"]["verdict"] == "HOLDS"
    assert K.judge(_s(f=(0.25, 0.25, 0.5)))["arms"]["K1B-F"]["verdict"] == "DEGRADES"
    # VOID: twin alone, at the floor, never compared to W (ruling 219 (c))
    j = K.judge(_s(twin=0.10))
    assert j["VOID"] and j["arms"] == {}
    j = K.judge(_s(twin=0.099, w=(0.05, 0.5, 0.5)))             # W 0.05 on 3301 < twin: NOT void
    assert not j["VOID"] and not j["NOT_JUDGED"], j
    # NOT JUDGED: W < 0.176 on >= 2/3; independent of the twin
    j = K.judge(_s(w=(0.17, 0.1, 0.9)))
    assert j["NOT_JUDGED"] and not j["VOID"] and j["arms"] == {}
    assert not K.judge(_s(w=(0.176, 0.1, 0.9)))["NOT_JUDGED"]
    j = K.judge(_s(w=(0.0, 0.0, 0.9), twin=0.5))                # both print, each its own fact
    assert j["VOID"] and j["NOT_JUDGED"]
    # W = 0 on a seed: r = 1 if X = 0, inf if X > 0
    j = K.judge(_s(w=(0.0, 0.5, 0.5), f=(0.0, 0.1, 0.1), r=(0.2, 0.1, 0.1)))
    assert j["arms"]["K1B-F"]["r"][3301] == 1.0 and math.isinf(j["arms"]["K1B-R"]["r"][3301])
    # not home -> refused, nothing judged
    s = _s(); del s[("K1B-R", 3303)]
    _raises(lambda: K.judge(s), "not home")
    # mutant: a judge that compares the twin to W (the pre-219 draft) is caught
    def mutant(scores):          # pre-219 draft: the twin also VOIDs when it reaches K1-W
        out = K.judge(scores)
        out["VOID"] = out["VOID"] or scores[("K1B-W-lr0", 3301)] >= scores[("K1B-W", 3301)]
        return out
    planted = _s(twin=0.02, w=(0.01, 0.5, 0.5))
    assert mutant(planted)["VOID"] and not K.judge(planted)["VOID"]
    # records: score, cut refused, crash scores 0
    v, note = K.score(_rec("K1B-W", 3301, _lives(True)))
    assert v == 1.0 and note is None, (v, note)
    v, _ = K.score(_rec("K1B-W", 3301, _lives(False)))
    assert v == 0.0
    v, note = K.score(_rec("K1B-F", 3302, _lives(True), error="boom"))
    assert v == 0.0 and "scores 0" in note
    _raises(lambda: K.score(_rec("K1B-F", 3302, _lives(True), cut=True)), "cut")
    # read: draft refuses; frozen reads ONCE; metric hash pinned
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        (td / "rec").mkdir()
        units = {}
        for arm, seed in K.CELLS:
            u = 4 if arm == "K1B-W-lr0" else seed - 3300
            units.setdefault(u, {})[f"{arm}_s{seed}"] = _rec(arm, seed, _lives(arm != "K1B-W-lr0"))
        for u, cells in units.items():
            (td / "rec" / f"k1b_s{u}.json").write_text(json.dumps({"cells": cells}))
        draft, frozen = td / "d.md", td / "f.md"
        draft.write_text("**STATUS: DRAFT\n"); frozen.write_text("**STATUS: FROZEN x\n")
        reads = td / "reads.jsonl"
        _raises(lambda: K.read(td / "rec", draft, reads), "not FROZEN")
        _raises(lambda: K.read(td / "rec", frozen, reads, code_hash="0" * 64), "frozen hash")
        out = K.read(td / "rec", frozen, reads)
        assert not out["VOID"] and out["arms"]["K1B-R"]["verdict"] == "HOLDS"
        assert reads.read_text().count("\n") == 1
        _raises(lambda: K.read(td / "rec", frozen, reads), "already read once")
        (td / "rec" / "k1b_s3.json").unlink()
        _raises(lambda: K.read(td / "rec", frozen, td / "r2.jsonl"), "not home")
        assert not (td / "r2.jsonl").exists()
    # the real prereg FROZE 12-15 10:09 with no unit home: the real read refuses
    # "not home" and burns nothing (a once-read never spent early)
    _raises(lambda: K.read(Path("/nonexistent"), K.PREREG, None), "not home")
    print("test_k1b_read: ALL PASS")


if __name__ == "__main__":
    main()
