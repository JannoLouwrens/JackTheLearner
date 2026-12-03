"""Planted verdicts for experiments/eye_race_read.py — synthetic cells only."""
import json
import re
import tempfile
from pathlib import Path

from experiments import eye_race_read as ER

MAIN = list(range(3201, 3221))
SH = list(range(3201, 3206))


def cell(r, meals=100, reloc=None, complete=True):
    return {"late_rate": r, "meals": meals,
            "relocations": meals if reloc is None else reloc, "complete": complete}


def world(H=2.0, C=2.0, R=0.5, N=1.5, F=0.3, spread=0.1):
    """Each arm's rate + a small deterministic per-seed spread."""
    def arm(base, seeds):
        return {s: cell(base + spread * ((s * 7) % 5 - 2) / 2) for s in seeds}
    return {"H-bins16": arm(H, MAIN), "C-hind": arm(C, MAIN),
            "T-randlit": arm(R, SH), "T-noext": arm(N, SH), "F-blind": arm(F, SH)}


def test_line5_challenger_takes_seat():
    v = ER.judge(world(H=2.0, C=3.0))
    assert v["verdict"] == "HINDSIGHT_TAKES_SEAT" and v["line"] == 5 and v["p"] < 0.05


def test_line5_holder_higher_table_hurts():
    v = ER.judge(world(H=3.0, C=2.0, R=0.5))
    assert v["verdict"] == "BINS16_HOLDS_TABLE_HURTS" and v["p"] < 0.05


def test_line5_equal_not_distinguished():
    v = ER.judge(world(H=2.0, C=2.0))
    assert v["verdict"] == "NOT_DISTINGUISHED" and v["p"] > 0.5


def test_line4_width_twin_gate():
    v = ER.judge(world(H=2.0, C=3.0, R=3.5))   # twin as good as the challenger
    assert v["verdict"] == "NOT_SHOWN_WIDTH" and v["line"] == 4


def test_line3_mean_clause_cannot_fire_after_line2():
    # FINDING for the sitting: line 2 lets through only F < 0.5 H, i.e. H > 2 F,
    # so line 3's "H mean < 2 x F mean" can never fire; only its 4-of-5 clause can.
    for H, F in [(1.0, 0.49), (1.0, 0.499999), (2.0, 0.9)]:
        v = ER.judge(world(H=H, C=3.0, F=F, spread=0.0))
        assert v["line"] != 3
    assert ER.judge(world(H=1.0, C=3.0, F=0.5, spread=0.0))["line"] == 2


def test_line3_seed_count_clause():
    w = world(H=2.0, C=3.0, F=0.3, spread=0.0)
    for s in (3201, 3202):                      # holder below floor on 2 of 5
        w["H-bins16"][s] = cell(0.1)
        w["H-bins16"][s + 10] = cell(4.0)       # mean still high
    assert ER.judge(w)["verdict"] == "NOT_JUDGED_BUDGET"


def test_line2_ruler_broken():
    v = ER.judge(world(H=2.0, C=3.0, F=1.2))
    assert v["verdict"] == "NOT_JUDGED_RULER" and v["line"] == 2


def test_line1_void_relocations_and_incomplete():
    w = world(H=2.0, C=3.0)
    w["C-hind"][3210] = cell(3.0, meals=90, reloc=89)
    assert ER.judge(w)["verdict"] == "VOID"
    w = world(H=2.0, C=3.0)
    w["F-blind"][3203] = cell(0.3, complete=False)
    assert ER.judge(w)["verdict"] == "VOID"


def test_line1_counts_living_meal_steps_not_raw_meals():
    # two foods in one decision (2 meals, 1 relocation) and a meal on the death
    # decision (no relocation, rebirth) are the world's legal behaviour: no VOID
    w = world(H=2.0, C=3.0)
    w["C-hind"][3210] = dict(cell(3.0, meals=90, reloc=87), meal_steps_alive=87)
    assert ER.judge(w)["verdict"] == "HINDSIGHT_TAKES_SEAT"
    # a living meal step left unrelocated still VOIDs
    w["C-hind"][3210] = dict(cell(3.0, meals=90, reloc=86), meal_steps_alive=87)
    assert ER.judge(w)["verdict"] == "VOID"


def test_line5_is_unpaired():
    # A big shared seed effect with a small, perfectly consistent challenger edge:
    # a PAIRED test rejects (p ~ 2/2^20); the frozen UNPAIRED test must not.
    w = world(H=2.0, C=2.0, spread=0.0)
    for i, s in enumerate(MAIN):
        base = 2.0 + 0.4 * i
        w["H-bins16"][s] = cell(base)
        w["C-hind"][s] = cell(base + 0.05)
    v = ER.judge(w)
    assert v["line"] == 5 and v["verdict"] == "NOT_DISTINGUISHED" and v["p"] > 0.5, v
    from scipy.stats import permutation_test
    import numpy as np
    a = np.array([w["C-hind"][s]["late_rate"] for s in MAIN])
    b = np.array([w["H-bins16"][s]["late_rate"] for s in MAIN])
    paired = permutation_test((a, b), lambda x, y: np.mean(x - y), permutation_type="samples",
                              n_resamples=20000, random_state=1).pvalue
    assert paired < 0.001, paired     # the case discriminates: paired would seat C-hind


def test_noext_decides_nothing():
    a, b = ER.judge(world(H=2.0, C=3.0, N=0.0)), ER.judge(world(H=2.0, C=3.0, N=9.0))
    assert a["verdict"] == b["verdict"] == "HINDSIGHT_TAKES_SEAT" and a["p"] == b["p"]


REFUSALS = [
    (lambda w: w["H-bins16"].__setitem__(3221, cell(2.0)) or w["C-hind"].__setitem__(3221, cell(2.0)), "outside 3201-3220"),
    (lambda w: w["T-randlit"].__setitem__(3206, cell(0.5)), "outside 3201-3205"),
    (lambda w: w["F-blind"].pop(3204), "missing"),
    (lambda w: w["C-hind"].pop(3215), "share one seed set"),
    (lambda w: w.pop("T-noext"), "no cells"),
]


def _refused(fn, msg):
    try:
        fn()
    except ER.Refused as e:
        assert re.search(msg, str(e)), (msg, str(e))
        return
    raise AssertionError(f"not refused: {msg}")


def test_refusals():
    for mutate, msg in REFUSALS:
        w = world(H=2.0, C=3.0)
        mutate(w)
        _refused(lambda: ER.judge(w), msg)


def test_unfrozen_prereg_refused_and_files_round_trip():
    tmp_path = Path(tempfile.mkdtemp())
    _refused(lambda: ER.read(tmp_path), "not FROZEN")   # the real prereg is a DRAFT today
    w = world(H=2.0, C=3.0)
    for arm, cs in w.items():
        for s, c in cs.items():
            (tmp_path / f"er_{arm}_s{s}.json").write_text(json.dumps(c))
    fake = tmp_path / "p.md"
    fake.write_text("# x\n\n**STATUS: FROZEN test\n")
    assert ER.read(tmp_path, prereg=fake)["verdict"] == "HINDSIGHT_TAKES_SEAT"


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok", name)
    print("PASS")
