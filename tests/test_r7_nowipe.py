"""prereg/r7_nowipe.md (DRAFT): no read on a draft, every cell once, each way of the rule seen, a run with the wrong learner refused,
the early stop never says yes; and, in his real world, N is the base's own life until the first redraw would come.

    PYTHONPATH=. nice -n 19 /data/venvs/jack-std/bin/python tests/test_r7_nowipe.py [fast]
"""
import json
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
from experiments import stage2_venue as Q            # noqa: E402
from experiments.forge import r7_nowipe as R         # noqa: E402

F = lambda m, h: {s: (m * (1 + .01 * (s % 3)), h * (1 + .01 * (s % 3))) for s in R.SEEDS}  # noqa: E731
T, V, D = F(3.9, 2.6), F(3.5, 4), {s: (.3, 25) for s in R.FIRST}


def refused(f, words):
    try:
        f()
    except R.Refused as e:
        assert words in str(e), e
    else:
        raise AssertionError(f"not refused: {words}")


def test_cells():
    flat = [c for u in R.UNITS for c in R.cells(u)]
    assert len(flat) == len(set(flat)) == 44 and all(len(R.cells(u)) == 4 for u in R.UNITS)
    for a, (lo, hi) in R.ARMS.items():
        assert sorted(s for b, s in flat if b == a) == list(range(lo, hi)), a
    assert {s for u in R.FIRST_UNITS for _, s in R.cells(u)} == set(R.FIRST)
    refused(lambda: R.cells(12), "no unit")


def test_settings():
    from experiments import pilot_b2 as b2
    b, c5 = b2.PILOT_R4_ARMS["R4-BK1"], b2.PILOT_R4_ARMS["R4-C5"]
    for a in "ND":
        assert R.config(a) == {k: v for k, v in b.items() if k != "param_resets"}
    assert R.config("V") == c5 and len(c5["param_resets"]) == 9
    R.config("N")["lr"] = 0
    assert b == b2.PILOT_R4_ARMS["R4-BK1"] and "param_resets" in b


def test_a_draft_is_not_read():
    real = Q.frozen
    try:
        Q.frozen = lambda t: False
        refused(R.read, "not FROZEN")
        refused(R.first, "not FROZEN")
    finally:
        Q.frozen = real


def test_rule():
    J = lambda n, d=D, v=V: R.judge(n, T, v, d)  # noqa: E731
    says = lambda *a: J(*a)["says"]  # noqa: E731
    assert says(F(4.5, 1.3)) == "EATS MORE AND LIVES LONGER"
    assert says(F(4.5, 2.5)) == "EATS MORE" and says(F(3.9, 1.3)) == "LIVES LONGER"
    some = {s: (T[s][0] * (.99 if i % 2 else 1.005), T[s][1] * (.95 if i % 2 else 1.02)) for i, s in enumerate(R.SEEDS)}
    assert says(some) == "AS GOOD, UNTOUCHED"
    assert says(F(3.8, 2.7)) == "WORSE"                       # he starves more on every seed: never "as good"
    assert says(F(3.3, 2.5)) == "WORSE" and says(F(4.5, 4)) == "WORSE"
    mixed = {s: (T[s][0] * (1.3 if i % 2 else .75), T[s][1]) for i, s in enumerate(R.SEEDS)}
    assert says(mixed) == "NOT SHOWN"
    assert J(some)["the_turning_holds_him"] and not J(some, F(3.8, 2.5))["the_turning_holds_him"]
    assert J(some)["beats_plain_variation"] and not J(some, D, F(4, 2))["beats_plain_variation"]


def test_early_stop():
    assert R.go_on(F(1.9, 9), T)["says"].startswith("COLLAPSED") and R.go_on(F(2.0, 9), T)["says"] == "FLY THE REST"


def cell(a, s, m):
    return dict(r7=a, seed=s, decisions=R.T_DEC, rc=0, turned=R.TURNED[a], redraws=R.REDRAWS[a],
                lives=[dict(decisions=5000, floor_meals=m, apples=0, cause="capped")] * 100)


def test_read():
    keep = (R.OUT, R.base, Q.frozen)
    with tempfile.TemporaryDirectory(dir="/data/tmp") as d:
        def plant(n=20, **spoil):
            for u in R.UNITS:
                c = {f"{a}|{s}": cell(a, s, {"N": n, "V": 15, "D": 1}[a]) for a, s in R.cells(u)}
                if "N|1490" in c:
                    c["N|1490"].update(spoil)
                Path(d, f"r7_{u}.json").write_text(json.dumps({"cells": c}))
        try:
            R.OUT, R.base, Q.frozen = Path(d), lambda: F(3.9, 2.6), lambda t: True
            plant()
            r = R.read()
            assert r["says"] == "EATS MORE AND LIVES LONGER" and r["meals"]["N"] == 4.0, r["says"]
            for spoil in (dict(redraws=9), dict(turned=False), dict(decisions=499_999), dict(error="x"), dict(rc=1)):
                plant(**spoil)
                refused(R.read, "N|1490")
            plant(n=5)
            refused(R.read, "closed this round")
            Path(d, "r7_7.json").unlink()
            refused(R.read, "unit 7 is not home")
        finally:
            R.OUT, R.base, Q.frozen = keep


def test_base_is_round_5s_own():
    row = json.loads((REPO / "experiments/forge/rounds/r5/reads.jsonl").read_text().splitlines()[0])
    d, b = json.loads(row["text"]), R.base()
    assert {int(k): tuple(v) for k, v in d["T"].items()} == b


def test_in_his_world():
    """6,000 decisions, learning from 5,000: N lives the base's own life (no redraw due yet), D another one; each says what its learner was."""
    from experiments.forge.r5_turned import cell as r5_cell
    with tempfile.TemporaryDirectory(dir="/data/tmp") as d:
        n, t, x = R.cell("N", 1899, 6000, d), r5_cell("T", 1899, 6000), R.cell("D", 1899, 6000)
        assert n["lives"] == t["lives"] and n["lives"] != x["lives"]
        assert (n["turned"], n["redraws"], x["turned"], x["redraws"]) == (True, 0, False, 0)
        assert "param_resets" not in n and len(t["param_resets"]) == 9
        assert {p.name for p in Path(d).iterdir()} == {"brain_N_1899.zip", "actor_N_1899.npz"}


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_") and not (k == "test_in_his_world" and "fast" in sys.argv):
            f()
            print("ok", k, flush=True)
