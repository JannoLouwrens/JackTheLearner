"""J64 forge r4: the reader and the launcher variant, on planted unit files. No learner runs.

Planted: nothing is read on a draft, without the lock, before all cells are home, or twice; the ruler stops the round; a climb only
buys a rerun; C5 on top buys nothing; the rerun is judged on ITS seeds alone (an arm that climbed by luck and is equal there is not
named, a better one is); a cut cell scores 0 and counts against its arm; foreign and doubled cells are refused. Mutants: a rerun test
that always says yes, and a reader whose C5 may win, are caught.

    PYTHONPATH=. /data/venvs/jack-std/bin/python tests/test_forge_r4_read.py
"""
import json
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(REPO), str(REPO / "tests")]

from test_forge_r3_read import refused, write_units  # noqa: E402

from experiments import j24_chain as jc  # noqa: E402
from experiments import j24_launch as jl  # noqa: E402
from experiments import pilot_b2 as p2  # noqa: E402
from experiments.forge import r4_read as R  # noqa: E402

T = p2.R4_T
SPEC = dict(json.loads((R.ROUND / "spec.json").read_text()), status="FROZEN (planted)")
BASE = {"R4-BK1": 0.44, "R4-BK1-lr0": 0.0, "R4-P6": 0.60, "R4-K1R": 0.40, "R4-C5": 0.46}


def s_files(d, frac=BASE, mutate=None):
    return write_units(Path(d) / "s", "r4", p2.r4_cells(), lambda a, s: frac[a], T, mutate=mutate)


def s_read(d, files, spec=SPEC):
    return R.read_s(spec, files, Path(d) / "read_S.json", lock_dir=None)


def rerun(d, frac, arms=("R4-BK1", "R4-P6")):
    # seeds differ a little, so the test has something to shuffle
    cells = [(a, s) for s in SPEC["rerun"]["seeds"] for a in arms]
    f = write_units(Path(d) / "r", "r4r", cells, lambda a, s: frac[a] + 0.02 * (s % 5), T)
    return R.read_rerun(SPEC, f, Path(d) / "read_S.json", Path(d) / "read_rerun.json", lock_dir=None)


def test_rung_s():
    with tempfile.TemporaryDirectory() as d:
        f = s_files(d)
        assert "not FROZEN" in refused(R.read_s, dict(SPEC, status="DRAFT"), f, Path(d) / "x.json", lock_dir=None)
        assert "lock" in refused(R.read_s, SPEC, f, Path(d) / "x.json", lock_dir=Path(d))
        assert s_read(d, f[:-1])["status"] == "NOT HOME" and not (Path(d) / "read_S.json").exists()
        o = s_read(d, f)
        assert o["buys_rerun"] == ["P6"] and "nothing named" in o["says"], o
        assert abs(o["means"]["P6"] - 0.60) < 1e-9 and abs(o["beside_paired_gap"]["P6"]["mean"] - 0.16) < 1e-9
        assert "already read once" in refused(s_read, d, f)
        assert "two files" in refused(R.rows_of, f + f[:1], {f"{a}_s{s}" for a, s in p2.r4_cells()}, T, "x")
        assert "not a cell" in refused(R.rows_of, f, {"R4-BK1_s1471"}, T, "x")


def test_ruler_c5_and_a_cut_cell():
    for frac, mutate, status, buys in (
            (dict(BASE, **{"R4-BK1": 0.20}), None, "NOT JUDGED (ruler)", []),
            (dict(BASE, **{"R4-C5": 0.80}), None, "OK", []),                     # plain variation on top
            (dict(BASE, **{"R4-P6": 0.42}), None, "OK", []),                     # below the seat
            (BASE, lambda a, s, r: dict(r, cut=True) if a == "R4-P6" and s < 1475 else r, "OK", [])):
        with tempfile.TemporaryDirectory() as d:
            o = s_read(d, s_files(d, frac, mutate))
            assert o["status"] == status and o["buys_rerun"] == buys, o
            assert bool(o["zero_scored"]) == bool(mutate)
            assert refused(rerun, d, BASE), "a rerun nobody bought was read"


def test_rerun_is_judged_on_its_own_seeds():
    for p6, named in ((0.44, []), (0.70, ["P6"])):
        with tempfile.TemporaryDirectory() as d:
            assert "only after rung S" in refused(rerun, d, BASE)
            s_read(d, s_files(d))                                                # P6 climbs in both
            o = rerun(d, dict(BASE, **{"R4-P6": p6}))
            assert o["better_than_the_seat"] == named, o
            assert "already read once" in refused(rerun, d, BASE)
    with tempfile.TemporaryDirectory() as d:
        s_read(d, s_files(d))
        assert rerun(d, {"R4-BK1": 0.10, "R4-P6": 0.9})["status"] == "NOT JUDGED (ruler)"


def test_mutants_are_caught():
    old = R.perm_p, R.new_arms
    try:
        R.perm_p = lambda *a, **k: 0.0
        with tempfile.TemporaryDirectory() as d:
            s_read(d, s_files(d))
            assert rerun(d, dict(BASE, **{"R4-P6": 0.44}))["better_than_the_seat"], "a test that always says yes looks like the real one"
        R.new_arms = lambda spec: [c["id"] for c in spec["candidates"]]
        with tempfile.TemporaryDirectory() as d:
            assert s_read(d, s_files(d, dict(BASE, **{"R4-C5": 0.80})))["buys_rerun"] == ["C5"]
    finally:
        R.perm_p, R.new_arms = old


def test_the_variant_flies_the_specs_cells():
    try:
        jl.set_variant("r4")
        flat = [c for u in jl.SEEDS for c in jl.cells(u)]
        assert jl.RUN_T == T == 500_000 and jl.SEEDS == tuple(range(1, 18)) and flat == p2.r4_cells() and len(flat) == 50
        assert set(jc.R4_ONLY) == set(p2.PILOT_R4_ARMS) and set(jc.R4_ONLY) <= set(jc.CARRIED_ARMS) and jl.MAX_SEGS == 3
        assert not jl.frozen(json.dumps(dict(SPEC, status="DRAFT, to be FROZEN")).encode()) and jl.frozen(json.dumps(SPEC).encode())
        assert all(v["out"] != jl.OUT for n, v in jl.VARIANTS.items() if n != "r4")
        assert set(R.ARM_ID) == set(jc.R4_ONLY)
    finally:
        jl.set_variant("j24")
    S, Rr = SPEC["rungs"]["S"], SPEC["rerun"]
    assert not set(S["seeds"]) & set(Rr["seeds"]) and len(Rr["seeds"]) == 20 and Rr["decisions"] == S["decisions"]


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f(); print("PASS", k, flush=True)
    print("ALL PASS")
