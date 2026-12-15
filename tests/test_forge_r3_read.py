"""J52: forge r3's reader — planted unit files, every refusal and branch, mutants caught.
    PYTHONPATH=. /data/venvs/jack-std/bin/python tests/test_forge_r3_read.py"""
import copy
import json
import tempfile
from pathlib import Path

from experiments.forge import Refused
from experiments.forge import r3_read as R
from experiments.forge.metric import metric_hash
from experiments.pilot_b2 import r2_cells, r3_cells, r3s_cells

DRAFT = json.loads((Path(R.__file__).parent / "drafts" / "r3_spec.json").read_text())
H = metric_hash()


def lives(frac: float, T: int, n: int = 100):
    """n equal lives; the first round(frac * late) late-half lives sustained."""
    d = T // n
    late = [i for i in range(n) if (i + 1) * d > T // 2]
    good = set(late[:round(frac * len(late))])
    return [{"decisions": d, "cause": "capped" if i in good else "starved",
             "intake": 2.0 if i in good else 0.0, "basal_drain": 1.0,
             "floor_meals": 3 if i in good else 0, "apples": 0} for i in range(n)]


def write_units(dirp: Path, tag: str, cells, frac_of, T, per=3, mutate=None):
    dirp.mkdir(parents=True, exist_ok=True)
    for u in range(0, len(cells), per):
        cs = {}
        for a, s in cells[u:u + per]:
            rec = {"lives": lives(frac_of(a, s), T), "rc": 0, "T": T, "decisions": T}
            if mutate:
                rec = mutate(a, s, rec)
            cs[f"{a}_s{s}"] = rec
        (dirp / f"{tag}_s{u // per + 1}.json").write_text(
            json.dumps({"cells": cs, "kernel": {"duration_s": 3600.0 * 8}}))
    return sorted(str(p) for p in dirp.glob(f"{tag}_s*.json"))


S_FRAC = {"R2-BK1": 0.24, "R2-P0": 0.08, "R2-P2": 0.34, "R2-P6": 0.32, "R2-C5": 0.30,
          "R2-BK1-lr0": 0.02}


def frozen():
    sp = copy.deepcopy(DRAFT)
    sp["status"] = "FROZEN 2026-12-15 (test)"
    return sp


def setup(tmp: Path, m_frac=None, side=0.32, m_mut=None):
    s_files = write_units(tmp / "s", "r2", r2_cells(), lambda a, s: S_FRAC[a], R.T_S)
    m_frac = m_frac or {"R3-BK1": 0.80, "R3-P2": 0.86, "R3-P6": 0.82, "R3-C5": 0.79,
                        "R3-BK1-lr0": 0.20}
    m_files = write_units(tmp / "m", "r3", r3_cells(), lambda a, s: m_frac[a], R.T_M,
                          mutate=m_mut)
    side_files = write_units(tmp / "x", "r3s", r3s_cells(), lambda a, s: side, R.T_S)
    return s_files, m_files, side_files


def check(name, cond):
    print(("PASS " if cond else "FAIL ") + name)
    assert cond, name


def refused(fn, *a, **k):
    try:
        fn(*a, **k)
    except Refused as e:
        return str(e)
    return None


def main():
    with tempfile.TemporaryDirectory() as t:
        t = Path(t)
        s, m, x = setup(t)
        sp = frozen()
        from experiments.forge import climb
        from experiments.forge.r2_read import rows_from_units
        c = climb(frozen(), rows_from_units(s, H), "S", code_hash=H)
        check(f"S planted climbs P2, P6 (entrants by rule; {c.climbers})", c.climbers == ["P2", "P6"])
        check("draft refused", "not FROZEN" in (refused(R.read_m, DRAFT, m, s, code_hash=H,
                                                       reads=None) or ""))
        check("moved metric hash refused", "frozen hash" in (refused(
            R.read_m, sp, m, s, code_hash="0" * 64, reads=None) or ""))
        out = R.read_m(sp, m[:-1], s, code_hash=H, reads=t / "rm.jsonl")
        check("M not home -> NOT HOME, no receipt",
              out["status"] == "NOT HOME" and not (t / "rm.jsonl").exists())
        out = R.read_m(sp, m, s, code_hash=H, reads=t / "rm.jsonl")
        check(f"M: entrants P2/P6, yardstick C5 -> one climber P2 ({out.get('climbers')})",
              out["status"] == "OK" and out["entrants"] == ["P2", "P6"]
              and out["yardstick"] == "C5" and out["climbers"] == ["P2"])
        check("M means are the planted fractions",
              abs(out["means"]["P2"] - 0.86) < 1e-9 and abs(out["means"]["B+K1"] - 0.80) < 1e-9)
        check("second M read refused", "already read once" in (refused(
            R.read_m, sp, m, s, code_hash=H, reads=t / "rm.jsonl") or ""))
        # duplicate cell across files
        dup = t / "dup"
        dup.mkdir()
        (dup / "a.json").write_text(Path(m[0]).read_text())
        check("cell in two files refused", "two files" in (refused(
            R.read_m, sp, m + [str(dup / "a.json")], s, code_hash=H, reads=None) or ""))
        # foreign cell
        bad = json.loads(Path(m[0]).read_text())
        bad["cells"]["R3-P7_s1461"] = next(iter(bad["cells"].values()))
        (dup / "b.json").write_text(json.dumps(bad))
        check("foreign cell refused", "not a cell" in (refused(
            R.read_m, sp, m[1:] + [str(dup / "b.json")], s, code_hash=H, reads=None) or ""))

    with tempfile.TemporaryDirectory() as t:     # ruler
        t = Path(t)
        s, m, x = setup(t, m_frac={"R3-BK1": 0.30, "R3-P2": 0.9, "R3-P6": 0.9,
                                   "R3-C5": 0.39, "R3-BK1-lr0": 0.1})
        out = R.read_m(frozen(), m, s, code_hash=H, reads=None)
        check("B+K1 0.30 < 0.398 -> NOT JUDGED, no climber read",
              out["status"] == "NOT JUDGED (ruler)" and "climbers" not in out)

    with tempfile.TemporaryDirectory() as t:     # cut cells score 0 (spec 'crash' line)
        t = Path(t)
        cut = lambda a, sd, r: {**r, "cut": True} if a == "R3-P2" else r  # noqa: E731
        s, m, x = setup(t, m_mut=cut)
        out = R.read_m(frozen(), m, s, code_hash=H, reads=None)
        check("cut P2 cells score 0 and count against it -> P6 climbs, P2 does not",
              out["means"]["P2"] == 0.0 and out["climbers"] == ["P6"]
              and len(out["zero_scored"]) == 10)

    with tempfile.TemporaryDirectory() as t:     # side line
        t = Path(t)
        s, m, x = setup(t, side=0.32)
        sp = frozen()
        out = R.read_side(sp, x, s, code_hash=H, reads=t / "rs.jsonl")
        check(f"P7 0.32 > B+K1 .24, lr0 .02, C5 .30 -> PASSES ({out['against']})",
              out["status"] == "PASSES")
        check("second side read refused", "already read once" in (refused(
            R.read_side, sp, x, s, code_hash=H, reads=t / "rs.jsonl") or ""))
    for v, want in ((0.30, "FAILS"), (0.28, "FAILS"), (0.10, "FAILS")):
        with tempfile.TemporaryDirectory() as t:
            t = Path(t)
            s, m, x = setup(t, side=v)
            out = R.read_side(frozen(), x, s, code_hash=H, reads=None)
            check(f"P7 {v} (C5 .30, 50 late lives; equal never passes) -> {want}", out["status"] == want)
    with tempfile.TemporaryDirectory() as t:
        t = Path(t)
        s, m, x = setup(t)
        out = R.read_side(frozen(), x[:-1], s, code_hash=H, reads=t / "rs.jsonl")
        check("side not home -> NOT HOME, no receipt",
              out["status"] == "NOT HOME" and not (t / "rs.jsonl").exists())

    # mutant: a reader that compares P7 only to B+K1 would pass 0.28 — the real one fails it
    with tempfile.TemporaryDirectory() as t:
        t = Path(t)
        s, m, x = setup(t, side=0.28)
        saved = R.SIDE_AGAINST
        R.SIDE_AGAINST = ("B+K1",)
        try:
            mut = R.read_side(frozen(), x, s, code_hash=H, reads=None)["status"]
        finally:
            R.SIDE_AGAINST = saved
        check("mutant (vs B+K1 only) passes 0.28 -> the C5 clause is what fails it",
              mut == "PASSES")
    print("ALL PASS")


if __name__ == "__main__":
    main()
