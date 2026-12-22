"""E4 part (b) (J61, ruling 254): the launcher variant, on the real prereg file.
  refuses   while STATUS-B says DRAFT, although STATUS-A on the same file is FROZEN
  mutant    the variant reading STATUS-A's stamp would build a job: the guard is the stamp
  jobs      with STATUS-B frozen (in memory) all four units build and compile; 12 cells, once each
  late      a planted E4 record is read by e2c's 150k late rule; S2's 500k would give nan
    PYTHONPATH=. /data/venvs/jack-std/bin/python tests/test_e4b_launch.py [print]"""
import math
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
from experiments import j24_chain as jc   # noqa: E402
from experiments import j24_launch as jl  # noqa: E402

HEAD = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True,
                      text=True).stdout.strip()
TEXT = (REPO / "docs/research/prereg/e4_learned_eye.md").read_bytes()
DRAFT = TEXT.replace(b"**STATUS-B: FROZEN", b"**STATUS-B: DRAFT")
FROZEN = DRAFT.replace(b"**STATUS-B: DRAFT", b"**STATUS-B: FROZEN")


def body(u, text):
    real, jl.prereg_at = jl.prereg_at, lambda pin: text
    try:
        return jl.job_body(u, HEAD)
    finally:
        jl.prereg_at = real


def main(show=False):
    assert DRAFT != FROZEN and b"**STATUS-A: FROZEN" in TEXT
    jl.set_variant("e4b")
    try:
        try:
            body(1, DRAFT)
            raise AssertionError("a DRAFT part (b) built a job")
        except jl.rr.Refused as e:
            assert "not FROZEN" in str(e), e
        jl.STAMP = "**STATUS-A:"
        body(1, DRAFT)                                   # mutant: part (a)'s stamp unlocks it
        jl.set_variant("e4b")
        flat = [c for u in jl.SEEDS for c in jl.cells(u)]
        assert len(flat) == len(set(flat)) == 12 and len(jl.SEEDS) == 4
        assert set(flat) == {(a, s) for a in jc.E4_ONLY for s in (3101, 3102, 3103)}
        assert (jl.RUN_T, jl.VENUE) == (300_000, "kaggle-cpu")
        for u in jl.SEEDS:
            b = body(u, FROZEN)
            compile(b, f"e4b_{u}", "exec")
            assert all(a in b for a, _ in jl.cells(u))
            if show:
                print(f"--- unit {u}: {jl.cells(u)}, {len(b)} bytes")
        if show:
            print(body(1, FROZEN))
        assert not {s for _, s in jl.timing_cells()} & {3101, 3102, 3103}
    finally:
        jl.set_variant("j24")
    life = lambda n, m: {"decisions": n, "cause": "starved", "floor_meals": m, "apples": 0}
    rec = {"pilot_arm": "E4-G", "seed": 3101, "T": 300_000, "decisions": 300_000, "rc": 0,
           "lives": [life(50_000, 1 if i < 3 else 7) for i in range(6)]}
    c = jc.s2_cell(rec)
    assert (c["late_from"], c["late_lives"], c["late_meals_per_life"], c["arm"]) == (150_000, 3, 7.0, "G")
    keep, jc.E4_ONLY = jc.E4_ONLY, ()
    try:
        assert math.isnan(jc.s2_cell(rec)["late_meals_per_life"])     # mutant: S2's window
    finally:
        jc.E4_ONLY = keep
    print("ALL PASS")


if __name__ == "__main__":
    main("print" in sys.argv[1:])
