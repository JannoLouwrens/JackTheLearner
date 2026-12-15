"""J52 forge r3, build 2: `j24_launch --variant r3` (rung M's 50 cells at 1M).

  pack     17 units, seed-major from pilot_b2.r3_cells(): 16 x 3 + the last 2,
           every unit mixes arms, the lr-0 twin on all 10 seeds 1461-1470, no
           unit holds two twins, every arm a carried R3 arm.
  freeze   the 'prereg' is rounds/r3/spec.json; absent, the committed DRAFT, a
           spec without status, malformed JSON -> every job REFUSES. A planted
           FROZEN copy of the draft builds a parseable body naming 'r3', 1M and
           the unit's cells.
  machine  own out / timing paths (never r2's or J32's), cap 4 kernels a run.
  mutants  r2's pack in r3's seat, a DRAFT status that merely contains
           "FROZEN", r3's arms missing from the carried set -> each caught.

Pure bookkeeping, no learner runs:
    /data/venvs/jackthelearner/bin/python tests/test_r3_launch.py
"""
import ast
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tests"))

from test_j24_launch import HEAD, refused, with_prereg  # noqa: E402
from experiments import j24_chain as jc  # noqa: E402
from experiments import j24_launch as jl  # noqa: E402
from experiments import pilot_b2 as p2  # noqa: E402

DRAFT = (REPO / "experiments/forge/drafts/r3_spec.json").read_bytes()


def _flat():
    return [c for u in jl.SEEDS for c in jl.cells(u)]


def _pack_ok() -> bool:
    flat = _flat()
    sizes = [len(jl.cells(u)) for u in jl.SEEDS]
    twins = [c for c in flat if c[0] == "R3-BK1-lr0"]
    return (jl.SEEDS == tuple(range(1, 18)) and flat == p2.r3_cells() and len(flat) == 50
            and sizes == [3] * 16 + [2]
            and all(len({a for a, _ in jl.cells(u)}) == len(jl.cells(u)) for u in jl.SEEDS)
            and all(sum(a == "R3-BK1-lr0" for a, _ in jl.cells(u)) <= 1 for u in jl.SEEDS)
            and sorted(s for _, s in twins) == list(range(1461, 1471))
            and all(a in jc.R3_ONLY and a in jc.CARRIED_ARMS for a, _ in flat))


def test_r3_pack_17_units_at_1m():
    try:
        jl.set_variant("r3")
        assert jl.RUN_T == p2.R3_T == 1_000_000
        assert _pack_ok()
        assert set(jc.R3_ONLY) == set(p2.PILOT_R3_ARMS)
        # mutant: r2's pack in r3's seat
        real = jl.PACK
        jl.PACK = jl.r2_pack()
        jl.SEEDS = tuple(sorted(jl.PACK))
        assert not _pack_ok(), "mutant: r2's pack passed as r3's"
        jl.PACK, jl.SEEDS = real, tuple(sorted(real))
        # mutant: r3's arms not carried
        real_c = jc.CARRIED_ARMS
        jc.CARRIED_ARMS = tuple(a for a in real_c if a not in jc.R3_ONLY)
        try:
            assert not _pack_ok(), "mutant: uncarried r3 arms passed"
        finally:
            jc.CARRIED_ARMS = real_c
        assert _pack_ok()
    finally:
        jl.set_variant("j24")


def test_r3_machine_paths_and_cap():
    try:
        jl.set_variant("r3")
        assert jl.PREREG == "experiments/forge/rounds/r3/spec.json"
        assert jl.OUT == Path("/data/jack-logs/forge/r3/chains") and jl.TAG == "r3"
        assert jl.TIMING_FILE == Path("/data/jack-logs/forge/r3/timing_kernel.json")
        assert jl.MAX_SEGS == 4
        others = {n: v for n, v in jl.VARIANTS.items() if n != "r3"}
        assert all(v["out"] != jl.OUT and v["timing"] != jl.TIMING_FILE
                   for v in others.values()), "r3 shares a folder with another variant"
    finally:
        jl.set_variant("j24")
    assert jl.MAX_SEGS == 3 and jl.PACK is None


def test_r3_refuses_until_the_spec_is_frozen():
    try:
        jl.set_variant("r3")
        at_head = jl.prereg_at(HEAD)
        assert at_head is None or jl.frozen(at_head), "r3's spec sits in rounds/ only frozen"
        d = json.loads(DRAFT)
        assert d["round"] == "r3" and d["status"].startswith("DRAFT")
        assert not jl.frozen(DRAFT), "the draft spec must not pass the guard"
        assert "FROZEN" in d["status"], "the draft's status names FROZEN (the mutant below bites)"
        assert refused(lambda: with_prereg(DRAFT, lambda: jl.job_body(1, HEAD)))
        assert refused(lambda: with_prereg(None, lambda: jl.job_body(1, HEAD)))
        assert refused(lambda: with_prereg(b"{not json", lambda: jl.job_body(1, HEAD)))
        assert refused(lambda: with_prereg(json.dumps({"round": "r3"}).encode(),
                                           lambda: jl.job_body(1, HEAD)))
        # mutant: a guard that reads "FROZEN anywhere in status" would open the draft
        assert "FROZEN" in d["status"] and not d["status"].startswith("FROZEN")
        stamped = dict(d, status="FROZEN 2026-12-15 (planted)")
        for u in (1, 17):
            b = with_prereg(json.dumps(stamped).encode(), lambda: jl.job_body(u, HEAD))
            ast.parse(b)
            assert repr(jl.cells(u)) in b and "'r3'" in b and "1000000" in b, u
        assert refused(lambda: jl.cells(18)) and refused(lambda: jl.cells(1461))
    finally:
        jl.set_variant("j24")


if __name__ == "__main__":
    for k, v in list(globals().items()):
        if k.startswith("test_"):
            v()
            print("ok", k, flush=True)
    print("ALL PASS")
