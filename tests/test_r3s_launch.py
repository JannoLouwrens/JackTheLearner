"""J52 forge r3, side line: `j24_launch --variant r3s` (P7 on rung S, 300k).

  pack     2 units from pilot_b2.r3s_cells(): R3S-P7 on 1451-1455 (r2's seeds,
           read against r2's HOME rows), 3 + 2, every cell a carried R3S arm,
           no base / twin / control cell (those rows are r2's, never re-run),
           and no seed of rung M (1461-1470).
  freeze   the guard is r3's: rounds/r3/spec.json, status beginning FROZEN. The
           committed DRAFT, an absent spec, malformed JSON, a status-less spec
           -> every job REFUSES. A planted FROZEN copy builds a parseable body
           naming 'r3s', 300000 and the unit's cells.
  machine  own out / timing folder under forge/r3/side_S (never r3's M chains,
           r2's chains or any other variant's), r1_run's default cap 3.
  mutants  r3's M pack in the side seat, rung-M seeds, a P7 cell missing from
           the carried set -> each caught.

Pure bookkeeping, no learner runs:
    /data/venvs/jackthelearner/bin/python tests/test_r3s_launch.py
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
    side = json.loads(DRAFT)["side_S"]["P7"]
    return (jl.SEEDS == (1, 2) and flat == p2.r3s_cells() and len(flat) == side["cells"] == 5
            and [len(jl.cells(u)) for u in jl.SEEDS] == [3, 2]
            and [s for _, s in flat] == side["seeds"] == list(p2.R2_SEEDS)
            and not {s for _, s in flat} & set(p2.R3_SEEDS)
            and all(a == "R3S-P7" and a in jc.R3S_ONLY and a in jc.CARRIED_ARMS
                    for a, _ in flat))


def test_r3s_pack_2_units_at_300k():
    try:
        jl.set_variant("r3s")
        assert jl.RUN_T == p2.R3S_T == p2.R2_T == 300_000
        assert json.loads(DRAFT)["side_S"]["P7"]["decisions"] == jl.RUN_T
        assert _pack_ok()
        assert set(jc.R3S_ONLY) == set(p2.PILOT_R3S_ARMS)
        real = jl.PACK
        for mutant in (jl.r3_pack(),                                    # M's pack
                       {1: [("R3S-P7", s) for s in (1461, 1462, 1463)],  # M's seeds
                        2: [("R3S-P7", 1464), ("R3S-P7", 1465)]}):
            jl.PACK, jl.SEEDS = mutant, tuple(sorted(mutant))
            assert not _pack_ok(), "mutant pack passed"
        jl.PACK, jl.SEEDS = real, tuple(sorted(real))
        real_c = jc.CARRIED_ARMS
        jc.CARRIED_ARMS = tuple(a for a in real_c if a not in jc.R3S_ONLY)
        try:
            assert not _pack_ok(), "mutant: uncarried P7 passed"
        finally:
            jc.CARRIED_ARMS = real_c
        assert _pack_ok()
    finally:
        jl.set_variant("j24")


def test_r3s_machine_paths_and_cap():
    try:
        jl.set_variant("r3s")
        assert jl.PREREG == "experiments/forge/rounds/r3/spec.json"
        assert jl.OUT == Path("/data/jack-logs/forge/r3/side_S/chains") and jl.TAG == "r3s"
        assert jl.TIMING_FILE == Path("/data/jack-logs/forge/r3/side_S/timing_kernel.json")
        assert jl.MAX_SEGS == 3
        others = {n: v for n, v in jl.VARIANTS.items() if n != "r3s"}
        assert all(v["out"] != jl.OUT and v["timing"] != jl.TIMING_FILE
                   and v.get("tag") != jl.TAG for v in others.values()), \
            "r3s shares a folder or tag with another variant"
    finally:
        jl.set_variant("j24")


def test_r3s_refuses_until_the_round_is_frozen():
    try:
        jl.set_variant("r3s")
        at_head = jl.prereg_at(HEAD)
        assert at_head is None or jl.frozen(at_head), "r3's spec sits in rounds/ only frozen"
        d = json.loads(DRAFT)
        assert not jl.frozen(DRAFT)
        assert refused(lambda: with_prereg(DRAFT, lambda: jl.job_body(1, HEAD)))
        assert refused(lambda: with_prereg(None, lambda: jl.job_body(1, HEAD)))
        assert refused(lambda: with_prereg(b"{not json", lambda: jl.job_body(1, HEAD)))
        assert refused(lambda: with_prereg(json.dumps({"round": "r3"}).encode(),
                                           lambda: jl.job_body(1, HEAD)))
        stamped = dict(d, status="FROZEN 2026-12-15 (planted)")
        for u in (1, 2):
            b = with_prereg(json.dumps(stamped).encode(), lambda: jl.job_body(u, HEAD))
            ast.parse(b)
            assert repr(jl.cells(u)) in b and "'r3s'" in b and "300000" in b, u
        assert refused(lambda: jl.cells(3)) and refused(lambda: jl.cells(1451))
    finally:
        jl.set_variant("j24")


if __name__ == "__main__":
    for k, v in list(globals().items()):
        if k.startswith("test_"):
            v()
            print("ok", k, flush=True)
    print("ALL PASS")
