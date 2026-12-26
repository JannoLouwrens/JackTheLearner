"""J24 (5): the kernel job for one seed's three carried cells (pure parts).

  freeze   no job for a pin whose prereg is a DRAFT (today's HEAD is one);
           a planted FROZEN prereg builds a job that pins its sha.
  refusals short pin, segment out of range, a seed not 941–943.
  job      compiles; holds the seed's three J24 arms; segment 0 starts fresh,
           segment n resumes from /kaggle/input.
  carry    find_carry: exactly one WHOLE carry or refused (none, two, partial).

    /data/venvs/jack-std/bin/python tests/test_j24_launch.py
"""
import ast
import os
import hashlib
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from experiments import j24_chain as jc  # noqa: E402
from experiments import j24_launch as jl  # noqa: E402
from experiments.forge import r1_run as rr  # noqa: E402

HEAD = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"],
                      capture_output=True, text=True).stdout.strip()
FROZEN = b"# eye_bins16\n\n**STATUS: FROZEN 2026-11-26, ruling 999.**\n"
DRAFT = b"# eye_bins16\n\n**STATUS: DRAFT, NOT FROZEN (planted).**\n"
# Real history, not a plant: eye_bins16 was frozen at 03e6285d; its parent
# holds the DRAFT text. (Until 11-26 these tests read HEAD as the draft;
# that premise expired at the freeze, so the guard is now checked on the
# real pre-freeze commit and on a planted draft.)
FREEZE_SHA = "03e6285d"
PRE_FREEZE = subprocess.run(["git", "-C", str(REPO), "rev-parse", FREEZE_SHA + "^"],
                            capture_output=True, text=True).stdout.strip()


def refused(f):
    try:
        f()
    except rr.Refused:
        return True
    return False


def with_prereg(text, f):
    real = jl.prereg_at
    jl.prereg_at = lambda pin: text
    try:
        return f()
    finally:
        jl.prereg_at = real


def test_frozen_reads_the_status_line():
    assert not jl.frozen(None) and not jl.frozen(b"")
    assert not jl.frozen(jl.prereg_at(PRE_FREEZE)), "pre-freeze prereg is a draft"
    assert jl.frozen(jl.prereg_at(HEAD)), "eye_bins16 is frozen since 03e6285d"
    assert not jl.frozen(DRAFT)
    assert jl.frozen(FROZEN)
    assert not jl.frozen(b"**STATUS: DRAFT, NOT FROZEN**\n**STATUS: FROZEN x**\n"), \
        "only the first STATUS line counts"


def test_no_job_on_a_draft():
    assert refused(lambda: jl.job_body(941, PRE_FREEZE)), "the pre-freeze prereg is a draft"
    assert refused(lambda: with_prereg(DRAFT, lambda: jl.job_body(941, HEAD))), \
        "a planted draft at any pin gets no job"


def test_refusals():
    ok = lambda **k: with_prereg(FROZEN, lambda: jl.job_body(**k))  # noqa: E731
    assert refused(lambda: ok(seed=941, pin=HEAD[:10]))
    assert refused(lambda: ok(seed=941, pin=HEAD, segment=rr.MAX_SEGMENTS))
    assert refused(lambda: ok(seed=941, pin=HEAD, segment=-1))
    assert refused(lambda: ok(seed=951, pin=HEAD)), "a smoke seed never gets a job"


def test_job_compiles_and_holds_the_seeds_three_cells():
    b0 = with_prereg(FROZEN, lambda: jl.job_body(942, HEAD))
    b1 = with_prereg(FROZEN, lambda: jl.job_body(942, HEAD, segment=1))
    for b in (b0, b1):
        ast.parse(b)
        assert repr([(a, 942) for a in jc.J24_ONLY]) in b
        assert repr(hashlib.sha256(FROZEN).hexdigest()) in b
        assert "J24_T" not in b and "500000" in b
    assert "resume_root=None" in b0 and "resume_root='/kaggle/input'" in b1
    assert "'segment': 1" not in b0 and '"segment": 1' in b1


def _whole(d, partial=False):
    d.mkdir(parents=True)
    for n in rr.CARRY_NEEDS[:-1] if partial else rr.CARRY_NEEDS:
        (d / n).write_bytes(b"x")


def test_find_carry_one_whole_or_refused():
    with tempfile.TemporaryDirectory() as t:
        root = Path(t)
        name = jc.carry_name("K-bins16", 941)
        assert refused(lambda: jl.find_carry(root, "K-bins16", 941)), "none"
        _whole(root / "a" / "partial" / name, partial=True)
        assert refused(lambda: jl.find_carry(root, "K-bins16", 941)), "a partial is none"
        _whole(root / "a" / "b" / "c" / name)
        assert jl.find_carry(root, "K-bins16", 941) == root / "a" / "b" / "c" / name
        assert refused(lambda: jl.find_carry(root, "K-bins16-blind", 941)), "other arm"
        _whole(root / "z" / name)
        assert refused(lambda: jl.find_carry(root, "K-bins16", 941)), "two"


def test_cell_refuses_without_a_carry_dir():
    assert refused(lambda: jl.main(["cell", "--arm", "K-bins16", "--seed", "951",
                                    "--T", "576", "--out", "/dev/null"]))


def _dirs(t):
    jl.OUT, jl.SEGS = Path(t), Path(t) / "segments"


def test_kernel_refuses_before_any_submit():
    real = (jl.OUT, jl.SEGS)
    with tempfile.TemporaryDirectory() as t:
        _dirs(t)
        try:
            assert refused(lambda: jl.kernel(951, HEAD)), "smoke seed"
            assert refused(lambda: jl.kernel(941, HEAD, segment=1)), "needs seg 0 home"
            jl.raw_file(941).write_text("{}")
            assert refused(lambda: jl.kernel(941, HEAD)), "a seed runs once"
            jl.SEGS.mkdir()
            jl.seg_file(942, 0).write_text('{"pin": "%s", "cells": {}}' % ("f" * 40))
            assert refused(lambda: jl.kernel(942, HEAD, segment=1)), "one pin a run"
            jl.seg_file(943, 0).write_text('{"pin": "%s", "cells": {}}' % HEAD)
            assert refused(lambda: jl.kernel(943, HEAD, segment=1)), "carried nothing"
            assert refused(lambda: jl.kernel(943, HEAD)), "segment 0 already home"
        finally:
            jl.OUT, jl.SEGS = real


def test_chain_carries_waits_out_the_guard_and_goes_on():
    calls, slept = [], []

    def fake(seed, pin, seg):
        calls.append((seed, seg))
        if seed == 941 and seg < 2:
            return {"next_segment": seg + 1}
        if seed == 942 and len([c for c in calls if c[0] == 942]) == 1:
            raise RuntimeError("Uncommitted changes in experiments/x.py")
        if seed == 943:
            raise RuntimeError("kaggle said no")
        return {}
    real = (jl.OUT, jl.SEGS)
    with tempfile.TemporaryDirectory() as t:
        _dirs(t)
        try:
            done = jl.chain([941, 942, 943], HEAD, sleep=slept.append, kernel_fn=fake)
        finally:
            jl.OUT, jl.SEGS = real
    assert calls == [(941, 0), (941, 1), (941, 2), (942, 0), (942, 0), (943, 0)], calls
    assert done[941] == "home" and done[942] == "home" and done[943].startswith("failed")
    assert slept == [rr.GUARD_WAIT_S]


def test_timing_body_runs_only_the_smoke_seed():
    from experiments import j24_launch as j
    b = j.timing_body("a" * 40)
    compile(b, "timing", "exec")
    assert "951" in b and not any(str(s) in b for s in j.SEEDS)
    assert "__" not in b.replace("__name__", "")
    assert j.TIMING_T == j.jc.CHUNK and f", {j.jc.CHUNK}," in b
    j.jc.rr.chunk_rule(j.TIMING_T, j.jc.CHUNK, 32, 5000)   # the rule that sank the 5k kernel
    for bad in (("abc", 20000), ("a" * 40, 0), ("a" * 40, 5000), ("a" * 40, 20001)):
        try:
            j.timing_body(*bad)
        except j.rr.Refused:
            continue
        raise AssertionError(f"timing_body took {bad}")


def test_k1_variant_own_prereg_files_and_cells():
    """J24 follow-up DRAFT: --variant k1 reads ITS prereg (a draft today, so
    no job), holds the K1 arms, writes under its own folder/label; switching
    back restores J24's exact names."""
    j24 = (jl.PREREG, jl.ARMS, jl.OUT, jl.SEGS, jl.TAG, jl.TIMING_FILE)
    try:
        jl.set_variant("k1")
        assert jl.PREREG == "docs/research/prereg/eye_bins16_k1.md"
        assert refused(lambda: with_prereg(DRAFT, lambda: jl.job_body(941, HEAD))), \
            "no K1 job on a draft (planted, so this survives the K1 freeze)"
        assert jl.cells(941) == [(a, 941) for a in jc.J24K1_ONLY]
        b = with_prereg(FROZEN, lambda: jl.job_body(941, HEAD))
        ast.parse(b)
        assert repr([(a, 941) for a in jc.J24K1_ONLY]) in b and "'j24k1'" in b
        assert "K-bins16" not in b.replace("K1-bins16", "")
        assert jl.raw_file(941) == Path("/data/jack-logs/j24k1/chains/j24k1_s941.json")
        assert jl.seg_file(941, 1).parent == Path("/data/jack-logs/j24k1/chains/segments")
        assert refused(lambda: jl.set_variant("nope"))
    finally:
        jl.set_variant("j24")
    assert (jl.PREREG, jl.ARMS, jl.OUT, jl.SEGS, jl.TAG, jl.TIMING_FILE) == j24
    assert jl.raw_file(941) == Path("/data/jack-logs/j24/chains/j24_s941.json")
    b = with_prereg(FROZEN, lambda: jl.job_body(941, HEAD))
    assert "'j24'" in b and "K1-" not in b


B20_DRAFT_SHA = "e797d367"   # real history: pilot_b20.md drafted, NOT frozen


def test_b20_variant_packs_25_cells_at_1m_and_refuses_a_draft():
    """J32: --variant b20 reads pilot_b20.md (DRAFT at its own drafting commit
    and as a plant -> no job), packs sighted 2001-2020 + blind 2001-2005 three a
    kernel into 9 units, runs 1M decisions, own folder; back to j24 restores."""
    from experiments.pilot_b2 import PILOT_B20_ARMS
    j24 = (jl.PREREG, jl.ARMS, jl.OUT, jl.SEGS, jl.TAG, jl.SEEDS, jl.PACK, jl.RUN_T)
    try:
        jl.set_variant("b20")
        assert jl.PREREG == "docs/research/prereg/pilot_b20.md"
        assert set(jc.B20_ONLY) == set(PILOT_B20_ARMS) and set(jc.B20_ONLY) <= set(jc.CARRIED_ARMS)
        draft_pin = subprocess.run(["git", "-C", str(REPO), "rev-parse", B20_DRAFT_SHA],
                                   capture_output=True, text=True).stdout.strip()
        assert not jl.frozen(jl.prereg_at(draft_pin)), "pilot_b20 was drafted as a DRAFT"
        assert refused(lambda: jl.job_body(1, draft_pin)), "no b20 job on the real draft"
        assert refused(lambda: with_prereg(DRAFT, lambda: jl.job_body(1, HEAD))), \
            "no b20 job on a planted draft"
        assert jl.SEEDS == tuple(range(1, 10))
        flat = [c for u in jl.SEEDS for c in jl.cells(u)]
        assert [len(jl.cells(u)) for u in jl.SEEDS] == [3] * 8 + [1]
        assert sorted(s for a, s in flat if a == "B20-bins16") == list(range(2001, 2021))
        assert sorted(s for a, s in flat if a == "B20-bins16-blind") == list(range(2001, 2006))
        assert len(set(flat)) == 25, "no cell twice"
        assert refused(lambda: jl.cells(10)) and refused(lambda: jl.cells(2001))
        b = with_prereg(FROZEN, lambda: jl.job_body(7, HEAD))
        ast.parse(b)
        assert repr(jl.cells(7)) in b and "'b20'" in b and "1000000" in b and "500000" not in b
        assert jl.raw_file(9) == Path("/data/jack-logs/pilot_b20/chains/b20_s9.json")
        assert jl.seg_file(9, 1) == Path("/data/jack-logs/pilot_b20/chains/segments/b20_s9_seg1.json")
    finally:
        jl.set_variant("j24")
    assert (jl.PREREG, jl.ARMS, jl.OUT, jl.SEGS, jl.TAG, jl.SEEDS, jl.PACK, jl.RUN_T) == j24
    assert jl.cells(941) == [(a, 941) for a in jc.J24_ONLY]


def test_race_variant_packs_55_cells_at_500k_refuses_the_draft_and_exports():
    """J38: --variant race reads eye_race.md (FROZEN 12-04 by ruling 166 + the
    spread probe's RUNNABLE_500K read; a DRAFT is still refused, as a plant), packs H/C on 3201-3220 + three twins on 3201-3205 three a kernel into 19
    units (a seed's holder and challenger in one unit), runs 500k, own folder;
    `export` writes the reader's er_<arm>_s<seed>.json from assembled units, once,
    complete only for whole records; back to j24 restores."""
    import json
    from experiments.pilot_b2 import PILOT_ER_ARMS
    from experiments import eye_race_read as ER
    j24 = (jl.PREREG, jl.ARMS, jl.OUT, jl.SEGS, jl.TAG, jl.SEEDS, jl.PACK, jl.RUN_T)
    try:
        jl.set_variant("race")
        assert jl.PREREG == "docs/research/prereg/eye_race.md"
        assert set(jc.ER_ONLY) == set(PILOT_ER_ARMS) and set(jc.ER_ONLY) <= set(jc.CARRIED_ARMS)
        assert jl.frozen(jl.prereg_at(HEAD)), "eye_race.md is FROZEN at HEAD (ruling 166)"
        assert refused(lambda: with_prereg(DRAFT, lambda: jl.job_body(1, HEAD)))
        assert jl.SEEDS == tuple(range(1, 20))
        assert [len(jl.cells(u)) for u in jl.SEEDS] == [3] * 18 + [1]
        flat = [c for u in jl.SEEDS for c in jl.cells(u)]
        assert len(set(flat)) == 55, "no cell twice"
        for a in ("H-bins16", "C-hind"):
            assert sorted(s for x, s in flat if x == a) == list(ER.ALL_SEEDS)
        for a in ("T-randlit", "T-noext", "F-blind"):
            assert sorted(s for x, s in flat if x == a) == list(ER.SHARED_SEEDS)
        unit = {c: u for u in jl.SEEDS for c in jl.cells(u)}
        same = sum(unit[("H-bins16", s)] == unit[("C-hind", s)] for s in ER.ALL_SEEDS)
        assert same == 18, f"holder and challenger share a kernel on {same}/20 seeds"
        b = with_prereg(FROZEN, lambda: jl.job_body(1, HEAD))
        ast.parse(b)
        assert repr(jl.cells(1)) in b and "'er'" in b and "500000" in b and "1000000" not in b
        assert jl.raw_file(19) == Path("/data/jack-logs/j38/race/chains/er_s19.json")
        real = (jl.OUT, jl.SEGS)
        with tempfile.TemporaryDirectory() as t:
            _dirs(t)
            race = {"meals": 30, "late_meals": 20, "meal_steps": 29, "meal_steps_alive": 28,
                    "relocated": 28, "eats_on_death": 1, "late_from": 250000, "windows": {"5": 20}}
            whole = {"pilot_arm": "x", "T": 500000, "decisions": 500000, "rc": 0,
                     "race": race, "hindsight": None, "lives": []}
            cl = jl.cells(1)
            raw = {"pin": HEAD, "kernel": {"job_id": ["u/k0"]}, "cells": {
                f"{a}_s{s}": dict(whole, pilot_arm=a, seed=s) for a, s in cl}}
            raw["cells"][f"{cl[2][0]}_s{cl[2][1]}"].update(cut=True, decisions=480000)
            jl.raw_file(1).write_text(json.dumps(raw))
            wrote = jl.export_race()
            assert sorted(wrote) == sorted(f"er_{a}_s{s}.json" for a, s in cl), wrote
            got = ER.load(Path(t) / "cells")
            h = got["H-bins16"][3201]
            assert h["complete"] is True and abs(h["late_rate"] - 0.08) < 1e-12
            assert (h["meals"], h["relocations"], h["meal_steps_alive"]) == (30, 28, 28)
            assert got[cl[2][0]][3201]["complete"] is False, "a cut record is not complete"
            assert jl.export_race() == [], "a cell is written once"
            raw["cells"].pop(f"{cl[0][0]}_s{cl[0][1]}")
            jl.raw_file(2).write_text(json.dumps(dict(raw, cells={
                f"{a}_s{s}": dict(whole, pilot_arm=a, seed=s) for a, s in jl.cells(1)})))
            assert refused(lambda: jl.export_race([2])), "a unit holding another unit's cells"
        jl.OUT, jl.SEGS = real
    finally:
        jl.set_variant("j24")
    assert refused(lambda: jl.export_race()), "export is the race variant's"
    assert (jl.PREREG, jl.ARMS, jl.OUT, jl.SEGS, jl.TAG, jl.SEEDS, jl.PACK, jl.RUN_T) == j24



def test_spread_variant_packs_6_cells_off_the_race_seeds_and_refuses_the_draft():
    """J38 OPEN 5: --variant spread = the race's holder on 3291-3295 + F-blind on
    3291, 2 units of 3, 500k, own folder and tag; no seed the race runs (no peek);
    refuses a draft; exports the race's cell contract; back to j24 restores."""
    import json
    from experiments.pilot_b2 import PILOT_ER_ARMS
    from experiments import eye_race_read as ER
    j24 = (jl.PREREG, jl.ARMS, jl.OUT, jl.SEGS, jl.TAG, jl.SEEDS, jl.PACK, jl.RUN_T)
    try:
        jl.set_variant("spread")
        assert jl.PREREG == "docs/research/prereg/eye_spread_probe.md"
        # 12-04: the probe was FROZEN at 95a440cb (ruling 164), so HEAD is no longer
        # a draft; the draft refusal is still planted via with_prereg(DRAFT).
        assert jl.frozen(jl.prereg_at(HEAD)), "the probe is FROZEN at HEAD (ruling 164)"
        assert refused(lambda: with_prereg(DRAFT, lambda: jl.job_body(1, HEAD))), \
            "no probe job on a draft"
        assert jl.SEEDS == (1, 2) and [len(jl.cells(u)) for u in jl.SEEDS] == [3, 3]
        flat = [c for u in jl.SEEDS for c in jl.cells(u)]
        assert sorted(flat) == sorted([("H-bins16", s) for s in range(3291, 3296)]
                                      + [("F-blind", 3291)])
        assert all(a in PILOT_ER_ARMS for a, _ in flat), "the race's own arms, unchanged"
        assert not {s for _, s in flat} & (set(ER.ALL_SEEDS) | {3299}), "a race seed = a peek"
        assert jl.RUN_T == 500000 and jl.TAG == "ersp"
        b = with_prereg(FROZEN, lambda: jl.job_body(2, HEAD))
        ast.parse(b)
        assert repr(jl.cells(2)) in b and "'ersp'" in b and "500000" in b
        assert jl.raw_file(2) == Path("/data/jack-logs/j38/spread/chains/ersp_s2.json")
        real = (jl.OUT, jl.SEGS)
        with tempfile.TemporaryDirectory() as t:
            _dirs(t)
            race = {"meals": 12, "late_meals": 9, "meal_steps": 12, "meal_steps_alive": 12,
                    "relocated": 12, "eats_on_death": 0, "late_from": 250000, "windows": {}}
            whole = {"T": 500000, "decisions": 500000, "rc": 0, "race": race,
                     "hindsight": None, "lives": []}
            raw = {"pin": HEAD, "kernel": {"job_id": ["u/k0"]}, "cells": {
                f"{a}_s{s}": dict(whole, pilot_arm=a, seed=s) for a, s in jl.cells(2)}}
            jl.raw_file(2).write_text(json.dumps(raw))
            assert sorted(jl.export_race()) == sorted(
                f"er_{a}_s{s}.json" for a, s in jl.cells(2))
            got = json.loads((Path(t) / "cells" / "er_F-blind_s3291.json").read_text())
            assert got["complete"] is True and abs(got["late_rate"] - 0.036) < 1e-12
            # the seam the real read crosses: export's cells -> eye_spread_read's loader.
            # Unit 1 not home -> its 3 holder seeds are LOST, never filled.
            from experiments import eye_spread_read as SR
            loaded = SR.load(Path(t) / "cells")
            assert set(loaded) == {"H-bins16", "F-blind"}
            assert set(loaded["H-bins16"]) == {3294, 3295} and set(loaded["F-blind"]) == {3291}
            v = SR.judge(loaded)
            assert sorted(v["lost"]) == [f"H-bins16/s{s}" for s in (3291, 3292, 3293)]
            assert v["outcome"] == "TAKE_1M_OR_RETURN", v["outcome"]   # 2 home seeds tie F: 0 > 2F
            assert v["learnability"]["above_2F_of_5"] == 0
            assert all(r["relocations"] == r["meal_steps_alive"] for r in v["rows"] if not r.get("LOST"))
            assert v["spread"]["holder_n"] == 2 and v["spread"]["cv"] == 0.0
        jl.OUT, jl.SEGS = real
    finally:
        jl.set_variant("j24")
    assert (jl.PREREG, jl.ARMS, jl.OUT, jl.SEGS, jl.TAG, jl.SEEDS, jl.PACK, jl.RUN_T) == j24


def _j32_cell(arm, seed, cut):
    """A record shaped like J32's real ones: arm "b" (the brain), the cell's arm in pilot_arm."""
    return {"arm": "b", "pilot_arm": arm, "seed": seed, "lives": [1],
            **({"cut": True, "resumable": True} if cut else {"decisions": 1000000})}


def _j32_seg(i, cells, pin=None):
    return {"cells": {f"{a}_s{sd}": _j32_cell(a, sd, cut) for a, sd, cut in cells},
            "round": "b20", "rung": "J24", "pin": pin or HEAD, "spec_sha256": "x",
            "segment": i, "kernel": {"job_id": f"u/k{i}", "duration_s": 10.0}}


def test_j32_segments_carry_by_cell_key_and_assemble():
    """12-02: all 9 pilot_b20 units refused at assembly (resumable read the record's
    arm "b", not the cell key) and units 1/5's seg 2 re-ran a finished cell (no carry,
    kernel refused). Planted on J32's real record shape."""
    j24 = (jl.PREREG, jl.ARMS, jl.OUT, jl.SEGS, jl.TAG, jl.SEEDS, jl.PACK, jl.RUN_T)
    A, B = "B20-bins16", "B20-bins16-blind"
    s0 = _j32_seg(0, [(A, 2001, True), (A, 2002, True), (A, 2003, True)])
    s1 = _j32_seg(1, [(A, 2001, False), (A, 2002, True), (A, 2003, False)])
    assert rr.resumable(s0) == [(A, 2001), (A, 2002), (A, 2003)]
    assert rr.resumable(s1) == [(A, 2002)]
    assert rr.resumable(_j32_seg(0, [(B, 2005, True)])) == [(B, 2005)], "'-blind' arm name"
    s1all = _j32_seg(1, [(A, 2001, False), (A, 2002, False), (A, 2003, False)])
    raw = rr.assemble([s0, s1all])
    assert set(raw["cells"]) == {f"{A}_s{s}" for s in (2001, 2002, 2003)}
    assert all(c["decisions"] == 1000000 for c in raw["cells"].values())
    assert refused(lambda: rr.assemble([s0, _j32_seg(1, [(A, 2001, False)])])), \
        "a segment that dropped a carried run still refuses"
    try:
        jl.set_variant("b20")
        cont = with_prereg(FROZEN, lambda: jl.job_body(1, HEAD, 2, cl=rr.resumable(s1)))
        ast.parse(cont)
        nopin = cont.replace(HEAD, "")   # a pin sha can hold "2003" (d92003ca did)
        assert repr([(A, 2002)]) in cont and "2001" not in nopin and "2003" not in nopin
        assert refused(lambda: with_prereg(FROZEN, lambda: jl.job_body(1, HEAD, 2,
                                                                          cl=[(A, 2004)]))), \
            "a continuation cannot run another unit's cell"
        assert refused(lambda: with_prereg(FROZEN, lambda: jl.job_body(1, HEAD, 2, cl=[])))
        with tempfile.TemporaryDirectory() as t:
            _dirs(t)
            jl.SEGS.mkdir()
            assert refused(lambda: jl.assemble_home(1, HEAD)), "nothing home"
            jl.seg_file(1, 0).write_text(__import__("json").dumps(s0))
            jl.seg_file(1, 1).write_text(__import__("json").dumps(s1))
            assert jl.resume_point(1) == 2
            assert refused(lambda: jl.assemble_home(1, HEAD)), "s2002 still carries"
            calls = []
            done = jl.chain([1], HEAD, sleep=lambda s: None,
                            kernel_fn=lambda sd, pin, seg: calls.append((sd, seg)) or {})
            assert calls == [(1, 2)], f"a re-launched chain resumes at seg 2, not 0: {calls}"
            jl.seg_file(2, 0).write_text(__import__("json").dumps(
                _j32_seg(0, [(A, 2004, True), (A, 2005, True), (A, 2006, True)])))
            jl.seg_file(2, 1).write_text(__import__("json").dumps(
                _j32_seg(1, [(A, 2004, False), (A, 2005, False), (A, 2006, False)])))
            assert refused(lambda: jl.assemble_home(2, "f" * 40)), "other pin"
            done = jl.chain([2], HEAD, sleep=lambda s: None,
                            kernel_fn=lambda *a: (_ for _ in ()).throw(AssertionError("ran")))
            assert done[2] == "home" and jl.raw_file(2).exists(), done
            assert refused(lambda: jl.assemble_home(2, HEAD)), "a seed assembles once"
    finally:
        jl.set_variant("j24")
    assert (jl.PREREG, jl.ARMS, jl.OUT, jl.SEGS, jl.TAG, jl.SEEDS, jl.PACK, jl.RUN_T) == j24


def test_stage2_timing_times_a_units_shape_into_its_own_file():
    """S10 (freeze sheet): the freeze-day timing kernel must time what a stage-2
    unit runs — 3 S2-B cells (dark-eye shadow on) in one kernel — on no race
    seed, into a file no other variant reads. Before 12-06 it timed S2-B +
    F-blind (2 cells) into J32's pilot_b20 path, shared with b20 and r2."""
    from experiments import j24_launch as jl
    try:
        jl.set_variant("stage2")
        cl = jl.timing_cells()
        assert cl == [("S2-B", 951), ("S2-B", 952), ("S2-B", 953)], cl
        assert len(cl) == len(jl.PACK[min(jl.PACK)]) and {a for a, _ in jl.PACK[min(jl.PACK)]} == {"S2-B"}
        assert not any(sd in {x for u in jl.PACK.values() for _, x in u} for _, sd in cl)
        assert jl.TIMING_FILE == Path("/data/jack-logs/stage2/timing_kernel.json")
        others = {str(v["timing"]) for k, v in jl.VARIANTS.items() if k != "stage2"}
        assert str(jl.TIMING_FILE) not in others
        b = jl.timing_body("a" * 40)
        compile(b, "timing", "exec")
        assert "[('S2-B', 951), ('S2-B', 952), ('S2-B', 953)]" in b and "F-blind" not in b
        # mutant: a timing cell on a race seed is refused
        jl.TIMING_CELLS = (("S2-B", 3001),)
        try:
            jl.timing_cells()
        except jl.rr.Refused:
            pass
        else:
            raise AssertionError("timing cell on race seed 3001 was taken")
        # other variants unchanged: every arm on 951
        jl.set_variant("r2")
        assert jl.timing_cells() == [(a, 951) for a in jl.ARMS]
        assert jl.TIMING_FILE == Path("/data/jack-logs/pilot_b20/timing_kernel.json")
    finally:
        jl.set_variant("j24")


def test_stage2_variant_packs_b_on_21_fresh_seeds_at_1m_and_refuses_the_draft():
    """J31 (2): --variant stage2 = B's keep (K1) on J32's cell + the race world's
    dark-eye condition, seeds 3001-3021 (7 units of 3), 1M, own folder. The rule
    is a DRAFT at HEAD (no `**STATUS: FROZEN` line), so no job builds — ruling
    168: the freeze is a sitting's. No seed any pilot lived; the arm is J32's
    cell byte for byte except eye_blackout = J34's measured (rho, D set)."""
    from experiments import pilot_b2 as P
    j24 = (jl.PREREG, jl.ARMS, jl.OUT, jl.SEGS, jl.TAG, jl.SEEDS, jl.PACK, jl.RUN_T)
    try:
        jl.set_variant("stage2")
        assert jl.PREREG == "docs/research/prereg/stage2_a_vs_b.md"
        # 12-06, ruling 185: a sitting FROZE B's arms — the real page now carries
        # the stamp, and the page before that sitting (3ea6d5eb) still refuses.
        assert jl.frozen(jl.prereg_at(HEAD)), "B's arms are FROZEN since ruling 185"
        _pre = "3ea6d5eb8a93b29129edc8fdba79fbdfd1bd9231"
        assert not jl.frozen(jl.prereg_at(_pre)), "the page before the sitting was a draft"
        assert refused(lambda: jl.job_body(1, _pre)), "no stage-2 job on the pre-freeze pin"
        assert refused(lambda: with_prereg(DRAFT, lambda: jl.job_body(1, HEAD)))
        assert set(jc.S2_ONLY) == set(P.PILOT_S2_ARMS) <= set(jc.CARRIED_ARMS)
        c, b20 = P.arm_cfg("S2-B"), P.PILOT_B20_ARMS["B20-bins16"]
        assert {k: v for k, v in c.items() if k != "eye_blackout"} == b20, \
            "S2-B is J32's cell exactly, plus the dark eye only"
        assert c["eye_blackout"] == P.PILOT_MF_ARMS["MF-bins16"]["eye_blackout"], \
            "J34's measured rho/D, not a new one"
        assert c["param_resets"] == list(range(50_000, 1_000_000, 50_000))
        assert c["terminal_obs"] == "dying"
        assert jl.SEEDS == tuple(range(1, 10))
        assert [len(jl.cells(u)) for u in jl.SEEDS] == [3] * 8 + [2]
        flat = [cc for u in jl.SEEDS for cc in jl.cells(u)]
        assert flat == ([("S2-B", s) for s in range(3001, 3022)]
                        + [("S2-F-blind", s) for s in range(3001, 3006)]), \
            "21 B runs first, then the blind floor on 3001-3005 (S20 default)"
        f = P.arm_cfg("S2-F-blind")
        assert {k: v for k, v in f.items() if k != "eye_blackout"} == \
            P.PILOT_B20_ARMS["B20-bins16-blind"], "the floor is J32's blind twin exactly"
        assert f["eye_blackout"] == c["eye_blackout"], "the floor lives in S2-B's world"
        assert f.get("blind") is True and not c.get("blind")
        lived = (set(P.B20_SEEDS) | set(P.MF_SEEDS) | set(P.ER_SEEDS) | set(P.ERSP_SEEDS)
                 | {3299})
        assert not {s for _, s in flat} & lived, "a pilot's seed in the race"
        assert refused(lambda: jl.cells(10)) and refused(lambda: jl.cells(3001))
        assert jl.RUN_T == 1_000_000 and jl.TAG == "s2"
        b = with_prereg(FROZEN, lambda: jl.job_body(4, HEAD))
        ast.parse(b)
        assert repr(jl.cells(4)) in b and "'s2'" in b and "1000000" in b
        assert jl.raw_file(7) == Path("/data/jack-logs/stage2/chains/s2_s7.json")
    finally:
        jl.set_variant("j24")
    assert (jl.PREREG, jl.ARMS, jl.OUT, jl.SEGS, jl.TAG, jl.SEEDS, jl.PACK, jl.RUN_T) == j24


def _s2_rec(arm, seed, meals_by_start, T=1_000_000):
    """A synthetic carried record: lives (start decision, decisions, meals)."""
    lives, t = [], 0
    for start, n, m in meals_by_start:
        assert start == t
        lives.append({"decisions": n, "cause": "starved", "floor_meals": m, "apples": 0})
        t += n
    lives[-1]["cause"] = "unfinished"
    return {"pilot_arm": arm, "seed": seed, "T": T, "decisions": t, "lives": lives}


def test_stage2_export_writes_the_readers_contract_and_the_reader_reads_it():
    """J31 (3)->(2) gap: `export` turns assembled stage-2 units into the files
    `stage2_read.load` takes — late meals a life over lives STARTING >= 500k
    (unfinished last life excluded), best 50k window (life in the window it
    ENDS in), complete only for an uncut whole run. Planted: a life that starts
    at 499,999 is NOT late; a cut run is complete False; mutant late_from 0 caught."""
    import json as _j
    from experiments import stage2_read as SR
    # 4 lives: 0-400k (40 meals), 400k-499,999 (9), 499,999-600k (70), 600k-1M unfinished
    rec = _s2_rec("S2-B", 3001, [(0, 400_000, 40), (400_000, 99_999, 9),
                                 (499_999, 100_001, 70), (600_000, 400_000, 1)])
    c = jc.s2_cell(rec)
    assert c["complete"] and c["arm"] == "B"
    assert c["late_lives"] == 0 and c["late_meals_per_life"] != c["late_meals_per_life"], \
        "a life starting at 499,999 is not late; the unfinished life never counts"
    rec2 = _s2_rec("S2-B", 3002, [(0, 500_000, 10), (500_000, 200_000, 30),
                                  (700_000, 250_000, 50), (950_000, 50_000, 2)])
    c2 = jc.s2_cell(rec2)
    assert c2["late_lives"] == 2 and c2["late_meals_per_life"] == 40.0
    assert c2["best_window_meals_per_life"] == 50.0      # 50 meals, life ends in window 18
    cut = dict(rec2, cut=True)
    assert jc.s2_cell(cut)["complete"] is False and "late_meals_per_life" not in jc.s2_cell(cut)
    short = dict(rec2, decisions=999_000)
    assert jc.s2_cell(short)["complete"] is False
    # mutant: late counted from 0 would give (10+30+50)/3 = 30, not 40
    old = jc.S2_LATE_FROM
    try:
        jc.S2_LATE_FROM = 0
        assert jc.s2_cell(rec2)["late_meals_per_life"] != 40.0, "mutant late_from 0 not caught"
    finally:
        jc.S2_LATE_FROM = old
    # export -> files the reader loads under its own arm names
    j24 = (jl.PREREG, jl.ARMS, jl.OUT, jl.SEGS, jl.TAG, jl.SEEDS, jl.PACK, jl.RUN_T)
    with tempfile.TemporaryDirectory() as td:
        try:
            jl.set_variant("stage2")
            jl.OUT = Path(td)
            u9 = {f"{a}_s{sd}": _s2_rec(a, sd, [(0, 500_000, 1), (500_000, 500_000, 3)])
                  for a, sd in jl.cells(9)}
            jl.raw_file(9).parent.mkdir(parents=True, exist_ok=True)
            jl.raw_file(9).write_text(_j.dumps({"cells": u9, "pin": "x",
                                                "kernel": {"job_id": "k"}}))
            wrote = jl.export_s2()
            assert sorted(wrote) == ["s2_F-blind_s3004.json", "s2_F-blind_s3005.json"]
            assert jl.export_s2() == [], "a cell is written once"
            got = SR.load(Path(td) / "cells")
            assert set(got) == {"F-blind"} and set(got["F-blind"]) == {3004, 3005}
            assert got["F-blind"][3004]["complete"] is True
            bad = dict(u9); bad.pop(next(iter(bad)))
            jl.raw_file(9).write_text(_j.dumps({"cells": bad, "pin": "x",
                                                "kernel": {"job_id": "k"}}))
            (Path(td) / "cells" / "s2_F-blind_s3004.json").unlink()
            assert refused(lambda: jl.export_s2()), "a unit missing a cell refuses"
        finally:
            jl.set_variant("j24")
    assert (jl.PREREG, jl.ARMS, jl.OUT, jl.SEGS, jl.TAG, jl.SEEDS, jl.PACK, jl.RUN_T) == j24


def test_stage2mem_variant_packs_bmem_on_bs_seeds_at_1m_and_refuses_the_draft():
    """J31 (2): --variant stage2mem = B-mem (S2-Bmem) on S2-B's own seeds
    3001-3021, 3 a unit -> 7 units, 1M, own folder; the draft refuses every job
    (ruling 168); export writes stage2_read's s2_B-mem_s<seed> files."""
    j24 = (jl.PREREG, jl.ARMS, jl.OUT, jl.SEGS, jl.TAG, jl.SEEDS, jl.PACK, jl.RUN_T)
    try:
        jl.set_variant("stage2mem")
        assert jl.PREREG == "docs/research/prereg/stage2_a_vs_b.md"
        # B-mem was stamped at d5081c0e (ruling 198, 12-09); the "real draft"
        # premise expired there, so the guard is checked on the real pre-stamp
        # commit (same pattern as FREEZE_SHA above) and, below, on B's stamp alone.
        pre_bmem = subprocess.run(["git", "-C", str(REPO), "rev-parse", "d5081c0e^"],
                                  capture_output=True, text=True).stdout.strip()
        assert refused(lambda: jl.job_body(1, pre_bmem)), \
            "no B-mem job on the real pre-stamp prereg"
        assert jl.SEEDS == tuple(range(1, 8)) and jl.RUN_T == 1_000_000 and jl.TAG == "s2m"
        flat = [cc for u in jl.SEEDS for cc in jl.cells(u)]
        assert flat == [("S2-Bmem", s) for s in range(3001, 3022)], "paired with S2-B's seeds"
        assert jl.OUT != Path("/data/jack-logs/stage2/chains"), "own folder, never B's"
        assert jc.S2_READER_ARM["S2-Bmem"] == "B-mem"
        assert refused(lambda: jl.cells(8))
        # ruling 185/188: B's stamp (`**STATUS: FROZEN`) never unlocks B-mem
        assert refused(lambda: with_prereg(FROZEN, lambda: jl.job_body(2, HEAD))), \
            "B's freeze line must not launch B-mem"
        bm = b"# s2\n\n**STATUS: FROZEN (B only)**\n**STATUS-BMEM: FROZEN (planted)**\n"
        assert refused(lambda: with_prereg(
            bm.replace(b"STATUS-BMEM: FROZEN", b"STATUS-BMEM: DRAFT"), lambda: jl.job_body(2, HEAD)))
        b = with_prereg(bm, lambda: jl.job_body(2, HEAD))
        ast.parse(b)
        assert repr(jl.cells(2)) in b and "'s2m'" in b and "1000000" in b
    finally:
        jl.set_variant("j24")
    assert (jl.PREREG, jl.ARMS, jl.OUT, jl.SEGS, jl.TAG, jl.SEEDS, jl.PACK, jl.RUN_T) == j24


def test_race_relaunch_unit_110_reruns_unit_10s_lost_cells_once():
    """12-05: unit 10 came home with H-bins16_s3210 and T-randlit_s3204 at 0
    decisions (native .so build race). Rule line 1 allows ONE relaunch from the
    last whole carry (none -> from scratch): unit 110. Never in SEEDS; refused
    until unit 10 is home and only for lost 0-decision cells; export holds a
    lost cell back until its relaunch is home, then writes the relaunch record
    (complete only if whole), and never a cell twice."""
    import json
    from experiments import eye_race_read as ER
    try:
        jl.set_variant("race")
        assert 110 not in jl.SEEDS and jl.cells(110) == [("H-bins16", 3210), ("T-randlit", 3204)]
        assert set(jl.cells(110)) <= set(jl.cells(10))
        b = with_prereg(FROZEN, lambda: jl.job_body(110, HEAD))
        ast.parse(b)
        assert repr(jl.cells(110)) in b and "C-hind" not in b
        real = (jl.OUT, jl.SEGS)
        with tempfile.TemporaryDirectory() as t:
            _dirs(t)
            assert refused(lambda: jl.relaunch_ok(110)), "unit 10 not home"
            race = {"meals": 30, "late_meals": 20, "meal_steps": 29, "meal_steps_alive": 28,
                    "relocated": 28, "eats_on_death": 1, "late_from": 250000, "windows": {"5": 20}}
            whole = {"T": 500000, "decisions": 500000, "rc": 0, "race": race,
                     "hindsight": None, "lives": [{}]}
            lost = {"T": 500000, "rc": 1, "error": "rc=1: OSError file too short", "lives": []}
            raw = {"pin": HEAD, "kernel": {"job_id": "u/k10"}, "cells": {
                "H-bins16_s3210": dict(lost, pilot_arm="H-bins16", seed=3210),
                "C-hind_s3210": dict(whole, pilot_arm="C-hind", seed=3210),
                "T-randlit_s3204": dict(lost, pilot_arm="T-randlit", seed=3204)}}
            jl.raw_file(10).write_text(json.dumps(raw))
            jl.relaunch_ok(110)
            ok_c = json.loads(json.dumps(raw))
            ok_c["cells"]["T-randlit_s3204"] = dict(whole, pilot_arm="T-randlit", seed=3204)
            jl.raw_file(10).write_text(json.dumps(ok_c))
            assert refused(lambda: jl.relaunch_ok(110)), "a whole cell is never relaunched"
            jl.raw_file(10).write_text(json.dumps(raw))
            assert jl.export_race([10]) == ["er_C-hind_s3210.json"], "lost cells wait"
            rl = {"pin": "f" * 40, "kernel": {"job_id": "u/k110"}, "cells": {
                "H-bins16_s3210": dict(whole, pilot_arm="H-bins16", seed=3210),
                "T-randlit_s3204": dict(whole, pilot_arm="T-randlit", seed=3204, cut=True)}}
            jl.raw_file(110).write_text(json.dumps(rl))
            assert sorted(jl.export_race([10])) == ["er_H-bins16_s3210.json",
                                                    "er_T-randlit_s3204.json"]
            assert jl.export_race([10]) == [], "a cell is written once"
            got = ER.load(Path(t) / "cells")
            h = got["H-bins16"][3210]
            assert h["complete"] is True and h["unit"] == 110 and h["relaunch_of"] == 10
            assert "file too short" in h["first_error"]
            assert got["T-randlit"][3204]["complete"] is False, "a failed relaunch stays lost"
        jl.OUT, jl.SEGS = real
    finally:
        jl.set_variant("j24")
    assert jl.RELAUNCH == {} and refused(lambda: jl.cells(110))


def test_r2_variant_packs_30_cells_at_300k_and_refuses_until_the_spec_is_frozen():
    """J43 forge r2 (iii): 10 mixed units at 300k; the 'prereg' is the round's
    spec in rounds/r2/ (absent until the freeze moves it there); a spec whose
    status is DRAFT, a moved-but-unstamped one, or a malformed one refuses."""
    import json as _json
    from experiments import pilot_b2 as p2
    try:
        jl.set_variant("r2")
        assert jl.PREREG == "experiments/forge/rounds/r2/spec.json"
        assert jl.RUN_T == p2.R2_T == 300_000 and jl.SEEDS == tuple(range(1, 11))
        flat = [c for u in jl.SEEDS for c in jl.cells(u)]
        assert flat == p2.r2_cells() and all(len(jl.cells(u)) == 3 for u in jl.SEEDS)
        assert all(a in jc.R2_ONLY for a, _ in flat)
        assert jl.prereg_at(HEAD) is None or jl.frozen(jl.prereg_at(HEAD)), \
            "r2's spec sits in rounds/ only frozen"
        # the draft as it stood before the freeze (5f0a91a7, the 10:10 intent)
        draft = subprocess.run(["git", "-C", str(REPO), "show",
                                "5f0a91a7:experiments/forge/drafts/r2_spec.json"],
                               capture_output=True, check=True).stdout
        frozen_now = open(REPO / "experiments/forge/rounds/r2/spec.json", "rb").read()
        assert jl.frozen(frozen_now), "the committed r2 spec is FROZEN"
        assert _json.loads(frozen_now)["rungs"] == _json.loads(draft)["rungs"]
        assert not jl.frozen(draft), "the draft spec must not pass the guard"
        assert refused(lambda: with_prereg(draft, lambda: jl.job_body(1, HEAD)))
        assert refused(lambda: with_prereg(None, lambda: jl.job_body(1, HEAD)))
        assert not jl.frozen(b"{not json")
        assert not jl.frozen(_json.dumps({"round": "r2"}).encode()), "no status = not frozen"
        stamped = _json.loads(draft)
        stamped["status"] = "FROZEN 2026-12-05 (planted)"
        b = with_prereg(_json.dumps(stamped).encode(), lambda: jl.job_body(1, HEAD))
        ast.parse(b)
        assert repr(jl.cells(1)) in b and "'r2'" in b and "300000" in b
        assert jl.frozen(FROZEN) and not jl.frozen(DRAFT), "markdown preregs unchanged"
    finally:
        jl.set_variant("j24")
    assert jl.PREREG == "docs/research/prereg/eye_bins16.md" and jl.PACK is None


def test_stage2mem_timing_times_a_bmem_units_shape_on_961_963_without_the_stamp():
    """J45 (ruling 188): one < 1 kernel-h kernel, 3 S2-Bmem cells on timing seeds
    961-963, 20k decisions each, into B-mem's own timing file. `timing` is not a
    race job, so it builds on the UNSTAMPED page while every race job refuses."""
    from experiments import j24_launch as jl
    try:
        jl.set_variant("stage2mem")
        cl = jl.timing_cells()
        assert cl == [("S2-Bmem", 961), ("S2-Bmem", 962), ("S2-Bmem", 963)], cl
        assert len(cl) == len(jl.PACK[min(jl.PACK)]) and {a for a, _ in jl.PACK[min(jl.PACK)]} == {"S2-Bmem"}
        assert jl.TIMING_FILE == Path("/data/jack-logs/j31/memtime/timing_kernel.json")
        others = {str(v["timing"]) for k, v in jl.VARIANTS.items() if k != "stage2mem"}
        assert str(jl.TIMING_FILE) not in others
        b = jl.timing_body("a" * 40)            # real (unstamped) prereg: builds
        compile(b, "timing", "exec")
        assert "[('S2-Bmem', 961), ('S2-Bmem', 962), ('S2-Bmem', 963)]" in b
        assert "'S2-B'," not in b, "times B-mem, never B"
        pre_bmem = subprocess.run(["git", "-C", str(REPO), "rev-parse", "d5081c0e^"],
                                  capture_output=True, text=True).stdout.strip()
        assert refused(lambda: jl.job_body(1, pre_bmem)), \
            "race jobs still refuse unstamped (real pre-stamp commit; stamped d5081c0e)"
        # mutant: a B-mem timing cell on a race seed is refused
        jl.TIMING_CELLS = (("S2-Bmem", 3001),)
        assert refused(lambda: jl.timing_cells()), "timing cell on race seed 3001 was taken"
    finally:
        jl.set_variant("j24")

def test_segment_cap_is_per_variant_and_no_variant_moves_it_today():
    """J31 12-06: stage 2's B units need all 3 segments r1_run allows. A variant's
    `max_segments` key is the ONLY way to move the cap; no variant sets it today
    (so no running chain changes); with it set to 4, segment 3 builds and a unit
    whose seg 2 still carries resumes at seg 3 instead of assembling not-whole.
    Planted: at the default cap the same unit assembles (cut) — the key matters."""
    import json as _j
    # 12-09: the "no variant sets it" premise expired when J49's e2 variant (never
    # launched; 3 units need 4 sessions) took max_segments 4. The assert is kept,
    # narrowed to an exact map: every OTHER variant — every chain that has flown —
    # still sits at r1_run's 3, and a new key anywhere turns this red.
    MOVED = {"e2": 4, "stage2mem": 6,   # J48 12-09: B-mem units need 4-5 sessions (ruling 198)
             "e2b": 2, "e2c": 2,       # J53 12-14: 300k pilots, one carry at most (never flown)
             "k1b": 4,                 # J55 12-14: 1M 3-cell units ~15.6 h (never flown)
             "r3": 4,                  # J52 12-15: J32's 1M units took 2-3 of 3 (never flown)
             "h1m": 4,                 # J65 12-22: slow host 26.5 h at 1M (never flown)
             "lf4": 4, "lf4p": 4,      # J66 12-23: r3's 1M 3-cell units took 2-3 (never flown)
             "e3": 2,                  # E3 12-15: 300k(+50k) pilot = e2c's shape (never flown)
             "e4r": 2, "l7r": 2,       # J61 12-25, J68 12-26: 300k on a T4, set before either flew (this map was not updated then)
             "e41m": 5}                # J61 12-26: 1M with one wide replay (DRAFT, never flown)
    assert {k: v["max_segments"] for k, v in jl.VARIANTS.items()
            if "max_segments" in v} == MOVED, "only the named variants move the cap"
    A = "B20-bins16"
    segs = [_j32_seg(0, [(A, 2001, True), (A, 2002, True), (A, 2003, True)]),
            _j32_seg(1, [(A, 2001, True), (A, 2002, True), (A, 2003, True)]),
            _j32_seg(2, [(A, 2001, False), (A, 2002, True), (A, 2003, False)])]
    try:
        for name in jl.VARIANTS:
            jl.set_variant(name)
            assert rr.MAX_SEGMENTS == 3 and jl.MAX_SEGS == MOVED.get(name, 3), name
        jl.set_variant("b20")
        assert refused(lambda: with_prereg(FROZEN, lambda: jl.job_body(1, HEAD, 3, cl=[(A, 2002)]))), \
            "segment 3 refused at the default cap"
        with tempfile.TemporaryDirectory() as t:     # planted: default cap -> assembles cut
            _dirs(t)
            jl.SEGS.mkdir()
            for i, sg in enumerate(segs):
                jl.seg_file(1, i).write_text(_j.dumps(sg))
            raw = jl.assemble_home(1, HEAD)
            assert raw["cells"][f"{A}_s2002"].get("cut"), "cap 3: s2002 assembles cut (not whole)"
        jl.VARIANTS["b20"]["max_segments"] = 4
        jl.set_variant("b20")
        assert jl.MAX_SEGS == 4
        ast.parse(with_prereg(FROZEN, lambda: jl.job_body(1, HEAD, 3, cl=[(A, 2002)])))
        assert refused(lambda: with_prereg(FROZEN, lambda: jl.job_body(1, HEAD, 4, cl=[(A, 2002)])))
        with tempfile.TemporaryDirectory() as t:
            _dirs(t)
            jl.SEGS.mkdir()
            for i, sg in enumerate(segs):
                jl.seg_file(1, i).write_text(_j.dumps(sg))
            assert refused(lambda: jl.assemble_home(1, HEAD)), "seg 2 still carries under cap 4"
            calls = []
            jl.chain([1], HEAD, sleep=lambda s: None,
                     kernel_fn=lambda sd, pin, seg: calls.append((sd, seg)) or {})
            assert calls == [(1, 3)], f"cap 4 resumes at seg 3: {calls}"
            assert not jl.raw_file(1).exists()
    finally:
        jl.VARIANTS["b20"].pop("max_segments", None)
        jl.set_variant("j24")
    assert jl.MAX_SEGS == 3


def test_stage2_export_holds_a_lost_cell_for_its_one_relaunch_and_writes_relaunch_of():
    """J31: stage2_read --void needs `relaunch_of` on a not-whole cell. export_s2
    holds a not-whole cell named in S2_RELAUNCH until its relaunch is home, then
    writes the relaunch record (complete only if whole) with relaunch_of, once.
    No entry -> the not-whole cell is written as it is (the reader refuses it)."""
    import json
    T = 1_000_000
    def whole(a, sd):
        return _s2_rec(a, sd, [(0, 600_000, 60), (600_000, 400_000, 1)])

    def cut(a, sd):
        return dict(_s2_rec(a, sd, [(0, 600_000, 60), (600_000, 380_000, 1)]),
                    decisions=980_000, cut=True)
    saved = dict(jl.S2_RELAUNCH)
    try:
        jl.S2_RELAUNCH.clear()
        jl.S2_RELAUNCH[101] = (1, (("S2-B", 3003),))
        jl.set_variant("stage2")
        assert 101 not in jl.SEEDS and jl.cells(101) == [("S2-B", 3003)]
        real = (jl.OUT, jl.SEGS)
        with tempfile.TemporaryDirectory() as t:
            _dirs(t)
            raw = {"pin": HEAD, "kernel": {"job_id": "u/k1"}, "cells": {
                "S2-B_s3001": whole("S2-B", 3001),
                "S2-B_s3002": whole("S2-B", 3002),
                "S2-B_s3003": cut("S2-B", 3003)}}
            jl.raw_file(1).write_text(json.dumps(raw))
            assert sorted(jl.export_s2([1])) == ["s2_B_s3001.json", "s2_B_s3002.json"], \
                "the lost cell waits for its relaunch"
            rl = {"pin": "f" * 40, "kernel": {"job_id": "u/k101"}, "cells": {
                "S2-B_s3003": whole("S2-B", 3003)}}
            jl.raw_file(101).write_text(json.dumps(rl))
            assert jl.export_s2([1]) == ["s2_B_s3003.json"]
            assert jl.export_s2([1]) == [], "a cell is written once"
            c = json.loads((Path(t) / "cells" / "s2_B_s3003.json").read_text())
            assert c["complete"] is True and c["unit"] == 101 and c["relaunch_of"] == 1
            # a relaunch that is itself not whole stays not whole, relaunch_of carried
            (Path(t) / "cells" / "s2_B_s3003.json").unlink()
            rl["cells"]["S2-B_s3003"] = cut("S2-B", 3003)
            jl.raw_file(101).write_text(json.dumps(rl))
            jl.export_s2([1])
            c = json.loads((Path(t) / "cells" / "s2_B_s3003.json").read_text())
            assert c["complete"] is False and c["relaunch_of"] == 1
            # no table entry: written as it is, no relaunch_of (the reader refuses it)
            jl.S2_RELAUNCH.clear()
            jl.set_variant("stage2")
            _dirs(t)
            (Path(t) / "cells" / "s2_B_s3003.json").unlink()
            jl.export_s2([1])
            c = json.loads((Path(t) / "cells" / "s2_B_s3003.json").read_text())
            assert c["complete"] is False and "relaunch_of" not in c
        jl.OUT, jl.SEGS = real
    finally:
        jl.S2_RELAUNCH.clear()
        jl.S2_RELAUNCH.update(saved)
        jl.set_variant("j24")
    assert jl.RELAUNCH == {}


def test_stage2_carry_relaunch_mounts_the_base_last_segment_and_runs_one_segment():
    """Ruling 197: a cell cut at the 3-segment cap relaunches ONCE from its own
    last carry — the relaunch unit's segment 0 mounts the base's LAST segment
    kernel and resumes only the cut cells, each checked against the receipt's
    decisions; it is never carried on to a second segment. Refused: a whole
    cell, a cut below the cap, a receipt that disagrees with the raw, a mix of
    scratch and carry cells, a second segment."""
    import json
    from experiments import gpu
    T = 1_000_000

    def whole(a, sd):
        return _s2_rec(a, sd, [(0, 600_000, 60), (600_000, 400_000, 1)])

    def cut(a, sd, n=980_000):
        return dict(_s2_rec(a, sd, [(0, 600_000, 60)]), decisions=n, cut=True,
                    resumable=True, carry=jc.carry_name(a, sd))
    saved, real_sub = dict(jl.S2_RELAUNCH), gpu.submit
    try:
        jl.S2_RELAUNCH.clear()
        jl.S2_RELAUNCH[101] = (1, (("S2-B", 3003),))
        jl.set_variant("stage2")
        real = (jl.OUT, jl.SEGS)
        with tempfile.TemporaryDirectory() as t:
            _dirs(t)
            jl.SEGS.mkdir()
            jobs = ["u/seg0", "u/seg1", "u/seg2"]
            raw = {"pin": HEAD, "segments": 3, "kernel": {"job_id": jobs}, "cells": {
                "S2-B_s3001": whole("S2-B", 3001), "S2-B_s3002": whole("S2-B", 3002),
                "S2-B_s3003": cut("S2-B", 3003)}}
            seg2 = {"pin": HEAD, "segment": 2, "kernel": {"job_id": "u/seg2"},
                    "cells": {"S2-B_s3003": cut("S2-B", 3003)}}
            assert refused(lambda: jl.relaunch_ok(101)), "base not home"
            jl.raw_file(1).write_text(json.dumps(raw))
            assert refused(lambda: jl.relaunch_ok(101)), "receipt (last segment) not home"
            jl.seg_file(1, 2).write_text(json.dumps(seg2))
            rl = jl.relaunch_ok(101)
            assert rl == {"mode": "carry", "mount": "u/seg2",
                          "expect": [("S2-B", 3003, 980_000)]}, rl
            b = with_prereg(FROZEN, lambda: jl.job_body(101, HEAD, 0, expect=rl["expect"]))
            ast.parse(b)
            assert "resume_root='/kaggle/input'" in b and "('S2-B', 3003, 980000)" in b
            assert "expect=None" in with_prereg(FROZEN, lambda: jl.job_body(2, HEAD))
            assert refused(lambda: with_prereg(FROZEN, lambda: jl.job_body(
                2, HEAD, 0, expect=[("S2-B", 3004, 1)]))), "expect only on a relaunch unit"
            assert refused(lambda: with_prereg(FROZEN, lambda: jl.job_body(
                101, HEAD, 0, expect=[("S2-B", 3001, 1)]))), "receipts must name the cells"
            # the kernel: mounts seg 2, one segment, assembled even if cut again
            seen = {}

            class Sub:
                ok, job_id, duration_s, charge_seconds, message = True, "u/k101", 9.0, 0.0, ""
                artifacts = {}

            def fake_submit(job, **kw):
                seen.update(kw, job=job)
                return Sub()
            gpu.submit = fake_submit
            again = dict(cut("S2-B", 3003, 1_000_000), cut=True, resumable=True)
            real_rj, real_bj = gpu.result_json, gpu.build_job
            gpu.build_job = lambda body: body
            gpu.result_json = lambda sub, name: {"cells": {"S2-B_s3003": again}, "round": "s2",
                                                 "rung": "J24", "pin": HEAD, "segment": 0,
                                                 "spec_sha256": "x"}
            Sub.artifacts = {jl.SUMMARY: "x"}
            try:
                out = with_prereg(FROZEN, lambda: jl.kernel(101, HEAD, 0))
            finally:
                gpu.result_json, gpu.build_job = real_rj, real_bj
            assert seen["kernel_sources"] == ["u/seg2"], seen.get("kernel_sources")
            assert "('S2-B', 3003, 980000)" in seen["job"] and "'/kaggle/input'" in seen["job"]
            assert "next_segment" not in out and jl.raw_file(101).exists(), "ONE segment"
            assert refused(lambda: with_prereg(FROZEN, lambda: jl.kernel(101, HEAD, 1)))
            # refusals on the base
            jl.raw_file(101).unlink()
            for bad in (dict(raw, segments=2),
                        dict(raw, kernel={"job_id": ["u/seg0", "u/seg1", "u/other"]}),
                        dict(raw, cells=dict(raw["cells"], **{"S2-B_s3003": whole("S2-B", 3003)})),
                        dict(raw, cells=dict(raw["cells"], **{"S2-B_s3003": cut("S2-B", 3003, 960_000)}))):
                jl.raw_file(1).write_text(json.dumps(bad))
                assert refused(lambda: jl.relaunch_ok(101)), bad.get("segments")
            jl.S2_RELAUNCH[101] = (1, (("S2-B", 3003), ("S2-B", 3002)))
            jl.set_variant("stage2")
            _dirs(t)
            lost = {"T": T, "rc": 1, "error": "rc=1", "lives": [], "pilot_arm": "S2-B", "seed": 3002}
            jl.raw_file(1).write_text(json.dumps(dict(raw, cells=dict(raw["cells"], **{"S2-B_s3002": lost}))))
            assert refused(lambda: jl.relaunch_ok(101)), "scratch + carry mixed"
        jl.OUT, jl.SEGS = real
    finally:
        gpu.submit = real_sub
        jl.S2_RELAUNCH.clear()
        jl.S2_RELAUNCH.update(saved)
        jl.set_variant("j24")
    assert jl.RELAUNCH == {}


def test_e2_variant_packs_three_seed_twin_units_exports_and_its_twin_is_blind():
    """J49 E2 (prereg/e2_unlabelled_eye.md): --variant e2 = 3 units, each seed
    3101-3103 with its OWN blind twin, 1M, max_segments 4, tag e2 in its own
    folder; every race job refuses on a commit where the prereg is a DRAFT
    (276e1876 — a fixed commit, so a later freeze cannot turn this green by
    accident); export writes stage2_read's files (B / F-blind) for tag e2; and
    the twin's eye is ZERO on row128 while E2-B's is not (the control that must
    fail actually sees nothing). Mutant: export refusing tag e2 is caught."""
    import json as _j
    import numpy as np
    from experiments import pilot_b2 as P
    from experiments import stage2_read as SR
    j24 = (jl.PREREG, jl.ARMS, jl.OUT, jl.SEGS, jl.TAG, jl.SEEDS, jl.PACK, jl.RUN_T)
    with tempfile.TemporaryDirectory() as td:
        try:
            jl.set_variant("e2")
            assert jl.PREREG == "docs/research/prereg/e2_unlabelled_eye.md"
            assert jl.TAG == "e2" and jl.SEEDS == (1, 2, 3) and jl.RUN_T == 1_000_000
            assert jl.MAX_SEGS == 4
            assert jl.OUT == Path("/data/jack-logs/e2/chains")
            for u, sd in zip(jl.SEEDS, (3101, 3102, 3103)):
                assert jl.cells(u) == [("E2-B", sd), ("E2-F-blind", sd)], jl.cells(u)
            others = {str(v["out"]) for k, v in jl.VARIANTS.items() if k != "e2"}
            assert str(jl.OUT) not in others, "e2 writes its own folder"
            assert refused(lambda: jl.job_body(1, "276e1876")), "no E2 job on the draft prereg"
            # export under tag e2 -> the reader's contract
            jl.OUT = Path(td)
            u2 = {f"{a}_s{sd}": _s2_rec(a, sd, [(0, 500_000, 1), (500_000, 500_000, 3)])
                  for a, sd in jl.cells(2)}
            jl.raw_file(2).parent.mkdir(parents=True, exist_ok=True)
            jl.raw_file(2).write_text(_j.dumps({"cells": u2, "pin": "x",
                                                "kernel": {"job_id": "k"}}))
            assert jl.raw_file(2).name == "e2_s2.json"
            assert sorted(jl.export_s2()) == ["s2_B_s3102.json", "s2_F-blind_s3102.json"]
            got = SR.load(Path(td) / "cells")
            assert set(got) == {"B", "F-blind"} and got["B"][3102]["complete"] is True
            old = jl.S2_TAGS
            try:
                jl.S2_TAGS = ("s2", "s2m")
                assert refused(lambda: jl.export_s2()), "mutant: e2 outside S2_TAGS not caught"
            finally:
                jl.S2_TAGS = old
        finally:
            jl.set_variant("j24")
    assert (jl.PREREG, jl.ARMS, jl.OUT, jl.SEGS, jl.TAG, jl.SEEDS, jl.PACK, jl.RUN_T) == j24
    # the twin is blind on THIS eye (row128 + name paint), the sighted arm is not
    seen = {}
    for arm in ("E2-B", "E2-F-blind"):
        env = P.pilot_world(arm, True, "body", "body")(3101)
        o, _ = env.reset(seed=3101)
        w = env.w if hasattr(env, "w") else env.unwrapped.w
        n = int(np.asarray(w.observe_pure()["vision"]).size)
        assert 0 < n < o.shape[0]
        seen[arm] = (n, o.shape[0], float(np.abs(o[:n]).sum()))
    assert seen["E2-B"][:2] == seen["E2-F-blind"][:2], seen
    assert seen["E2-F-blind"][2] == 0.0 and seen["E2-B"][2] > 0.0, seen


def test_stage2mem_errored_kernel_is_reattached_once_and_its_cut_cells_carried_on():
    """J48 12-09: units 1/2 at pin 16906915 wrote all three cut cells + carries,
    then `run_parallel` raised KeyError 'lives' (a cut B-mem record has none):
    Kaggle said ERROR, the fresh watcher fetched nothing, the chain died. Now:
    no KeyError on a lives-less record; a submit that ends status=error with
    nothing fetched has the named files of the kernel in THIS process's own
    receipt pulled (submit's final result drops artifacts on an error); they
    become segment 0 and the chain carries on. No receipt / another pid's -> raises."""
    import json
    import os
    from experiments import gpu
    from experiments.gpu import JobResult
    bm = b"# s2\n\n**STATUS: FROZEN (B only)**\n**STATUS-BMEM: FROZEN (planted)**\n"
    real = (gpu.submit, gpu.build_job, gpu.SUBMISSION_LOG, gpu._kaggle_fetch_output)
    try:
        jl.set_variant("stage2mem")
        with tempfile.TemporaryDirectory() as t:
            _dirs(t)
            log, job = Path(t) / "subs.jsonl", "u/jack-cpu-1"
            gpu.SUBMISSION_LOG, gpu.build_job = log, (lambda body: body)
            cells = jl.cells(1)
            files = {}
            for a, sd in cells:
                f = Path(t) / jl.cell_file(a, sd)
                f.write_text(json.dumps({"arm": "b-mem", "pilot_arm": a, "seed": sd,
                                         "T": 1_000_000, "decisions": 219000, "cut": True,
                                         "resumable": True, "carry": jc.carry_name(a, sd)}))
                files[f.name] = str(f)
            calls, pulled = [], []

            def fake_submit(body, **kw):
                calls.append(os.environ.get("JACK_REUSE_KERNEL"))
                return JobResult("kaggle-cpu", False,
                                 message="all backends failed: kaggle-cpu: status=error")

            def fake_fetch(ref, work, fetch, fetch_only, timeout_s=300):
                pulled.append((ref, sorted(fetch), fetch_only))
                d = Path(work) / "out"
                d.mkdir()
                for n, f in files.items():
                    (d / n).write_text(Path(f).read_text())
                (d / (ref.split("/")[-1] + ".log")).write_text("[]")
                return d, ""
            gpu.submit, gpu._kaggle_fetch_output = fake_submit, fake_fetch
            other = {"phase": "result", "attempt_id": "1-99999999-kaggle-cpu",
                     "message": "status=error", "job_id": "u/not-mine"}
            log.write_text(json.dumps(other) + "\n")
            try:
                with_prereg(bm, lambda: jl.kernel(1, HEAD, 0))
                raise AssertionError("another process's errored kernel was reattached")
            except RuntimeError:
                pass
            assert calls == [None] and not pulled and not jl.seg_file(1, 0).exists()
            mine = dict(other, attempt_id=f"1-{os.getpid()}-kaggle-cpu", job_id=job)
            log.write_text(json.dumps(other) + "\n" + json.dumps(mine) + "\n")
            calls.clear()
            r = with_prereg(bm, lambda: jl.kernel(1, HEAD, 0))
            assert calls == [None], "one submit, no second push"
            assert len(pulled) == 1 and pulled[0][0] == job and pulled[0][2] is True
            assert set(files) <= set(pulled[0][1]), "only the named files"
            assert r.get("next_segment") == 1, r
            seg = json.loads(jl.seg_file(1, 0).read_text())
            assert seg["kernel"]["job_id"] == job and seg["pin"] == HEAD
            assert [k for k, v in seg["cells"].items() if v["decisions"] == 219000] == \
                [f"{a}_s{sd}" for a, sd in cells]
            assert rr.resumable(seg), "segment 1 must mount this kernel's carries"
    finally:
        gpu.submit, gpu.build_job, gpu.SUBMISSION_LOG, gpu._kaggle_fetch_output = real
        jl.set_variant("j24")


def test_ruling_208_resumes_bmem_seg1_on_a_moved_pin_and_holds_provisional_units():
    """Ruling 208 (12-14): B-mem units 1-3 ran seg 0 at 61c69a41; every seg-1 cell
    died loading its carry (fixed 104b1482). Segment 1 may run on a LATER pin only
    for units 1-3, only from a seg 0 at 61c69a41, only on a pin holding the fix,
    and the kernel checks each mounted carry against seg 0's (seed, decisions)
    receipt. Units 1/2 are PROVISIONAL: assembled but never exported. Every other
    unit, segment or pin still refuses "one pin a run"."""
    import json
    from experiments import gpu
    from experiments.gpu import JobResult
    bm = b"# s2\n\n**STATUS: FROZEN (B only)**\n**STATUS-BMEM: FROZEN (planted)**\n"
    OLD, FIX = jl.RESUME_FROM_PIN, jl.RESUME_MIN_PIN
    PRE_FIX = subprocess.run(["git", "-C", str(REPO), "rev-parse", FIX + "^"],
                             capture_output=True, text=True).stdout.strip()
    real = (gpu.submit, gpu.build_job)
    try:
        jl.set_variant("stage2mem")
        assert jl.RESUME == {1: True, 2: True, 3: False}
        with tempfile.TemporaryDirectory() as t:
            _dirs(t)
            jl.SEGS.mkdir()
            seen = []

            def seg0(u, pin=OLD, dec=205000):
                return {"cells": {f"{a}_s{sd}": {"arm": "b-mem", "pilot_arm": a, "seed": sd,
                                                  "decisions": dec, "cut": True,
                                                  "resumable": True} for a, sd in jl.cells(u)},
                        "round": "s2m", "rung": "J24", "pin": pin, "spec_sha256": "x",
                        "segment": 0, "kernel": {"job_id": f"u/seg0-{u}", "duration_s": 1.0}}

            def fake_submit(body, **kw):
                seen.append((body, kw.get("kernel_sources")))
                out = Path(t) / jl.SUMMARY
                cl = ast.literal_eval(body.split("r = run_parallel(")[1].split(", os.environ")[0])
                out.write_text(json.dumps({
                    "cells": {f"{a}_s{sd}": {"arm": "b-mem", "pilot_arm": a, "seed": sd,
                                             "decisions": 1_000_000} for a, sd in cl},
                    "round": "s2m", "rung": "J24", "pin": HEAD, "spec_sha256": "x",
                    "segment": 1}))
                return JobResult("kaggle-cpu", True, artifacts={jl.SUMMARY: str(out)},
                                 job_id="u/seg1", duration_s=2.0)
            gpu.submit, gpu.build_job = fake_submit, (lambda body: body)
            # unit 4 (not ruled) at OLD -> HEAD: refused, nothing submitted
            jl.seg_file(4, 0).write_text(json.dumps(seg0(4)))
            assert refused(lambda: with_prereg(bm, lambda: jl.kernel(4, HEAD, 1))), "unit 4"
            # unit 3 whose seg 0 ran on another pin: refused
            jl.seg_file(3, 0).write_text(json.dumps(seg0(3, pin="e" * 40)))
            assert refused(lambda: with_prereg(bm, lambda: jl.kernel(3, HEAD, 1))), "seg0 pin"
            # unit 3 onto a pin WITHOUT the fix: refused
            jl.seg_file(3, 0).write_text(json.dumps(seg0(3)))
            assert refused(lambda: with_prereg(bm, lambda: jl.kernel(3, PRE_FIX, 1))), "no fix"
            assert not seen, "a refusal submits nothing"
            # the receipt is not checkable at any other segment
            assert refused(lambda: with_prereg(bm, lambda: jl.job_body(
                3, HEAD, 2, cl=jl.cells(3), expect=[(a, sd, 1) for a, sd in jl.cells(3)])))
            # unit 3 at HEAD: one submit, mounts seg 0's kernel, receipts = seg-0 decisions
            r = with_prereg(bm, lambda: jl.kernel(3, HEAD, 1))
            body, src = seen[-1]
            assert src == ["u/seg0-3"], src
            want = [(a, sd, 205000) for a, sd in jl.cells(3)]
            assert repr(want) in body and "resume_root='/kaggle/input'" in body, body[-600:]
            seg1 = json.loads(jl.seg_file(3, 1).read_text())
            assert seg1["resumed"] == {"ruling": 208, "from_pin": OLD, "pin": HEAD,
                                       "provisional": False, "expect": [list(w) for w in want]}
            raw = json.loads(jl.raw_file(3).read_text())
            assert raw["pin"] == HEAD and raw["pins"] == [OLD, HEAD] == r["pins"]
            assert all(c["decisions"] == 1_000_000 for c in raw["cells"].values())
            # a mixed tail (seg 2 on yet another pin) refuses at assembly
            assert refused(lambda: jl.assemble_segs(3, [seg0(3), seg1, dict(seg1, pin="d" * 40,
                                                                           segment=2)]))
            # without the resume record assembly refuses the pin change as before
            assert refused(lambda: jl.assemble_segs(3, [seg0(3), {k: v for k, v in seg1.items()
                                                                  if k != "resumed"}]))
            # unit 1: PROVISIONAL — resumed and assembled; ruling 209 COUNTS it
            jl.seg_file(1, 0).write_text(json.dumps(seg0(1, dec=243000)))
            with_prereg(bm, lambda: jl.kernel(1, HEAD, 1))
            assert json.loads(jl.raw_file(1).read_text())["resumed"]["provisional"] is True
            assert jl.COUNTED == {1: 209, 2: 209}
            # the hold still holds a provisional unit no ruling counted (planted:
            # unit 1 with its ruling withdrawn) — nothing exported
            jl.COUNTED = {2: 209}
            wrote = jl.export_s2([1])
            assert wrote == [] and not list((jl.OUT / "cells").glob("*s300[1-3]*")), wrote
            # counted (ruling 209): exported like any unit, one cell file a seed
            jl.COUNTED = {1: 209, 2: 209}
            wrote = jl.export_s2([1])
            assert sorted(wrote) == [f"s2_B-mem_s{sd}.json" for sd in (3001, 3002, 3003)], wrote
    finally:
        gpu.submit, gpu.build_job = real
        jl.set_variant("j24")
    assert jl.RESUME == {}


def test_s36_a_chain_whose_segment_died_says_failed_not_home():
    """S36 (12-10): B-mem units 1-3 logged "CHAIN DONE home" when every cell of
    segment 1 returned ERROR rc=1. Planted: seg 0 cut and carried, seg 1 every
    cell rc=1 -> `SEGMENT 1 FAILED`, the chain says failed, exits non-zero and
    leaves a flag file; a re-launched chain (assemble only) says failed again.
    A whole seg 1 -> "home", no flag, records unchanged. Mutant (the old
    behaviour: no cell is read as failed) -> "home": the test catches it."""
    import json
    from experiments import gpu
    from experiments.gpu import JobResult
    real = (gpu.submit, gpu.build_job, rr.CHAIN_FAILED, rr.failed_cells)

    def run(t, die, mutant=False):
        _dirs(t)
        rr.CHAIN_FAILED = Path(t) / "chain_failed"
        if mutant:
            rr.failed_cells = lambda payload, want: []

        def fake_submit(body, **kw):
            seg = 1 if kw.get("kernel_sources") else 0
            cl = ast.literal_eval(body.split("r = run_parallel(")[1].split(", os.environ")[0])
            if seg == 0:
                cells = {f"{a}_s{sd}": {"pilot_arm": a, "seed": sd, "decisions": 20000, "rc": 0,
                                        "cut": True, "resumable": True, "lives": []}
                         for a, sd in cl}
            elif die:
                cells = {f"{a}_s{sd}": {"pilot_arm": a, "seed": sd, "rc": 1, "lives": [],
                                        "error": "rc=1: KeyError: 'obj2'"} for a, sd in cl}
            else:
                cells = {f"{a}_s{sd}": {"pilot_arm": a, "seed": sd, "decisions": 40000,
                                        "rc": 0, "lives": []} for a, sd in cl}
            out = Path(t) / f"sum{seg}.json"
            out.write_text(json.dumps({"cells": cells, "round": "s2", "rung": "J24", "pin": HEAD,
                                       "spec_sha256": "x", "segment": seg}))
            return JobResult("kaggle-cpu", True, artifacts={jl.SUMMARY: str(out)},
                             job_id=f"u/seg{seg}", duration_s=1.0)
        gpu.submit, gpu.build_job = fake_submit, (lambda body: body)
        return with_prereg(FROZEN, lambda: jl.chain([1], HEAD, sleep=lambda s: None))

    def exits(done):
        try:
            rr.chain_exit(done)
        except SystemExit as e:
            return e.code
        return 0
    try:
        jl.set_variant("stage2")
        with tempfile.TemporaryDirectory() as t:
            done = run(t, die=True)
            assert done[1].startswith("failed: SEGMENT 1 FAILED") and exits(done) == 1, done
            flag = Path(t) / "chain_failed" / "s2_s1"
            assert flag.is_file() and "KeyError" in flag.read_text(), list(Path(t).rglob("*"))
            assert jl.raw_file(1).exists(), "the record is kept"
            jl.raw_file(1).unlink()
            flag.unlink()                        # a re-launched chain: assemble only
            done = with_prereg(FROZEN, lambda: jl.chain([1], HEAD, sleep=lambda s: None))
            assert done[1].startswith("failed: SEGMENT 1 FAILED") and flag.is_file(), done
        with tempfile.TemporaryDirectory() as t:
            done = run(t, die=False)
            assert done == {1: "home"} and exits(done) == 0, done
            assert not (Path(t) / "chain_failed").exists()
            assert all(c["decisions"] == 40000 for c in
                       json.loads(jl.raw_file(1).read_text())["cells"].values())
        with tempfile.TemporaryDirectory() as t:
            done = run(t, die=True, mutant=True)
            assert done == {1: "home"}, "the mutant is the 12-10 behaviour"
    finally:
        gpu.submit, gpu.build_job, rr.CHAIN_FAILED, rr.failed_cells = real
        jl.set_variant("j24")


def test_k1b_variant_packs_wfr_units_and_a_twin_and_refuses_the_draft():
    """J55 (prereg/k1_bounded_buffer.md): --variant k1b = units 1-3 each seed
    3301-3303's K1B-W / F / R, unit 4 the lr-0 twin on 3301 alone; 1M; cap 4; its
    own folder and timing file; no job on the DRAFT commit 530e6b8c; the timing
    kernel builds on seeds 3391-3393 with no prereg seed. Mutants: a timing cell
    on race seed 3301 is refused; a pack with the twin on a sighted seed set
    (twin arm missing) would leave the must-fail control unflown — caught."""
    try:
        jl.set_variant("k1b")
        assert jl.PREREG == "docs/research/prereg/k1_bounded_buffer.md"
        assert jl.TAG == "k1b" and jl.SEEDS == (1, 2, 3, 4) and jl.RUN_T == 1_000_000
        assert jl.MAX_SEGS == 4 and jl.ARMS == jc.K1B_ONLY
        assert jl.OUT == Path("/data/jack-logs/k1b/chains")
        assert jl.TIMING_FILE == Path("/data/jack-logs/k1b/timing_kernel.json")
        for u, sd in zip((1, 2, 3), (3301, 3302, 3303)):
            assert jl.cells(u) == [("K1B-W", sd), ("K1B-F", sd), ("K1B-R", sd)], jl.cells(u)
        assert jl.cells(4) == [("K1B-W-lr0", 3301)]
        flat = [c for u in jl.SEEDS for c in jl.cells(u)]
        assert {a for a, _ in flat} == set(jc.K1B_ONLY), "every arm flies, the twin included"
        others = {str(v["out"]) for k, v in jl.VARIANTS.items() if k != "k1b"}
        assert str(jl.OUT) not in others, "k1b writes its own folder"
        others_t = {str(v["timing"]) for k, v in jl.VARIANTS.items() if k != "k1b"}
        assert str(jl.TIMING_FILE) not in others_t, "k1b times into its own file"
        assert refused(lambda: jl.job_body(1, "530e6b8c")), "no K1B job on the draft prereg"
        assert jl.timing_cells() == [("K1B-W", 3391), ("K1B-F", 3392), ("K1B-R", 3393)]
        ast.parse(jl.timing_body(HEAD))
        assert "3391" in jl.timing_body(HEAD) and "3301" not in jl.timing_body(HEAD)
        jl.TIMING_CELLS = (("K1B-R", 3301),)
        assert refused(lambda: jl.timing_cells()), "mutant: timing on race seed 3301 taken"
        real = jl.k1b_pack
        jl.k1b_pack = lambda: {u: c for u, c in real().items() if u != 4}
        jl.set_variant("k1b")
        assert "K1B-W-lr0" not in {a for u in jl.SEEDS for a, _ in jl.cells(u)}, \
            "mutant: a pack without the twin is visibly different"
        jl.k1b_pack = real
    finally:
        jl.set_variant("j24")


def test_timing_kernel_timeout_is_the_variants_and_e2b_holds_its_slow_s_cell():
    """J53 risk 12-14 21:50: e2b's S cell prices ~1.8 h on Kaggle (box 3.95 dec/s x 0.78)
    before 4-cell contention; the fixed 3 h watcher would have cut its timing kernel.
    The variant now names est/timeout; every other variant is byte-equal (1 h / 3 h)."""
    import experiments.gpu as g
    from types import SimpleNamespace
    seen = {}

    def fake_submit(job, **kw):
        seen.update(kw)
        return SimpleNamespace(ok=False, artifacts={}, message="fake")
    real, real_build = g.submit, g.build_job
    g.submit, g.build_job = fake_submit, (lambda body, **kw: body)   # build_job refuses a dirty tree
    pin = "0" * 40
    try:
        for name, est, to in (("e2b", 2.5, 6 * 3600), ("e2c", 1.0, 3 * 3600),
                              ("k1b", 1.0, 3 * 3600), ("j24", 1.0, 3 * 3600)):
            jl.set_variant(name)
            if jl.TIMING_FILE.exists():
                continue
            seen.clear()
            try:
                jl.timing(pin)
            except (RuntimeError, rr.Refused):
                pass
            assert seen.get("est_hours") == est and seen.get("timeout_s") == to, (name, seen)
        jl.set_variant("e2b")
        need_s = 20000 / (3.95 * 0.78)
        assert jl.TIMING_TIMEOUT_S >= 2 * need_s, "timeout must hold S twice over (contention)"
        assert jl.TIMING_TIMEOUT_S < 12 * 3600, "inside Kaggle's 12 h session"
        # mutant: a variant switch that forgot to reset leaves e2b's 6 h on j24
        jl.TIMING_TIMEOUT_S = 6 * 3600
        jl.set_variant("j24")
        assert jl.TIMING_TIMEOUT_S == 3 * 3600, "mutant: e2b's timeout leaked into j24"
    finally:
        g.submit, g.build_job = real, real_build
        jl.set_variant("j24")


def _need_jax():
    """S38 (b): a cell child imports jax; the project venv has none, so these skip
    WITH A PRINTED REASON there rather than read as a red (they run under jack-std)."""
    import importlib.util
    import unittest
    if importlib.util.find_spec("jax") is None:
        raise unittest.SkipTest(f"jax absent in {sys.executable} - run under jack-std")


def test_ruling_217_gpu_timing_venue_e2b_only_kaggle_only_and_cpu_byte_equal():
    """J53 ruling 217: `timing --venue kaggle-gpu` = ONE Kaggle T4 probe of e2b's S and
    Z on timing seed 972, <= 1 T4-h, its own file; the CPU default body is byte-equal
    to the pre-217 code (read from git); every cell child refuses unless jax's backend
    is the GPU. Known-positives through the real path: a box cell under
    JACK_REQUIRE_GPU=1 dies 'not a GPU'; a cell past the cap is killed and marked.
    Mutants: a CPU-backend probe written as a price; a GPU run allowed to fail over."""
    _need_jax()
    import importlib.util
    import json as _json
    import os
    import experiments.gpu as g
    from types import SimpleNamespace
    pin = "0" * 40
    old_src = subprocess.run(["git", "-C", str(REPO), "show", "6b83f4b3:experiments/j24_launch.py"],
                             capture_output=True, text=True, check=True).stdout
    spec = importlib.util.spec_from_loader("j24_launch_pre217", loader=None)
    old = importlib.util.module_from_spec(spec)
    old.__file__ = jl.__file__
    exec(compile(old_src, "j24_launch_pre217", "exec"), old.__dict__)
    try:
        for name in ("j24", "e2b", "e2c", "k1b", "stage2mem"):
            jl.set_variant(name)
            old.set_variant(name)
            assert jl.timing_body(pin) == old.timing_body(pin), f"CPU body moved on {name}"
        for name in ("j24", "k1b", "stage2mem"):
            jl.set_variant(name)
            assert refused(lambda: jl.timing_body(pin, venue="kaggle-gpu")), f"{name} got a GPU venue"
        # ruling 220: e2c's ONE probe — Z / H / HY on timing seed 973, its own file, no
        # prereg seed, same splice as e2b's; its RACE venue stays CPU (no switch yet).
        jl.set_variant("e2c")
        bc = jl.timing_body(pin, venue="kaggle-gpu")
        compile(bc, "gpu_timing_e2c", "exec")
        assert jl.timing_cells("kaggle-gpu") == [("E2CM-Z", 973), ("E2CM-H", 973),
                                                 ("E2CM-HY", 973)]
        assert all(str(sd) not in bc for sd in (3101, 3102, 3103)), "a prereg seed in e2c's probe"
        assert jl._GPU_ENV in bc and jl._GPU_TRIO in bc and 'JACK_REQUIRE_GPU"] = "1"' in bc
        assert jl.GPU_TIMING_FILE.name == "timing_kernel_gpu.json" and "e2c" in str(jl.GPU_TIMING_FILE)
        assert jl.GPU_TIMING_FILE != jl.TIMING_FILE and jl.VENUE == "kaggle-cpu"
        jl.set_variant("e2b")
        assert refused(lambda: jl.timing_body(pin, venue="colab")), "unknown venue taken"
        b = jl.timing_body(pin, venue="kaggle-gpu")
        compile(b, "gpu_timing", "exec")
        assert jl.timing_cells("kaggle-gpu") == [("E2B-S", 972), ("E2B-Z", 972)]
        assert all(str(sd) not in b for sd in (3101, 3102, 3103)), "a prereg seed in the probe"
        assert b.index('"JAX_PLATFORMS"] = "cuda"') < b.index("git"), "cuda set after the clone"
        assert b.index("+ __PINS__".replace("__PINS__", "[")) < b.index("jax[cuda12]==0.11.2")
        assert b.index("jax[cuda12]==0.11.2") < b.index("run_parallel(")
        # 12-15 install fault: the pushed kernel (Pascal fix + body) must leave the
        # constraint at a torch SB3 2.9.2 (>=2.8) accepts BEFORE the pins install, and
        # rewrite it before its own torch install. Mutant: the pre-fix body.
        def constraint_ok(body):
            k = g._kernel_body(body)
            pins = k.index("+ [")
            last = k.rfind('write("torch==', 0, pins)
            inst = k.find('"torch==2.11.0", "--index-url"', 0, pins)
            return (last >= 0 and k[last:].startswith('write("torch==2.11.0\\n")')
                    and 0 <= last < inst and "whl/cpu" in k[inst:pins])
        assert constraint_ok(b), "torch constraint left at the Pascal pin before SB3's install"
        assert not constraint_ok(b.replace(jl._GPU_TORCH, "")), "mutant (no re-pin) not caught"
        assert jl._GPU_TORCH not in jl.timing_body(pin), "CPU body got the GPU torch re-pin"
        assert 'JACK_REQUIRE_GPU"] = "1"' in b and f"cap_s={float(jl.GPU_CAP_S)!r}" in b
        assert jl.GPU_TIMING_FILE != jl.TIMING_FILE
        assert jl.GPU_TIMING_EST_H <= 1.0 and jl.GPU_CAP_S < jl.GPU_TIMING_TIMEOUT_S <= 75 * 60
        # submit: Kaggle T4 only, under JACK_NO_FAILOVER; CPU kwargs unchanged
        seen = {}

        def fake_submit(job, **kw):
            seen.update(kw)
            return SimpleNamespace(ok=False, artifacts={}, message="fake")
        real, real_build = g.submit, g.build_job
        g.submit, g.build_job = fake_submit, (lambda body, **kw: body)
        env0 = os.environ.pop("JACK_NO_FAILOVER", None)
        try:
            if not jl.GPU_TIMING_FILE.exists():
                assert refused(lambda: jl.timing(pin, venue="kaggle-gpu")), \
                    "mutant: a GPU probe allowed to fail over onto Colab"
                assert not seen, "refused AFTER submitting"
                os.environ["JACK_NO_FAILOVER"] = "1"
                try:
                    jl.timing(pin, venue="kaggle-gpu")
                except RuntimeError:
                    pass
                assert (seen["prefer"], seen["gpu"], seen["est_hours"], seen["timeout_s"]) == \
                    ("kaggle", "T4", 1.0, 70 * 60), seen
            if not jl.TIMING_FILE.exists():
                seen.clear()
                try:
                    jl.timing(pin)
                except RuntimeError:
                    pass
                assert (seen["prefer"], seen["est_hours"], seen["timeout_s"]) == \
                    ("kaggle-cpu", 2.5, 6 * 3600) and "gpu" not in seen, seen
        finally:
            g.submit, g.build_job = real, real_build
            os.environ.pop("JACK_NO_FAILOVER", None)
            if env0 is not None:
                os.environ["JACK_NO_FAILOVER"] = env0
        # the read: planted summaries
        with tempfile.TemporaryDirectory() as td:
            dest = Path(td) / "timing_kernel_gpu.json"
            sub = SimpleNamespace(job_id="planted", duration_s=1.0)
            cl = jl.timing_cells("kaggle-gpu")
            ok = {"cells": {"E2B-S_s972": {"jax_backend": "gpu", "jax_devices": ["cuda:0"],
                                           "decisions_per_s": 30.0},
                            "E2B-Z_s972": {"jax_backend": "gpu", "jax_devices": ["cuda:0"],
                                           "capped_at_s": 2700.0, "decisions_per_s": 99.0}}}
            out = jl._gpu_timing_out(ok, pin, 20000, cl, sub, dest)
            assert dest.exists() and out["decisions_per_s"]["E2B-S_s972"] == 30.0
            assert out["decisions_per_s"]["E2B-Z_s972"] is None, "a capped cell's rate invented"
            assert abs(out["rate_below"]["E2B-Z_s972"] - 20000 / 2700) < 1e-9
            dest.unlink()
            cpu = _json.loads(_json.dumps(ok))
            cpu["cells"]["E2B-Z_s972"]["jax_backend"] = "cpu"   # mutant: jax fell back to CPU
            try:
                jl._gpu_timing_out(cpu, pin, 20000, cl, sub, dest)
                raise AssertionError("mutant: a CPU-backend probe was written as a GPU price")
            except RuntimeError:
                pass
            assert not dest.exists() and (Path(td) / "timing_kernel_gpu.failed_planted.json").exists()
            try:
                jl._gpu_timing_out({"cells": {}}, pin, 20000, cl, sub, dest)
                raise AssertionError("an empty probe was written as a price")
            except RuntimeError:
                assert not dest.exists()
            # real path: a cell under JACK_REQUIRE_GPU=1 on this CPU-only box refuses;
            # without it, a cell past a 5 s cap is killed and marked capped.
            os.environ["JACK_REQUIRE_GPU"] = "1"
            try:
                r = jl.run_parallel([("E2B-Z", 972)], Path(td) / "a", 20000, Path(td) / "ca",
                                    cap_s=120)
            finally:
                os.environ.pop("JACK_REQUIRE_GPU", None)
            c = r["E2B-Z_s972"]
            assert c["rc"] != 0 and "not a GPU" in c.get("error", ""), c
            r = jl.run_parallel([("E2B-Z", 972)], Path(td) / "b", 20000, Path(td) / "cb", cap_s=5)
            c = r["E2B-Z_s972"]
            assert c.get("capped_at_s") == 5.0 and c["rc"] != 0, c
    finally:
        jl.set_variant("j24")


def test_ruling_217_e2b_race_venue_is_the_variants_kaggle_t4_and_cpu_bodies_byte_equal():
    """J53 12-15: the switch fired, so e2b's RACE kernels run on a Kaggle T4 — a variant
    key, never a flag (one venue for every arm of every seed, ruling 217 (e)). Every
    other variant's job body is byte-equal to the pre-change code (read from git);
    e2b's body carries the probe's exact splice (cuda env + no prealloc + REQUIRE_GPU
    first, the torch re-pin, jax[cuda12] trio after the pins, before run_parallel);
    kernel() refuses without JACK_NO_FAILOVER and submits prefer kaggle / T4 / 3.8 h.
    Mutants: e2b's venue key removed (CPU body, CPU submit) — caught."""
    import importlib.util
    import os
    import experiments.gpu as g
    from types import SimpleNamespace
    pin = "0" * 40
    old_src = subprocess.run(["git", "-C", str(REPO), "show", "8c4246fc:experiments/j24_launch.py"],
                             capture_output=True, text=True, check=True).stdout
    spec = importlib.util.spec_from_loader("j24_launch_pre_venue", loader=None)
    old = importlib.util.module_from_spec(spec)
    old.__file__ = jl.__file__
    exec(compile(old_src, "j24_launch_pre_venue", "exec"), old.__dict__)

    def body(mod, name, seed=None):
        mod.set_variant(name)
        text = (mod.STAMP + " FROZEN planted\n").encode()
        real = mod.prereg_at
        mod.prereg_at = lambda p: text
        try:
            return mod.job_body(seed if seed is not None else mod.SEEDS[0], pin)
        finally:
            mod.prereg_at = real
    saved = dict(jl.VARIANTS["e2b"])
    # variants born after the snapshot have no pre-change body; named, so a new one is
    # a visible edit here and never a silent skip (r3s: J52's P7 side line, 12-15;
    # e3: E3's draft variant, 12-15 — its job_body refuses outright, so no body to compare)
    AFTER = {"r3s", "e3", "stage2h", "h1m", "e4b", "lf4", "lf4p", "r4", "r4r", "e4r", "l7r", "e41m", "r4w"}   # J61, J64, J68 12-25/26; J64, 12-23; J66; J63, J65 and J61, 12-22
    assert set(jl.VARIANTS) - set(old.VARIANTS) == AFTER, set(jl.VARIANTS) - set(old.VARIANTS)
    try:
        for name in sorted(jl.VARIANTS):
            if name == "e2b" or name in AFTER:
                continue
            assert body(jl, name) == body(old, name), f"CPU job body moved on {name}"
            assert jl.VENUE == "kaggle-cpu" and jl.EST_HOURS == 7.5, name
        b = body(jl, "e2b")
        assert jl.VENUE == "kaggle-gpu" and jl.EST_HOURS == 3.8
        compile(b, "e2b_gpu_job", "exec")
        assert b.startswith(jl._GPU_ENV), "cuda env not first"
        assert 'XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"' in b and 'JACK_REQUIRE_GPU"] = "1"' in b
        assert b.index(jl._GPU_TORCH) < b.index("git") < b.index("check=True)\n" + jl._GPU_TRIO) \
            < b.index("run_parallel(") , "splice order"
        assert b.replace(jl._GPU_ENV, "", 1).replace(jl._GPU_TRIO, "", 1) == body(old, "e2b"), \
            "e2b's body differs from the CPU one by more than the probe's splice"
        seen = {}

        def fake_submit(job, **kw):
            seen.update(kw)
            return SimpleNamespace(ok=False, artifacts={}, message="fake")
        real, real_build, real_pa = g.submit, g.build_job, jl.prereg_at
        g.submit, g.build_job = fake_submit, (lambda body, **kw: body)
        jl.prereg_at = lambda p: b"**STATUS: FROZEN planted\n"
        env0 = os.environ.pop("JACK_NO_FAILOVER", None)
        with tempfile.TemporaryDirectory() as td:
            out0, segs0 = jl.OUT, jl.SEGS
            try:
                jl.set_variant("e2b")
                jl.OUT, jl.SEGS = Path(td), Path(td) / "segments"
                assert refused(lambda: jl.kernel(jl.SEEDS[0], pin)), \
                    "mutant: a GPU race kernel allowed to fail over onto Colab"
                assert not seen, "refused AFTER submitting"
                os.environ["JACK_NO_FAILOVER"] = "1"
                try:
                    jl.kernel(jl.SEEDS[0], pin)
                except RuntimeError:
                    pass
                assert (seen["prefer"], seen["gpu"], seen["est_hours"]) == ("kaggle", "T4", 3.8), seen
                # mutant: the venue key dropped -> CPU submit, CPU body
                seen.clear()
                del jl.VARIANTS["e2b"]["venue"]
                jl.set_variant("e2b")
                jl.OUT, jl.SEGS = Path(td), Path(td) / "segments"
                try:
                    jl.kernel(jl.SEEDS[0], pin)
                except RuntimeError:
                    pass
                assert seen["prefer"] == "kaggle-cpu", "mutant (no venue key) not caught"
            finally:
                jl.OUT, jl.SEGS = out0, segs0
                g.submit, g.build_job, jl.prereg_at = real, real_build, real_pa
                os.environ.pop("JACK_NO_FAILOVER", None)
                if env0 is not None:
                    os.environ["JACK_NO_FAILOVER"] = env0
    finally:
        jl.VARIANTS["e2b"].clear()
        jl.VARIANTS["e2b"].update(saved)
        jl.set_variant("j24")


def test_e3_variant_packs_a_x_units_times_on_974_and_carries_per_arm_T():
    """E3 (prereg/e3_teacher_labels.md, DRAFT, ruling 227): --variant e3 = units 1-3 each seed
    3101-3103's E3-A / E3-X (e2c's seeds, paired); cap 2; its own folder and timing file; the
    timing kernel builds on seed 974 with no prereg seed. A draft job refuses; a FROZEN one
    carries per-arm T {E3-A 360k (300k + 60k tail), E3-X 300k} (12-15 22:40). Mutants: a
    350k cell (not whole chunks), a T dict missing an arm, a timing cell on race seed 3101."""
    try:
        jl.set_variant("e3")
        assert jl.PREREG == "docs/research/prereg/e3_teacher_labels.md"
        assert jl.TAG == "e3" and jl.SEEDS == (1, 2, 3, 4, 5, 6, 7) and jl.MAX_SEGS == 2
        assert jl.ARMS == jc.E3_ONLY == ("E3-A", "E3-X")
        for u, sd in zip((1, 2, 3, 4, 5), (3101, 3102, 3103, 3104, 3105)):   # ruling 228
            assert jl.cells(u) == [("E3-A", sd), ("E3-X", sd)], jl.cells(u)
        for u, sd in zip((6, 7), (3104, 3105)):     # E3's own comparison rows (ruling 228)
            assert jl.cells(u) == [("E2CM-Z", sd), ("E2CM-H", sd), ("E2CM-HY", sd)], jl.cells(u)
            assert jl.kernel_T(jl.cells(u), jl.RUN_T) == {a: 300_000 for a in jc.E2CM_ONLY}
        # an E3 record carries `lives`, never `race`: _whole must read it by the s2 contract
        # (planted 12-16: under er_cell every finished E3 cell read NOT whole)
        T = 360_000
        lives = [{"decisions": 100_000, "cause": "starved", "floor_meals": 3, "apples": 0},     # starts 0
                 {"decisions": 100_000, "cause": "starved", "floor_meals": 5, "apples": 0},     # starts 100k
                 {"decisions": 110_000, "cause": "starved", "floor_meals": 9, "apples": 0},     # 200k: late
                 {"decisions": 40_000, "cause": "starved", "floor_meals": 4, "apples": 0},      # 310k: tail
                 {"decisions": 10_000, "cause": "unfinished", "floor_meals": 0, "apples": 0}]   # never counted
        rec = {"pilot_arm": "E3-A", "seed": 3101, "T": T, "decisions": T, "rc": 0, "lives": lives}
        assert jl._whole(rec), "a finished E3 cell read not whole"
        saved = jl.S2_TAGS
        try:
            jl.S2_TAGS = tuple(t for t in saved if t != "e3")
            assert refused(lambda: jl._whole(rec)) or not jl._whole(rec), \
                "mutant: e3 outside S2_TAGS still read whole"
        finally:
            jl.S2_TAGS = saved
        c = jc.s2_cell(rec)
        assert c["late_from"] == 150_000 and c["late_to"] == 300_000
        assert c["complete"] and c["arm"] == "E3-A"
        assert c["late_lives"] == 1 and c["late_meals_per_life"] == 9, c   # tail life NOT late
        assert c["tail_lives"] == 1 and c["tail_meals_per_life"] == 4, c
        others = {str(v["out"]) for k, v in jl.VARIANTS.items() if k != "e3"}
        assert str(jl.OUT) not in others, "e3 writes its own folder"
        others_t = {str(v["timing"]) for k, v in jl.VARIANTS.items() if k != "e3"}
        assert str(jl.TIMING_FILE) not in others_t, "e3 times into its own file"
        assert refused(lambda: with_prereg(DRAFT, lambda: jl.job_body(1, HEAD))), "no E3 job on the draft"
        # per-arm T (12-15 22:40): a FROZEN prereg builds unit 1 with E3-A 360k / E3-X 300k
        b = with_prereg(FROZEN, lambda: jl.job_body(1, HEAD))
        ast.parse(b)
        assert "{'E3-A': 360000, 'E3-X': 300000}" in b, "per-arm T not in the e3 body"
        assert jl.kernel_T([("E3-X", 3101)], 300_000) == {"E3-X": 300_000}
        real = dict(jl.ARM_T)
        jl.ARM_T["E3-A"] = 350_000            # mutant: the draft's old 50k tail (not whole)
        assert refused(lambda: with_prereg(FROZEN, lambda: jl.job_body(1, HEAD))), \
            "mutant: a 350k cell (not whole 20k chunks) built a kernel"
        jl.ARM_T.clear(); jl.ARM_T.update(real)
        with tempfile.TemporaryDirectory() as td:   # a dict missing an arm refuses first
            assert refused(lambda: jl.run_parallel([("E3-X", 3101)], td, {"E3-A": 360_000},
                                                   carry_root=td)), "arm missing from T ran"
            assert not os.listdir(td), "a refused kernel started a cell"
        assert jl.timing_cells() == [("E3-A", 974), ("E3-X", 974)]
        body = jl.timing_body(HEAD)
        ast.parse(body)
        assert "974" in body and "3101" not in body
        jl.TIMING_CELLS = (("E3-X", 3101),)
        assert refused(lambda: jl.timing_cells()), "mutant: timing on race seed 3101 taken"
    finally:
        jl.set_variant("j24")


if __name__ == "__main__":
    import unittest
    for k, v in list(globals().items()):
        if k.startswith("test_"):
            try:
                v()
                print("ok", k)
            except unittest.SkipTest as e:
                print("SKIP", k, "-", e)
    print("ALL PASS")
