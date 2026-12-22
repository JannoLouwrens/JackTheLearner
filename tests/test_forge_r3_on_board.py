"""Planted tests: round 3's two-part read (`r3_read`, ORDERS J52) reaches the
scoreboard by script, verbatim, and the board refuses what the reader could
not have printed.

The text here is PRINTED BY THE REAL `r3_read.main()` on planted unit files
(the helpers of tests/test_forge_r3_read.py), against the REAL frozen r3 spec
(read, never written). Its receipts go to a scratch folder. If the reader's
print format drifts from what the board parses, this goes red.

Run: /data/venvs/jackthelearner/bin/python -m tests.test_forge_r3_on_board
"""
import atexit
import contextlib
import io
import json
import shutil
import subprocess
import tempfile
from pathlib import Path

from experiments.forge import Refused
from experiments.forge import r3_read as R
from scripts import forge_append_read as A
from scripts import forge_scoreboard as F
from tests.test_forge_r3_read import setup

SPEC = F.ROUNDS / "r3" / "spec.json"
FAILS = []


def check(name, cond):
    print(("ok   " if cond else "FAIL ") + name)
    if not cond:
        FAILS.append(name)


def scratch():
    d = Path(tempfile.mkdtemp(dir="/data/tmp" if Path("/data/tmp").is_dir() else None))
    atexit.register(shutil.rmtree, d, True)
    return d


REAL_RECEIPTS = (R.READS_M, R.READS_SIDE)   # the read-once receipts of record: never touched here


def _run_reader(tmp: Path) -> str:
    """The REAL r3_read.main() over tmp/{s,m,x}. Its read functions bind their receipt
    path as a DEFAULT ARGUMENT at import (patching R.READS_* would not move it), so
    they are wrapped to pass reads= into tmp explicitly; main() looks them up at call time."""
    saved = (R.S_DIR, R.M_DIR, R.SIDE_DIR, R.read_m, R.read_side)
    rm, rs = R.read_m, R.read_side
    R.S_DIR, R.M_DIR, R.SIDE_DIR = tmp / "s", tmp / "m", tmp / "x"
    R.read_m = lambda *a, **k: rm(*a, **{**k, "reads": tmp / "reads_M.jsonl"})
    R.read_side = lambda *a, **k: rs(*a, **{**k, "reads": tmp / "reads_side.jsonl"})
    before = [(p.exists(), p.stat().st_mtime if p.exists() else None) for p in REAL_RECEIPTS]
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            R.main(["--spec", str(SPEC)])
    finally:
        R.S_DIR, R.M_DIR, R.SIDE_DIR, R.read_m, R.read_side = saved
    after = [(p.exists(), p.stat().st_mtime if p.exists() else None) for p in REAL_RECEIPTS]
    assert before == after, f"the test touched the real receipts {REAL_RECEIPTS}"
    assert (tmp / "reads_M.jsonl").exists() or "NOT HOME" in buf.getvalue() \
        or "REFUSED" in buf.getvalue(), "the reader's receipt did not land in the scratch folder"
    return buf.getvalue()


def printed(tmp: Path, **kw):
    """Plant unit files, point the REAL reader at them, run its main(); return its stdout."""
    setup(tmp, **kw)
    return _run_reader(tmp)


def again(tmp: Path):
    """A second run of the real reader over the same scratch folder."""
    return _run_reader(tmp)


def round_dir():
    d = scratch() / "r3"
    d.mkdir()
    shutil.copy(SPEC, d / "spec.json")
    return d


def appended(text: str, look=1, attempt=1, d=None):
    d = d or round_dir()
    f = scratch() / f"look{look}_{attempt}.txt"
    f.write_text(text)
    A.append(d, A.make_row(f, look, attempt, "planted (test)", at="2026-12-16 00:00"))
    return d


def board(d):
    return "\n".join(F.render_round(d, require_committed=False))


def refuses(text, name):
    try:
        appended(text)
    except Refused:
        check(f"refused: {name}", True)
        return
    check(f"refused: {name}", False)


def edit_part(text, part, fn):
    """Rewrite one JSON part of a real transcript (as a hand edit would)."""
    p = F.parts_read(text)
    out = []
    for name in F._PARTS:
        d = p[name]
        if name == part:
            d = fn(json.loads(json.dumps(d)))
        out.append(f"{name}: REFUSED: {d['why']}" if d.get("status") == "REFUSED"
                   else f"{name}: " + json.dumps(d, indent=1))
    return "\n".join(out) + "\n"


def main():
    t1 = scratch()
    ok = printed(t1)          # P2 0.86 > P6 0.82 > base 0.80 > C5 0.79; P7 0.32 vs .24/.02/.30
    p = F.parts_read(ok, json.loads(SPEC.read_text()))
    check("real reader: rung M judged OK, P2 climbs alone (k = 1)",
          p["rung M"]["status"] == "OK" and p["rung M"]["climbers"] == ["P2"])
    check("real reader: yardstick is C5", p["rung M"]["yardstick"] == "C5")
    check("real reader: side line P7 PASSES", p["side line P7"]["status"] == "PASSES")
    d = appended(ok)
    b = board(d)
    check("board renders the M verdict", "**OK**, 1 climb: `P2`" in b)
    check("board names P6 as not climbing", "| `P6` | published |" in b and "| `P6` | published | 0.82" in b)
    check("board shows the yardstick row", "| `C5` | control |" in b and "yardstick only" in b)
    check("board renders the side line", "Side line P7: **PASSES**" in b)
    check("board: published pays at M", "| published | 2 | 1 | P7 PASSES | yes |" in b)
    check("board shows the reader's cost", "kernel-h." in b and "of 310 kernel-h" in b)

    # a second run of the real reader: both parts already read -> both REFUSED; look 2 is shown
    two = again(t1)
    pp = F.parts_read(two)
    check("second run: both parts REFUSED by the reader",
          pp["rung M"]["status"] == "REFUSED" and pp["side line P7"]["status"] == "REFUSED")
    appended(two, look=2, d=d)
    b2 = board(d)
    check("board keeps look 1's verdict beside look 2's refusals",
          "**OK**, 1 climb: `P2`" in b2 and "Rung M: the reader REFUSED" in b2)

    # the side line home, rung M not: M NOT HOME (no receipt), side read
    t3 = scratch()
    s, m, x = setup(t3)
    for f in m[5:]:
        Path(f).unlink()
    partial = again(t3)
    q = F.parts_read(partial)
    check("partial: M NOT HOME, side read",
          q["rung M"]["status"] == "NOT HOME" and q["side line P7"]["status"] == "PASSES")
    bp = board(appended(partial))
    check("board: NOT HOME line and 'not read yet' at M",
          "Rung M: NOT HOME — 15 of 50" in bp and "| published | — | — | P7 PASSES | not read yet |" in bp)

    # ruler fails: NOT JUDGED, no arm read
    nj = printed(scratch(), m_frac={"R3-BK1": 0.30, "R3-P2": 0.9, "R3-P6": 0.9, "R3-C5": 0.9,
                                    "R3-BK1-lr0": 0.1}, side=0.10)
    r = F.parts_read(nj)
    check("ruler: real reader NOT JUDGED", r["rung M"]["status"] == "NOT JUDGED (ruler)")
    check("side FAILS at 0.10", r["side line P7"]["status"] == "FAILS")
    bn = board(appended(nj))
    check("board: NOT JUDGED, no table", "**NOT JUDGED**" in bn and "| `P2` |" not in bn)
    check("board: side FAILS with the ✗ marks", "Side line P7: **FAILS**" in bn and "✗" in bn)
    check("board: no verdict at M", "no verdict (not judged)" in bn)

    # refusals: what the reader could not have printed
    refuses(edit_part(nj, "rung M", lambda d: {**d, "climbers": ["P2"]}),
            "a climber list beside NOT JUDGED")
    refuses(edit_part(nj, "rung M", lambda d: {**d, "baseline_mean": 0.5}),
            "NOT JUDGED with base above the ruler")
    refuses(edit_part(ok, "rung M", lambda d: {**d, "ruler": 0.176}), "a ruler other than 0.398")
    refuses(edit_part(ok, "rung M", lambda d: {**d, "baseline_mean": 0.30,
                                                "means": {**d["means"], "B+K1": 0.30}}),
            "judged with base below the ruler")
    refuses(edit_part(ok, "rung M", lambda d: {**d, "climbers": ["P2", "P6"],
                                                "reasons": {**d["reasons"], "P6": "CLIMBS"}}),
            "two climbers when the next rung is L (k = 1)")
    refuses(edit_part(ok, "rung M", lambda d: {**d, "climbers": ["P6"]}),
            "climbers disagree with the CLIMBS reasons")
    refuses(edit_part(ok, "rung M", lambda d: {**d, "status": "STOPPED"}), "STOPPED with a climber")
    refuses(edit_part(ok, "rung M", lambda d: {**d, "means": {k: v for k, v in d["means"].items()
                                                              if k != "C5"}}),
            "the yardstick's mean missing")
    refuses(edit_part(ok, "rung M", lambda d: {**d, "yardstick": "P6"}), "a yardstick that is no control")
    refuses(edit_part(ok, "rung M", lambda d: {**d, "baseline_mean": d["baseline_mean"] + 0.01}),
            "base mean differs from the read's B+K1 mean")
    refuses(edit_part(ok, "side line P7", lambda d: {**d, "P7_mean": 0.25,
                                                      "P7_by_seed": {k: 0.25 for k in d["P7_by_seed"]}}),
            "PASSES while not above C5 (0.25 vs 0.30)")
    refuses(edit_part(nj, "side line P7", lambda d: {**d, "status": "PASSES"}),
            "PASSES with a ✗ in strictly_above")
    refuses(edit_part(ok, "side line P7", lambda d: {**d, "P7_mean": d["P7_mean"] + 0.05,
                                                      "strictly_above": d["strictly_above"]}),
            "P7_mean not the mean of its seeds")
    refuses(edit_part(ok, "side line P7", lambda d: {**d, "P7_by_seed": {
        str(int(k) + 100): v for k, v in d["P7_by_seed"].items()}}), "P7 seeds not the spec's")
    refuses(edit_part(ok, "side line P7", lambda d: {**d, "against": {
        k: v for k, v in d["against"].items() if k != "C5"}}), "C5 left out of the comparison")
    mi, si = ok.index("rung M:"), ok.index("side line P7:")
    refuses(ok[si:] + ok[mi:si], "parts out of order")
    refuses(ok[mi:si], "the side part missing")
    refuses(ok + "side line P7: REFUSED: twice\n", "a part twice")
    refuses("hello\n" + ok, "text before the first part")
    refuses(ok.replace("\n \"status\"", "\nstatus junk\n \"status\"", 1), "a stray line inside a part")
    refuses("rung M: REFUSED: x\nmore\nside line P7: REFUSED: y\n", "text after a REFUSED part")

    # rows in results.jsonl beside the parts read -> the board's ruler-less climb() is refused
    dr = appended(ok)
    (dr / "results.jsonl").write_text(json.dumps({"arm": "P2", "rung": "M", "seed": 1461,
                                                  "score": 1.0, "metric_sha256": "x"}) + "\n")
    br = board(dr)
    check("rows in results.jsonl beside a parts read -> REFUSED", "REFUSED" in br and "**OK**" not in br)

    # the real r3 with no read: the parts layout, not the generic climb table
    b0 = board(round_dir())
    check("unread r3: ruler, side line, 'no part read yet'",
          "ruler first (base mean at M ≥ 0.398" in b0 and "side line `P7`" in b0
          and "Rule frozen; no part read yet." in b0)

    # MUTANTS — each must turn a check above red
    # the board BEFORE it learned r3 (cfd2c9d9's parent); "HEAD" went stale the moment
    # cfd2c9d9 landed, so this mutant was red at every HEAD since 12-16
    old = subprocess.run(["git", "show", "cfd2c9d9~1:scripts/forge_scoreboard.py"], capture_output=True,
                         text=True, cwd=F.REPO).stdout
    ns = {"__name__": "old_board", "__file__": str(F.REPO / "scripts" / "forge_scoreboard.py")}
    exec(compile(old, "old_board", "exec"), ns)
    dm = round_dir()
    (dm / "reads.jsonl").write_text(json.dumps(A.make_row(_tmpfile(ok), 1, 1, "m", at="x")) + "\n")
    mut = "\n".join(ns["render_round"](dm, require_committed=False))
    check("MUTANT old board: does not render the r3 verdict", "**OK**, 1 climb: `P2`" not in mut)

    saved = F._check_side
    F._check_side = lambda d, spec: None
    try:
        appended(edit_part(nj, "side line P7", lambda d: {**d, "status": "PASSES"}))
        caught = True
    except Refused:
        caught = False
    finally:
        F._check_side = saved
    check("MUTANT no side check: a PASSES with a ✗ would be appended", caught)

    saved = F._check_m
    F._check_m = lambda d, spec: None
    try:
        appended(edit_part(nj, "rung M", lambda d: {**d, "baseline_mean": 0.5}))
        caught = True
    except Refused:
        caught = False
    finally:
        F._check_m = saved
    check("MUTANT no M check: NOT JUDGED above the ruler would be appended", caught)

    # The waiter's trailer (r3_waiter.py writes exactly this when the reader exits
    # non-zero): a real second run (rc 2, both parts REFUSED) + the trailer, empty stderr.
    def trailer(rc=2, stderr=""):
        return f"\n# r3_waiter: reader rc={rc} head=84f99b526c stderr:\n" + stderr
    t3 = scratch()
    first = printed(t3)
    rerun = again(t3)
    try:
        b3 = board(appended(rerun + trailer(), look=2, d=appended(first)))
        check("waiter trailer (rc 2, empty stderr) is appended and look 2 shown",
              "Look 2" in b3 or "look 2" in b3.lower())
    except Refused as e:
        check(f"waiter trailer (rc 2, empty stderr) is appended ({e})", False)
    check("trailer parse == the reader's own parse",
          F.parts_read(rerun + trailer()) == F.parts_read(rerun))
    refuses(rerun + trailer(1, "Traceback (most recent call last):\n  boom\n"),
            "a trailer carrying the reader's stderr")
    refuses(rerun + trailer() + trailer(), "two waiter trailers")
    refuses(rerun + trailer() + "rung M: REFUSED: planted\n", "a part after the trailer")
    refuses(rerun.replace("side line P7", trailer().strip() + "\nside line P7", 1),
            "a trailer between the parts")

    saved = F.reader_lines
    def loose(text):   # MUTANT: drop from the trailer header to the end, stderr or not
        ls = text.splitlines()
        for i, ln in enumerate(ls):
            if ln.startswith("# r3_waiter:"):
                return [x for x in ls[:i] if x.strip()]
        return ls
    F.reader_lines = loose
    try:
        appended(rerun + trailer(1, "Traceback (most recent call last):\n  boom\n"))
        caught = True
    except Refused:
        caught = False
    finally:
        F.reader_lines = saved
    check("MUTANT loose trailer: a reader's traceback would be appended", caught)

    print(f"\n{'ALL PASS' if not FAILS else f'{len(FAILS)} FAILED: {FAILS}'}")
    return 0 if not FAILS else 1


def _tmpfile(text):
    f = scratch() / "t.txt"
    f.write_text(text)
    return f


if __name__ == "__main__":
    raise SystemExit(main())
