"""Planted tests: round 2's ruler read (`r2_read`, ORDERS J43) reaches the
scoreboard by script, verbatim, and the board refuses what the reader could
not have printed.

The reader's text here is PRINTED BY THE REAL `r2_read.main` — its `read`
is replaced by planted results, its json.dumps print line is not — so if its
output format drifts from what the board parses, this goes red. No raw unit
file is opened. The spec is the real frozen r2 spec (read, never written).

Run: /data/venvs/jackthelearner/bin/python -m tests.test_forge_r2_on_board
"""
import atexit
import contextlib
import io
import json
import shutil
import tempfile
from pathlib import Path

from experiments.forge import Refused
from experiments.forge import r2_read as R
from scripts import forge_append_read as A
from scripts import forge_scoreboard as F

SPEC = F.ROUNDS / "r2" / "spec.json"
MEANS = {"B+K1": 0.2387, "P0": 0.0791, "P2": 0.3348, "P6": 0.3302, "C5": 0.2552, "B+K1-lr0": 0.0195}
OK = {"status": "OK", "baseline_mean": 0.2387, "climbers": ["P2", "P6"], "means": MEANS,
      "control_mean": 0.2552,
      "reasons": {"P0": "not in the top third (cut 0.2552)", "P2": "CLIMBS", "P6": "CLIMBS",
                  "C5": "not in the top third (cut 0.2552)"}}


def scratch():
    d = Path(tempfile.mkdtemp(dir="/data/tmp" if Path("/data/tmp").is_dir() else None))
    atexit.register(shutil.rmtree, d, True)
    return d


def printed(result):
    """Run the REAL reader's main() with a planted read(); return what it printed."""
    saved = R.read
    R.read = lambda spec, files, **k: result
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            rc = R.main(["--raw", str(scratch())])
    finally:
        R.read = saved
    assert rc == 0
    return buf.getvalue()


def round_dir(results=False):
    d = scratch() / "r2"
    d.mkdir()
    shutil.copy(SPEC, d / "spec.json")
    if results:
        sp = json.loads(SPEC.read_text())   # a whole rung of rows climb() would rank, ruler-blind
        h = sp["outcome"]["metric_sha256"]
        (d / "results.jsonl").write_text("".join(json.dumps(
            {"arm": a, "rung": "S", "seed": s, "score": v, "tiebreak": 0.0, "metric_sha256": h,
             "core_hours": 0, "kernel_hours": 0}) + "\n"
            for a, v in MEANS.items() for s in sp["rungs"]["S"]["seeds"]))
    return d


def add(d, text, look=1, attempt=1):
    f = scratch() / "read1.txt"
    f.write_text(text)
    A.append(d, A.make_row(f, look, attempt, "planted", at="2026-12-06 15:35"))


def refused(fn, word):
    try:
        fn()
    except Refused as e:
        assert word in str(e), e
        return
    raise AssertionError(f"not refused ({word})")


def board(d):
    return "\n".join(F.render_round(d, require_committed=False))


def test_real_reader_ok_read_renders():
    d = round_dir()
    add(d, printed(OK))
    b = board(d)
    assert "REFUSED" not in b, b
    assert "ruler passed (base 0.2387 ≥ 0.176)" in b and "2 climb: `P2`, `P6`" in b
    assert "| `P2` | published | 0.3348 | +0.0961 | CLIMBS |" in b
    assert "| `B+K1-lr0` | never trains | 0.0195 |" in b
    assert "| published | 3 | 2 | 0 | yes |" in b and "| control | 1 | 0 | 0 | the yardstick |" in b


def test_not_judged_renders_and_reads_no_arm():
    d = round_dir()
    add(d, printed({"status": "NOT JUDGED (ruler)", "baseline_mean": 0.12, "ruler": 0.176}))
    b = board(d)
    assert "**NOT JUDGED**" in b and "no arm was read" in b
    assert "| published | 3 | 0 | 0 | not read yet |" in b


def test_climbers_beside_not_judged_refused():
    bad = {"status": "NOT JUDGED (ruler)", "baseline_mean": 0.12, "ruler": 0.176, "climbers": ["P2"]}
    refused(lambda: add(round_dir(), printed(bad)), "no arm is read when the ruler fails")


def test_not_judged_above_ruler_refused():
    bad = {"status": "NOT JUDGED (ruler)", "baseline_mean": 0.2, "ruler": 0.176}
    refused(lambda: add(round_dir(), printed(bad)), "is not below the ruler")


def test_judged_below_ruler_refused():
    refused(lambda: add(round_dir(), printed(dict(OK, baseline_mean=0.1))), "below the ruler")


def test_climber_list_disagreeing_with_reasons_refused():
    refused(lambda: add(round_dir(), printed(dict(OK, climbers=["P2", "P6", "C5"]))),
            "disagree with the reasons")
    refused(lambda: add(round_dir(), printed(dict(OK, climbers=["P2"]))), "disagree with the reasons")


def test_stopped_with_climbers_refused():
    refused(lambda: add(round_dir(), printed(dict(OK, status="STOPPED"))), "STOPPED")


def test_unknown_status_refused():
    refused(lambda: add(round_dir(), printed(dict(OK, status="WON"))), "unknown status")


def test_results_rows_beside_ruler_read_refused():
    d = round_dir(results=True)
    add(d, printed(OK))
    b = board(d)
    assert "r2 — REFUSED" in b and "applies no ruler" in b, b


def test_arm_set_not_the_spec_refused():
    d = round_dir()
    m = {k: v for k, v in MEANS.items() if k != "P0"}
    add(d, printed(dict(OK, means=m, reasons={k: v for k, v in OK["reasons"].items() if k != "P0"})))
    assert "REFUSED — the read's arms" in board(d)


def test_hand_edit_of_the_read_refused():
    d = round_dir()
    add(d, printed(OK))
    p = d / "reads.jsonl"
    p.write_text(p.read_text().replace("0.3348", "0.9348"))
    assert "r2 — REFUSED" in board(d) and "does not hash" in board(d)


def test_the_real_read_of_record_passes_if_present():
    f = Path("/data/jack-logs/forge/r2/reads/read1.txt")
    if not f.is_file():
        return
    d = round_dir()
    A.append(d, A.make_row(f, 1, 1, "read of record"))
    b = board(d)
    assert "REFUSED" not in b and "2 climb: `P2`, `P6`" in b, b


if __name__ == "__main__":
    n = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            n += 1
            print("PASS", name)
    print(f"{n}/{n} PASS")
