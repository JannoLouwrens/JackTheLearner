"""Planted tests: a harness check's read (`check2_read`, ORDERS J35, ruling 150)
reaches the scoreboard by script, verbatim, with the caller's UTC stamp line.

The reader's text here is PRINTED BY THE REAL `check2_read.main` — its judge
call and git/file access are replaced by planted results, its print line is
not — so if its output format drifts from what the board parses, this goes
red. No raw run file is opened.

Run: /data/venvs/jackthelearner/bin/python -m tests.test_forge_check_on_board
"""
import atexit
import contextlib
import io
import json
import shutil
import tempfile
from pathlib import Path
from types import SimpleNamespace

from experiments.forge import Refused
from experiments.forge import check2_read as C
from scripts import forge_append_read as A
from scripts import forge_scoreboard as F

STAMP = "2026-12-03T22:22:58Z\n"


def scratch():
    d = Path(tempfile.mkdtemp(dir="/data/tmp" if Path("/data/tmp").is_dir() else None))
    atexit.register(shutil.rmtree, d, True)
    return d


def printed(decision="A_DIFFERS", p1=0.0015, ok=True, crossed=(10, 0)):
    """Run the REAL reader's main() with planted judge results; return what it printed."""
    out = {"verdict": SimpleNamespace(decision=decision, look=1, p1=p1), "n": (10, 10),
           "crossed": crossed, "not_ok": {}, "pass": ok}
    empty = scratch()
    saved = (C.check_lock, C.read, C._git, C.R1L_RAW, C.R1M_RAW, C.frozen_sha, C.R1L_ROUND)
    rnd = scratch()
    (rnd / "spec.json").write_text("{}\n")
    C.check_lock = lambda *_: None
    C.read = lambda *a, **k: out
    C._git = lambda *a: SimpleNamespace(stdout=b"{}" if a[0] == "show" else b"")
    C.R1L_RAW = C.R1M_RAW = empty
    C.frozen_sha, C.R1L_ROUND = (lambda: "f" * 40), rnd
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            rc = C.main(["--r1m-freeze", "d78ac7e7"])
    finally:
        C.check_lock, C.read, C._git, C.R1L_RAW, C.R1M_RAW, C.frozen_sha, C.R1L_ROUND = saved
    assert rc == 0, buf.getvalue()
    return buf.getvalue()


def empty_round():
    d = scratch()
    (d / "spec.json").write_text("{}\n")
    return d


def add(d, text, look=1, attempt=1, note="none"):
    f = scratch() / "check.out"
    f.write_text(text)
    A.append(d, A.make_row(f, look, attempt, note, at="2026-12-03 22:23"))
    return f


def refused(fn, word):
    try:
        fn()
    except Refused as e:
        assert word in str(e), e
        return
    raise AssertionError(f"not refused ({word})")


def test_real_reader_output_with_stamp_renders():
    d = empty_round()
    add(d, STAMP + printed(), note="run once by J35")
    text = "\n".join(F.render_reads(d))
    assert "harness check #2, K1 against E-food-lr0 — **A_DIFFERS** at look 1, p1 0.0015 → check **PASS**" in text, text
    assert "scores no candidate" in text
    assert STAMP.strip() in text          # the stamp stays in the verbatim block
    assert "Note: run once by J35" in text


def test_without_stamp_renders_too():
    d = empty_round()
    add(d, printed())
    assert "check **PASS**" in "\n".join(F.render_reads(d))


def test_failed_check_renders_failed():
    d = empty_round()
    add(d, STAMP + printed(decision="NO_DIFFERENCE", p1=0.41, ok=False, crossed=(10, 9)))
    text = "\n".join(F.render_reads(d))
    assert "**NO_DIFFERENCE**" in text and "check **FAILED**" in text, text


def test_verdict_and_result_disagreeing_is_refused():
    d = empty_round()
    bad = STAMP + printed().replace("-> PASS", "-> FAILED")
    refused(lambda: add(d, bad), "passes iff A_DIFFERS")
    assert not (d / "reads.jsonl").exists()
    bad2 = printed(decision="NO_DIFFERENCE", ok=False).replace("-> FAILED", "-> PASS")
    refused(lambda: add(d, bad2), "passes iff A_DIFFERS")


def test_two_stamps_or_stamp_alone_is_refused():
    d = empty_round()
    refused(lambda: add(d, STAMP + STAMP + printed()), "not a reader's output")
    refused(lambda: add(d, STAMP), "not a reader's output")
    refused(lambda: add(d, "12-03 22:22\n" + printed()), "not a reader's output")


def test_hand_edited_check_is_refused_by_the_board():
    d = empty_round()
    add(d, STAMP + printed())
    row = json.loads((d / "reads.jsonl").read_text())
    row["text"] = row["text"].replace("p1 0.0015", "p1 0.0001")
    (d / "reads.jsonl").write_text(json.dumps(row) + "\n")
    assert "refused" in "\n".join(F.render_reads(d))


def test_r1L_reads_still_load():
    """The committed r1L transcript renders exactly as before the change."""
    rows = F.load_reads(F.ROUNDS / "r1L")
    assert [(r["look"], r["attempt"]) for r in rows] == [(1, 1), (1, 2), (2, 1)]
    assert "NEEDS_LOOK_2" in "\n".join(F.render_reads(F.ROUNDS / "r1L"))


def test_committed_r1M_read_matches_its_file():
    p = F.ROUNDS / "r1M" / "reads.jsonl"
    if not p.is_file():
        return
    src = Path("/data/jack-logs/forge/r1M/check2_read.out")
    row = json.loads(p.read_text().splitlines()[0])
    if src.is_file():
        assert row["text"] == src.read_text(), "committed r1M read differs from the reader's file"


def test_committed_board_unchanged():
    assert F.main(["--check"]) == 0


if __name__ == "__main__":
    fails = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            try:
                fn()
                print("ok  ", name)
            except Exception as e:  # noqa: BLE001
                fails += 1
                print("FAIL", name, type(e).__name__, e)
    print(f"{fails} failed")
    raise SystemExit(1 if fails else 0)
