"""Planted tests: round 1-L's two-primary read (look 2 of the frozen log-rank
AND Test A, `r1L_late_read`, ruling 153) reaches the scoreboard by script.

The reader's text here is PRINTED BY THE REAL `r1L_late_read.main` — its
judge calls are replaced by planted numbers, its print lines are not — so if
the reader's output format ever drifts from what the board parses, this file
goes red before the real read is taken. No tranche-2 byte is opened.

Run: /data/venvs/jackthelearner/bin/python -m tests.test_forge_late_on_board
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
from experiments.forge import r1L_late_read as LR
from scripts import forge_append_read as A
from scripts import forge_scoreboard as F


def scratch():
    d = Path(tempfile.mkdtemp(dir="/data/tmp" if Path("/data/tmp").is_dir() else None))
    atexit.register(shutil.rmtree, d, True)
    return d


def printed(k1=(0.91,) * 10, ef=(0.0,) * 10, keep=(10, 0), p=0.0000, v1="NOT_SHOWN", v2="A_DIFFERS_LATE"):
    """Run the REAL reader's main() with planted judge results; return what it printed."""
    raw = scratch()
    look2 = {"verdict": SimpleNamespace(decision=v1, look=2, p1=0.8376, p2=0.4123),
             "pin": "495a766d8c" + "0" * 30, "books": {"K1": 20, "E-food": 20}, "crossed": {"K1": 20},
             "status": {}}
    late = {"late": {"decision": v2, "keep": keep, "p": p,
                     "baseline_reproduced_forgetting": keep[1] < LR.SANITY},
            "rates": {"K1": list(k1), "E-food": list(ef)}, "not_ok": {}, "pin": "x"}
    saved = (LR.check_lock, LR.read_late, LR.L.read, LR.L.RAW, LR.L.frozen_sha)
    LR.check_lock = lambda *_: None
    LR.read_late = lambda *a, **k: late
    LR.L.read = lambda *a, **k: look2
    LR.L.RAW, LR.L.frozen_sha = raw, (lambda: "f" * 40)
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            rc = LR.main([])
    finally:
        LR.check_lock, LR.read_late, LR.L.read, LR.L.RAW, LR.L.frozen_sha = saved
    assert rc == 0, buf.getvalue()
    return buf.getvalue()


def round_with_r1L_reads():
    """A scratch round holding the committed r1L reads (look 1, attempts 1-2)."""
    d = scratch()
    (d / "spec.json").write_text("{}\n")
    # look 2 is committed since 12-04 (f5994f91); these tests plant their own look 2,
    # so the scratch copy holds the look-1 rows only, byte for byte
    rows = (F.ROUNDS / "r1L" / "reads.jsonl").read_text().splitlines(keepends=True)
    look1 = [r for r in rows if json.loads(r)["look"] == 1]
    assert len(look1) == 2, look1
    (d / "reads.jsonl").write_text("".join(look1))
    return d


def add(d, text, look=2, attempt=1, note="none"):
    f = scratch() / "look2.txt"
    f.write_text(text)
    A.append(d, A.make_row(f, look, attempt, note, at="2026-12-04 10:00"))
    return f


def refused(fn, word):
    try:
        fn()
    except Refused as e:
        assert word in str(e), e
        return
    raise AssertionError(f"not refused ({word})")


def test_real_reader_output_renders_both_verdicts():
    d = round_with_r1L_reads()
    add(d, printed())
    out = "\n".join(F.render_reads(d))
    assert "Primary 1, frozen log-rank, K1 against E-food: **NOT_SHOWN** at look 2, p1 0.8376" in out
    assert "seeds 1431-1440 only: **A_DIFFERS_LATE** — keepers 10/10 vs 0/10" in out
    assert "| `K1` | 0.91 0.91 0.91 0.91 0.91 0.91 0.91 0.91 0.91 0.91 |" in out
    assert "| `E-food` | 0.00 0.00" in out
    assert "Sanity, decides nothing: baseline forgetting REPRODUCED" in out
    assert "**NEEDS_LOOK_2**, p1 0.8376" in out          # look 1 still shown above it


def test_not_shown_late_with_spaces_parses():
    d = round_with_r1L_reads()
    add(d, printed(keep=(7, 2), p=0.0414, v2="NOT SHOWN LATE", ef=(0.6, 0.6) + (0.0,) * 8))
    out = "\n".join(F.render_reads(d))
    assert "**NOT SHOWN LATE** — keepers 7/10 vs 2/10, Boschloo p 0.0414 (alpha 0.025)" in out


def test_primary1_alone_is_refused():
    lone = printed().splitlines()[0] + "\n"
    refused(lambda: add(round_with_r1L_reads(), lone), "PRIMARY 2")


def test_hand_edited_verdict_is_refused_by_the_board():
    d = round_with_r1L_reads()
    add(d, printed(v2="NOT SHOWN LATE", keep=(5, 4), p=1.0))
    p = d / "reads.jsonl"
    p.write_text(p.read_text().replace("NOT SHOWN LATE", "A_DIFFERS_LATE"))
    out = "\n".join(F.render_reads(d))
    assert "refused" in out and "A_DIFFERS_LATE" not in out


def test_append_refuses_and_writes_nothing():
    d = round_with_r1L_reads()
    before = (d / "reads.jsonl").read_bytes()
    refused(lambda: add(d, "K1 wins\n"), "not a reader's output")
    refused(lambda: add(d, printed(), look=1, attempt=2), "repeated or out of order")
    refused(lambda: add(d, printed(), note=" "), "--note")
    refused(lambda: add(d, ""), "empty")
    assert (d / "reads.jsonl").read_bytes() == before
    add(d, printed())
    refused(lambda: add(d, printed(), attempt=2), "already in")


def test_row_hash_is_the_file_bytes():
    d = round_with_r1L_reads()
    f = add(d, printed())
    row = F.load_reads(d)[-1]
    assert row["text"] == f.read_text() and row["file"] == str(f)


def test_cli_refuses_unknown_round():
    f = scratch() / "x.txt"
    f.write_text(printed())
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = A.main(["--round", "no-such-round", "--look", "2", "--attempt", "1",
                     "--file", str(f), "--note", "n"])
    assert rc == 1 and "REFUSED" in buf.getvalue()


def test_committed_board_unchanged():
    assert F.OUT.read_text() == F.render()


if __name__ == "__main__":
    import sys
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    bad = 0
    for n, f in tests:
        try:
            f()
            print("PASS", n)
        except Exception as e:   # noqa: BLE001
            bad += 1
            print("FAIL", n, repr(e))
    print(f"{len(tests) - bad}/{len(tests)} passed")
    sys.exit(1 if bad else 0)
