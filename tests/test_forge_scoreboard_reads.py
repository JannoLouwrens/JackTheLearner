"""Planted tests for the scoreboard's rendering of a continuation round's
reads (`reads.jsonl` in `experiments/forge/rounds/<round>/`): the reader's
printed output kept verbatim with its sha256, re-hashed by the board.

Run: /data/venvs/jackthelearner/bin/python -m tests.test_forge_scoreboard_reads
"""
import atexit
import hashlib
import json
import shutil
import tempfile
from pathlib import Path

from experiments.forge import Refused
from scripts import forge_scoreboard as F

R1L = F.ROUNDS / "r1L"
READ = ("PRIMARY K1 vs E-food: NEEDS_LOOK_2 at look 1  p1 0.8376  p2 nan  (n_perm 2000, seed 0, pin abc)\n"
        "check #13 books: {'K1': 2}  crossed: {'K1': 2}  not ok: {}\n"
        "  K1          rung-M late-half rate mean 0.906  0.86 0.93\n")


def row(look=1, attempt=1, text=READ, **over):
    r = {"look": look, "attempt": attempt, "at": "2026-12-02 13:23", "file": "/x",
         "sha256": hashlib.sha256(text.encode()).hexdigest(), "text": text, "note": "n"}
    r.update(over)
    return r


def scratch():
    d = Path(tempfile.mkdtemp(dir="/data/tmp" if Path("/data/tmp").is_dir() else None))
    atexit.register(shutil.rmtree, d, True)
    return d


def folder(rows):
    d = scratch()
    (d / "reads.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    return d


def refused(rows, word):
    try:
        F.load_reads(folder(rows))
    except Refused as e:
        assert word in str(e), e
        return
    raise AssertionError("not refused")


def test_planted_read_renders_verdict_and_beside():
    out = "\n".join(F.render_reads(folder([row()])))
    assert "**NEEDS_LOOK_2**, p1 0.8376" in out
    assert "| `K1` | 0.906 | 0.86 0.93 |" in out
    assert "decides nothing" in out


def test_refused_read_renders_as_refused():
    t = "REFUSED: runs missing [('K2', 1)]\n"
    out = "\n".join(F.render_reads(folder([row(text=t)])))
    assert "the reader REFUSED" in out and "NEEDS_LOOK_2" not in out


def test_hand_edited_verdict_is_refused():
    r = row()
    r["text"] = r["text"].replace("NEEDS_LOOK_2", "PASS")
    refused([r], "does not hash")


def test_board_shows_refusal_not_the_edited_text():
    r = row()
    r["text"] = r["text"].replace("NEEDS_LOOK_2", "PASS")
    out = "\n".join(F.render_reads(folder([r])))
    assert "refused" in out and "PASS" not in out


def test_text_not_from_a_reader_is_refused():
    refused([row(text="K1 wins by a mile\n")], "not a reader's output")


def test_missing_or_extra_key_is_refused():
    r = row()
    del r["note"]
    refused([r], "keys")
    refused([row(verdict="PASS")], "keys")


def test_repeated_or_disordered_attempts_are_refused():
    refused([row(), row()], "repeated or out of order")
    refused([row(attempt=2), row(attempt=1)], "repeated or out of order")


def test_no_reads_file_keeps_the_old_line():
    d = scratch()
    assert F.render_reads(d) == [] and F.load_reads(d) == []


def test_committed_r1L_record_matches_the_reader_files():
    rows = F.load_reads(R1L)
    assert [(r["look"], r["attempt"]) for r in rows] == [(1, 1), (1, 2), (2, 1)]
    for r in rows:
        p = Path(r["file"])
        if p.is_file():                      # the raw read sits on /data, on this box only
            assert hashlib.sha256(p.read_bytes()).hexdigest() == r["sha256"], p
    assert "NEEDS_LOOK_2" in rows[1]["text"] and "p1 0.8376" in rows[1]["text"]
    assert "NOT_DISTINGUISHED at look 2" in rows[2]["text"] and "A_DIFFERS_LATE" in rows[2]["text"]


def test_rung_s_round_with_parent_is_not_routed_as_continuation():
    # J43 12-05: r2 carries `parent` as lineage but is a rung-S round; r1L is rung L.
    rounds = R1L.parent
    assert "REFUSED" not in F.render_round(rounds / "r2")[0]
    assert "Continuation of" in F.render_round(rounds / "r1L")[2]


def test_a_draft_round_is_not_called_frozen():
    # FORGE 12-23: r4's DRAFT spec was printed as "Rule frozen; no rung read yet."
    for st in ("DRAFT 2026-12-22 (JACK)", "NOT frozen", ""):
        assert "NOT frozen" in F.rule_line({"status": st}, "x"), st
    for spec in ({}, {"status": "FROZEN 2026-12-15 16:55 UTC"}):
        assert F.rule_line(spec, "no run read yet.") == "Rule frozen; no run read yet."
    spec = json.loads((R1L.parent / "r4" / "spec.json").read_text())
    page = "\n".join(F.render_round(R1L.parent / "r4"))
    if not spec["status"].startswith("FROZEN"):
        assert "Rule frozen" not in page and "DRAFT" in page


def test_scoreboard_is_current():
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
