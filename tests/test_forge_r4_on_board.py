"""Round 4's two reads (`r4_read`, ORDERS J64) reach the scoreboard by script, verbatim; the board refuses what the reader could not
have printed. The text is PRINTED BY THE REAL `r4_read.main()` on planted unit files, in a scratch folder; no learner runs.

Mutants: the board of afa044b4 (cannot show the read), and a board that lets a rerun stand without the rung-S read that bought it.

    PYTHONPATH=. /data/venvs/jack-std/bin/python tests/test_forge_r4_on_board.py
"""
import contextlib
import io
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(REPO), str(REPO / "tests")]

from test_forge_r3_read import write_units  # noqa: E402

from experiments import pilot_b2 as p2  # noqa: E402
from experiments.forge import Refused  # noqa: E402
from experiments.forge import r4_read as R  # noqa: E402
from scripts import forge_append_read as A  # noqa: E402
from scripts import forge_scoreboard as F  # noqa: E402

SPEC = json.loads((R.ROUND / "spec.json").read_text())
T = SPEC["rungs"]["S"]["decisions"]
BASE = {"R4-BK1": 0.44, "R4-BK1-lr0": 0.0, "R4-P6": 0.60, "R4-K1R": 0.40, "R4-C5": 0.46}


def run(logs: Path, *argv) -> str:
    """The REAL main() over the scratch folder: it builds every path from LOGS when called."""
    old, R.LOGS, buf = R.LOGS, logs, io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            R.main(list(argv))
    finally:
        R.LOGS = old
    return buf.getvalue()


def s_text(logs, frac=BASE, drop=0, mutate=None) -> str:
    for f in write_units(logs / "chains", "r4", p2.r4_cells(), lambda a, s: frac[a], T, mutate=mutate)[:drop]:
        Path(f).unlink()
    return run(logs)


def rerun_text(logs, p6, seat=0.44) -> str:
    cells = [(a, s) for s in SPEC["rerun"]["seeds"] for a in ("R4-BK1", "R4-P6")]
    write_units(logs / "rerun" / "chains", "r4r", cells, lambda a, s: {"R4-BK1": seat, "R4-P6": p6}[a] + 0.02 * (s % 5), T)
    return run(logs, "rerun")


@contextlib.contextmanager
def scratch():
    with tempfile.TemporaryDirectory(dir="/data/tmp") as t:
        d = Path(t) / "r4"
        d.mkdir()
        shutil.copy(R.ROUND / "spec.json", d / "spec.json")
        yield Path(t), d


def add(d, text, look=1):
    f = d.parent / f"look{look}.txt"
    f.write_text(text)
    A.append(d, A.make_row(f, look, 1, "planted", at="2026-12-23 00:00"))


def board(d) -> str:
    return "\n".join(F.render_round(d, require_committed=False))


def refuses(d, text, words, look=1):
    try:
        add(d, text, look)
    except Refused as e:
        assert words in str(e), (words, str(e))
        return
    raise AssertionError(f"not refused: {words}")


def edit(text, **kw) -> str:
    return json.dumps({**json.loads(text), **kw}, indent=1) + "\n"


def test_unread():
    with scratch() as (_, d):
        b = board(d)
        assert "Rule frozen; no run read yet." in b and "**A climb names nothing**" in b and "| published | 2 | 0 | — | not read yet |" in b


def test_a_climb_names_nothing_until_the_rerun():
    for p6, line, pays in ((0.70, "better than the seat: `P6`", "| published | 2 | 1 | 1 | yes |"),
                           (0.44, "**nothing named**", "| published | 2 | 1 | 0 | **NO** |")):
        with scratch() as (t, d):
            add(d, s_text(t))
            b = board(d)
            assert "**worth a rerun, nothing named**: `P6`" in b and "| published | 2 | 1 | — | waits for the rerun |" in b, b
            assert "| `C5` | control | 0.46 |" in b and "| `B+K1-lr0` | never trains | 0 |" in b, b
            add(d, rerun_text(t, p6), look=2)
            b = board(d)
            assert line in b and pays in b and "worth a rerun" in b, b
            add(d, run(t), look=3)                                    # a second read of S: the reader's own refusal, shown
            assert "REFUSED: already read once" in board(d) and pays in board(d)


def test_the_other_endings():
    cut = lambda a, s, r: dict(r, cut=True) if a == "R4-P6" and s < 1475 else r  # noqa: E731
    for frac, mutate, say, pay in (
            (dict(BASE, **{"R4-BK1": 0.2}), None, "Rung S **NOT JUDGED**", "| published | 2 | 0 | — | no verdict (not judged) |"),
            (dict(BASE, **{"R4-C5": 0.8}), None, "**no new arm climbs**", "| control | 1 | 1 | — | the yardstick |"),
            (dict(BASE, **{"R4-P6": 0.42}), None, "**no new arm climbs**", "| published | 2 | 0 | — | **NO** |"),
            (BASE, cut, "Scored 0 by the spec's crash line", "| published | 2 | 0 | — | **NO** |")):
        with scratch() as (t, d):
            add(d, s_text(t, frac, mutate=mutate))
            assert say in board(d) and pay in board(d), board(d)
    with scratch() as (t, d):
        add(d, s_text(t, drop=1))
        assert "Rung S NOT HOME — 47 of 50" in board(d) and "not read yet" in board(d), board(d)
    with scratch() as (t, d):
        add(d, s_text(t))
        add(d, rerun_text(t, 0.9, seat=0.1), look=2)
        assert "Rerun **NOT JUDGED**" in board(d) and "no verdict (not judged)" in board(d)
    with scratch() as (_, d):                                         # over budget: climb() gives no means at all
        stop = {"read": "S", "seat_mean": 0.44, "ruler": R.RULER, "zero_scored": [], "status": "STOPPED", "says": "x", "buys_rerun": [],
                "climbers": [], "means": {}, "late_meals": {}, "reasons": {}, "spent": {"kernel_hours": 301.0, "core_hours": 0.0},
                "beside_paired_gap": {}, "read_at": "x"}
        add(d, json.dumps(stop, indent=1))
        assert "Rung S **STOPPED** — over budget (301.00 of 300" in board(d)


def test_what_the_reader_could_not_print_is_refused():
    with scratch() as (t, d):
        s = s_text(t)
        o = json.loads(s)
        refuses(d, edit(s, ruler=0.1), "not the frozen")
        refuses(d, edit(s, seat_mean=0.2), "with the seat at")
        refuses(d, edit(s, seat_mean=0.3), "seat mean are not the spec's")
        refuses(d, edit(s, status="NOT JUDGED (ruler)"), "with keys")
        refuses(d, edit(s, status="STOPPED"), "yet arms climb")
        refuses(d, edit(s, buys_rerun=[]), "buys a rerun for")
        refuses(d, edit(s, climbers=["C5"]), "disagree with the reasons")
        refuses(d, edit(s, means={**o["means"], "P6": 0.45}), "without beating")
        refuses(d, edit(s, means={k: v for k, v in o["means"].items() if k != "C5"}), "its arms")
        refuses(d, edit(s, beside_paired_gap={**o["beside_paired_gap"], "P6": {"mean": 0.3, "ci95": [0, 1]}}), "paired gaps")
        r = rerun_text(t, 0.70)
        refuses(d, r, "no rung-S read before it")
        add(d, s)
        refuses(d, edit(s, read_at="later"), "read twice", look=2)
        q = json.loads(r)
        refuses(d, edit(r, better_than_the_seat=[]), "names []", look=2)
        refuses(d, edit(r, line=0.5), "the line", look=2)
        refuses(d, edit(r, over_budget=True), "over_budget", look=2)
        refuses(d, edit(r, means={**q["means"], "C5": 0.5}), "rung S bought", look=2)
        (d / "results.jsonl").write_text(json.dumps({"arm": "P6", "rung": "S", "seed": 1471, "score": 1.0, "metric_sha256": "x"}) + "\n")
        assert "REFUSED" in board(d) and "worth a rerun" not in board(d)
    with scratch() as (t, d):                                         # a rule with no rerun cannot carry this read
        s = s_text(t)
        (d / "spec.json").write_text(json.dumps({k: v for k, v in SPEC.items() if k != "rerun"}))
        refuses(d, s, "has no rerun")


def test_mutants_are_caught():
    old = subprocess.run(["git", "show", "afa044b4:scripts/forge_scoreboard.py"], capture_output=True, text=True, cwd=REPO, check=True).stdout
    ns = {"__name__": "old_board", "__file__": str(REPO / "scripts" / "forge_scoreboard.py")}
    exec(compile(old, "old_board", "exec"), ns)
    with scratch() as (t, d):
        add(d, s_text(t))
        assert "worth a rerun, nothing named**" not in "\n".join(ns["render_round"](d, require_committed=False))
    real = F.rerun_read
    F.rerun_read = lambda text, spec, bought=None: real(text, spec, bought or ["P6"])
    try:
        with scratch() as (t, d):
            s_text(t)
            add(d, rerun_text(t, 0.70))                               # goes through only on the mutant
    finally:
        F.rerun_read = real


if __name__ == "__main__":
    receipts = [R.LOGS / n for n in ("read_S.json", "read_rerun.json")]
    before = [p.exists() for p in receipts]
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f(); print("PASS", k, flush=True)
    assert before == [p.exists() for p in receipts], "the test touched the real receipts"
    print("ALL PASS")
