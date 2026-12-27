"""Round 5's one read (`r5_turned`, ORDERS J64) reaches the scoreboard by script, verbatim, and the board refuses a headline its own
seeds do not give. The text comes from the REAL `r5_turned.read()` on planted unit files in a scratch folder; no learner runs.

    PYTHONPATH=. nice -n 19 /data/venvs/jack-std/bin/python tests/test_forge_r5_on_board.py
"""
import contextlib
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(REPO), str(REPO / "tests")]

from test_r5_turned import life, plant  # noqa: E402

from experiments import stage2_venue as Q  # noqa: E402
from experiments.forge import Refused, SOURCES  # noqa: E402
from experiments.forge import r5_turned as R  # noqa: E402
from scripts import forge_append_read as A  # noqa: E402
from scripts import forge_scoreboard as F  # noqa: E402

ROUND = F.ROUNDS / "r5"


def text(t, seat=(10, 1), arm=(20, 0), twin=(1, 1)) -> str:
    """What `python -m experiments.forge.r5_turned read` prints; each pair = meals a 5,000-decision life, starves or not."""
    keep = (R.OUT, R.seat.__defaults__, Q.frozen)
    d = Path(tempfile.mkdtemp(dir=t))
    plant(d)
    for f in d.glob("*.json"):
        o = json.loads(f.read_text())
        for k, c in o["cells"].items():
            m, dies = seat if k.startswith("R4") else arm if k[0] == "T" else twin
            c["lives"] = life(m, dies, 500_000)
        f.write_text(json.dumps(o))
    try:
        R.OUT, Q.frozen, R.seat.__defaults__ = d, (lambda _: True), (f"{d}/r4r_s*.json",)
        return json.dumps(R.read(), indent=1) + "\n"
    finally:
        R.OUT, R.seat.__defaults__, Q.frozen = keep


@contextlib.contextmanager
def scratch():
    with tempfile.TemporaryDirectory(dir="/data/tmp") as t:
        d = Path(t) / "r5"
        d.mkdir()
        shutil.copy(ROUND / "spec.json", d / "spec.json")
        yield Path(t), d


def add(d, txt, look=1):
    f = d.parent / f"look{look}.txt"
    f.write_text(txt)
    A.append(d, A.make_row(f, look, 1, "planted", at="2026-12-29 00:00"))


def board(d) -> str:
    return "\n".join(F.render_round(d, require_committed=False))


def refuses(d, txt, words, look=1):
    try:
        add(d, txt, look)
    except Refused as e:
        assert words in str(e), (words, str(e))
        return
    raise AssertionError(f"not refused: {words}")


def edit(txt, **kw) -> str:
    return json.dumps({**json.loads(txt), **kw}, indent=1) + "\n"


def test_the_card_names_the_frozen_page_and_no_term_of_its_own():
    spec = json.loads((ROUND / "spec.json").read_text())
    assert Q.frozen((REPO / spec["page"]).read_text()) and spec["page"] == R.PREREG
    assert spec["candidates"][0]["source"] in SOURCES and not {"rungs", "seeds", "budget", "outcome"} & set(spec)


def test_unread():
    with scratch() as (_, d):
        b = board(d)
        assert "Rule frozen; no run read yet." in b and "| inventor | 1 | not read yet |" in b and "500,000 decisions" in b, b


def test_each_ending():
    for kw, says, word in ((dict(), "EATS MORE AND LIVES LONGER", "yes; the sitting rules the seat"),
                           (dict(arm=(20, 1)), "EATS MORE", "yes; the sitting rules the seat"),
                           (dict(arm=(10, 0)), "LIVES LONGER", "yes; the sitting rules the seat"),
                           (dict(arm=(10, 1)), "NOT SHOWN", "**NO**"),
                           (dict(arm=(5, 1)), "EATS LESS", "**NO**"),
                           (dict(twin=(30, 1)), "NOT READ: the twin did not fail", "no verdict")):
        with scratch() as (t, d):
            add(d, text(t, **kw))
            b = board(d)
            assert f"`T` **{says}**." in b and f"| inventor | 1 | {word}" in b, b
            assert ("is not \"no better\"" in b) == (says == "NOT SHOWN") and ("it did NOT" in b) == ("twin" in kw), b


def test_what_the_reader_could_not_print_is_refused():
    with scratch() as (t, d):
        s = text(t, arm=(10, 1))
        o = json.loads(s)
        refuses(d, edit(s, says="EATS MORE"), "its own seeds give 'NOT SHOWN'")
        refuses(d, edit(s, p_meals=0.01), "prints p_meals")
        refuses(d, edit(s, meals=[2.5, 2.0]), "prints meals")
        refuses(d, edit(s, twin_fails=False), "prints twin_fails")
        refuses(d, edit(s, T={k: v for k, v in o["T"].items() if k != "1490"}), "arm T")
        refuses(d, edit(s, extra=1), "keys")
        refuses(d, "Traceback (most recent call last):\n", "not its reader's output")
        add(d, "REFUSED: the seat is home on 7 of 20 seeds\n")
        assert "the reader REFUSED — the seat is home on 7 of 20" in board(d) and "not read yet" in board(d)
        add(d, s, look=2)
        refuses(d, text(t), "read once", look=3)
        (d / "results.jsonl").write_text("{}\n")
        assert "REFUSED" in board(d) and "NOT SHOWN" not in board(d)
    with scratch() as (t, d):                                    # another round cannot carry this read
        shutil.copy(F.ROUNDS / "r4" / "spec.json", d / "spec.json")
        refuses(d, text(t), "reads.jsonl line 1")


def test_mutants_are_caught():
    old = subprocess.run(["git", "show", "7995975f:scripts/forge_scoreboard.py"], capture_output=True, text=True, cwd=REPO, check=True).stdout
    ns = {"__name__": "old_board", "__file__": str(REPO / "scripts" / "forge_scoreboard.py")}
    exec(compile(old, "old_board", "exec"), ns)
    with scratch() as (t, d):
        add(d, text(t))
        assert "LIVES LONGER**" not in "\n".join(ns["render_round"](d, require_committed=False))
    real = F.own_read
    F.own_read = lambda txt, spec: json.loads(txt)               # a board that trusts the headline
    try:
        with scratch() as (t, d):
            add(d, edit(text(t, arm=(10, 1)), says="EATS MORE"))  # goes through only on the mutant
    finally:
        F.own_read = real


if __name__ == "__main__":
    real = R.OUT / "read.txt"
    before = real.exists()
    for k, f in list(globals().items()):
        if k.startswith("test_") and callable(f):
            f(); print("PASS", k, flush=True)
    assert before == real.exists(), "the test touched the real read"
    print("ALL PASS")
