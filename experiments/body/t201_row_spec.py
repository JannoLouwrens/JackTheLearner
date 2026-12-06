"""T2.01's spec implementation for the FROZEN row (`docs/research/prereg/t201_mjx.md`, `799ea9c0`) —
WIRED 2026-12-06 (ruling 186) as `experiments/tests/t2_01_frozen_row.py`; it replaced the old torch
`t2_01_locomotion_vs_random.py`, now `t201_torch_superseded.py` and unreachable from `run`.

Why it exists: `experiments.run T2.01` is the only ledger writer and still trains the OLD torch
Gym-Humanoid pipeline (~6 GPU-h, INBOX 12-05 19:30). Ruling 165 replaced that task with the w1_walker
Playground HumanoidWalk row; its arithmetic is `experiments/body/t201_row_read.read` (tests 10/10).
This module routes THAT read through `run_spec`, so the sitting's re-registration is one pointer
(the registry's impl + depends_on), not new code written after the row's scores are visible.

It submits nothing and trains nothing: it reads the four harvested files in `t201_row_read.SRC_DIR` (= w1_walker.OUT; READ_DIR is the read record's folder — the 12-06 13:4x run read the wrong one, ERROR).
  INCOMPLETE (a session not home)  -> raises RowNotHome: the run lands as ERROR, no verdict.
  VOID (twin clears, no baseline, apparatus clause) -> Status.VOID with metrics["void_reason"].
  PASS / FAIL -> the registered bar, unchanged: z >= 5 AND every seed > random AND the twin does not clear.
"""
from __future__ import annotations

from pathlib import Path

from ..protocol import Ledger, Status, run_spec
from . import t201_row_read as R


class RowNotHome(RuntimeError):
    """A row session is not home (or not `check`ed whole). No verdict is recorded from a partial row."""


class W1NotReproduced(RuntimeError):
    """Ruling 186: the row stands on Row W-1 REPRODUCES (it replaced T2.00/T0.09 as the dependency).
    Without that heading in KNOWN_ANSWERS.md the spec refuses — no verdict."""


KNOWN_ANSWERS = Path(__file__).resolve().parents[2] / "docs" / "research" / "KNOWN_ANSWERS.md"


def _w1_reproduces(path: Path | None = None) -> bool:
    try:
        text = (path or KNOWN_ANSWERS).read_text()
    except OSError:
        return False
    return any(l.startswith("## Row W-1 ") and "**REPRODUCES**" in l for l in text.splitlines())


_CACHE: dict = {}


def _read(d: Path | None = None) -> dict:
    if not _CACHE:
        if not _w1_reproduces():
            raise W1NotReproduced("no '## Row W-1 ... **REPRODUCES**' heading in %s" % KNOWN_ANSWERS)
        r = R.read(d or R.SRC_DIR)
        if r["outcome"] == "INCOMPLETE":
            raise RowNotHome(r["why"])
        _CACHE.update(r)
    return _CACHE


def _experiment(seed: int) -> dict:
    # run_spec calls this once per declared seed (3); the row is ONE read of all three — cached.
    r = _read()
    m = {"prereg": r["prereg"], "K": r["K"], "true_steps": R.E, "outcome_by_reader": r["outcome"]}
    if r["outcome"] == "VOID":
        m["void_reason"] = r["why"]
    if "z" in r:
        rnd = r["random"]
        m.update(random_mean=round(rnd["mean"], 2), random_std=round(rnd["std"], 3), random_n=rnd["n"],
                 trained_means=[round(x, 1) for x in r["scores"]], trained_mean=round(r["mean"], 1),
                 trained_std=round(r["seed_sd"], 2), sigma_used=round(r["sigma"], 3),
                 sigma_advantage=round(r["z"], 3), all_seeds_beat_random=r["all_seeds_beat_random"])
    return m


def _control(seed: int) -> dict:
    """The lr-0 twin (same config, learning rate 0) must NOT clear the same bar."""
    r = _read()
    if "twin_z" not in r:
        return {"twin_scored": False}
    return {"twin_scored": True, "twin_score": round(r["twin"]["score"], 2),
            "untrained_sigma_advantage": round(r["twin_z"], 3), "twin_clears": r["twin_clears"]}


def _check(m: dict, c: dict):
    if m.get("void_reason"):
        return Status.VOID
    ok = (m["sigma_advantage"] >= R.SIGMA_BAR and m["all_seeds_beat_random"]
          and not c["twin_clears"])
    # The reader is the frozen arithmetic; a disagreement here is a wiring bug, never a verdict.
    if ok != (m["outcome_by_reader"] == "PASS"):
        raise RuntimeError("t201_row_spec._check disagrees with t201_row_read: %r vs %r"
                           % (ok, m["outcome_by_reader"]))
    return ok


def run(ledger: Ledger | None = None):
    from ..registry import BY_ID
    _CACHE.clear()
    return run_spec(BY_ID["T2.01"], _experiment, _check, control_fn=_control, ledger=ledger)
