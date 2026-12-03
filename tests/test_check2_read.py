"""Planted refusals for harness check #2's reader (J35, ruling 150). No raw
run is scored here: every case must refuse before compare_looks."""
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments.forge import Refused
from experiments.forge import check2_read as c2

REPO = Path(__file__).resolve().parents[1]
L = json.loads((REPO / "experiments/forge/rounds/r1L/spec.json").read_text())
M = json.loads(subprocess.run(["git", "-C", str(REPO), "show", f"{c2.R1M_PIN}:{c2.R1M_PATH}"],
                              capture_output=True, check=True).stdout)
OK = dict(l_sha="a", l_freeze="a", m_sha="b", m_freeze="b", code_diff=[c2.R1M_PATH])


class raises:
    def __init__(self, exc, match):
        self.exc, self.match = exc, match

    def __enter__(self):
        return self

    def __exit__(self, t, e, tb):
        assert t is not None and issubclass(t, self.exc), f"did not refuse ({self.match})"
        assert self.match in str(e), f"refused for another reason: {e}"
        return True


def go(l_files=None, m_files=None, **kw):
    return c2.read(L, l_files or {}, M, m_files or {}, **{**OK, **kw})


def test_unfrozen_r1m_refused():
    with raises(Refused, match="not frozen"):
        go(m_freeze=None)


def test_code_drift_refused():
    with raises(Refused, match="more than"):
        go(code_diff=[c2.R1M_PATH, "experiments/forge/r1_run.py"])


def test_tranche2_file_refused():
    with raises(Refused, match="tranche-2"):
        go(l_files={"L_g2-0.json": {}})


def test_r1m_lists_only_fresh_lr0():
    assert {a for a, _ in c2.tranche_cells(M)} == {c2.LR0}
    assert not c2.tranche_cells(L) & c2.tranche_cells(M)


def test_missing_runs_named_never_read_short():
    with raises(Refused, match="runs missing"):
        go()


def test_wrong_pin_and_unlisted_cell_refused():
    f = {"round": "r1M", "rung": "L", "spec_sha256": "b", "pin": c2.R1L_PIN, "cells": {}}
    with raises(Refused, match="pin"):
        go(m_files={"L_g1-0.json": f})
    f = {**f, "pin": c2.R1M_PIN, "cells": {"K1_s1423": {"arm": "K1", "seed": 1423}}}
    with raises(Refused, match="not a listed"):
        go(m_files={"L_g1-0.json": f})


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
        print("PASS", t.__name__)
    print(f"{len(tests)}/{len(tests)} PASS")
