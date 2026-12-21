"""J61 steps 3-4: part (a)'s T4 chain refuses an unfrozen prereg, holds the row cap
(ruling 239: 15.0 T4-h), stops on a pair that is not whole, and runs the 1M harness
with evals kept. Fake submitter only - nothing here touches Kaggle."""
import ast
import re
import tempfile
from pathlib import Path

from experiments import e4_anf_chain as c

PIN = "b" * 40
FROZEN = b"# E4\n**STATUS: DRAFT x\n**STATUS-A: FROZEN 2026-12-21 at venue T4\n"
DRAFT = b"# E4\n**STATUS: DRAFT x\n**STATUS-A: DRAFT\n"


def _cell(arm, capped=False):
    if capped:
        return {"capped_at_s": c.CAP_S}
    return {"arm": arm, "T": c.T, "score_last10pct": 5000.0, "jax_backend": "gpu"}


def _fake(billed, capped_seed=None, calls=None):
    def f(pin, seed, body):
        calls.append(seed)
        assert repr(seed) in body and repr(c.T) in body
        raw = {"cells": {a: _cell(a, capped=(seed == capped_seed)) for a in ("anf", "dense")}}
        return {"job_id": f"k{seed}", "ok": True, "billed_h": billed, "raw": raw}
    return f


def test_body_is_the_1m_harness_with_evals_kept():
    b = c.body(PIN, 3101, FROZEN)
    ast.parse(b)
    assert not set(re.findall(r"__[A-Z]+__", b))
    assert "if not True:" in b                       # evals are kept for the score
    assert "1000000" in b and "3101" in b and "jax[cuda12]" in b


def test_refuses_unfrozen_and_foreign_seed():
    for text in (DRAFT, b"", None):
        try:
            c.body(PIN, 3101, text if text is not None else b"")
        except c.Refused:
            pass
        else:
            raise AssertionError("unfrozen prereg did not refuse")
    try:
        c.body(PIN, 911, FROZEN)
    except c.Refused:
        return
    raise AssertionError("timing seed accepted as a part (a) seed")


def test_row_cap_stops_before_overrun():
    """3.1 h sessions: 4 fit (12.4), the 5th would make 15.5 > 15.0 -> left for CPU.
    MUTANT (no admit check) submits all five."""
    with tempfile.TemporaryDirectory() as d:
        calls = []
        log = c.run_chain(PIN, submit_fn=_fake(3.1, calls=calls), out=Path(d), text=FROZEN)
        assert calls == [3101, 3102, 3103, 3104], calls
        assert log["left_for_cpu"] == [3105]
        assert all((Path(d) / c.summary_name(s)).exists() for s in calls)


def test_at_price_all_five_fit():
    with tempfile.TemporaryDirectory() as d:
        calls = []
        c.run_chain(PIN, submit_fn=_fake(2.9, calls=calls), out=Path(d), text=FROZEN)
        assert calls == list(c.SEEDS)


def test_cut_life_stops_the_chain_and_is_not_home():
    with tempfile.TemporaryDirectory() as d:
        calls = []
        log = c.run_chain(PIN, submit_fn=_fake(2.9, capped_seed=3102, calls=calls),
                          out=Path(d), text=FROZEN)
        assert calls == [3101, 3102]
        assert not (Path(d) / c.summary_name(3102)).exists()
        assert "3102" in log["stopped"]
        # resumable: a rerun skips the home seed and retries the cut one first
        calls2 = []
        c.run_chain(PIN, submit_fn=_fake(2.9, calls=calls2), out=Path(d), text=FROZEN)
        assert calls2[0] == 3102 and 3101 not in calls2


def test_unfrozen_chain_refuses():
    with tempfile.TemporaryDirectory() as d:
        try:
            c.run_chain(PIN, submit_fn=_fake(1.0, calls=[]), out=Path(d), text=DRAFT)
        except c.Refused:
            return
    raise AssertionError("chain ran on a DRAFT prereg")


if __name__ == "__main__":  # no pytest in the project venv
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("PASS", name)
