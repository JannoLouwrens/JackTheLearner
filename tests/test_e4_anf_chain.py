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


def _plant_attempts(d, bills):
    for s, b in bills.items():
        (d / f"attempt_{s}_1.json").write_text('{"billed_h": %s}' % b)
        (d / c.summary_name(s)).write_text("{}")


def test_cpu_route_takes_only_certain_leftovers():
    """Today's row: 3101 home at 3.85 T4-h, 3102-3104 still reachable by T4 (if they
    bill the price), 3105 never. MUTANT (no certain_leftover guard) seats 3104 too,
    which the live T4 chain may still submit - one seed run twice."""
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        _plant_attempts(d, {3101: 3.85})
        assert c.certain_leftover(d) == [3105]
        try:
            c.run_cpu(PIN, 3104, submit_fn=lambda *a: 1 / 0, out=d, text=FROZEN)
        except c.Refused:
            pass
        else:
            raise AssertionError("CPU seat taken by a seed the T4 chain can still reach")
        _plant_attempts(d, {3102: 3.85, 3103: 3.85})
        assert c.certain_leftover(d) == [3104, 3105]


def test_cpu_pair_home_on_cpu_backend_and_not_t4_billed():
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        _plant_attempts(d, {3101: 3.85})
        seen = []

        def f(pin, seed, body):
            seen.append(body)
            raw = {"cells": {a: dict(_cell(a), jax_backend="cpu") for a in ("anf", "dense")}}
            return {"job_id": "kc", "ok": True, "cpu_h": 9.0, "raw": raw}
        att = c.run_cpu(PIN, 3105, submit_fn=f, out=d, text=FROZEN)
        assert att["whole"] and (d / c.summary_name(3105)).exists()
        assert "'kaggle-cpu'" in seen[0] and repr(float(c.CPU_CAP_S)) in seen[0]
        assert "jax[cuda12]" not in seen[0]
        assert abs(c.billed_h(d) - 3.85) < 1e-9      # CPU hours are not T4-h
        # a gpu-backend cell on the CPU route is NOT whole (venue mislabel)
        assert c.whole({"cells": {a: _cell(a) for a in ("anf", "dense")}}, backend="cpu")


def test_reader_accepts_cpu_venue_only_on_cpu_backend():
    import json
    from experiments import e4_anf_read as r
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        ev = [{"t": 5000 * (i + 1), "ret": 5000.0} for i in range(200)]
        for s in c.SEEDS:
            venue = c.CPU_VENUE if s == 3105 else None
            be = "cpu" if s == 3105 else "gpu"
            cells = {a: dict(_cell(a), jax_backend=be, evals=ev) for a in ("anf", "dense")}
            rec = {"seed": s, "pin": r.PIN, "raw": {"cells": cells}}
            if venue:
                rec["venue"] = venue
            (d / c.summary_name(s)).write_text(json.dumps(rec))
        try:
            r.load(d)
        except r.Refused as e:
            assert "not whole" not in str(e), e    # other refusals (eval shape) are r's own
        rec = json.loads((d / c.summary_name(3105)).read_text())
        rec.pop("venue")
        (d / c.summary_name(3105)).write_text(json.dumps(rec))
        try:
            r.load(d)
        except r.Refused as e:
            assert "3105 is not whole" in str(e), e
        else:
            raise AssertionError("cpu cells read as a T4 seed")


def test_cpu_wait_launches_only_once_certain():
    """The 3104 waiter: no launch while T4 can still reach the seed; once 3102/3103
    bill 3.85 it is certain leftover and runs exactly once. MUTANT (launch on the
    first poll, no certain_leftover check) runs 3104 while the T4 chain may still
    submit it - caught by the first assertion."""
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        _plant_attempts(d, {3101: 3.85})
        ran, polls, clock = [], [], [0.0]

        def sleep(_s):
            polls.append(len(ran))
            clock[0] += 600
            if len(polls) == 2:
                _plant_attempts(d, {3102: 3.85})
            if len(polls) == 4:
                _plant_attempts(d, {3103: 3.85})
        r = c.wait_cpu(PIN, 3104, until_ts=1e9, out=d, run=lambda p, s, out: ran.append(s),
                       sleep=sleep, now=lambda: clock[0])
        assert polls == [0, 0, 0, 0], polls          # nothing launched while reachable
        assert r == "ran" and ran == [3104]


def test_cpu_wait_stands_down():
    """Gives up without launching: seed home by T4, a CPU attempt already written,
    or the hour passed while still reachable."""
    boom = lambda *a, **k: (_ for _ in ()).throw(AssertionError("launched"))
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        _plant_attempts(d, {3101: 3.85, 3104: 3.0})
        assert c.wait_cpu(PIN, 3104, 1e9, out=d, run=boom, sleep=boom) == "home"
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        _plant_attempts(d, {3101: 3.85, 3102: 3.85, 3103: 3.85})
        (d / "cpu_attempt_3104_1.json").write_text("{}")
        assert c.wait_cpu(PIN, 3104, 1e9, out=d, run=boom, sleep=boom) == "attempted"
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        _plant_attempts(d, {3101: 3.85})
        assert c.wait_cpu(PIN, 3104, 0.0, out=d, run=boom, sleep=boom,
                          now=lambda: 1.0) == "gave up"


if __name__ == "__main__":  # no pytest in the project venv
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("PASS", name)
