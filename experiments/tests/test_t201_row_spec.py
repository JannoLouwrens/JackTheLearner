"""`experiments/body/t201_row_spec.py` (T2.01 drop-in for the FROZEN row): planted PASS / FAIL / VOID /
INCOMPLETE routed through _experiment/_control/_check exactly as run_spec calls them, and the
registered bar's three clauses each able to refuse."""
import pytest

from experiments.body import t201_row_read as R
from experiments.body import t201_row_spec as S
from experiments.protocol import Status
from experiments.tests.test_t201_row_read import _plant, _write


def _verdict(d, monkeypatch):
    monkeypatch.setattr(R, "SRC_DIR", d)
    S._CACHE.clear()
    m, c = S._experiment(0), S._control(0)
    assert S._experiment(1) == m                      # one read for all declared seeds
    return S._check(m, c), m, c


def test_pass(tmp_path, monkeypatch):
    _plant(tmp_path, [700.0, 750.0, 800.0])
    ok, m, c = _verdict(tmp_path, monkeypatch)
    assert ok is True and m["sigma_advantage"] >= 5 and c["twin_clears"] is False
    assert m["random_n"] == 384 and m["true_steps"] == 127_795_200


def test_fail_on_spread(tmp_path, monkeypatch):
    _plant(tmp_path, [92.0, 715.0, 790.0])
    ok, m, _ = _verdict(tmp_path, monkeypatch)
    assert ok is False and m["sigma_advantage"] < 5


def test_twin_clearing_voids(tmp_path, monkeypatch):
    _plant(tmp_path, [700.0, 750.0, 800.0], twin=700.0)
    ok, m, c = _verdict(tmp_path, monkeypatch)
    assert ok is Status.VOID and "twin" in m["void_reason"] and c["twin_clears"]


def test_apparatus_void_without_scores(tmp_path, monkeypatch):
    _plant(tmp_path, [700.0, 750.0, 800.0], per={1: {"impl": "Impl.TORCH"}})
    ok, m, c = _verdict(tmp_path, monkeypatch)
    assert ok is Status.VOID and m["void_reason"] and c == {"twin_scored": False}


def test_not_home_raises_no_verdict(tmp_path, monkeypatch):
    for s, x in zip((0, 1), [700.0, 750.0]):
        _write(tmp_path, s, None, x)
    monkeypatch.setattr(R, "SRC_DIR", tmp_path)
    S._CACHE.clear()
    with pytest.raises(S.RowNotHome):
        S._experiment(0)


def test_check_refuses_disagreeing_with_reader():
    m = {"sigma_advantage": 9.0, "all_seeds_beat_random": True, "outcome_by_reader": "FAIL"}
    with pytest.raises(RuntimeError):
        S._check(m, {"twin_clears": False})


# --- ruling 186 wiring: `run T2.01` resolves to the frozen-row module, and a planted below-bar row
# WRITES FAIL through run_spec (temp ledger, deps stubbed satisfied — the real ledger is never touched).

def test_run_resolves_to_frozen_row_and_not_torch():
    from experiments.protocol import module_path_for
    from experiments.registry import BY_ID
    p = module_path_for("T2.01", strict=True)
    assert p.name == "t2_01_frozen_row.py"
    assert BY_ID["T2.01"].depends_on == ["T1.14", "T0.10"]
    import experiments.tests.t2_01_frozen_row as W
    # writer == reader file: test_run_spec_refuses_an_aliased_experiment (S34).
    assert set(W.IMPL_DEPS) == {"experiments/body/t201_row_spec.py", "experiments/body/t201_row_read.py"}


def _run_into_temp_ledger(tmp_path, monkeypatch, scores, **kw):
    from experiments.protocol import Ledger
    import experiments.tests.t2_01_frozen_row as W
    row = tmp_path / "row"
    row.mkdir()
    _plant(row, scores, **kw)
    monkeypatch.setattr(R, "SRC_DIR", row)
    led = Ledger(tmp_path / "ledger.json")
    monkeypatch.setattr(led, "unsatisfied", lambda spec: [])
    return W.run(ledger=led)


def test_below_bar_row_writes_fail(tmp_path, monkeypatch):
    res = _run_into_temp_ledger(tmp_path, monkeypatch, [92.0, 715.0, 790.0])
    assert res.status is Status.FAIL and res.metrics["sigma_advantage"] < 5


def test_above_bar_row_writes_pass(tmp_path, monkeypatch):
    res = _run_into_temp_ledger(tmp_path, monkeypatch, [700.0, 750.0, 800.0])
    assert res.status is Status.PASS


def test_refuses_without_w1_reproduces(tmp_path, monkeypatch):
    ka = tmp_path / "KA.md"
    ka.write_text("## Row W-1 — the body's known-answer row: **FAILS TO REPRODUCE**\n")
    monkeypatch.setattr(S, "KNOWN_ANSWERS", ka)
    _plant(tmp_path, [700.0, 750.0, 800.0])
    monkeypatch.setattr(R, "SRC_DIR", tmp_path)
    S._CACHE.clear()
    with pytest.raises(S.W1NotReproduced):
        S._experiment(0)
    assert S._w1_reproduces() is False and S._w1_reproduces(S.KNOWN_ANSWERS) is False


def test_run_spec_refuses_an_aliased_experiment(tmp_path):
    """S34 / ruling 204: handing run_spec a fn defined outside the registered module (the 12-06
    alias) is refused before anything is run or written; the registered wrapper is not."""
    from experiments.protocol import Ledger, run_spec, _refuse_foreign_impl, _impl_sha, impl_sha_of, module_path_for
    from experiments.registry import BY_ID
    import experiments.tests.t2_01_frozen_row as W
    led = Ledger(tmp_path / "ledger.json")
    with pytest.raises(RuntimeError, match="t201_row_spec.py.*t2_01_frozen_row.py"):
        run_spec(BY_ID["T2.01"], S._experiment, S._check, control_fn=S._control, ledger=led)
    assert not (tmp_path / "ledger.json").exists()
    _refuse_foreign_impl("T2.01", W._experiment)                      # ordinary: no raise
    assert _impl_sha(W._experiment) == impl_sha_of(str(module_path_for("T2.01")))  # sha unchanged
    _refuse_foreign_impl("NO.SUCH", S._experiment)                    # unregistered: left alone
