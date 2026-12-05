"""`experiments/body/t201_row_spec.py` (T2.01 drop-in for the FROZEN row): planted PASS / FAIL / VOID /
INCOMPLETE routed through _experiment/_control/_check exactly as run_spec calls them, and the
registered bar's three clauses each able to refuse."""
import pytest

from experiments.body import t201_row_read as R
from experiments.body import t201_row_spec as S
from experiments.protocol import Status
from experiments.tests.test_t201_row_read import _plant, _write


def _verdict(d, monkeypatch):
    monkeypatch.setattr(R, "READ_DIR", d)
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
    monkeypatch.setattr(R, "READ_DIR", tmp_path)
    S._CACHE.clear()
    with pytest.raises(S.RowNotHome):
        S._experiment(0)


def test_check_refuses_disagreeing_with_reader():
    m = {"sigma_advantage": 9.0, "all_seeds_beat_random": True, "outcome_by_reader": "FAIL"}
    with pytest.raises(RuntimeError):
        S._check(m, {"twin_clears": False})
