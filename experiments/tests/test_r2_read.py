"""J43 r2_read: planted chain files -> ruler first, then forge.climb."""
import json
import pytest
from experiments.forge import Refused
from experiments.forge.r2_read import read, RULER
from experiments.pilot_b2 import r2_cells

SPEC = json.load(open("experiments/forge/drafts/r2_spec.json"))
H = SPEC["outcome"]["metric_sha256"]


def _lives(good: bool):
    return [{"decisions": 50_000, "cause": "capped" if good else "starved",
             "intake": 2.0 if good else 0.1, "basal_drain": 1.0,
             "floor_meals": 30 if good else 1, "apples": 0} for _ in range(6)]


def _write(tmp_path, good_arms, extra=None):
    cells = {f"{a}_s{s}": {"lives": _lives(a in good_arms)} for a, s in r2_cells()}
    if extra:
        cells.update(extra)
    p = tmp_path / "u.json"
    p.write_text(json.dumps({"cells": cells, "kernel": {"duration_s": 3600 * 30}}))
    return [p]


def test_good_base_reaches_climb(tmp_path):
    out = read(SPEC, _write(tmp_path, {"R2-BK1", "R2-P2"}), code_hash=H)
    assert out["status"] == "OK" and out["baseline_mean"] >= RULER
    assert out["means"]["B+K1-lr0"] == 0.0


def test_starved_base_not_judged(tmp_path):
    out = read(SPEC, _write(tmp_path, {"R2-P2"}), code_hash=H)
    assert out["status"].startswith("NOT JUDGED")


def test_unknown_cell_refused(tmp_path):
    with pytest.raises(Refused):
        read(SPEC, _write(tmp_path, set(), {"R2-X_s1451": {"lives": []}}), code_hash=H)


def test_duplicate_cell_refused(tmp_path):
    f = _write(tmp_path, {"R2-BK1"})
    g = tmp_path / "v.json"; g.write_text(f[0].read_text())
    with pytest.raises(Refused):
        read(SPEC, [f[0], g], code_hash=H)


def test_wrong_metric_hash_refused(tmp_path):
    with pytest.raises(Refused):
        read(SPEC, _write(tmp_path, {"R2-BK1"}), code_hash="0" * 64)
