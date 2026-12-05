"""Planted tests for the B-7 reader (experiments/b7_read.py): the frozen rule can say
REPRODUCES, MISS and VOID, and refuses a draft pin or a missing seed."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import tempfile  # noqa: E402

from experiments import b7_read  # noqa: E402
from experiments.b7mem_launch import CHUNK_FROZEN_MARK, FROZEN_MARK  # noqa: E402

PIN = "c" * 40
FROZEN_ROW = f"## Row B-7 x\n{FROZEN_MARK} ...\n"


def _evals(level):
    return [{"step": s, "ret": level} for s in range(2000, 51001, 1000)]


def _plant(tmp, mem_level, flat_level, lost=None, pin=PIN, drop=None):
    m, f = tmp / "mem", tmp / "flat"
    m.mkdir(); f.mkdir()
    for s in range(4):
        rec = {"arm": "B7mem", "seed": s, "complete": s != lost, "evals": _evals(mem_level), "pin": pin}
        if s == lost:
            rec["lost"] = "stalled"
        if s != drop:
            (m / f"b7mem_s{s}.json").write_text(json.dumps(rec))
        (f / f"b7flat_s{s}.json").write_text(json.dumps(
            {"arm": "B7flat", "seed": s, "complete": True, "evals": _evals(flat_level)}))
    return m, f


def _read(m, f, row=FROZEN_ROW):
    return b7_read.read(m, f, row_fn=lambda pin: row)


def test_reproduces(tmp_path):
    assert _read(*_plant(tmp_path, -170.0, -1490.0))["verdict"] == "REPRODUCES"


def test_miss(tmp_path):
    r = _read(*_plant(tmp_path, -300.0, -1490.0))
    assert r["verdict"] == "MISS" and r["arm_score"] == -300.0


def test_twin_inside_band_voids(tmp_path):
    assert _read(*_plant(tmp_path, -170.0, -180.0))["verdict"] == "VOID"


def test_lost_seed_voids_never_replaced(tmp_path):
    r = _read(*_plant(tmp_path, -170.0, -1490.0, lost=2))
    assert r["verdict"] == "VOID" and r["mem_seed_scores"][2] is None


def test_draft_pin_refused(tmp_path):
    try:
        _read(*_plant(tmp_path, -170.0, -1490.0), row="## Row B-7 x\n- draft only\n")
    except b7_read.Refused:
        return
    raise AssertionError("draft pin read")


def test_missing_seed_refused(tmp_path):
    try:
        _read(*_plant(tmp_path, -170.0, -1490.0, drop=3))
    except b7_read.Refused:
        return
    raise AssertionError("missing seed read")


def test_real_freeze_commit():
    """The real pre-freeze commit is refused and the real freeze commit accepted."""
    from experiments.b7mem_launch import frozen, row_at
    assert frozen(row_at("c848d888")) and not frozen(row_at("c848d888^"))


C_ROW = FROZEN_ROW + f"{CHUNK_FROZEN_MARK} ...\n"


def _plant_c(tmp, level, chunk=(64, 32)):
    """B-7c files (b7c_s*), twin as B-7's."""
    m, f = _plant(tmp, level, -1490.0)
    for s in range(4):
        r = json.loads((m / f"b7mem_s{s}.json").read_text())
        r["chunk"] = list(chunk) if chunk else None
        (m / f"b7c_s{s}.json").write_text(json.dumps(r))
        (m / f"b7mem_s{s}.json").unlink()
    return m, f


def _refused(f):
    try:
        f()
    except b7_read.Refused:
        return True
    return False


def test_b7c_reads_same_judgement(tmp_path):
    m, f = _plant_c(tmp_path, -172.0)
    assert b7_read.read(m, f, row_fn=lambda p: C_ROW, chunked=True)["verdict"] == "REPRODUCES"


def test_b7c_miss(tmp_path):
    m, f = _plant_c(tmp_path, -300.0)
    assert b7_read.read(m, f, row_fn=lambda p: C_ROW, chunked=True)["verdict"] == "MISS"


def test_b7c_refuses_unfrozen_addendum_and_unchunked_files(tmp_path):
    (tmp_path / "a").mkdir(); (tmp_path / "b").mkdir()
    m, f = _plant_c(tmp_path / "a", -172.0)
    assert _refused(lambda: b7_read.read(m, f, row_fn=lambda p: FROZEN_ROW, chunked=True))
    m2, f2 = _plant_c(tmp_path / "b", -172.0, chunk=None)
    assert _refused(lambda: b7_read.read(m2, f2, row_fn=lambda p: C_ROW, chunked=True))
    assert _refused(lambda: b7_read.read(m, f, row_fn=lambda p: C_ROW))   # B-7 stem absent


if __name__ == "__main__":
    import inspect
    fails = 0
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            try:
                if inspect.signature(f).parameters:
                    with tempfile.TemporaryDirectory() as d:
                        f(Path(d))
                else:
                    f()
                print("PASS", name)
            except Exception as e:  # noqa: BLE001
                fails += 1
                print("FAIL", name, repr(e))
    raise SystemExit(1 if fails else 0)


# --- J42 row B-7d (ruling 174): the same judgement on GRU / 0.25 / [128, 32], seeds 100-103 ---
B7D_TEXT = f"# Row B-7d\n\n**FROZEN 2026-12-05 07:38 {b7_read.B7D_MARK} ...\n"


def _plant_b7d(tmp, mem_level, flat_level, cfg=None, lost=None, drop=None):
    m, f = tmp / "b7d", tmp / "flat"
    m.mkdir(parents=True); f.mkdir(parents=True)
    for s in b7_read.B7D_SEEDS:
        rec = {"arm": "B7mem", "seed": s, "complete": s != lost, "evals": _evals(mem_level),
               "cfg": dict(cfg or b7_read.B7D_CFG, eval_eps=20)}
        if s != drop:
            (m / f"b7d_s{s}.json").write_text(json.dumps(rec))
    for s in range(4):
        (f / f"b7flat_s{s}.json").write_text(json.dumps(
            {"arm": "B7flat", "seed": s, "complete": True, "evals": _evals(flat_level)}))
    return m, f


def _read_b7d(m, f, text=B7D_TEXT):
    return b7_read.read_b7d(PIN, m, f, prereg_fn=lambda pin: text)


def test_b7d_reproduces_miss_void(tmp_path):
    assert _read_b7d(*_plant_b7d(tmp_path / "a", -175.0, -1490.0))["verdict"] == "REPRODUCES"
    assert _read_b7d(*_plant_b7d(tmp_path / "b", -300.0, -1490.0))["verdict"] == "MISS"
    assert _read_b7d(*_plant_b7d(tmp_path / "c", -175.0, -170.0))["verdict"] == "VOID"
    r = _read_b7d(*_plant_b7d(tmp_path / "d", -175.0, -1490.0, lost=102))
    assert r["verdict"] == "VOID" and "102" in r["why"]


def test_b7d_refuses_wrong_shape_missing_seed_unfrozen(tmp_path):
    for i, bad in enumerate(({"core": "lstm", "ratio": 0.25, "chunk": [128, 32]},
                             {"core": "gru", "ratio": 1.0, "chunk": [128, 32]},
                             {"core": "gru", "ratio": 0.25, "chunk": [64, 32]})):
        try:
            _read_b7d(*_plant_b7d(tmp_path / f"s{i}", -175.0, -1490.0, cfg=bad))
            raise AssertionError(f"read a non-B-7d shape {bad}")
        except b7_read.Refused:
            pass
    for name, kw, text in (("miss", {"drop": 103}, B7D_TEXT), ("draft", {}, "# Row B-7d DRAFT\n")):
        try:
            _read_b7d(*_plant_b7d(tmp_path / name, -175.0, -1490.0, **kw), text=text)
            raise AssertionError(name)
        except b7_read.Refused:
            pass


def test_b7d_prereg_frozen_at_launch_pin():
    text = b7_read.b7d_prereg_at("a7be7d46")
    assert text and b7_read.B7D_MARK in text
