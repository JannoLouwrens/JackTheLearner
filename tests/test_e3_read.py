"""Planted tests for experiments/e3_read.py (J57; prereg e3_teacher_labels.md, ruling 228)."""
import json
import tempfile
from pathlib import Path

from experiments import e3_read as E
from experiments import stage2_read as R


class _raises:
    """_raises(Refused, match=...) without pytest (not installed on this box)."""
    def __init__(self, exc, match):
        self.exc, self.match = exc, match

    def __enter__(self):
        return self

    def __exit__(self, t, v, tb):
        assert t is not None, f"did not raise {self.match!r}"
        assert issubclass(t, self.exc) and self.match in str(v), (t, v)
        return True


def _cell(arm, seed, late, lives=10, tail=None, tail_lives=5, complete=True):
    c = {"arm": arm, "seed": seed, "T": E.T[arm], "complete": complete,
         "late_from": 150_000, "late_meals_per_life": late, "late_lives": lives}
    if arm.startswith("E3-"):
        c["late_to"] = 300_000
    if arm == "E3-A":
        c.update(tail_meals_per_life=late if tail is None else tail, tail_lives=tail_lives)
    return c


def _world(a=10.0, x=2.0, h=2.0, z=1.0, over=None):
    """Every seed: A=a, X=x, H=h, Z=z unless `over` = {(arm, seed): cell}."""
    e3, e2c = {}, {}
    for s in E.SEEDS:
        src = e2c if s in E.E2C_SEEDS else e3
        for arm, v in (("Z", z), ("H", h)):
            src.setdefault(arm, {})[s] = _cell(arm, s, v)
        e3.setdefault("E3-X", {})[s] = _cell("E3-X", s, x)
        e3.setdefault("E3-A", {})[s] = _cell("E3-A", s, a)
    for (arm, s), c in (over or {}).items():
        (e2c if arm in ("Z", "H") and s in E.E2C_SEEDS else e3).setdefault(arm, {})[s] = c
    return e3, e2c


def test_teaches():
    out = E.judge(*_world())
    assert out["counts"] == {"eats": 5, "teaches": 5, "control_fails": 5, "survives": 5}
    assert out["credited"] and out["branch"].startswith("teaches:")


def test_four_of_five_is_enough_three_is_not():
    over = {("E3-A", 3101): _cell("E3-A", 3101, 2.5)}        # 2.5 < 1.5 x 2 ... no: 2.5 < 3
    assert E.judge(*_world(over=over))["clauses"]["teaches"]
    over[("E3-A", 3102)] = _cell("E3-A", 3102, 2.5)
    out = E.judge(*_world(over=over))
    assert out["counts"]["teaches"] == 3 and not out["clauses"]["teaches"]
    assert not out["credited"]


def test_teach_bar_is_max_of_h_and_x():
    # X 3.0 > H 2.0 but X <= 1.5 x H (control still fails); A 4.0 > 1.5 x H but not > 1.5 x X
    out = E.judge(*_world(a=4.0, x=3.0, h=2.0))
    assert out["clauses"]["control_fails"] and out["clauses"]["eats"]
    assert out["counts"]["teaches"] == 0
    assert out["branch"].startswith("eats but does not teach")


def test_void_when_control_does_not_fail():
    out = E.judge(*_world(a=20.0, x=3.5, h=2.0))           # X 3.5 > 1.5 x 2
    assert not out["clauses"]["control_fails"] and out["branch"].startswith("VOID")
    assert not out["credited"]


def test_tail_falls_not_credited():
    over = {("E3-A", s): _cell("E3-A", s, 10.0, tail=7.9) for s in E.SEEDS[:2]}
    assert E.judge(*_world(over=over))["counts"]["survives"] == 3
    out = E.judge(*_world(over=over))
    assert out["branch"].startswith("tail falls") and not out["credited"]
    over = {("E3-A", s): _cell("E3-A", s, 10.0, tail=8.0) for s in E.SEEDS}   # == 0.8 x holds
    assert E.judge(*_world(over=over))["clauses"]["survives"]


def test_no_tail_life_refused_by_name():
    over = {("E3-A", 3105): _cell("E3-A", 3105, 10.0, tail=float("nan"), tail_lives=0)}
    out = E.judge(*_world(over=over))
    assert any("E3-A s3105: no finished life starts in the tail" in r for r in out["refused"])
    assert out["counts"]["survives"] == 4


def test_no_late_life_counts_as_neither():
    over = {("E3-A", 3103): _cell("E3-A", 3103, float("nan"), lives=0)}
    out = E.judge(*_world(over=over))
    assert any("E3-A s3103: no finished life" in r for r in out["refused"])
    assert out["counts"]["teaches"] == 4 and out["counts"]["eats"] == 4


def test_wrong_t_and_late_window_refused():
    bad = _cell("E3-A", 3101, 10.0); bad["T"] = 300_000          # tail never run
    bad2 = _cell("E3-X", 3102, 2.0); bad2["late_to"] = None        # late not cut at 300k
    out = E.judge(*_world(over={("E3-A", 3101): bad, ("E3-X", 3102): bad2}))
    assert any("E3-A s3101: T 300000" in r for r in out["refused"])
    assert any("E3-X s3102: late ends at None" in r for r in out["refused"])


def test_no_eats_branch_hole():
    for a, x, h, z in ((1.0, 1.0, 1.0, 1.0), (4.0, 3.0, 2.0, 1.0), (3.5, 1.0, 1.0, 2.0),
                       (20.0, 4.0, 2.0, 1.0), (10.0, 2.0, 2.0, 1.0)):
        out = E.judge(*_world(a, x, h, z))
        assert out["branch"] and isinstance(out["credited"], bool)
    assert E.judge(*_world(3.5, 1.0, 1.0, 2.0))["branch"].startswith("teaches but does not eat")


def test_e2c_rows_never_rerun_and_seeds_fixed():
    e3, e2c = _world()
    e3.setdefault("H", {})[3101] = _cell("H", 3101, 2.0)
    with _raises(R.Refused, match="never re-run"):
        E.judge(e3, e2c)
    e3, e2c = _world()
    e3["E3-A"][3199] = _cell("E3-A", 3199, 10.0)
    with _raises(R.Refused, match="outside 3101-3105"):
        E.judge(e3, e2c)


def _dump(d: Path, cells: dict):
    d.mkdir(parents=True, exist_ok=True)
    for arm, runs in cells.items():
        for s, c in runs.items():
            (d / f"s2_{arm}_s{s}.json").write_text(json.dumps(c))


def test_read_once_frozen_and_not_home():
    with tempfile.TemporaryDirectory() as t:
        t = Path(t)
        e3, e2c = _world()
        _dump(t / "e2c", e2c)
        part = {k: dict(v) for k, v in e3.items()}
        del part["E3-A"][3104]
        _dump(t / "e3", part)
        pre = t / "p.md"
        pre.write_text("**STATUS: DRAFT**\n")
        reads = t / "reads.jsonl"
        with _raises(R.Refused, match="not FROZEN"):
            E.read(t / "e3", t / "e2c", pre, reads)
        pre.write_text("**STATUS: FROZEN 2026-12-16**\n")
        with _raises(R.Refused, match="not home"):
            E.read(t / "e3", t / "e2c", pre, reads)
        assert not reads.exists()                    # the once is untouched
        _dump(t / "e3", e3)
        assert E.read(t / "e3", t / "e2c", pre, reads)["credited"]
        with _raises(R.Refused, match="already read once"):
            E.read(t / "e3", t / "e2c", pre, reads)


def test_real_prereg_refuses_not_home():
    """Today (12-16) no E3 unit is home: the real read must refuse without burning the once."""
    if E.READS.exists() or not E.E2C_CELLS.exists():
        return   # E3 already read, or e2c cells not on this box
    with tempfile.TemporaryDirectory() as t:
        if (E.E3_CELLS.exists() and len(list(E.E3_CELLS.glob("s2_*.json"))) >= 16):
            return   # E3 cells home
        with _raises(R.Refused, match="not home"):
            E.read(reads=Path(t) / "r.jsonl")


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f()
    print("ALL PASS")
