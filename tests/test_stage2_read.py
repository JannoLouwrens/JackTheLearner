"""stage2_read on synthetic cells only: planted cases each way + mutants caught."""
import contextlib
import json
import re
import tempfile
from pathlib import Path

from experiments import stage2_read as R

S = R.ALL_SEEDS


class _Raises:
    def __init__(self, exc, match=None):
        self.exc, self.match = exc, match

    def __enter__(self):
        return self

    def __exit__(self, et, ev, tb):
        assert et is not None and issubclass(et, self.exc), f"did not raise {self.exc}"
        assert self.match is None or re.search(self.match, str(ev)), str(ev)
        return True


class _MP:
    def __init__(self):
        self.saved = []

    def setattr(self, obj, name, val):
        self.saved.append((obj, name, getattr(obj, name)))
        setattr(obj, name, val)

    def undo(self):
        while self.saved:
            o, n, v = self.saved.pop()
            setattr(o, n, v)


class pytest:
    raises = _Raises


def cells(a=20.0, b=20.0, bmem=None, floor=5.0, spread=1.0, floor_hi=0, drop=None):
    def arm(mu):
        return {s: {"late_meals_per_life": mu + spread * ((i % 5) - 2) / 2,
                    "best_window_meals_per_life": mu + 1, "late_lives": 50,
                    "complete": True} for i, s in enumerate(S)}
    c = {"A": arm(a), "B": arm(b), "F-blind": {
        s: {"late_meals_per_life": floor, "complete": True} for s in R.FLOOR_SEEDS}}
    if bmem is not None:
        c["B-mem"] = arm(bmem)
    for s in R.FLOOR_SEEDS[:floor_hi]:
        c["F-blind"][s]["late_meals_per_life"] = 100.0
    if drop:
        del c[drop[0]][drop[1]]
    return c


def test_planted_each_way():
    assert R.judge(cells(a=30, b=20), 2)["verdict"] == "A_AHEAD"
    assert R.judge(cells(a=20, b=30), 2)["verdict"] == "B_AHEAD"
    assert R.judge(cells(a=20, b=20), 2)["verdict"] == "NOT_DISTINGUISHED"
    assert R.judge(cells(a=1, b=1), 1)["verdict"] == "FUTILE"
    assert R.judge(cells(a=1, b=1), 2)["verdict"] == "NEITHER_EATS"
    assert R.judge(cells(floor_hi=2), 2)["verdict"] == "VOID"
    r = R.judge(cells(floor_hi=1), 2)          # one floor run eating is allowed
    assert r["verdict"] != "VOID" and r["floor_eats"] == 1
    r = R.judge(cells(a=30, b=20, bmem=20), 2)
    assert r["seat"] is None and "perm_Bmem_vs_B" in r["beside"]


def test_bar_from_floor_and_reached_and_lost():
    c = cells(a=20, b=8, floor=5.0, spread=0)   # θ = 10: B late 8 never eats
    r = R.judge(c, 2)
    assert r["theta_late"] == 10.0 and r["eats"]["B"] == "0/21"
    for s in S:                                  # best window 12 > θ, late 8 <= θ
        c["B"][s]["best_window_meals_per_life"] = 12.0
    assert len(R.judge(c, 2)["reached_and_lost"]["B"]) == 21


def test_refusals():
    with pytest.raises(R.Refused, match="outside"):
        c = cells(); c["A"][4001] = c["A"][3001]; R.judge(c, 2)
    with pytest.raises(R.Refused, match="missing"):
        R.judge(cells(drop=("B", 3021)), 2)
    R.judge(cells(drop=("B", 3021)), 1)         # look 1 does not need 3021
    with pytest.raises(R.Refused, match="absent"):
        c = cells(); del c["A"]; R.judge(c, 2)
    with pytest.raises(R.Refused, match="whole"):
        c = cells(); c["A"][3002]["complete"] = False; R.judge(c, 2)
    with pytest.raises(R.Refused, match="floor"):
        R.judge(cells(drop=("F-blind", 3001)), 2)
    with pytest.raises(R.Refused, match="S21"):   # nan never reaches the test as a value
        c = cells(a=30, b=20); c["B"][3003]["late_meals_per_life"] = float("nan"); R.judge(c, 2)
    with pytest.raises(R.Refused, match="S21"):
        c = cells(); c["F-blind"][3002]["late_meals_per_life"] = float("nan"); R.judge(c, 2)


def test_read_refuses_draft_and_second_read():
    tmp_path = Path(tempfile.mkdtemp())
    raw = tmp_path / "raw"; raw.mkdir()
    for arm, runs in cells(a=30, b=20).items():
        for s, d in runs.items():
            (raw / f"s2_{arm}_s{s}.json").write_text(json.dumps(d))
    draft = tmp_path / "d.md"; draft.write_text("**STATUS: DRAFT**\n")
    frozen = tmp_path / "f.md"; frozen.write_text("**STATUS: FROZEN 2026-12-04**\n")
    reads = tmp_path / "reads.jsonl"
    with pytest.raises(R.Refused, match="FROZEN"):
        R.read(raw, 2, prereg=draft, reads=reads)
    assert R.read(raw, 2, prereg=frozen, reads=reads)["verdict"] == "A_AHEAD"
    with pytest.raises(R.Refused, match="already read"):
        R.read(raw, 2, prereg=frozen, reads=reads)
    assert R.read(raw, 1, prereg=frozen, reads=reads)["look"] == 1
    assert R.prereg_frozen() is False           # the real draft stays unjudged


def test_b_half():
    """B's half alone (J31 Read): same bar and checks as the full read, no
    A needed, no test run, its own reads file — the A-vs-B look stays unread."""
    c = cells(b=20, floor=5.0, spread=0); del c["A"]
    r = R.judge_b_half(c, 1)
    assert r["verdict"] == "B_HALF" and r["eats"] == "10/10" and r["theta_late"] == 10.0
    assert r["seat"] is None and r["test"] is None and "p" not in r
    c2 = cells(a=20, b=20, floor=5.0, spread=0)      # same cells -> same bar as judge
    assert R.judge(c2, 1)["theta_late"] == R.judge_b_half(c2, 1)["theta_late"]
    c = cells(b=8, floor=5.0, spread=0); del c["A"]
    for s in S:
        c["B"][s]["best_window_meals_per_life"] = 12.0
    r = R.judge_b_half(c, 2)
    assert r["eats"] == "0/21" and len(r["reached_and_lost"]) == 21
    c = cells(floor_hi=2); del c["A"]
    assert R.judge_b_half(c, 1)["verdict"] == "VOID"
    with pytest.raises(R.Refused, match="missing"):
        R.judge_b_half(cells(drop=("B", 3005)), 1)
    R.judge_b_half(cells(drop=("B", 3021)), 1)       # look 1 does not need 3021
    with pytest.raises(R.Refused, match="floor"):
        R.judge_b_half(cells(drop=("F-blind", 3001)), 1)
    with pytest.raises(R.Refused, match="S21"):
        c = cells(); c["B"][3003]["late_meals_per_life"] = float("nan"); R.judge_b_half(c, 1)
    c = cells(); c["A"][3002]["complete"] = False       # A's cells are not its business
    R.judge_b_half(c, 1)
    tmp = Path(tempfile.mkdtemp()); raw = tmp / "raw"; raw.mkdir()
    for arm, runs in cells(b=20).items():
        if arm != "A":
            for s, d in runs.items():
                (raw / f"s2_{arm}_s{s}.json").write_text(json.dumps(d))
    frozen = tmp / "f.md"; frozen.write_text("**STATUS: FROZEN 2026-12-06**\n")
    bh = tmp / "reads_b_half.jsonl"
    assert R.read_b_half(raw, 1, prereg=frozen, reads=bh)["verdict"] == "B_HALF"
    with pytest.raises(R.Refused, match="already read"):
        R.read_b_half(raw, 1, prereg=frozen, reads=bh)
    assert not (tmp / "reads.jsonl").exists()
    with pytest.raises(R.Refused, match="absent"):   # the full read still refuses without A
        R.read(raw, 1, prereg=frozen, reads=tmp / "reads.jsonl")
    assert R.read_b_half.__defaults__[-1] is None and R.READS.name == "reads.jsonl"


def test_mutants_caught():
    monkeypatch = _MP()
    # m1: bar at 1x the floor -> runs between 1x and 2x would count as eating
    base = R.judge(cells(a=8, b=8, floor=5.0, spread=0), 1)["verdict"]
    monkeypatch.setattr(R, "BAR_MULT", 1.0)
    assert R.judge(cells(a=8, b=8, floor=5.0, spread=0), 1)["verdict"] != base == "FUTILE"
    monkeypatch.undo()
    # m2: alpha loosened to 0.05 -> a planted p in (0.025, 0.05) would seat A
    c = cells(a=21.0, b=20, spread=2.0)
    p = R.judge(c, 2)
    assert 0.025 <= p["p"] < 0.05 and p["verdict"] == "NOT_DISTINGUISHED"
    monkeypatch.setattr(R, "ALPHA", 0.05)
    assert R.judge(c, 2)["verdict"] == "A_AHEAD"
    monkeypatch.undo()
    # m3: look 1 widened to all 21 -> a look-1 read with 3021 missing would refuse
    monkeypatch.setattr(R, "LOOK_SEEDS", {1: S, 2: S})
    with pytest.raises(R.Refused):
        R.judge(cells(drop=("B", 3021)), 1)
    monkeypatch.undo()
    # m4: the seat must never be set by the eating race alone (ruling 137)
    assert R.judge(cells(a=30, b=20), 2)["seat"] is None


def test_unequal_n_only_under_welch():
    """A's n cut below B's (S2): refused unless the frozen test is Welch."""
    mp = _MP()
    a5 = {1: S[:5], 2: S[:5]}
    mp.setattr(R, "A_LOOK_SEEDS", a5)
    for t in ("perm", "welch_perm"):
        mp.setattr(R, "PRIMARY_TEST", t)
        with pytest.raises(R.Refused, match="unequal n"):
            R.judge(cells(a=30, b=20), 2)
    mp.setattr(R, "PRIMARY_TEST", "welch")
    r = R.judge(cells(a=30, b=20), 2)
    assert r["verdict"] == "A_AHEAD" and r["n_A"] == 5 and r["eats"]["A"] == "5/5"
    assert R.judge(cells(a=20, b=20), 2)["verdict"] == "NOT_DISTINGUISHED"
    c = cells(a=30, b=20)
    for s in S[5:]:
        del c["A"][s]                            # A only needs its own 5 seeds
    assert R.judge(c, 2)["verdict"] == "A_AHEAD"
    with pytest.raises(R.Refused, match="missing"):
        del c["A"][S[0]]; R.judge(c, 2)
    mp.undo()
    with pytest.raises(R.Refused, match="missing"):   # default still needs all 21 of A
        R.judge(c, 2)


def test_type_i_known_answer():
    """§8's known answer: at 5 v 21 sd 3:1 the built permutation over-rejects,
    Welch holds. A reader is trusted at unequal n only after this shows."""
    assert R.type_i(5, 21, 3.0, "welch", sims=2000) <= 0.04
    assert R.type_i(5, 21, 3.0, "perm", sims=300) >= 0.08
    assert R.type_i(21, 21, 1.0, "welch", sims=2000) <= 0.04


if __name__ == "__main__":
    for k, v in list(globals().items()):
        if k.startswith("test_"):
            v()
            print("ok", k)
    print("ALL PASS")
