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


def test_bmem_half_sensitivity_ruling_209():
    """Ruling 209: units 1/2 (3001-3006) COUNT; the read also prints the same
    statistic without them, labelled "sensitivity, decides nothing". Planted:
    B-mem ahead ONLY on 3001-3006 -> the read says BMEM_AHEAD (they count), the
    sensitivity over 3007-3010 says NOT_DISTINGUISHED and moves nothing.
    Mutants: the sensitivity deciding (verdict read from it), and an empty
    left-out list (n 10), are caught."""
    c = cells(b=20, bmem=20); del c["A"]
    for s in range(3001, 3007):
        c["B-mem"][s]["late_meals_per_life"] = 60.0
    r = R.judge_bmem_half(c, 1)
    assert r["comparison"] == "BMEM_AHEAD" and r["n"] == 10, r
    sn = r["sensitivity"]
    assert sn["label"] == "sensitivity, decides nothing" and sn["left_out"] == list(range(3001, 3007))
    assert sn["seeds"] == list(range(3007, 3011)) and sn["n"] == 4
    assert sn["comparison_if_it_decided"] == "NOT_DISTINGUISHED" and abs(sn["diff"]) < 1e-9
    assert "comparison" not in sn and "verdict" not in sn
    # the reverse: B-mem behind only on 3001-3006 -> sensitivity sees no gap, read sees B ahead
    c2 = cells(b=20, bmem=20); del c2["A"]
    for s in range(3001, 3007):
        c2["B-mem"][s]["late_meals_per_life"] = 11.0
    r2 = R.judge_bmem_half(c2, 1)
    assert r2["comparison"] == "B_AHEAD" and r2["sensitivity"]["comparison_if_it_decided"] == "NOT_DISTINGUISHED"
    mp = _MP()
    try:
        mp.setattr(R, "RULED_209_SEEDS", ())
        assert R.judge_bmem_half(c, 1)["sensitivity"]["n"] == 10      # mutant: nothing left out
    finally:
        mp.undo()
    # mutant: a reader that let the sensitivity decide would flip the planted read
    assert r["comparison"] != sn["comparison_if_it_decided"]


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
    # the real prereg froze B's arms ONLY (ruling 185): the A-vs-B read must refuse it
    assert R.prereg_frozen() is True and R.a_frozen() is False
    bonly = tmp_path / "b.md"
    bonly.write_text("**STATUS: FROZEN — B's ARMS ONLY — sitting 12-06.**\n")
    with pytest.raises(R.Refused, match="B's arms only"):
        R.read(raw, 2, prereg=bonly, reads=tmp_path / "r2.jsonl")
    assert not (tmp_path / "r2.jsonl").exists()   # nothing written on refusal
    bonly.write_text(bonly.read_text() + "**STATUS-A: DRAFT**\n")
    with pytest.raises(R.Refused, match="B's arms only"):
        R.read(raw, 2, prereg=bonly, reads=tmp_path / "r2.jsonl")
    bonly.write_text(bonly.read_text().replace("STATUS-A: DRAFT", "STATUS-A: FROZEN 2026-12-12"))
    assert R.read(raw, 2, prereg=bonly, reads=tmp_path / "r2.jsonl")["verdict"] == "A_AHEAD"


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
    import inspect
    assert inspect.signature(R.read_b_half).parameters["reads"].default is None
    assert R.READS.name == "reads.jsonl"


def _not_whole(c, arm, seed, relaunched=True):
    c[arm][seed] = {"arm": arm, "seed": seed, "complete": False}
    if relaunched:
        c[arm][seed]["relaunch_of"] = 1
    return c


def test_void_by_name():
    """J31 branch: a cell not whole after its ONE relaunch is VOID by name and
    the read says n. Only an existing, not-whole, relaunched cell voids."""
    c = _not_whole(cells(b=20, floor=5.0, spread=0), "B", 3003); del c["A"]
    with pytest.raises(R.Refused, match="whole"):        # unvoided: still refused
        R.judge_b_half(c, 1)
    r = R.judge_b_half(c, 1, void=[("B", 3003)])
    assert r["n"] == 9 and r["eats"] == "9/9" and r["void"] == ["B:3003"]
    assert 3003 not in r["per_run"] and r["n_floor"] == 5
    with pytest.raises(R.Refused, match="whole run is never voided"):
        c2 = cells(); del c2["A"]; R.judge_b_half(c2, 1, void=[("B", 3003)])
    with pytest.raises(R.Refused, match="absent"):
        R.judge_b_half(cells(drop=("B", 3003)), 1, void=[("B", 3003)])
    with pytest.raises(R.Refused, match="relaunch"):     # no relaunch yet -> no void
        c3 = _not_whole(cells(), "B", 3003, relaunched=False)
        R.judge_b_half(c3, 1, void=[("B", 3003)])
    with pytest.raises(R.Refused, match="not in look"):  # 3015 is not in look 1
        R.judge_b_half(_not_whole(cells(), "B", 3015), 1, void=[("B", 3015)])
    with pytest.raises(R.Refused, match="not read here"):
        R.judge_b_half(_not_whole(cells(), "A", 3003), 1, void=[("A", 3003)])
    # a floor seed voided: the bar comes from the 4 left
    c = _not_whole(cells(b=20, floor=5.0, spread=0), "F-blind", 3003)
    c["F-blind"][3001]["late_meals_per_life"] = 9.0      # floor left 9,5,5,5 -> θ 12
    r = R.judge_b_half(c, 1, void=[("F-blind", 3003)])
    assert r["n_floor"] == 4 and r["theta_late"] == 12.0 and r["n"] == 10
    c = _not_whole(_not_whole(cells(), "F-blind", 3003), "F-blind", 3004)
    with pytest.raises(R.Refused, match="floor seeds left"):
        R.judge_b_half(c, 1, void=[("F-blind", 3003), ("F-blind", 3004)])
    with pytest.raises(R.Refused, match="sitting"):      # the A-vs-B read takes no void
        R.judge(_not_whole(cells(), "B", 3003), 1, void=[("B", 3003)])
    # through the files: the read records n and the void
    tmp = Path(tempfile.mkdtemp()); raw = tmp / "raw"; raw.mkdir()
    for arm, runs in _not_whole(cells(b=20), "B", 3004).items():
        if arm != "A":
            for s, d in runs.items():
                (raw / f"s2_{arm}_s{s}.json").write_text(json.dumps(d))
    frozen = tmp / "f.md"; frozen.write_text("**STATUS: FROZEN 2026-12-06**\n")
    bh = tmp / "reads_b_half.jsonl"
    with pytest.raises(R.Refused, match="whole"):
        R.read_b_half(raw, 1, prereg=frozen, reads=bh)
    assert not bh.exists()                               # a refusal spends no look
    r = R.read_b_half(raw, 1, prereg=frozen, reads=bh, void=[("B", 3004)])
    assert json.loads(bh.read_text())["n"] == 9 == r["n"]


def test_void_mutants():
    mp = _MP()
    # m5: the void check skipped -> a whole run could be voided (cherry-picking a seed)
    mp.setattr(R, "_check_void", lambda cells, look, void, main: {(a, int(s)) for a, s in void})
    c = cells(); del c["A"]
    assert R.judge_b_half(c, 1, void=[("B", 3003)])["n"] == 9   # the mutant lets it through
    mp.undo()
    with pytest.raises(R.Refused):
        R.judge_b_half(c, 1, void=[("B", 3003)])
    # m6: MIN_FLOOR lowered -> a bar from 3 floor seeds would be read
    c = _not_whole(_not_whole(cells(), "F-blind", 3003), "F-blind", 3004); del c["A"]
    mp.setattr(R, "MIN_FLOOR", 3)
    assert R.judge_b_half(c, 1, void=[("F-blind", 3003), ("F-blind", 3004)])["n_floor"] == 3
    mp.undo()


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


def test_cell_must_be_a_stage2_run_and_name_its_file():
    """J31 12-07 rehearsal on the REAL export schema: the reader trusted
    `complete` alone, so a whole smoke cell (T 576) or a cell copied under
    another seed's name would have been judged. Each fault refused by name;
    the honest cell (T 1,000,000, fields == file) still reads."""
    c = cells(b=20, floor=5.0, spread=0); del c["A"]
    for arm, runs in c.items():
        for s, r in runs.items():
            r.update(T=R.S2_T, arm=arm, seed=s)
    assert R.judge_b_half(c, 1)["verdict"] == "B_HALF"          # control: honest reads
    c["B"][3007]["T"] = 576
    with pytest.raises(R.Refused, match=r"not 1,000,000 decisions \[3007\]"):
        R.judge_b_half(c, 1)
    c["B"][3007]["T"] = R.S2_T
    c["F-blind"][3002]["T"] = 500_000
    with pytest.raises(R.Refused, match=r"F-blind: runs not 1,000,000"):
        R.judge_b_half(c, 1)
    c["F-blind"][3002]["T"] = R.S2_T
    d = Path(tempfile.mkdtemp())
    for arm, runs in c.items():
        for s, r in runs.items():
            (d / f"s2_{arm}_s{s}.json").write_text(json.dumps(r))
    assert R.judge_b_half(R.load(d), 1)["verdict"] == "B_HALF"   # control via files
    f = d / "s2_B_s3008.json"; r = json.loads(f.read_text())
    f.write_text(json.dumps({**r, "seed": 3004}))
    with pytest.raises(R.Refused, match="cell says seed 3004, file says 3008"):
        R.load(d)
    f.write_text(json.dumps({**r, "arm": "F-blind"}))
    with pytest.raises(R.Refused, match="cell says arm 'F-blind', file says 'B'"):
        R.load(d)


def test_bmem_half():
    """B-mem's half (J48 (3)): planted each way, paired seeds, same bar as B's
    half, its own stamp and reads file; mutants caught."""
    c = cells(b=20, bmem=30, floor=5.0); del c["A"]
    r = R.judge_bmem_half(c, 1)
    assert r["verdict"] == "BMEM_HALF" and r["comparison"] == "BMEM_AHEAD" and r["p"] < R.ALPHA
    assert r["seat"] is None and r["n"] == 10 and r["eats"] == {"B-mem": "10/10", "B": "10/10"}
    assert r["theta_late"] == R.judge_b_half(c, 1)["theta_late"] == 10.0   # one bar
    assert R.judge_bmem_half(cells(b=20, bmem=12), 1)["comparison"] == "B_AHEAD"
    r = R.judge_bmem_half(cells(b=20, bmem=20), 1)
    assert r["comparison"] == "NOT_DISTINGUISHED" and r["p"] > 0.5
    # paired: look 1 reads seeds 3001-3010 of BOTH arms; B's look-2 seeds cannot move it
    c = cells(b=20, bmem=20)
    for s in S[10:]:
        c["B"][s]["late_meals_per_life"] = 0.0
    assert R.judge_bmem_half(c, 1)["comparison"] == "NOT_DISTINGUISHED"
    assert R.judge_bmem_half(cells(b=20, bmem=20, drop=("B-mem", 3021)), 1)["n"] == 10
    with pytest.raises(R.Refused, match="B-mem: missing"):
        R.judge_bmem_half(cells(bmem=20, drop=("B-mem", 3004)), 1)
    with pytest.raises(R.Refused, match="absent"):
        R.judge_bmem_half(cells(), 1)
    c = cells(bmem=20); c["B-mem"][3002]["complete"] = False
    with pytest.raises(R.Refused, match="not whole"):
        R.judge_bmem_half(c, 1)
    c = cells(bmem=20); c["B-mem"][3002]["T"] = 576
    with pytest.raises(R.Refused, match="1,000,000"):
        R.judge_bmem_half(c, 1)
    assert R.judge_bmem_half(cells(bmem=20, floor_hi=2), 1)["verdict"] == "VOID"
    # void: B-mem only, after its ONE relaunch; B's same seed drops too (equal, paired n)
    c = _not_whole(cells(b=20, bmem=20), "B-mem", 3003)
    r = R.judge_bmem_half(c, 1, void=[("B-mem", 3003)])
    assert r["n"] == 10 - 1 and 3003 not in r["per_run_B"] and r["void"] == ["B-mem:3003"]
    with pytest.raises(R.Refused, match="only B-mem seeds"):
        R.judge_bmem_half(_not_whole(cells(bmem=20), "B", 3003), 1, void=[("B", 3003)])
    with pytest.raises(R.Refused, match="relaunch"):
        R.judge_bmem_half(_not_whole(cells(bmem=20), "B-mem", 3003, relaunched=False), 1,
                          void=[("B-mem", 3003)])
    # files: two dirs, each gives only its own arms; stamp; once a look
    tmp = Path(tempfile.mkdtemp()); dm = tmp / "m"; db = tmp / "b"; dm.mkdir(); db.mkdir()
    c = cells(b=20, bmem=30)
    for s, d in c["B-mem"].items():
        (dm / f"s2_B-mem_s{s}.json").write_text(json.dumps(d))
    (dm / "s2_B_s3001.json").write_text(json.dumps({**c["B"][3001], "late_meals_per_life": 99.0}))
    for arm in ("B", "F-blind"):
        for s, d in c[arm].items():
            (db / f"s2_{arm}_s{s}.json").write_text(json.dumps(d))
    (db / "s2_B-mem_s3001.json").write_text(json.dumps({**c["B-mem"][3001], "complete": False}))
    bonly = tmp / "b.md"; bonly.write_text("**STATUS: FROZEN — B's ARMS ONLY — 12-06.**\n")
    rd = tmp / "r.jsonl"
    with pytest.raises(R.Refused, match="STATUS-BMEM"):
        R.read_bmem_half(dm, db, 1, prereg=bonly, reads=rd)
    bonly.write_text(bonly.read_text() + "**STATUS-BMEM: DRAFT**\n")
    with pytest.raises(R.Refused, match="STATUS-BMEM"):
        R.read_bmem_half(dm, db, 1, prereg=bonly, reads=rd)
    assert not rd.exists()
    bm = tmp / "m.md"; bm.write_text("**STATUS: DRAFT**\n**STATUS-BMEM: FROZEN 12-09**\n")
    with pytest.raises(R.Refused, match="STATUS-BMEM"):     # B's arms must be frozen too
        R.read_bmem_half(dm, db, 1, prereg=bm, reads=rd)
    fz = tmp / "f.md"
    fz.write_text("**STATUS: FROZEN — B's ARMS ONLY.**\n**STATUS-BMEM: FROZEN — 12-09.**\n")
    r = R.read_bmem_half(dm, db, 1, prereg=fz, reads=rd)
    assert r["comparison"] == "BMEM_AHEAD" and r["per_run_B"][3001] == 19.0   # stray B ignored
    with pytest.raises(R.Refused, match="already read"):
        R.read_bmem_half(dm, db, 1, prereg=fz, reads=rd)
    assert R.bmem_frozen() is True                       # the real prereg carries ruling 198
    assert R.BMEM_READS != R.READS and R.BMEM_READS.name != "reads_b_half.jsonl"
    # mutants: the comparison reading B's look-2 seeds, a bar from B-mem, B's stamp alone
    mp = _MP()
    try:
        mp.setattr(R, "LOOK_SEEDS", {1: S[10:20], 2: S})
        c = cells(b=20, bmem=20)
        for s in S[10:]:
            c["B"][s]["late_meals_per_life"] = 0.0
        assert R.judge_bmem_half(c, 1)["comparison"] == "BMEM_AHEAD"   # mutant moves it
    finally:
        mp.undo()
    try:
        mp.setattr(R, "FLOOR", ("B-mem",))
        assert R.judge_bmem_half(cells(b=20, bmem=30), 1)["verdict"] == "VOID"  # mutant bar
    finally:
        mp.undo()
    assert R.judge_bmem_half(cells(b=20, bmem=30), 1)["verdict"] == "BMEM_HALF"
    try:
        mp.setattr(R, "_check", lambda *a, **k: None)          # mutant: no whole-run check
        c = cells(bmem=20); c["B-mem"][3002]["complete"] = False
        assert R.judge_bmem_half(c, 1)["verdict"] == "BMEM_HALF"
    finally:
        mp.undo()
    try:
        mp.setattr(R, "bmem_frozen", R.prereg_frozen)
        assert R.bmem_frozen(bonly) is True                  # mutant would read on B's stamp
    finally:
        mp.undo()
    assert R.bmem_frozen(bonly) is False


if __name__ == "__main__":
    for k, v in list(globals().items()):
        if k.startswith("test_"):
            v()
            print("ok", k)
    print("ALL PASS")
