"""J52 forge r3 DRAFT (experiments/forge/drafts/r3_spec.json): rung M's arms.

Planted: (1) the base is J32's B20-bins16 cell EXACTLY (1M, K1's 50k..950k)
and equals the spec's base_settings; (2) every arm differs from the base in
exactly the keys the spec names, with the spec's values, and each arm's change
is r2's rung-S change for the same id (the arm that climbed is the arm that
runs); (3) the 50 cells are the spec's (4 arms x 1461-1470 + the lr-0 twin on
every seed), 17 units, every unit mixes arms; (4) run_pilot_cell forwards P2's
life_reset_every, P6's ent_coef and C5's knobs to run_b; (5) older dicts
untouched. Each check is a function that returns the list of problems, so the
mutants at the end can show a wrong dict is caught."""
import copy
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from experiments import pilot_b2 as p

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DRAFT = os.path.join(ROOT, "experiments/forge/drafts/r3_spec.json")
FROZEN = os.path.join(ROOT, "experiments/forge/rounds/r3/spec.json")


def _spec():
    return json.load(open(FROZEN if os.path.exists(FROZEN) else DRAFT))


def _diff(a, b):
    return {k for k in set(a) | set(b) if a.get(k, "<none>") != b.get(k, "<none>")}


def arm_problems(arms, spec) -> list:
    bad = []
    base = arms["R3-BK1"]
    if _diff(base, p.PILOT_B20_ARMS["B20-bins16"]):
        bad.append("base is not J32's B20-bins16 cell exactly")
    bs = spec["base_settings"]
    if base.get("param_resets") != bs["param_resets"]:
        bad.append("base resets != spec base_settings")
    if (base.get("ent_coef"), base.get("terminal_obs")) != ("auto", "dying"):
        bad.append("base temperature / terminal_obs")
    if (base.get("eye"), base.get("paint")) != ("bins16", "kind") or base.get("blind"):
        bad.append("base eye")
    for k in ("eye_blackout", "relocate_after_meal", "hindsight", "handed"):
        if k in base:
            bad.append(f"base carries {k}")
    cand = {c["id"]: c["settings"] for c in spec["candidates"]}
    want = {"R3-BK1-lr0": ({"lr"}, {"lr": 0.0}),
            "R3-P6": ({"ent_coef"}, cand["P6"]),
            "R3-C5": (set(cand["C5"]), cand["C5"]),
            "R3-P2": ({"param_resets", "life_reset_every"}, {"life_reset_every": 50_000})}
    for a, (keys, vals) in want.items():
        if _diff(arms[a], base) != keys:
            bad.append(f"{a} changes {sorted(_diff(arms[a], base))}, not {sorted(keys)}")
        for k, v in vals.items():
            if arms[a].get(k) != v:
                bad.append(f"{a}[{k}] = {arms[a].get(k)!r}, spec {v!r}")
    if "param_resets" in arms["R3-P2"]:
        bad.append("P2 carries param_resets (two reset arms)")
    marks = cand["P2"]["reset_marks"]
    every = arms["R3-P2"].get("life_reset_every") or 1
    if list(range(every, p.R3_T, every)) != marks:
        bad.append("P2's marks != spec reset_marks")
    # the same change as r2's rung-S arm of the same id
    r2b = p.PILOT_R2_ARMS["R2-BK1"]
    for i in ("P2", "P6", "C5", "BK1-lr0"):
        d2 = {k: p.PILOT_R2_ARMS["R2-" + i].get(k) for k in _diff(p.PILOT_R2_ARMS["R2-" + i], r2b)}
        d3 = {k: arms["R3-" + i].get(k) for k in _diff(arms["R3-" + i], base)}
        if d2 != d3:
            bad.append(f"{i}: r3 change {d3} != r2 change {d2}")
    return bad


def cell_problems(cells, spec) -> list:
    bad = []
    M = spec["rungs"]["M"]
    if p.R3_T != M["decisions"] or list(p.R3_SEEDS) != M["seeds"]:
        bad.append("T / seeds != spec rung M")
    if len(cells) != M["cells"] or len(set(cells)) != len(cells):
        bad.append(f"{len(cells)} cells, spec {M['cells']}")
    arms = {"R3-" + x.replace("B+K1", "BK1") for x in M["arms"]} | {"R3-BK1-lr0"}
    if {a for a, _ in cells} != arms:
        bad.append("arms != spec")
    for a in arms:
        want = M["twin"]["B+K1-lr0"] if a == "R3-BK1-lr0" else M["seeds"]
        if sorted(s for b, s in cells if b == a) != want:
            bad.append(f"{a} seeds")
    units = [cells[j:j + 3] for j in range(0, len(cells), 3)]
    if len(units) != spec["budget"]["units_M"]:
        bad.append(f"{len(units)} units, spec {spec['budget']['units_M']}")
    for u in units:
        if len({a for a, _ in u}) != len(u):
            bad.append(f"unit repeats an arm: {u}")
    return bad


def test_arms_are_the_spec():
    assert arm_problems(p.PILOT_R3_ARMS, _spec()) == []


def test_cells_are_the_spec_and_units_mix_arms():
    assert cell_problems(p.r3_cells(), _spec()) == []
    assert all(p.arm_cfg(a) is p.PILOT_R3_ARMS[a] for a, _ in p.r3_cells())


def _captured(arm):
    import experiments.pilot_b as pb
    got = {}

    def fake_run_b(seed, T, **kw):
        got.update(kw)
        return {"lives": []}
    old = pb.run_b, p.pilot_world
    pb.run_b, p.pilot_world = fake_run_b, (lambda *a, **k: (lambda s: None))
    try:
        p.run_pilot_cell(arm, 1461, False, T=10)
    finally:
        pb.run_b, p.pilot_world = old
    return got


def test_run_pilot_cell_forwards_each_change():
    kw = _captured("R3-P2")
    assert kw["life_reset_every"] == 50_000 and "param_resets" not in kw
    assert kw["ent_coef"] == "auto"
    assert _captured("R3-P6")["ent_coef"] == 0.1
    kw = _captured("R3-C5")
    assert (kw["lr"], kw["batch_size"], kw["tau"], kw["learning_starts"]) == \
        (0.000426691, 256, 0.00367271, 2500)
    kw = _captured("R3-BK1")
    assert kw["param_resets"] == list(range(50_000, 1_000_000, 50_000))
    assert "life_reset_every" not in kw and "lr" not in kw
    assert _captured("R3-BK1-lr0")["lr"] == 0.0


def test_older_dicts_untouched():
    assert p.PILOT_B20_ARMS["B20-bins16"]["param_resets"] == list(range(50_000, 1_000_000, 50_000))
    assert p.PILOT_R2_ARMS["R2-BK1"]["param_resets"] == [50_000, 100_000, 150_000, 200_000, 250_000]
    for d in (p.PILOT_B20_ARMS, p.PILOT_ER_ARMS, p.PILOT_S2_ARMS, p.J24K1_ARMS):
        for c in d.values():
            assert "life_reset_every" not in c


def test_mutants_are_caught():
    spec = _spec()
    muts = []
    m = copy.deepcopy(p.PILOT_R3_ARMS); m["R3-BK1"]["param_resets"] = list(p.R2_RESETS)
    muts.append(("base cut to r2's 300k resets", m))
    m = copy.deepcopy(p.PILOT_R3_ARMS); m["R3-P6"]["ent_coef"] = 0.2
    muts.append(("P6 wrong temperature", m))
    m = copy.deepcopy(p.PILOT_R3_ARMS); m["R3-P2"]["param_resets"] = list(p.B20_RESETS)
    muts.append(("P2 keeps K1's clock too", m))
    m = copy.deepcopy(p.PILOT_R3_ARMS); m["R3-C5"]["terminal_obs"] = None
    muts.append(("C5 drifts off the base world", m))
    m = copy.deepcopy(p.PILOT_R3_ARMS); m["R3-P2"]["life_reset_every"] = 100_000
    muts.append(("P2 at another period", m))
    for name, arms in muts:
        assert arm_problems(arms, spec), "MUTANT NOT CAUGHT: " + name
    c = p.r3_cells()
    for name, cells in (("twin on 5 seeds only", [x for x in c if not (x[0] == "R3-BK1-lr0" and x[1] > 1465)]),
                        ("arm-major order", sorted(c)),
                        ("a seed dropped", [x for x in c if x[1] != 1470])):
        assert cell_problems(cells, spec), "MUTANT NOT CAUGHT: " + name


if __name__ == "__main__":
    n = 0
    for k, f in list(globals().items()):
        if k.startswith("test_") and callable(f):
            f(); print("PASS", k); n += 1
    print(f"ALL PASS ({n})")
