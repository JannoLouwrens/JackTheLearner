"""J64 forge r4 DRAFT (experiments/forge/rounds/r4/spec.json): rung S's arms.

Planted: (1) the base is r3's base cell cut to 500k (the first half of its reset
schedule, nothing else) and equals the spec's base_settings; (2) every arm
differs from the base in exactly the keys the spec names, with its values, and
that change is the one already raced under the same name (P6, C5, twin: r3;
K1-R: J55's K1B-R), without J55's dark eye; (3) the cells are the spec's minus
the arms named NOT BUILT, every 3-cell unit mixes arms, the twin is on every
seed; a FROZEN spec may name no unbuilt arm; (4) run_pilot_cell forwards each
change to run_b; (5) older dicts untouched. Checks return the list of problems,
so the mutants show a wrong dict is caught."""
import copy
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from experiments import pilot_b2 as p

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SPEC = os.path.join(ROOT, "experiments/forge/rounds/r4/spec.json")
NAME = {"B+K1": "R4-BK1", "B+K1-lr0": "R4-BK1-lr0", "P6": "R4-P6", "K1-R": "R4-K1R", "C5": "R4-C5"}


def _spec():
    return json.load(open(SPEC))


def _change(arm, base):
    return {k: arm.get(k, "<none>") for k in set(arm) | set(base)
            if arm.get(k, "<none>") != base.get(k, "<none>")}


def arm_problems(arms, spec) -> list:
    bad = []
    base, r3 = arms["R4-BK1"], p.PILOT_R3_ARMS["R3-BK1"]
    if set(arms) != set(NAME.values()):
        bad.append(f"arms {sorted(arms)}")
    if set(_change(base, r3)) != {"param_resets"}:
        bad.append(f"base differs from r3's in {sorted(_change(base, r3))}")
    if base["param_resets"] != [m for m in r3["param_resets"] if m < p.R4_T]:
        bad.append("base resets are not r3's first half")
    bs = spec["base_settings"]
    if base["param_resets"] != bs["param_resets"]:
        bad.append("base resets != spec base_settings")
    if (base.get("ent_coef"), base.get("terminal_obs")) != ("auto", "dying"):
        bad.append("base temperature / terminal_obs")
    if (base.get("eye"), base.get("paint")) != ("bins16", "kind") or base.get("blind"):
        bad.append("base eye")
    for a, c in arms.items():
        for k in ("eye_blackout", "relocate_after_meal", "hindsight", "handed", "mouth_eye"):
            if k in c:
                bad.append(f"{a} carries {k}")
    want = {NAME[c["id"]]: c["settings"] for c in spec["candidates"] if c["id"] in NAME}
    want["R4-BK1-lr0"] = {"lr": spec["twin_settings"]["B+K1-lr0"]["lr"]}
    for a, vals in want.items():
        if _change(arms[a], base) != vals:
            bad.append(f"{a} changes {_change(arms[a], base)}, spec {vals}")
    raced = {"R4-" + i: _change(p.PILOT_R3_ARMS["R3-" + i], r3) for i in ("P6", "C5", "BK1-lr0")}
    raced["R4-K1R"] = _change(p.PILOT_K1B_ARMS["K1B-R"], p.PILOT_K1B_ARMS["K1B-W"])
    for a, ch in raced.items():
        if _change(arms[a], base) != ch:
            bad.append(f"{a}: change is not the raced one {ch}")
    return bad


def cell_problems(cells, spec, not_built=p.R4_NOT_BUILT) -> list:
    bad = []
    S = spec["rungs"]["S"]
    if p.R4_T != S["decisions"] or list(p.R4_SEEDS) != S["seeds"]:
        bad.append("T / seeds != spec rung S")
    if spec["status"].startswith("FROZEN") and set(not_built) & set(S["arms"]):
        bad.append(f"spec is FROZEN and names arms that do not exist: {not_built}")
    built = [a for a in S["arms"] if a not in not_built]
    want = {(NAME.get(a, a), s) for a in built for s in S["seeds"]}
    want |= {(NAME[t], s) for t, ss in S["twin"].items() for s in ss}
    if set(cells) != want or len(cells) != len(want):
        bad.append(f"cells are not the spec's: {len(cells)} vs {len(want)}")
    if len(cells) + len(S["seeds"]) * len(set(not_built) & set(S["arms"])) != S["cells"]:
        bad.append("cells + unbuilt arms' cells != spec's count")
    for u in (cells[j:j + 3] for j in range(0, len(cells), 3)):
        if len({a for a, _ in u}) != len(u):
            bad.append(f"unit repeats an arm: {u}")
    return bad


def test_arms_are_the_spec():
    assert arm_problems(p.PILOT_R4_ARMS, _spec()) == []


def test_cells_are_the_spec_and_units_mix_arms():
    assert cell_problems(p.r4_cells(), _spec()) == []
    assert all(p.arm_cfg(a) is p.PILOT_R4_ARMS[a] for a, _ in p.r4_cells())


def test_a_freeze_with_an_unbuilt_arm_is_caught():
    spec = _spec()
    spec["status"] = "FROZEN (planted)"
    if set(p.R4_NOT_BUILT) & set(spec["rungs"]["S"]["arms"]):
        assert any("do not exist" in b for b in cell_problems(p.r4_cells(), spec))


def _captured(arm):
    import experiments.pilot_b as pb
    got = {}

    def fake_run_b(seed, T, **kw):
        got.update(kw)
        return {"lives": []}
    old = pb.run_b, p.pilot_world
    pb.run_b, p.pilot_world = fake_run_b, (lambda *a, **k: (lambda s: None))
    try:
        p.run_pilot_cell(arm, 1471, False, T=10)
    finally:
        pb.run_b, p.pilot_world = old
    got.pop("world"), got.pop("partial_path")
    return got


def test_run_pilot_cell_forwards_each_change_and_nothing_else():
    base = _captured("R4-BK1")
    assert base["param_resets"] == list(range(50_000, 500_000, 50_000))
    for a, c in p.PILOT_R4_ARMS.items():
        assert _change(_captured(a), base) == _change(c, p.PILOT_R4_ARMS["R4-BK1"]), a


def test_older_dicts_untouched():
    assert p.PILOT_B20_ARMS["B20-bins16"]["param_resets"] == list(range(50_000, 1_000_000, 50_000))
    assert p.PILOT_R3_ARMS["R3-BK1"] == p.PILOT_B20_ARMS["B20-bins16"]
    assert "buffer_size" not in p.PILOT_B20_ARMS["B20-bins16"]


def test_mutants_are_caught():
    spec = _spec()

    def mut(arm, **kw):
        m = copy.deepcopy(p.PILOT_R4_ARMS)
        m[arm].update(kw)
        return m
    for name, arms in (
            ("base keeps r3's 1M schedule", mut("R4-BK1", param_resets=list(p.B20_RESETS))),
            ("P6 wrong temperature", mut("R4-P6", ent_coef=0.2)),
            ("K1-R without its reservoir", mut("R4-K1R", replay_buffer=None, reservoir_size=None)),
            ("K1-R in J55's dark world", mut("R4-K1R", eye_blackout=[0.002, [8]])),
            ("K1-R also drops the resets", mut("R4-K1R", param_resets=[])),
            ("C5 off the base world", mut("R4-C5", terminal_obs=None)),
            ("twin learns", mut("R4-BK1-lr0", lr=1e-5))):
        assert arm_problems(arms, spec), "MUTANT NOT CAUGHT: " + name
    c = p.r4_cells()
    for name, cells in (("twin on 5 seeds", [x for x in c if not (x[0] == "R4-BK1-lr0" and x[1] > 1475)]),
                        ("arm-major order", sorted(c)),
                        ("a seed dropped", [x for x in c if x[1] != 1480]),
                        ("a cell twice", c + c[:1])):
        assert cell_problems(cells, spec), "MUTANT NOT CAUGHT: " + name


if __name__ == "__main__":
    n = 0
    for k, f in list(globals().items()):
        if k.startswith("test_") and callable(f):
            f(); print("PASS", k); n += 1
    print(f"ALL PASS ({n})")
