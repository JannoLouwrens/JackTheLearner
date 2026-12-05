"""J43 forge r2 DRAFT (experiments/forge/drafts/r2_spec.json): rung S's arms.

Planted: (1) the base is J32's B20-bins16 cell with ONLY the reset schedule cut
to 300k (K1's 50k..250k); (2) every arm differs from the base in exactly the
keys the spec names, with the spec's values; (3) the 27 cells are the spec's
(5 arms x 1451-1455 + the lr-0 twin on 1451-1452) and every 3-cell unit mixes
arms; (4) run_pilot_cell forwards P2's life_reset_every and C5's knobs to
run_b (a forwarding-blind mutant is caught); (5) older dicts untouched."""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from experiments import pilot_b2 as p

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE = p.PILOT_R2_ARMS["R2-BK1"]


def _diff(a, b):
    return {k for k in set(a) | set(b) if a.get(k, "<none>") != b.get(k, "<none>")}


def test_base_is_j32_cell_cut_to_300k():
    assert _diff(BASE, p.PILOT_B20_ARMS["B20-bins16"]) == {"param_resets"}
    assert BASE["param_resets"] == [50_000, 100_000, 150_000, 200_000, 250_000]
    assert BASE["ent_coef"] == "auto" and BASE["terminal_obs"] == "dying"
    assert BASE["eye"] == "bins16" and BASE["paint"] == "kind"
    assert not BASE.get("blind") and "eye_blackout" not in BASE
    assert "relocate_after_meal" not in BASE and "hindsight" not in BASE


def test_each_arm_changes_only_its_named_keys():
    spec = json.load(open(os.path.join(ROOT, "experiments/forge/drafts/r2_spec.json")))
    cand = {c["id"]: c["settings"] for c in spec["candidates"]}
    a = p.PILOT_R2_ARMS
    assert _diff(a["R2-BK1-lr0"], BASE) == {"lr"} and a["R2-BK1-lr0"]["lr"] == 0.0
    assert _diff(a["R2-P0"], BASE) == {"param_resets"}
    assert a["R2-P0"]["param_resets"] == cand["P0"]["param_resets"]
    assert _diff(a["R2-P2"], BASE) == {"param_resets", "life_reset_every"}
    assert "param_resets" not in a["R2-P2"] and a["R2-P2"]["life_reset_every"] == 50_000
    assert _diff(a["R2-P6"], BASE) == {"ent_coef"}
    assert a["R2-P6"]["ent_coef"] == cand["P6"]["ent_coef"]
    assert _diff(a["R2-C5"], BASE) == {"lr", "batch_size", "tau", "learning_starts"}
    for k, v in cand["C5"].items():
        assert a["R2-C5"][k] == v, k


def test_cells_are_the_spec_and_units_mix_arms():
    spec = json.load(open(os.path.join(ROOT, "experiments/forge/drafts/r2_spec.json")))
    S = spec["rungs"]["S"]
    assert p.R2_T == S["decisions"] and list(p.R2_SEEDS) == S["seeds"]
    cells = p.r2_cells()
    assert len(cells) == S["cells"] == 27 and len(set(cells)) == 27
    assert {a for a, _ in cells} == {"R2-" + x.replace("B+K1", "BK1") for x in S["arms"]} | {"R2-BK1-lr0"}
    assert sorted(s for a, s in cells if a == "R2-BK1-lr0") == S["twin"]["B+K1-lr0"]
    for j in range(0, 27, 3):
        assert len({a for a, _ in cells[j:j + 3]}) == 3, cells[j:j + 3]


def _captured(arm):
    import experiments.pilot_b as pb
    got = {}

    def fake_run_b(seed, T, **kw):
        got.update(kw)
        return {"lives": []}
    old = pb.run_b, p.pilot_world
    pb.run_b, p.pilot_world = fake_run_b, (lambda *a, **k: (lambda s: None))
    try:
        p.run_pilot_cell(arm, 1451, False, T=10)
    finally:
        pb.run_b, p.pilot_world = old
    return got


def test_run_pilot_cell_forwards_p2_and_c5():
    kw = _captured("R2-P2")
    assert kw["life_reset_every"] == 50_000 and "param_resets" not in kw
    assert kw["ent_coef"] == "auto"
    kw = _captured("R2-C5")
    assert (kw["lr"], kw["batch_size"], kw["tau"], kw["learning_starts"]) == \
        (0.000426691, 256, 0.00367271, 2500)
    kw = _captured("R2-BK1")
    assert kw["param_resets"] == list(p.R2_RESETS) and "life_reset_every" not in kw
    assert "lr" not in kw and _captured("R2-BK1-lr0")["lr"] == 0.0


def test_older_dicts_untouched():
    assert p.PILOT_B20_ARMS["B20-bins16"]["param_resets"] == list(range(50_000, 1_000_000, 50_000))
    for d in (p.PILOT_B20_ARMS, p.PILOT_ER_ARMS, p.PILOT_S2_ARMS, p.J24K1_ARMS):
        for c in d.values():
            assert "life_reset_every" not in c


if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_") and callable(f):
            f(); print("PASS", n)
