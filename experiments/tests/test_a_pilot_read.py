"""J37: the pilot reader (`experiments/brain_a/a_pilot_read.py`) on planted harvests — built before any
life is home. Lives use 4 envs in lockstep: env-local step 37,500 = 150k total decisions."""
import json

from experiments.brain_a import a_pilot_read as R
from experiments.brain_a import in_world as W


def _lives(meals_late, meals_early=0, seed=4101):
    # one env: lives of 10k env steps (40k total). Starts 0..70k env steps = 0..280k total.
    out = []
    for i in range(8):
        late = 4 * i * 10_000 >= 150_000 and 4 * (i + 1) * 10_000 <= 300_000
        out.append({"seed": seed, "start": i * 10_000, "decisions": 10_000, "train": True,
                    "cause": "energy", "meals": meals_late if late else meals_early})
    out.append({"seed": seed, "start": 0, "decisions": 5, "train": False, "cause": "energy", "meals": 99})
    return out


def _plant(d, name, seed, lr0, late, embed=True, **over):
    lives = _lives(late, seed=seed)
    rec = {"seed": seed, "lr0": lr0, "world": "s2", "preset": "a2off", "total": W.PILOT_N,
           "cut": False, "last_step": 75_000, "rc": 0, "lives": lives}
    if embed:
        import tempfile, os
        with tempfile.TemporaryDirectory() as t:
            with open(os.path.join(t, "lives_x.jsonl"), "w") as f:
                f.write("\n".join(json.dumps(x) for x in lives))
            rec["read"] = W.read_lives(t)
    rec.update(over)
    (d / name).write_text(json.dumps(rec))


def _all(d, a1=12, a2=10, tw=1):
    _plant(d, "a_pilot_s2_s4101.json", 4101, False, a1)
    _plant(d, "a_pilot_s2_s4102.json", 4102, False, a2)
    _plant(d, "a_pilot_s2_s4101_lr0.json", 4101, True, tw)


def test_late_window_and_test_life_excluded(tmp_path):
    _all(tmp_path)
    g = R.read(tmp_path)["lives"]["s4101"]
    assert g["state"] == "home"
    # lives starting at 160k, 200k, 240k end <= 300k (3 late); test episode (99 meals) never counts
    assert g["read"]["late_lives"] == 3 and g["read"]["late_meals_a_life"] == 12


def test_both_eat_late(tmp_path):
    _all(tmp_path, 12, 10, 1)
    assert "both seeds" in R.read(tmp_path)["branches"][0]


def test_twin_eats_like_learner_is_void(tmp_path):
    _all(tmp_path, 5, 10, 5)
    assert "VOID" in R.read(tmp_path)["branches"][0]


def test_one_seed_does_not_eat(tmp_path):
    _all(tmp_path, 6, 1, 2)
    assert "does not eat late" in R.read(tmp_path)["branches"][0]


def test_mislabelled_file_refused(tmp_path):
    _all(tmp_path)
    _plant(tmp_path, "a_pilot_s2_s4101_lr0.json", 4101, False, 1)   # twin file without lr0
    g = R.read(tmp_path)["lives"]["twin_s4101"]
    assert g["state"] == "refused" and "lr0" in g["why"]


def test_embedded_read_mismatch_refused(tmp_path):
    _all(tmp_path)
    _plant(tmp_path, "a_pilot_s2_s4102.json", 4102, False, 10,
           read={"lives": 8, "late_lives": 3, "late_meals_a_life": 50.0, "meals_total": 30,
                 "test_lives_excluded": 1})
    assert R.read(tmp_path)["lives"]["s4102"]["state"] == "refused"


def test_once_guard_and_lost_must_be_named(tmp_path):
    src, out = tmp_path / "src", tmp_path / "out"
    src.mkdir()
    _plant(src, "a_pilot_s2_s4101.json", 4101, False, 12)
    _plant(src, "a_pilot_s2_s4101_lr0.json", 4101, True, 1)
    args = ["x", "--src", str(src), "--out", str(out)]
    assert R.main(args) == 3 and not (out / "read.json").exists()      # s4102 not home, not named
    assert R.main(args + ["--accept-lost", "s4102"]) == 0
    res = json.loads((out / "read.json").read_text())
    assert "one seed" in res["branches"][0]
    assert R.main(args + ["--accept-lost", "s4102"]) == 2               # read happens once


def test_dry_writes_nothing(tmp_path, capsys):
    _all(tmp_path)
    assert R.main(["x", "--dry", str(tmp_path), "--out", str(tmp_path / "o")]) == 0
    assert not (tmp_path / "o").exists()
    assert "13.5" in capsys.readouterr().out


# ---- ruling 182: numbered branch labels, one planted case per label, set before any life is home ----

def test_labels_carry_the_ruling(tmp_path):
    _all(tmp_path, 12, 10, 1)
    b = R.read(tmp_path)["branches"][0]
    assert b.startswith("branch (ruling 182)") and "proposed" not in b


def test_eats_late_needs_twice_the_twin():
    # >= twin + 1.0 but < 2 x twin: does NOT eat late (the margin, not "above the twin")
    assert R.seed_label(5.9, 3.0) == "does not eat late"
    assert R.seed_label(6.0, 3.0) == "eats late"            # boundary: 2 x twin, inclusive


def test_eats_late_needs_one_meal_over_the_twin():
    # >= 2 x twin but < twin + 1.0 (a near-zero twin): does NOT eat late
    assert R.seed_label(0.9, 0.0) == "does not eat late"
    assert R.seed_label(1.0, 0.0) == "eats late"            # boundary: twin + 1.0, inclusive
    assert R.seed_label(1.5, 0.6) == "does not eat late"    # 1.5 >= 1.2 but < 1.6


def test_no_late_life_is_not_readable_never_does_not_eat():
    assert R.seed_label(None, 1.0) == "not readable"


def test_void_boundary_twin_equal_is_void(tmp_path):
    _all(tmp_path, 4, 10, 4)
    assert "VOID" in R.read(tmp_path)["branches"][0]
    _all(tmp_path, 5, 10, 4)                                  # s4101 one above the twin: not VOID
    b = R.read(tmp_path)["branches"][0]
    assert "VOID" not in b and "s4101 does not eat late" in b   # 5 < 2 x 4


def test_margin_routes_both_seeds_to_does_not(tmp_path):
    # the old proposed rule ("> twin") would have said "both seeds" here; ruling 182 does not
    _all(tmp_path, 3, 3, 2)
    b = R.read(tmp_path)["branches"][0]
    assert "A does not eat late on both seeds" in b and "NOT a verdict" in b


def _no_late(d, name, seed, lr0):
    # every life ends past 300k total decisions -> no complete late life
    lives = [{"seed": seed, "start": 0, "decisions": 80_000, "train": True, "cause": "energy", "meals": 7}]
    (d / name).write_text(json.dumps({"seed": seed, "lr0": lr0, "world": "s2", "preset": "a2off",
                                      "total": W.PILOT_N, "cut": False, "last_step": 80_000, "rc": 0,
                                      "lives": lives}))


def test_seed_without_late_life_is_not_readable(tmp_path):
    _all(tmp_path, 12, 10, 1)
    _no_late(tmp_path, "a_pilot_s2_s4102.json", 4102, False)
    b = R.read(tmp_path)["branches"][0]
    assert "not readable" in b and "s4102 not readable" in b and "does not eat" not in b


def test_s4101_without_late_life_blocks_the_void_gate(tmp_path):
    _all(tmp_path, 12, 10, 1)
    _no_late(tmp_path, "a_pilot_s2_s4101.json", 4101, False)
    b = R.read(tmp_path)["branches"][0]
    assert "not readable" in b and "s4101 no complete late life" in b and "VOID —" not in b


def test_twin_without_late_life_blocks_the_void_gate(tmp_path):
    _all(tmp_path, 12, 10, 1)
    _no_late(tmp_path, "a_pilot_s2_s4101_lr0.json", 4101, True)
    b = R.read(tmp_path)["branches"][0]
    assert "not readable" in b and "twin no complete late life" in b


def test_one_seed_label_uses_the_margin(tmp_path):
    src = tmp_path
    _plant(src, "a_pilot_s2_s4101.json", 4101, False, 3)
    _plant(src, "a_pilot_s2_s4101_lr0.json", 4101, True, 2)
    b = R.read(src)["branches"][0]
    assert "one seed" in b and "s4101 does not eat late" in b


# ---- J54 (3): the e2 pilot (a_pilot_e2.md, FROZEN) — same rule, its own lives, world e2nb. Planted
# before any e2 life was home (12-14 ~22:30Z; s4103 running since 19:39Z, twin since 21:23Z). ----

def _plant_e2(d, name, seed, lr0, late, world="e2nb", **over):
    _plant(d, name, seed, lr0, late, world=world, **over)


def _all_e2(d, a1=12, a2=10, tw=1):
    _plant_e2(d, "a_pilot_e2_s4103.json", 4103, False, a1)
    _plant_e2(d, "a_pilot_e2_s4104.json", 4104, False, a2)
    _plant_e2(d, "a_pilot_e2_s4103_lr0.json", 4103, True, tw)


def test_e2_both_eat_says_where_b_fell(tmp_path):
    _all_e2(tmp_path, 12, 10, 1)
    res = R.read(tmp_path, "e2")
    assert set(res["lives"]) == {"s4103", "s4104", "twin_s4103"}
    assert all(g["state"] == "home" for g in res["lives"].values())
    b = res["branches"][0]
    assert b.startswith("branch (ruling 182)") and "A eats where B fell" in b
    assert "a_pilot_e2.md" in res["prereg"]


def test_e2_void_gated_on_4103(tmp_path):
    _all_e2(tmp_path, 5, 10, 5)
    assert "VOID" in R.read(tmp_path, "e2")["branches"][0] and "s4103" in R.read(tmp_path, "e2")["branches"][0]


def test_e2_falls_points_at_j53(tmp_path):
    _all_e2(tmp_path, 6, 1, 2)
    b = R.read(tmp_path, "e2")["branches"][0]
    assert "does not eat late" in b and "e2b_why_blind" in b


def test_e2_wrong_world_refused(tmp_path):
    # an s2-world life under an e2 name (or E2's unfixed `e2` eye) is refused, never read
    _all_e2(tmp_path)
    _plant_e2(tmp_path, "a_pilot_e2_s4104.json", 4104, False, 10, world="s2")
    _plant_e2(tmp_path, "a_pilot_e2_s4103_lr0.json", 4103, True, 1, world="e2")
    g = R.read(tmp_path, "e2")["lives"]
    assert g["s4104"]["state"] == "refused" and "world" in g["s4104"]["why"]
    assert g["twin_s4103"]["state"] == "refused"


def test_e2_does_not_read_s2_files(tmp_path):
    _all(tmp_path)                                  # only s2 lives home
    res = R.read(tmp_path, "e2")
    assert all(g["state"] == "lost" for g in res["lives"].values())
    assert "not readable" in res["branches"][0]


def test_e2_once_guard_own_dir_and_lost_names(tmp_path, capsys):
    src, out = tmp_path / "src", tmp_path / "out"
    src.mkdir()
    _plant_e2(src, "a_pilot_e2_s4103.json", 4103, False, 12)
    _plant_e2(src, "a_pilot_e2_s4103_lr0.json", 4103, True, 1)
    args = ["x", "--pilot", "e2", "--src", str(src), "--out", str(out)]
    assert R.main(args) == 3 and not (out / "read.json").exists()          # s4104 not home, not named
    assert R.main(args + ["--accept-lost", "s4102"]) == 2                  # an s2 life is not e2's to waive
    assert not (out / "read.json").exists()
    assert R.main(args + ["--accept-lost", "s4104"]) == 0
    res = json.loads((out / "read.json").read_text())
    assert "one seed" in res["branches"][0] and res["pilot"] == "e2"
    assert R.main(args + ["--accept-lost", "s4104"]) == 2                  # read happens once
    o = capsys.readouterr().out
    assert "0.69 / 0.57 / 1.3" in o and "5.84 / 9.55 / 12.2" in o and "8.0" in o


def test_e2_default_dir_is_not_s2s():
    assert R.PILOT_CFG["e2"]["read_dir"] != R.READ_DIR == R.PILOT_CFG["s2"]["read_dir"]


def test_s2_unchanged_by_e2(tmp_path):
    _all(tmp_path, 12, 10, 1)
    assert R.read(tmp_path)["branches"] == R.read(tmp_path, "s2")["branches"]
    assert R.read(tmp_path)["branches"][0] == ("branch (ruling 182): A eats late on both seeds -> S2 "
                                               "answered 'A learns here' (s4101 eats late, s4102 eats late)")
    assert "pilot" not in R.read(tmp_path)


# ---- J58: the h pilot (a_pilot_h.md, DRAFT 12-16) — ruling 219 (c): VOID is the twin ALONE against a
# floor fixed in the text (2.84), read before and apart from the learner. Planted before any h life flew.

def _all_h(d, a1=12, a2=10, tw=1):
    for name, seed, lr0, v in (("a_pilot_h_s4103.json", 4103, False, a1),
                               ("a_pilot_h_s4104.json", 4104, False, a2),
                               ("a_pilot_h_s4103_lr0.json", 4103, True, tw)):
        _plant(d, name, seed, lr0, v, world="e2h")


def test_h_void_at_the_floor_even_when_the_learner_eats(tmp_path):
    _all_h(tmp_path, 12, 10, 2.84)
    b = R.read(tmp_path, "h")["branches"][0]
    assert "VOID" in b and "2.84" in b and "eats late" not in b, b


def test_h_just_under_the_floor_reads_the_learner(tmp_path):
    _all_h(tmp_path, 12, 10, 2.83)
    b = R.read(tmp_path, "h")["branches"][0]
    assert "VOID" not in b and "A eats through H" in b, b


def test_h_learner_fails_over_a_floor_twin_is_falls_not_void(tmp_path):
    # the overlap ruling 219 removed: e2's rule calls this VOID (twin >= s4103), h's calls it a fall
    _all_h(tmp_path, 1, 1, 1.42)
    b = R.read(tmp_path, "h")["branches"][0]
    assert "VOID" not in b and "A below B's 2-of-3 on H" in b, b
    _all_e2(tmp_path, 1, 1, 1.42)
    assert "VOID" in R.read(tmp_path, "e2")["branches"][0]


def test_h_one_seed_and_wrong_world(tmp_path):
    _all_h(tmp_path, 12, 10, 1)
    (tmp_path / "a_pilot_h_s4104.json").unlink()
    assert "one seed" in R.read(tmp_path, "h")["branches"][0]
    _plant(tmp_path, "a_pilot_h_s4104.json", 4104, False, 10, world="e2nb")   # an e2 life under an h name
    assert R.read(tmp_path, "h")["lives"]["s4104"]["state"] != "home"


def test_h_default_dir_is_its_own():
    dirs = [C["read_dir"] for C in R.PILOT_CFG.values()]
    assert len(set(dirs)) == len(dirs)
