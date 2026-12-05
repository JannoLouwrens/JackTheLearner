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
