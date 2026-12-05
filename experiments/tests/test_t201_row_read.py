"""T2.01 row reader (`experiments/body/t201_row_read.py`) against `t201_mjx.md` (FROZEN 12-05):
planted PASS / FAIL / VOID / INCOMPLETE, and mutants the planted values must catch (ddof 0, seed sd
without the random-sd floor, the all-seeds rule dropped, the twin's RANDOM pooled, the twin ignored)."""
import json
import math

from experiments.body import t201_row_read as R
from experiments.body import w1_walker as W

EVAL_STEP = 9_830_400
RND = {"n": 128, "mean": 3.0, "std": 1.5}


def _lines(lr, score, random, cut=False, impl="Impl.JAX"):
    cfg = W.reference("HumanoidWalk", 1, R.K)
    if lr is not None:
        cfg["learning_rate"] = lr
    n_ev = cfg["num_evals"]
    L = ["IMPL " + impl, "CONFIG " + json.dumps(cfg, sort_keys=True),
         "TRUE_STEPS_EXPECTED %d" % W.expected_true_steps(cfg)]
    last = n_ev - 1 - (2 if cut else 0)
    for i in range(last + 1):
        L.append("EVAL " + json.dumps({"step": i * EVAL_STEP, "eval/episode_reward": score if i == last else 1.0}))
    if random is not None:
        L.append("RANDOM " + json.dumps(random))
    return L


def _write(d, seed, lr, score, random=RND, rc=0, **kw):
    name = W.local_name("HumanoidWalk", seed, lr, "kaggle", 1, R.K)
    (d / name).write_text(json.dumps({"probe": {"rc": rc}, "lines": _lines(lr, score, random, **kw)}))


def _plant(d, scores, twin=5.0, twin_random=None, per=None):
    for s, x in zip((0, 1, 2), scores):
        _write(d, s, None, x, **(per or {}).get(s, {}))
    _write(d, 0, 0.0, twin, random=twin_random or RND)


def test_E_is_the_frozen_step_count():
    assert R.E == 127_795_200 and R.K == 4
    assert W.expected_true_steps(W.reference("HumanoidWalk", 1, R.K)) == R.E


def test_pass(tmp_path):
    _plant(tmp_path, [700.0, 750.0, 800.0])       # sd 50, z (750-3)/50 = 14.9
    r = R.read(tmp_path)
    assert r["outcome"] == "PASS" and abs(r["z"] - 747.0 / 50.0) < 1e-9
    assert r["random"]["n"] == 384 and r["random_from"] == [0, 1, 2]


def test_fail_on_the_seed_spread(tmp_path):
    _plant(tmp_path, [92.0, 715.0, 790.0])        # the pilot's s12-like seed: sd ~383, z ~1.4
    r = R.read(tmp_path)
    assert r["outcome"] == "FAIL" and r["all_seeds_beat_random"]


def test_all_seeds_rule_is_read(tmp_path, monkeypatch):
    # At n 3 a seed at/below the random mean caps z at 2/sqrt(3) = 1.15, so the clause never binds
    # alone with the real sd; force a tiny sd so z clears 5 and only the all-seeds rule can refuse.
    monkeypatch.setattr(R, "sd1", lambda xs: 1e-9)
    tight = {"n": 128, "mean": 3.0, "std": 0.01}
    for s, x in zip((0, 1, 2), [3.0, 30.0, 30.0]):
        _write(tmp_path, s, None, x, random=tight)
    _write(tmp_path, 0, 0.0, 3.0, random=tight)
    r = R.read(tmp_path)
    assert r["z"] >= 5.0 and not r["all_seeds_beat_random"] and r["outcome"] == "FAIL"


def test_ddof1_and_random_floor(tmp_path):
    _plant(tmp_path, [300.0, 330.0, 360.0])
    r = R.read(tmp_path)
    assert abs(r["seed_sd"] - 30.0) < 1e-9                         # ddof 1 (ddof 0 = 24.49)
    d2 = tmp_path / "b"; d2.mkdir()
    _plant(d2, [10.0, 10.0, 10.0])                                  # seed sd 0 -> sigma = random sd
    r2 = R.read(d2)
    assert r2["seed_sd"] == 0.0 and r2["sigma"] == r2["random"]["std"]
    assert abs(r2["random"]["std"] - math.sqrt(381 * 1.5 ** 2 / 383)) < 1e-12
    assert r2["outcome"] == "FAIL"                                  # (10-3)/1.496 = 4.68 < 5


def test_twin_clearing_the_bar_voids(tmp_path):
    _plant(tmp_path, [700.0, 750.0, 800.0], twin=20.0)              # (20-3)/1.5 = 11.3 >= 5
    r = R.read(tmp_path)
    assert r["twin_clears"] and r["outcome"] == "VOID"


def test_twin_random_is_never_pooled(tmp_path):
    _plant(tmp_path, [700.0, 750.0, 800.0], twin_random={"n": 128, "mean": 500.0, "std": 1.0})
    r = R.read(tmp_path)
    assert r["random"]["n"] == 384 and abs(r["random"]["mean"] - 3.0) < 1e-12 and r["outcome"] == "PASS"


def test_missing_random_pools_the_rest_and_none_is_void(tmp_path):
    _plant(tmp_path, [700.0, 750.0, 800.0], per={1: {"random": None}})
    r = R.read(tmp_path)
    assert r["random_from"] == [0, 2] and r["random"]["n"] == 256 and r["outcome"] == "PASS"
    d2 = tmp_path / "b"; d2.mkdir()
    _plant(d2, [700.0, 750.0, 800.0], per={s: {"random": None} for s in (0, 1, 2)})
    assert R.read(d2)["outcome"] == "VOID"


def test_incomplete_and_apparatus_void(tmp_path):
    _plant(tmp_path, [700.0, 750.0, 800.0], per={2: {"cut": True}})
    r = R.read(tmp_path)
    assert r["outcome"] == "INCOMPLETE" and any("cut" in w[0] for w in r["lost"].values())
    d2 = tmp_path / "b"; d2.mkdir()
    _plant(d2, [700.0, 750.0, 800.0], per={1: {"impl": "Impl.WARP"}})
    assert R.read(d2)["outcome"] == "VOID"
    d3 = tmp_path / "c"; d3.mkdir()
    for s, x in zip((0, 1), [700.0, 750.0]):
        _write(d3, s, None, x)
    _write(d3, 0, 0.0, 5.0)
    assert R.read(d3)["outcome"] == "INCOMPLETE"


def test_once_guard_and_missing_refusal(tmp_path):
    src, out = tmp_path / "src", tmp_path / "out"
    src.mkdir()
    _plant(src, [700.0, 750.0])                                     # seed 2 missing
    assert R.main(["x", "--src", str(src), "--out", str(out)]) == 2 and not (out / "read.json").exists()
    _write(src, 2, None, 800.0)
    assert R.main(["x", "--src", str(src), "--out", str(out)]) == 0
    assert json.loads((out / "read.json").read_text())["outcome"] == "PASS"
    assert R.main(["x", "--src", str(src), "--out", str(out)]) == 3
