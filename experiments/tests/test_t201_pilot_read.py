"""J41 pilot reader (`experiments/body/t201_pilot_read.py`) against `t201_pilot.md` (FROZEN 12-04):
planted outcomes each way, lost-session rules, the once-guard, and mutants of the z formula that
the planted values must catch (ddof 0, seed sd instead of max(seed sd, random sd), the 5 sigma bar
instead of 7.5, reading E below the published 88.47M)."""
import json
import math

from experiments.body import t201_pilot_read as R
from experiments.body import w1_walker as W

EVAL_STEP = 9_830_400


def _lines(env, mult, curve, random=None, cut=False, impl="Impl.JAX"):
    cfg = W.reference(env, mult)
    n_ev = cfg["num_evals"]
    L = ["IMPL " + impl, "CONFIG " + json.dumps(cfg, sort_keys=True),
         "TRUE_STEPS_EXPECTED %d" % ((n_ev - 1) * EVAL_STEP)]
    last = n_ev - 1 - (2 if cut else 0)
    for i in range(last + 1):
        L.append("EVAL " + json.dumps({"step": i * EVAL_STEP, "wall_s": 400.0 * i,
                                       "eval/episode_reward": curve(i)}))
    if random is not None:
        L.append("RANDOM " + json.dumps(random))
    return L


def _write(d, env, seed, mult, curve, random=None, rc=0, **kw):
    name = W.local_name(env, seed, None, "kaggle", mult)
    (d / name).write_text(json.dumps({"probe": {"rc": rc}, "lines": _lines(env, mult, curve, random, **kw)}))


RND = {"n": 128, "mean": 5.0, "std": 2.0}


def _plant(d, walk_curves, stand=True, per=None):
    for seed, c in zip((10, 11, 12), walk_curves):
        _write(d, "HumanoidWalk", seed, 2, c, RND, **(per or {}).get(seed, {}))
    if stand:
        for seed in (10, 11):
            _write(d, "HumanoidStand", seed, 1, lambda i: 60.0 * i)


def test_judgeable_takes_the_smallest_E_at_or_past_published(tmp_path):
    # seeds spread 30 apart (sd 30): z = (mean - 5)/30. Mean climbs 50 a point from eval 9.
    # E9 mean 455 -> z 15 already (>= 7.5). Plant so E9 < 7.5 and E11 is the first >= 7.5.
    base = {9: 200.0, 10: 220.0, 11: 235.0, 12: 400.0}
    cur = lambda off: (lambda i: base.get(i, 50.0 + 10 * i) + off if i >= 9 else 1000.0 + off)
    _plant(tmp_path, [cur(-30), cur(0), cur(30)])
    r = R.read(tmp_path)
    zs = {z["E"] // EVAL_STEP: z["z"] for z in r["z"]}
    assert min(zs) == 9                       # nothing before the published point is read (eval 8 = 1000)
    assert zs[9] < 7.5 and zs[10] < 7.5 and zs[11] >= 7.5
    assert r["outcome"] == "JUDGEABLE_AT_E" and r["steps"] == 11 * EVAL_STEP
    assert abs(zs[11] - (235.0 - 5.0) / 30.0) < 1e-9


def test_not_judgeable_when_the_spread_swamps_the_mean(tmp_path):
    _plant(tmp_path, [lambda i: 100.0, lambda i: 400.0, lambda i: 700.0])   # sd 300, z (400-5)/300 = 1.3
    r = R.read(tmp_path)
    assert r["outcome"] == "NOT_JUDGEABLE" and "NOT JUDGEABLE at free-compute size" in r["why"]


def test_random_sd_is_the_floor_of_the_denominator(tmp_path):
    # identical seeds -> seed sd 0; z must use the pooled random sd 1.995: (20-5)/1.995 = 7.52 -> passes
    _plant(tmp_path, [lambda i: 20.0] * 3)
    r = R.read(tmp_path)
    assert all(z["seed_sd"] == 0.0 and z["den"] == r["random"]["std"] for z in r["z"])
    assert abs(r["random"]["std"] - math.sqrt(381 * 4.0 / 383)) < 1e-12 and r["outcome"] == "JUDGEABLE_AT_E"


def test_mutants_are_caught(tmp_path):
    # 3 seeds 300, 330, 360 at every point: sd1 30, sd0 24.49; z1 = 325/30 = 10.83
    _plant(tmp_path, [lambda i: 300.0, lambda i: 330.0, lambda i: 360.0])
    z = R.read(tmp_path)["z"][0]
    assert abs(z["seed_sd"] - 30.0) < 1e-9                  # ddof 1, not ddof 0 (24.49)
    assert abs(z["z"] - 325.0 / 30.0) < 1e-9
    assert R.Z_BAR == 7.5 and R.PUBLISHED_STEPS == 88_473_600
    # a z between 5 and 7.5 must NOT pass (mutant: the bare 5 sigma bar)
    d2 = tmp_path / "b"; d2.mkdir()
    _plant(d2, [lambda i: 150.0, lambda i: 180.0, lambda i: 210.0])         # z = 175/30 = 5.83
    assert R.read(d2)["outcome"] == "NOT_JUDGEABLE"


def test_pooled_random_is_the_union_of_episodes():
    a, b = {"n": 2, "mean": 1.0, "std": math.sqrt(2.0)}, {"n": 2, "mean": 5.0, "std": math.sqrt(2.0)}
    p = R.pool_random([a, b])             # episodes 0, 2, 4, 6
    assert p["n"] == 4 and p["mean"] == 3.0 and abs(p["std"] - math.sqrt(20.0 / 3)) < 1e-12


def test_lost_sessions_make_it_incomplete_and_are_named(tmp_path):
    for kw, why in (({"rc": 1}, "probe rc 1"), ({"cut": True}, "cut"), ({"impl": "Impl.WARP"}, "VOID")):
        d = tmp_path / why.split()[0]; d.mkdir()
        _plant(d, [lambda i: 300.0, lambda i: 330.0, lambda i: 360.0], per={11: kw})
        r = R.read(d)
        assert r["outcome"] == "INCOMPLETE" and "2 of 3" in r["why"]
        assert any(why in w for w in r["lost"]["w1_HumanoidWalk_s11_x2.kaggle.json"])
    d = tmp_path / "norandom"; d.mkdir()
    for seed in (10, 11, 12):
        _write(d, "HumanoidWalk", seed, 2, lambda i: 300.0 + seed, None)
    assert R.read(d)["outcome"] == "INCOMPLETE"


def test_main_refuses_missing_files_then_reads_once(tmp_path):
    src, out = tmp_path / "src", tmp_path / "out"
    src.mkdir()
    _plant(src, [lambda i: 300.0, lambda i: 330.0, lambda i: 360.0], stand=False)
    argv = ["r", "--src", str(src), "--out", str(out)]
    assert R.main(argv) == 2 and not (out / "read.json").exists()     # Stand files not harvested
    assert R.main(argv + ["--accept-missing"]) == 0
    assert json.loads((out / "read.json").read_text())["outcome"] == "JUDGEABLE_AT_E"
    assert R.main(argv + ["--accept-missing"]) == 3                    # once
    assert R.main(["r", "--dry", str(src)]) == 0                       # dry never writes, never refuses


def test_stand_pending_records_pending_not_lost_and_refuses_missing_walk(tmp_path):
    src, out = tmp_path / "src", tmp_path / "out"
    src.mkdir()
    _plant(src, [lambda i: 300.0, lambda i: 330.0, lambda i: 360.0], stand=False)
    argv = ["r", "--src", str(src), "--out", str(out)]
    assert R.main(argv) == 2                                           # plain read still waits
    assert R.main(argv + ["--stand-pending"]) == 0
    rec = json.loads((out / "read.json").read_text())
    assert rec["outcome"] == "JUDGEABLE_AT_E"
    assert all("HumanoidStand" in n for n in rec["pending"]) and len(rec["pending"]) == 2
    assert not any("HumanoidStand" in n for n in rec["lost"])
    assert R.main(argv + ["--stand-pending"]) == 3                     # once
    # control: a missing Walk file is never pendable
    src2, out2 = tmp_path / "src2", tmp_path / "out2"
    src2.mkdir()
    _plant(src2, [lambda i: 300.0, lambda i: 330.0, lambda i: 360.0], stand=False)
    victim = [f for f in src2.iterdir() if "HumanoidWalk" in f.name and "s12" in f.name]
    assert victim
    for f in victim:
        f.unlink()
    assert R.main(["r", "--src", str(src2), "--out", str(out2), "--stand-pending"]) == 2
    assert not (out2 / "read.json").exists()
