"""J60 (c) A-H2 (`docs/research/prereg/a_pilot_h2.md`, DRAFT): the h pilot on seeds 4105/4106, nothing
else moved; its reader takes the twin, 4103 and 4104 from the h pilot's ONCE-read record. Planted
harvests only — built before any h2 life flew."""
import json

import pytest

from experiments.brain_a import a_pilot_read as R
from experiments.brain_a import in_world as W
from experiments.tests.test_a_pilot_read import _lives

# the h pilot's read as written 12-21 07:08Z (exact values in its read.json)
PRIOR = {"s4103": 1.75, "s4104": 21.818181818181817, "twin_s4103": 1.3714285714285714}


def _prior(d, vals=PRIOR):
    f = d / "prior_read.json"
    f.write_text(json.dumps({"lives": {k: {"state": "home", "read": {"late_meals_a_life": v}}
                                       for k, v in vals.items()}}))
    return f


def _plant(d, seed, late):
    lives = _lives(late, seed=seed)
    import os, tempfile
    with tempfile.TemporaryDirectory() as t:
        with open(os.path.join(t, "lives_x.jsonl"), "w") as f:
            f.write("\n".join(json.dumps(x) for x in lives))
        r = W.read_lives(t)
    rec = {"seed": seed, "lr0": False, "world": "e2h", "preset": "a2off", "total": W.PILOT_N,
           "cut": False, "last_step": 75_000, "rc": 0, "lives": lives, "read": r}
    (d / f"a_pilot_h2_s{seed}.json").write_text(json.dumps(rec))


@pytest.fixture
def cfg(tmp_path, monkeypatch):
    C = dict(R.PILOT_CFG["h2"], prior_read=_prior(tmp_path))
    monkeypatch.setitem(R.PILOT_CFG, "h2", C)
    return C


def _br(tmp_path, a5, a6):
    for s, v in ((4105, a5), (4106, a6)):
        if v is not None:
            _plant(tmp_path, s, v)
    return _r1(R.read(tmp_path, "h2")["branches"])


def _r1(bs):
    """J62: R2 decides (line 0); the drafted R1 rule is printed beside it and these tests pin it."""
    return next(b for b in bs if b.startswith("R1 (beside, decides nothing): "))


def test_both_new_seeds_eat_is_three_of_four(tmp_path, cfg):
    b = _br(tmp_path, 5, 4)
    assert "A eats on H at 300k (3 of 4" in b, b


def test_one_new_seed_eats_is_a_coin(tmp_path, cfg):
    b = _br(tmp_path, 5, 2)          # 2 < 2 x 1.371 -> does not eat
    assert "coin" in b and "(2 of 4)" in b, b


def test_neither_eats_is_not_raced(tmp_path, cfg):
    b = _br(tmp_path, 1, 2)
    assert "not raced on H at 300k (1 of 4" in b, b


def test_a_lost_seed_is_not_answered(tmp_path, cfg):
    b = _br(tmp_path, 9, None)
    assert "not answered" in b and "s4106" in b, b


def test_bar_is_the_exact_twin_not_the_rounded_one(cfg):
    # 2 x 1.3714 = 2.7429: 2.742 does not eat, 2.743 does (the text's "2.74" is that bar rounded)
    def got(v):
        return {"s4105": {"state": "home", "read": {"late_meals_a_life": v}},
                "s4106": {"state": "home", "read": {"late_meals_a_life": 9.0}}}
    assert "(2 of 4)" in R.branches_h2(got(2.742), cfg)[0]
    assert "(3 of 4" in R.branches_h2(got(2.743), cfg)[0]


def test_prior_missing_or_altered_is_refused(tmp_path, cfg):
    cfg["prior_read"].unlink()
    assert "REFUSED" in _br(tmp_path, 5, 4)
    _prior(tmp_path, dict(PRIOR, s4104=2.0))          # a prior that no longer says 21.82
    assert "REFUSED" in _r1(R.read(tmp_path, "h2")["branches"])


def test_live_prior_record_matches_the_text():
    if not R.PILOT_CFG["h2"]["prior_read"].exists():
        pytest.skip("box only: the h pilot's read record")
    got = R.prior_h(R.PILOT_CFG["h2"])
    assert {k: round(v, 2) for k, v in got.items()} == R.PILOT_CFG["h2"]["prior_text"]


def test_h2_life_is_the_h_life_with_only_name_and_seed_moved():
    h = W.pilot_kernel_body(4103, False, "h")
    h2 = W.pilot_kernel_body(4105, False, "h2")
    assert h2 == h.replace("'a_pilot_h_s4103'", "'a_pilot_h2_s4105'").replace(
        "_NAME, _SEED, _LR0, _WORLD = 'a_pilot_h2_s4105', 4103,", "_NAME, _SEED, _LR0, _WORLD = 'a_pilot_h2_s4105', 4105,")
    assert W.PILOT_EST_H["h2"] == W.PILOT_EST_H["h"]


def test_h2_refuses_other_seeds_and_any_twin():
    for bad in (4103, 4104, 4107):
        with pytest.raises(ValueError):
            W.pilot_name(bad, False, "h2")
    with pytest.raises(ValueError, match="no lr-0 twin"):
        W.pilot_name(4105, True, "h2")


# ---- J62 / ruling 241: R2 (late meals per 1k decisions, every life prorated) decides; R1 beside ----

def _r2_twin(d, rate_per_1k=0.094216):
    """A twin record whose R2 rate is exactly `rate_per_1k`: one finished life spanning the whole window."""
    dec = 300_000 // 4
    f = d / "twin_rec.json"
    f.write_text(json.dumps({"lives": [{"start": 0, "decisions": dec, "cause": "energy", "train": True,
                                        "meals": rate_per_1k * 300_000 / 1000}]}))
    return f


@pytest.fixture
def cfg2(tmp_path, monkeypatch):
    C = dict(R.PILOT_CFG["h2"], prior_read=_prior(tmp_path), r2_twin_rec=_r2_twin(tmp_path))
    monkeypatch.setitem(R.PILOT_CFG, "h2", C)
    return C


def _plant_lives(d, seed, lives):
    rec = {"seed": seed, "lr0": False, "world": "e2h", "preset": "a2off", "total": W.PILOT_N,
           "cut": False, "last_step": 75_000, "rc": 0, "lives": lives}
    (d / f"a_pilot_h2_s{seed}.json").write_text(json.dumps(rec))


def _eater_with_long_unfinished_life(seed, meals=60):
    # starves until 150k total (37.5k per env), then ONE long eating life never finished at the cut:
    # R1 sees one finished late life with 0 meals; R2 sees 60 meals over 150k decisions = 0.4 / 1k
    return [{"seed": seed, "start": 0, "decisions": 30_000, "cause": "energy", "train": True, "meals": 0},
            {"seed": seed, "start": 30_000, "decisions": 7_500, "cause": "energy", "train": True, "meals": 0},
            {"seed": seed, "start": 37_500, "decisions": 1_000, "cause": "energy", "train": True, "meals": 0},
            {"seed": seed, "start": 38_500, "decisions": 36_500, "cause": "unfinished", "train": True,
             "meals": meals}]


def test_r2_counts_a_long_unfinished_eating_life(tmp_path, cfg2):
    for s in (4105, 4106):
        _plant_lives(tmp_path, s, _eater_with_long_unfinished_life(s))
    res = R.read(tmp_path, "h2")
    b = res["branches"]
    assert b[0].startswith("R2 (decides): A eats on H at 300k"), b
    assert abs(res["lives"]["s4105"]["late_rate_per_1k"] - 1000 * 60 * (36_500 / 36_500) / 150_000) < 1e-9
    # R1, beside, does not see it: the only finished late life ate nothing
    assert b[1].startswith("R1 (beside, decides nothing)") and "not raced on H at 300k (1 of 4" in b[1], b


def test_r2_one_of_two_is_a_coin_none_is_not_raced(tmp_path, cfg2):
    _plant_lives(tmp_path, 4105, _eater_with_long_unfinished_life(4105))
    _plant_lives(tmp_path, 4106, _eater_with_long_unfinished_life(4106, meals=5))   # 0.033 / 1k < bar
    assert "a coin" in R.read(tmp_path, "h2")["branches"][0]
    _plant_lives(tmp_path, 4105, _eater_with_long_unfinished_life(4105, meals=5))
    assert "not raced" in R.read(tmp_path, "h2")["branches"][0]


def test_r2_bar_is_exact_two_times_twin(tmp_path, cfg2):
    bar = 2 * R.r2_bar(cfg2)[0]
    # meals chosen so the rate sits just under / just over the bar
    for m, want in ((bar * 150 - 0.01, "coin"), (bar * 150 + 0.01, "A eats on H")):
        _plant_lives(tmp_path, 4105, _eater_with_long_unfinished_life(4105, meals=m))
        _plant_lives(tmp_path, 4106, _eater_with_long_unfinished_life(4106))
        assert want in R.read(tmp_path, "h2")["branches"][0]


def test_r2_no_late_decisions_is_not_answered(tmp_path, cfg2):
    _plant_lives(tmp_path, 4105, _eater_with_long_unfinished_life(4105))
    _plant_lives(tmp_path, 4106, [{"seed": 4106, "start": 0, "decisions": 20_000, "cause": "unfinished",
                                   "train": True, "meals": 3}])   # session died at 80k total
    assert "not answered" in R.read(tmp_path, "h2")["branches"][0]


def test_r2_twin_record_altered_is_refused(tmp_path, cfg2):
    _r2_twin(tmp_path, 0.05)
    for s in (4105, 4106):
        _plant_lives(tmp_path, s, _eater_with_long_unfinished_life(s))
    assert R.read(tmp_path, "h2")["branches"][0].startswith("R2 (decides): REFUSED")


def test_live_twin_record_gives_the_printed_bar():
    C = R.PILOT_CFG["h2"]
    if not C["r2_twin_rec"].exists():
        pytest.skip("box only: the h twin's record")
    tw, bar = R.r2_bar(C)
    assert round(bar, 5) == 0.18843 == C["r2_bar_text"]
