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
    return R.read(tmp_path, "h2")["branches"][0]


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
    assert "REFUSED" in R.read(tmp_path, "h2")["branches"][0]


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
