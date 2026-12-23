"""The arithmetic behind round 4's rule (experiments/forge/r4_power.py).

Planted: (1) with every arm equal and no ties, climb() alone names one of two new arms with
probability exactly 2/4 (EB left by ruling 264: the best of four equal arms is a new one); the simulation must find it;
(2) the permutation p is honest under no difference and small under a big one; (3) a huge gap is
always named, plain variation never is; (4) the rerun is judged on FRESH scores only and pays for
its cells; (5) a rule that skips its test, and a rerun judged on the scores that chose the arm, are
both caught naming too many. Records are read for the seat holder only."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from experiments.forge import r4_power as P

_z = np.array([-1.55, -1.0, -0.66, -0.37, -0.12, 0.13, 0.38, 0.65, 1.01, 1.53])
POOL = list(0.449 + 0.137 * (_z - _z.mean()) / _z.std(ddof=1))      # the seat's mean and sd, no ties
DRAFT, TEST10, TEST20, RE10, RE20 = P.RULES


def test_draft_rule_alone_names_a_no_better_arm_half_the_time():
    # distinct pool values: ties are rare, so the exact 1/2 holds to simulation noise
    w = P.rates(DRAFT, POOL, 0.0, 1500, 1)["wrong"]
    assert abs(w - 0.5) < 0.05, w


def test_permutation_p_is_honest():
    rng = np.random.default_rng(0)
    ps = [P.perm_p(rng.normal(size=10), rng.normal(size=10), rng, 400) for _ in range(800)]
    assert 0.03 < np.mean(np.array(ps) <= 0.05) < 0.075
    assert P.perm_p(np.full(10, 0.9), np.full(10, 0.1), rng) < 0.005
    assert P.perm_p(np.full(10, 0.1), np.full(10, 0.9), rng) > 0.99
    assert P.perm_p(np.full(10, 0.5), np.full(10, 0.5), rng) == 1.0


def test_tested_rules_hold_the_line_and_find_a_big_gap():
    for r in (TEST10, TEST20, RE10, RE20):
        assert P.rates(r, POOL, 0.0, 600, 1)["wrong"] <= 0.075, r
        assert P.rates(r, POOL, 0.4, 100, 2)["right"] >= 0.98, r


def test_plain_variation_is_never_a_winner():
    spec = P.round_spec(10)
    lo, hi = np.linspace(.3, .4, 10), np.linspace(.7, .8, 10)
    sc = {a: lo for a in ("B+K1", "P6", "K1-R")} | {"C5": hi, "B+K1-lr0": np.zeros(10)}
    assert P.play(spec, sc) == []
    sc["P6"] = hi + 0.05
    assert P.play(spec, sc) == ["P6"]


def test_cells_are_counted():
    spec = P.round_spec(10)
    assert P.one(DRAFT, spec, POOL, 0.0, np.random.default_rng(0))[1] == 50
    c = {P.one(RE20, spec, POOL, 0.0, np.random.default_rng(i))[1] for i in range(40)}
    assert c == {50, 90}, c      # one climber at most: the top third of three entrants


def test_draw_keeps_the_seats_mean_and_spread():
    x = P.draw(np.random.default_rng(0), POOL, 20000)
    assert abs(x.mean() - np.mean(POOL)) < 0.005 and abs(x.std() - np.std(POOL, ddof=1)) < 0.005
    y = P.draw(np.random.default_rng(0), POOL, 20000, 0.1)
    assert abs(y.mean() - x.mean() - 0.1) < 0.01


def test_mutants_are_caught():
    old_p, old_draw = P.perm_p, P.draw
    try:
        P.perm_p = lambda *a, **k: 0.0                      # the test is skipped
        assert P.rates(RE10, POOL, 0.0, 300, 1)["wrong"] > 0.35
    finally:
        P.perm_p = old_p
    # judged on the scores that chose the arm, at the rerun's own line
    rng, spec, bad = np.random.default_rng(1), P.round_spec(10), 0
    for _ in range(600):
        sc = {a: P.draw(rng, POOL, 10) for a in ("B+K1", "P6", "K1-R", "C5")}
        sc["B+K1-lr0"] = np.zeros(10)
        up = P.play(spec, sc)
        bad += any(P.perm_p(sc[a], sc["B+K1"], rng, 400) <= 0.05 / len(up) for a in up)
    assert bad / 600 > 1.4 * P.rates(RE10, POOL, 0.0, 600, 1)["wrong"], bad
    assert P.draw is old_draw


def test_the_record_is_the_drafts():
    if not os.path.isdir("/data/jack-logs/forge/r3/chains"):
        return
    s = P.seat_scores()
    assert len(s) == 10 and round(np.mean(s), 3) == 0.449 and round(np.std(s, ddof=1), 3) == 0.137


if __name__ == "__main__":
    n = 0
    for k, f in list(globals().items()):
        if k.startswith("test_") and callable(f):
            f(); print("PASS", k); n += 1
    print(f"ALL PASS ({n})")
