"""experiments/forge/r4_twenty.py: the two rounds side by side, and the rerun's odds."""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from experiments.forge import r4_twenty as M


def test_r4_scores_are_the_reads_own():
    # the read of record, on the board, was printed by the locked reader; this must agree to the digit
    row = json.loads(open(os.path.join(os.path.dirname(M.__file__), "rounds/r4/reads.jsonl")).readline())
    means = json.loads(row["text"])["means"]
    S = M.scores()
    for a in M.ARMS.values():
        assert sorted(S["r4", a]) == list(range(1471, 1481))
        assert sorted(S["r3", a]) == list(range(1461, 1471))
        assert abs(np.mean(list(S["r4", a].values())) - means[a]) < 1e-12, a


def test_two_sided_p_is_honest_and_sees_a_shift_either_way():
    rng = np.random.default_rng(1)
    ps = [M.two_sided(rng.normal(size=10), rng.normal(size=10), rng, 400) for _ in range(600)]
    assert 0.025 < np.mean(np.array(ps) <= 0.05) < 0.08
    a = np.linspace(.1, .2, 10)
    assert M.two_sided(a, a + .5, rng) < 0.001 and M.two_sided(a + .5, a, rng) < 0.001


def test_rerun_odds_hold_the_line_and_rise_with_the_gain():
    rng = np.random.default_rng(2)
    seat, arm = np.linspace(.3, .7, 20), np.linspace(.5, .9, 20)     # the arm's own lead must not leak in
    null, some, big = (M.rerun_names(seat, arm, g, 600, rng) for g in (0, .08, .3))
    assert null <= 0.08 and null < some < big and big > 0.98, (null, some, big)


if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_"):
            f(); print("PASS", n)
