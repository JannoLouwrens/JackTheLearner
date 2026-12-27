"""experiments/forge/r5_size.py: its inputs are the reads' own cells, and its test keeps its 5 % and sees a gain."""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from experiments.forge import r5_size as M


def test_the_cells_are_the_ones_already_read():
    S = M.load()
    row = json.loads(open(os.path.join(os.path.dirname(M.__file__), "rounds/r4/reads.jsonl")).readline())
    means = json.loads(row["text"])["means"]
    assert abs(np.mean(S["r4", "BK1"]["sustained"]) - means["B+K1"]) < 1e-12
    assert abs(np.mean(S["r4", "K1R"]["sustained"]) - means["K1-R"]) < 1e-12
    assert all(len(v) == 10 for arms in S.values() for v in arms.values())
    assert "rerun" not in M.FILES
    # stay_alive's own look at the same ten cells, 12-26: 5.1 starvations and 3.12 meals for the seat, 11.0 and 2.20 for K1-R
    assert round(np.mean(S["r4", "BK1"]["starved"]), 1) == 5.1 and round(np.mean(S["r4", "BK1"]["meals"]), 2) == 3.12
    assert round(np.mean(S["r4", "K1R"]["starved"]), 1) == 11.0 and round(np.mean(S["r4", "K1R"]["meals"]), 2) == 2.20


def test_no_gain_is_seen_one_time_in_twenty_and_a_gain_more_with_more_seeds():
    rng, pool = np.random.default_rng(3), np.linspace(2, 4, 20)
    null = M.seen(pool, pool, 10, 800, rng)
    few, many = (M.seen(pool, pool, n, 400, rng, 1.2) for n in (8, 30))
    assert 0.02 < null < 0.08 and null < few < many and many > 0.9, (null, few, many)
    assert M.seen(pool, pool * 1.5, 20, 200, rng) < 0.01       # a worse arm is not shown better


if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_"):
            f(); print("PASS", n)
