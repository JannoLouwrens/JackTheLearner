"""experiments/pay_eater.py: the plan is the best one, and it gives the known answers.

    PYTHONPATH=. nice -n 19 /data/venvs/jack-std/bin/python tests/test_pay_eater.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from experiments.pay_eater import N, PAYS, live, plan, worth   # noqa: E402

E = np.arange(N + 1)


def test_no_simple_plan_beats_it():
    """Its value is what living by it earns, and no "set out below x" rule earns more."""
    for pay in PAYS:
        for D, gamma, cost, burn in ((50, 0.995, 0.05, 1), (200, 0.999, 0.05, 1), (200, 0.995, 0.0, 3)):
            go, V = plan(pay, D, gamma, cost, burn)
            for e in (N, 1500):
                mine = worth(go, D, pay, gamma, cost, burn, e)
                assert abs(mine - V[e]) < 0.05, (pay, D, e, mine, V[e])
                best = max(worth(E < x, D, pay, gamma, cost, burn, e) for x in range(0, N + 2, 250))
                assert best <= mine + 0.05, (pay, D, e, best, mine)


def test_known_answers():
    assert live(plan("flat", 200, 0.999, 0.05)[0], 200)["starts_full"]                  # a constant pay: eats past the set point
    need = live(plan("need", 200, 0.999, 0.05)[0], 200)
    assert not need["starts_full"] and need["sets_out_at"] < 0.8 and not need["starved"]  # paid by need, far-sighted: waits for hunger
    assert all(live(plan(p, 3100)[0], 3100)["starved"] for p in PAYS)                     # out of reach: dies under any pay


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f()
            print("PASS", k, flush=True)
