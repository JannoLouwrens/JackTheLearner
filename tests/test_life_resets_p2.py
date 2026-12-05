"""J43 forge r2, arm P2: the life-boundary wipe (`pilot_b.life_resets_callback`).

Planted: a scripted run of dones (one life end every L decisions) drives the
callback on a fake model. (1) resets are appended only AT a life end, at the
first one >= each 50k mark; (2) a life spanning two marks fires ONE reset;
(3) over 300k with lives of 9k the count is within +-1 of K1's 300k//50k - 1
(K1's resets sit at 50k..250k = 5); (4) a mutant that ignores `dones` (fires
at the mark) is caught by (1); (5) run_b refuses P2 beside param_resets."""
import os
import sys
import types

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from experiments import pilot_b as pb


def _drive(cb, T, ends):
    model = types.SimpleNamespace(param_resets=None)
    cb.model = model
    cb._on_training_start()
    for n in range(1, T + 1):
        cb.num_timesteps = n
        cb.locals = {"dones": np.array([n in ends])}
        cb._on_step()
    return model.param_resets


def test_fires_only_at_life_ends_after_marks():
    ends = set(range(9000, 300_001, 9000))
    got = _drive(pb.life_resets_callback(50_000), 300_000, ends)
    assert got == [54_000, 108_000, 153_000, 207_000, 252_000]
    assert all(x in ends for x in got)
    assert abs(len(got) - 5) <= 1


def test_long_life_spanning_two_marks_fires_once():
    got = _drive(pb.life_resets_callback(50_000), 130_000, {40_000, 120_000})
    assert got == [120_000]


def test_mutant_ignoring_dones_is_caught():
    def mutant(every):
        cb = pb.life_resets_callback(every)
        real = cb._on_step

        def on_step():
            cb.locals = {"dones": np.array([True])}
            return real()
        cb._on_step = on_step
        return cb
    ends = set(range(9000, 300_001, 9000))
    got = _drive(mutant(50_000), 300_000, ends)
    assert got[0] == 50_000 and got[0] not in ends   # the check in test 1 fails it


def test_run_b_refuses_both_reset_arms():
    import inspect
    src = inspect.getsource(pb.run_b)
    guard = src.index("life_reset_every and param_resets are two reset arms")
    assert guard < src.index("model.learn(")


if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_") and callable(f):
            f(); print("PASS", n)
