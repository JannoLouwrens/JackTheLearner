"""J46 / ruling 196: the world-side Box(n)->argmax adapter for B / B-mem.

(1) uniform Box draws act near-uniformly (no index favoured by the adapter);
(2) bsuite's own memory_len scorer still reads random 0.0 and oracle 1.0 when
    both act THROUGH the adapter (the wrapper does not move the scorer).
(2) needs bsuite (overlay venv `/data/tmp/j46/venv`, appended by overlay()).
Run: /data/venvs/jack-std/bin/python -m tests.test_battery_argmax
"""
import sys
import tempfile

import numpy as np
import gymnasium as gym

from experiments.battery.bsuite_env import ArgmaxAction, BsuiteGym, one_hot, overlay


class _Disc(gym.Env):
    def __init__(self, n):
        self.observation_space = gym.spaces.Box(-1, 1, (1,), np.float32)
        self.action_space = gym.spaces.Discrete(n)
        self.last = None

    def reset(self, *, seed=None, options=None):
        return np.zeros(1, np.float32), {}

    def step(self, a):
        self.last = a
        return np.zeros(1, np.float32), 0.0, False, False, {}


def test_uniform_box_draws_act_near_uniformly():
    for n in (2, 5):
        _uniform(n)


def _uniform(n):
    w = ArgmaxAction(_Disc(n))
    assert w.action_space.shape == (n,)
    w.action_space.seed(0)
    N = 20_000
    counts = np.zeros(n)
    for _ in range(N):
        w.step(w.action_space.sample())
        counts[w.env.last] += 1
    freq = counts / N
    assert np.all(np.abs(freq - 1.0 / n) < 0.02), freq


def test_one_hot_acts_its_index_and_bad_shape_refused():
    w = ArgmaxAction(_Disc(5))
    for i in range(5):
        w.step(one_hot(i, 5))
        assert w.env.last == i
    for bad, exc in ((lambda: w.step(np.zeros(3)), ValueError),
                     (lambda: ArgmaxAction(gym.make("Pendulum-v1")), TypeError)):
        try:
            bad()
        except exc:
            continue
        raise AssertionError(f"{exc.__name__} not raised")


IDS = ("memory_len/0", "memory_len/5")


def _score_through_wrapper(root, arm):
    overlay()
    import bsuite
    from bsuite.logging import csv_load
    from bsuite.experiments.memory_len import analysis as ml
    rng = np.random.default_rng(0)
    for bid in IDS:
        raw = bsuite.load_and_record_to_csv(bid, results_dir=f"{root}/{arm}", overwrite=True)
        core = raw
        while not hasattr(core, "_context"):
            core = core._environment
        env = ArgmaxAction(BsuiteGym(env=raw))
        for _ in range(raw.bsuite_num_episodes):
            env.reset()
            done = False
            while not done:
                if arm == "oracle":
                    a = one_hot(int(core._context[core._query]), env.n_actions)
                else:
                    a = rng.uniform(-1, 1, env.n_actions).astype(np.float32)
                _, _, done, _, _ = env.step(a)
    df, _ = csv_load.load_bsuite(f"{root}/{arm}")
    return float(ml.score(df))


def test_scorer_random_zero_oracle_one_through_wrapper():
    with tempfile.TemporaryDirectory() as tmp:
        r = _score_through_wrapper(tmp, "random")
        o = _score_through_wrapper(tmp, "oracle")
    print(f"  scorer through wrapper: random {r:.4f} oracle {o:.4f}")
    assert abs(r) < 0.05 and abs(o - 1.0) < 1e-6, (r, o)


if __name__ == "__main__":
    fails = 0
    tests = [(n, f) for n, f in list(globals().items()) if n.startswith("test_")]
    for name, f in tests:
        try:
            f()
            print("PASS", name)
        except Exception as e:  # noqa: BLE001
            fails += 1
            print("FAIL", name, repr(e))
    print(f"{len(tests) - fails}/{len(tests)}")
    sys.exit(1 if fails else 0)
