"""MouthEye (LAB 12-14). Stub env with planted meals, plus a real e2nb smoke.
    PYTHONPATH=. nice -19 /data/venvs/jack-std/bin/python -m experiments.tests.test_mouth_eye
"""
import sys

import numpy as np


class _W:
    def observe_pure(self):
        return {"vision": np.zeros(1152, np.float32)}


import gymnasium as _gym


class _Stub(_gym.Env):
    """128 rays; ray 0 is nearest and wears FOOD (code 38) on meal steps, a WALL (161) otherwise;
    rays 1..127 wear 161 far away. Meals every 10th step."""
    def __init__(self):
        import gymnasium as gym
        self.w = _W()
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (1152 + 4,), np.float32)
        self.action_space = gym.spaces.Box(-1, 1, (2,), np.float32)
        self.t, self.meals = 0, 0

    def _obs(self):
        r = np.zeros((128, 9), np.float32)
        r[:, 0] = 0.9
        r[:, 1:] = [(161 >> b) & 1 for b in range(8)]
        if self.t % 10 == 9:                      # next step eats: food at the mouth now
            r[0, 0], r[0, 1:] = 0.01, [(38 >> b) & 1 for b in range(8)]
        else:
            r[0, 0] = 0.5
        return np.r_[r.reshape(-1), np.arange(4, dtype=np.float32)]

    def reset(self, **kw):
        return self._obs(), {"meals": self.meals}

    def step(self, a):
        if self.t % 10 == 9:
            self.meals += 1
        self.t += 1
        return self._obs(), 0.0, False, False, {"meals": self.meals}


def main() -> int:
    from experiments.mouth_eye import MouthEye, YokedMouthEye
    fails = []
    e = MouthEye(_Stub(), seed=1)
    o, _ = e.reset()
    assert o.shape == (256 + 4,) and e.observation_space.shape == o.shape, o.shape
    if np.any(o[1:256:2]):
        fails.append("lift non-zero before any meal")
    for _ in range(200):
        o, *_ = e.step(np.zeros(2))
    if e.meal[38] != 20 or e.meal.sum() != 20:
        fails.append(f"imprints {e.meal[38]}/{e.meal.sum()} != 20 food")
    lut = e.lift()
    if not lut[38] > 5 * lut[161]:
        fails.append(f"food lift {lut[38]:.2f} not >> wall {lut[161]:.2f}")
    if not np.allclose(o[256:], np.arange(4)):
        fails.append("rest of observation altered")
    y = YokedMouthEye(_Stub(), seed=1)       # MUST FAIL to name food
    y.reset()
    for _ in range(200):
        y.step(np.zeros(2))
    if y.meal.sum() != 20 or y.meal[38] > 6:
        fails.append(f"yoked imprints {y.meal.sum()}, food {y.meal[38]} (should be mostly wall)")
    s = e.state()                             # carry: a reloaded copy == the original
    e2 = MouthEye(_Stub(), seed=99)
    e2.load_state(s)
    if not np.array_equal(e2.lift(), e.lift()):
        fails.append("state round-trip changed lift")
    # real world smoke: e2nb, random actions; the world underneath is untouched
    from experiments.pilot_b2 import PILOT_RULE, pilot_world
    mk = lambda: pilot_world("E2NB-B", PILOT_RULE["food_floor_only"], PILOT_RULE["eye_frame"],  # noqa
                             PILOT_RULE["motor_frame"], PILOT_RULE["native_substep"])(7391)
    raw, wr = mk(), MouthEye(mk(), seed=7391)
    raw.action_space.seed(7391)
    o0, _ = raw.reset(seed=7391)
    o1, _ = wr.reset(seed=7391)
    for i in range(300):
        a = raw.action_space.sample()
        o0, *_ = raw.step(a)
        o1, *_ = wr.step(a)
        if not np.array_equal(o0[1152:], o1[256:]):
            fails.append(f"world diverged at {i}")
            break
    if wr.base.sum() == 0:
        fails.append("base table never filled in the real world")
    print("FAIL" if fails else "ALL PASS", fails)
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
