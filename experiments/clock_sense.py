"""J63's owed control: a learner TOLD THE TIME, and nothing else (`docs/FIELD_WATCH.md` N1; prereg/stage2_venue_v7.md, Branches).

On a published task that seemed to need memory, a memoryless net given the time step scored 91.7 against the LSTM's 95.0
(2610.33816). So "this world pays for memory" needs a memory learner to beat this one. ClockSense appends two numbers:

  decisions since he was born, and decisions since his last meal (since birth until he has eaten this life),

each as t / (t + HALF): 0 now, 1/2 after one regrowth at d = 0.75, towards 1. No place, no food, no sight. A handed sense:
scored and ineligible, never his. Built opt-in; no run uses it and no launcher names it yet.
"""
from __future__ import annotations

import numpy as np

from experiments.handed_sense import HandedSense

HALF = 251.0               # decisions: 0.75 x 66.9 s / 0.2 s


class ClockSense(HandedSense):
    """HandedSense's wrapper (its read-through and forwarded writes), with the clock as the handed numbers."""

    def __init__(self, env):
        super().__init__(env, mode="zero", encoding="radpi")          # two numbers
        self.born, self.fed, self.meals = 0, 0, None

    def extra(self) -> np.ndarray:
        return np.array([self.born / (self.born + HALF), self.fed / (self.fed + HALF)], np.float32)

    def reset(self, **kw):
        e = self.env
        continuing = bool(getattr(e, "_truncated", False) and not getattr(e, "_died", False))
        o, info = e.reset(**kw)
        if not continuing:                                            # a new life; a truncation is the same one
            self.born = self.fed = 0
        self.meals = self.env._meals()
        return np.concatenate([o, self.extra()]).astype(np.float32), info

    def step(self, action):
        o, r, term, trunc, info = self.env.step(action)
        n = self.env._meals()
        self.born += 1
        self.fed = 0 if n > self.meals else self.fed + 1
        self.meals = n
        return np.concatenate([o, self.extra()]).astype(np.float32), r, term, trunc, info
