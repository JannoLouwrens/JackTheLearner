"""The mark of lab_ate_here.py as a sense a LEARNER lives with (LAB 12-27). Opt-in; no run uses it and no launcher names it yet.

OwnMark appends 16 numbers, one for each food bin of his eye: 0 where he has not eaten from what stands there, else HALF / (HALF + age), age = decisions
since he ate from it: 1 at the meal, 1/2 after one regrowth. It is computed from his own flat senses alone (felt speed, felt hunger, what he sees), so
it is not a handed sense. What a mark MEANS is not told him: that it is worth walking past, and for how long, is his to learn. A lost mark says nothing.
  mode "own"    his mark
  mode "false"  THE TWIN: as many marks, as old, each on a random spot 2-6 m away
  mode "zero"   the numbers present and always 0 (a net of the same size)
"""
from __future__ import annotations

import numpy as np

from experiments.handed_sense import HandedSense
from experiments.lab_ate_here import Mark

HALF, MODES = 251.0, ("own", "false", "zero")


class OwnMark(HandedSense):
    """HandedSense's wrapper (its read-through and forwarded writes), with the marks as the added numbers."""

    def __init__(self, env, mode="own", seed=0):
        if mode not in MODES:
            raise ValueError(mode)
        super().__init__(env, mode="zero", encoding="radpi")
        from gymnasium import spaces
        self.kind, self.mark = mode, Mark(seed, mode == "false")
        self.observation_space = spaces.Box(-np.inf, np.inf, (env.observation_space.shape[0] + 16,), np.float32)

    def grown(self, o):
        x = np.zeros(16) if self.kind == "zero" else HALF / (HALF + self.mark.look(o))
        return np.concatenate([o, x]).astype(np.float32)

    def reset(self, **kw):
        e = self.env
        continuing = bool(getattr(e, "_truncated", False) and not getattr(e, "_died", False))
        o, info = e.reset(**kw)
        if not continuing:                                            # a new life; a truncation is the same one
            self.mark.new_life()
        return self.grown(o), info

    def step(self, action):
        o, r, term, trunc, info = self.env.step(action)
        return self.grown(o), r, term, trunc, info
