"""A life with fewer senses, from birth (page: docs/research/prereg/few_senses.md; plate_job page `few`). Opt-in; today's world is not touched.

GivenSenses hands the learner his 122 numbers with ear, touch and motion as they are, blank, or false. The eye and the needs are always true: no arm is blind or cannot feel hunger.
  mode "all"     as they are (today; through this same wrapper)
  mode "none"    ear, touch and motion are 0 on every look, acting and learning alike
  mode "motion"  motion true, ear and touch 0
  mode "false"   THE TWIN: ear, touch and motion out of his OWN earlier lives, played on in order from a random place, a new place each life: they change as true ones do and say
                 nothing about here. His first life has no earlier one and gets 0.
One size of net in every mode. Each look is changed once, so what he acted on is what he remembers."""
from __future__ import annotations

import numpy as np

from experiments.handed_sense import HandedSense
from experiments.senses_hidden import SENSE

GROUPS = ("ear", "touch", "motion")
MODES = {"all": {}, "none": dict.fromkeys(GROUPS, 0), "motion": dict.fromkeys(("ear", "touch"), 0), "false": dict.fromkeys(GROUPS, 1)}      # 0 blank, 1 false
LO, HI = SENSE["ear"][0], SENSE["motion"][1]


class GivenSenses(HandedSense):
    """HandedSense's wrapper (its read-through and forwarded writes); no number is added."""

    def __init__(self, env, mode, seed=0):
        if mode not in MODES:
            raise ValueError(mode)
        if env.observation_space.shape != (122,):
            raise ValueError("not the room's senses")
        super().__init__(env, mode="zero", encoding="radpi")
        self.kind, self.rng, self.observation_space = mode, np.random.default_rng([seed, 102]), env.observation_space
        self.past, self.n, self.start, self.at, self.first = np.zeros((4096, HI - LO), np.float32), 0, 0, None, None
        self.true, self.blank = dict.fromkeys(GROUPS, 0), dict.fromkeys(GROUPS, 0)        # looks on which the sense he got was the true one, and was all zeros

    def grown(self, o):
        o = np.asarray(o, np.float32)
        if self.n == len(self.past):
            self.past = np.concatenate([self.past, np.zeros_like(self.past)])
        self.past[self.n] = o[LO:HI]
        x, how = o.copy(), MODES[self.kind]
        if 1 in how.values() and self.start:
            if self.at is None or self.at >= self.start:                                   # only lives before this one
                self.at = int(self.rng.integers(self.start))
            other, self.at = self.past[self.at], self.at + 1
        else:
            other = np.zeros(HI - LO, np.float32)
        for s in GROUPS:
            i, j = SENSE[s]
            if s in how:
                x[i:j] = other[i - LO:j - LO] if how[s] else 0
            self.true[s] += bool((x[i:j] == o[i:j]).all())
            self.blank[s] += not x[i:j].any()
        self.n += 1
        return x

    def reset(self, **kw):
        e = self.env
        continuing = bool(getattr(e, "_truncated", False) and not getattr(e, "_died", False))
        o, info = e.reset(**kw)
        if not continuing:                                                                 # a new life; a truncation is the same one
            if self.n and self.first is None:
                self.first = self.n
            self.start, self.at = self.n, None
        return self.grown(o), info

    def step(self, action):
        o, r, term, trunc, info = self.env.step(action)
        return self.grown(o), r, term, trunc, info

    def record(self) -> dict:
        return dict(mode=self.kind, looks=self.n, first=self.first or self.n, true=self.true, blank=self.blank)


def fault(g, mode):
    """Why this record of what he was given is not that of `mode`, or None. Motion tells them apart: it holds his height, so a true one is never all zeros."""
    if not g or g["mode"] != mode or not g["looks"]:
        return f"given {g and g['mode']}"
    n, t, b = g["looks"], g["true"], g["blank"]
    ok = {"all": all(t[s] == n for s in GROUPS) and b["motion"] == 0,
          "none": all(b[s] == n for s in GROUPS),
          "motion": t["motion"] == n and b["motion"] == 0 and b["ear"] == b["touch"] == n,
          "false": b["motion"] == g["first"] < n and t["motion"] <= .01 * n}[mode]
    return None if ok else f"given {g}"
