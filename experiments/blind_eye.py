"""J17's must-fail arm: an eye with its width and no content.

`BlindEye(env)` hands the learner the world's observation with every VISION
number set to zero -- the same shape, the same audio / touch / proprio /
needs, the same world underneath (nothing in the simulation is touched: the
eye is still cast, its numbers are just not passed on). Rule:
docs/research/prereg/row128_vs_rays16.md (frozen, ruling 66), arm
`K-row128-blind`: if row128 beats 16 rays but NOT this arm, the gain was the
wider input, not sight.

Vision is the FIRST block of JackEnv's observation (jack_env.SENSES order);
its width is read from the world's own observe_pure(), never assumed.
"""
from __future__ import annotations

import numpy as np

from experiments.pilot_b import _Wrapper  # gymnasium.Wrapper


class BlindEye(_Wrapper):
    # pilot_b.PilotLives reads env.w / counters and WRITES these three through
    # whatever wraps the world (found 11-19 in handed_sense.HandedSense): reads
    # fall through, the named writes are forwarded, nothing else.
    FORWARD_SET = ("_pending_obs", "_truncated", "_died")

    def __init__(self, env):
        from experiments.jack_env import SENSES
        if SENSES[0] != "vision":
            raise RuntimeError("BlindEye: vision is no longer the first sense block")
        super().__init__(env)
        self.n_vision = None

    def __getattr__(self, name):
        if name == "env" or name.startswith("__"):
            raise AttributeError(name)
        return getattr(self.env, name)

    def __setattr__(self, name, value):
        if name in BlindEye.FORWARD_SET and "env" in self.__dict__:
            setattr(self.env, name, value)
        else:
            object.__setattr__(self, name, value)

    def _blind(self, o):
        if self.n_vision is None:
            # observe_pure, NOT observe: observe() draws from the world's random
            # stream (placebo, noise panel) and one extra draw would make this
            # arm's world differ from K-row128's (the planted test's control).
            self.n_vision = int(np.asarray(self.env.w.observe_pure()["vision"]).size)
            if not 0 < self.n_vision < o.shape[0]:
                raise RuntimeError(f"BlindEye: vision width {self.n_vision} vs obs {o.shape[0]}")
        o = np.array(o, dtype=np.float32, copy=True)
        o[:self.n_vision] = 0.0
        return o

    def reset(self, **kw):
        o, info = self.env.reset(**kw)
        return self._blind(o), info

    def step(self, action):
        o, r, term, trunc, info = self.env.step(action)
        return self._blind(o), r, term, trunc, info


class ShuffledEye(BlindEye):
    """J22's width-matched must-fail twin (ORDERS J22 (3); J17-2's
    `K-row128-shuffled`, frozen 11-22: "each step's ray values permuted:
    width and statistics kept, content destroyed"). Every observation's
    vision block is re-ordered by a fresh permutation of its RAYS -- whole
    [distance, material] pairs move together, so each channel keeps its
    values and the per-step multiset of rays is kept; WHERE each ray points
    is destroyed. Disclosed: what survives is non-directional ("food is
    visible somewhere, this near") -- the control asks whether the eye's
    ARRANGEMENT is what he learns from, not whether any vision helps.
    The permutation stream is the wrapper's own (seeded from the cell seed,
    offset), never the world's: the world underneath is the sighted arm's."""

    SEED_OFFSET = 7_919
    N_CH = 2

    def __init__(self, env, seed: int):
        super().__init__(env)
        self.rng = np.random.default_rng(int(seed) + self.SEED_OFFSET)

    def _blind(self, o):
        if self.n_vision is None:
            self.n_vision = int(np.asarray(self.env.w.observe_pure()["vision"]).size)
            if not 0 < self.n_vision < o.shape[0] or self.n_vision % self.N_CH:
                raise RuntimeError(f"ShuffledEye: vision width {self.n_vision} vs obs {o.shape[0]}")
        o = np.array(o, dtype=np.float32, copy=True)
        rays = o[:self.n_vision].reshape(-1, self.N_CH)
        o[:self.n_vision] = rays[self.rng.permutation(rays.shape[0])].reshape(-1)
        return o


class ShuffledBins(ShuffledEye):
    """J24's shuffled-bins twin for a LEARNER (ORDERS J24 (3): cells sighted /
    blind / shuffled-bins), the learner-side form of the hand forager's g6
    control (j24_bins_forager: food bins permuted by a fresh permutation every
    decision). The bins16 vision block is kind-major (fast_sim.bins16:
    N_KINDS rows x 16 azimuth bins, flattened); every observation's 16 bin
    COLUMNS are re-ordered by one fresh permutation shared by all kinds, so a
    bin keeps its kind profile (food AND water this near, in one direction)
    and the per-step multiset of bins is kept; WHICH direction it is in is
    destroyed. Disclosed: "food is visible somewhere, this near" survives (as
    in J22's ShuffledEye). Own RNG, never the world's."""

    def _blind(self, o):
        from experiments.fast_sim import BINS
        if self.n_vision is None:
            self.n_vision = int(np.asarray(self.env.w.observe_pure()["vision"]).size)
            if not 0 < self.n_vision < o.shape[0] or self.n_vision % BINS:
                raise RuntimeError(f"ShuffledBins: vision width {self.n_vision} vs obs {o.shape[0]}")
        o = np.array(o, dtype=np.float32, copy=True)
        b = o[:self.n_vision].reshape(-1, BINS)            # (kinds, 16)
        o[:self.n_vision] = b[:, self.rng.permutation(BINS)].reshape(-1)
        return o


class NoiseEye(BlindEye):
    """J53 / prereg e2b_why_blind arm N: the eye's WIDTH and SCALE with no
    information. Every observation's vision block is replaced by i.i.d.
    N(0, 1) numbers from the wrapper's OWN stream (seeded from the cell seed,
    offset), never the world's: the world underneath is NB's, byte for byte
    after the eye. VecNormalize then sees a unit-scale block of the same
    width as NB's, so N separates "a 1152-wide input poisons B" from "what
    the eye carries". Nothing outside the vision block moves (tested)."""

    SEED_OFFSET = 7_927

    def __init__(self, env, seed: int):
        super().__init__(env)
        self.rng = np.random.default_rng(int(seed) + self.SEED_OFFSET)

    def _blind(self, o):
        o = super()._blind(o)                      # width check + copy + zero
        o[:self.n_vision] = self.rng.standard_normal(self.n_vision).astype(np.float32)
        return o
