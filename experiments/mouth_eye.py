"""LAB 12-14 — MouthEye: the namebits eye re-read through what his mouth has named (live form of
`hindsight_nb.py`, ALIVE 2/3 on judge seeds 7341-7343: lift .420/.710/.733 vs raw eye .334/.206/.398,
yoked .145/.258/.208). An arm candidate for J53's family on `paint="namebits"`; NOT wired into
pilot_b2 here (J53's file and prereg are the worker's).

Per ray the 9 numbers [distance, 8 name bits] become 2: [closeness, LIFT of the ray's look], where
LIFT = P(look nearest at a meal) / P(look nearest at any decision), both counted ONLINE from his own
life (base counts every decision; meal counts when his own meal counter rises, imprinting the look
nearest him on the observation BEFORE the step that ate). Tables start EMPTY and are carried across
death (they are his memory); `state()` / `load_state()` for a chain's carry. Lift is 0 until the first
meal. Width 1152 -> 256; the rest of the observation is passed untouched.

`YokedMouthEye` (MUST FAIL): identical, but each meal imprints the nearest look of a uniformly random
decision among the last 2,000 (own RNG, seeded seed + 6_007): same imprint count and timing, the mouth
did not name it. The world's random stream is never touched (width read from observe_pure, once).
"""
from __future__ import annotations

import numpy as np

from experiments.pilot_b import _Wrapper

NB = 8
CH = 1 + NB
N_CODES = 1 << NB


class MouthEye(_Wrapper):
    FORWARD_SET = ("_pending_obs", "_truncated", "_died")
    YOKED = False

    def __init__(self, env, seed: int = 0):
        super().__init__(env)
        self.n_vision = int(np.asarray(self.env.w.observe_pure()["vision"]).size)
        if self.n_vision % CH or self.n_vision // CH != 128:
            raise RuntimeError(f"MouthEye needs row128 namebits (1152 wide), got {self.n_vision}")
        self.n_rays = self.n_vision // CH
        self.meal = np.zeros(N_CODES, np.int64)
        self.base = np.zeros(N_CODES, np.int64)
        self.recent = np.full(2000, -1, np.int64)
        self.n_seen = 0
        self.last_meals = None
        self.prev_code = -1
        self.rng = np.random.default_rng(int(seed) + 6_007)
        import gymnasium as gym
        lo = np.asarray(env.observation_space.low, np.float32)
        hi = np.asarray(env.observation_space.high, np.float32)
        w = 2 * self.n_rays
        self.observation_space = gym.spaces.Box(
            np.r_[np.full(w, -np.inf, np.float32), lo[self.n_vision:]],
            np.r_[np.full(w, np.inf, np.float32), hi[self.n_vision:]], dtype=np.float32)

    def __getattr__(self, name):
        if name == "env" or name.startswith("__"):
            raise AttributeError(name)
        return getattr(self.env, name)

    def __setattr__(self, name, value):
        if name in MouthEye.FORWARD_SET and "env" in self.__dict__:
            setattr(self.env, name, value)
        else:
            object.__setattr__(self, name, value)

    # ---- his memory
    def state(self) -> dict:
        return {"meal": self.meal.copy(), "base": self.base.copy(), "recent": self.recent.copy(),
                "n_seen": self.n_seen, "rng": self.rng.bit_generator.state}

    def load_state(self, s: dict) -> None:
        self.meal, self.base, self.recent = s["meal"].copy(), s["base"].copy(), s["recent"].copy()
        self.n_seen = int(s["n_seen"])
        self.rng.bit_generator.state = s["rng"]

    def lift(self) -> np.ndarray:
        mt, bt = self.meal.sum(), self.base.sum()
        if mt == 0 or bt == 0:
            return np.zeros(N_CODES, np.float32)
        return ((self.meal / mt) / np.maximum(self.base / bt, 1e-4)).astype(np.float32)

    # ---- the eye
    def _rays(self, o):
        r = np.asarray(o[:self.n_vision], np.float32).reshape(self.n_rays, CH)
        d = r[:, 0]
        hit = d < 1.0
        codes = (np.rint(r[:, 1:]).astype(np.int64) << np.arange(NB)).sum(1)
        return d, hit, codes

    def _see(self, o):
        d, hit, codes = self._rays(o)
        code = int(codes[np.argmin(np.where(hit, d, 9.0))]) if hit.any() else -1
        if code >= 0:
            self.base[code] += 1
        self.recent[self.n_seen % len(self.recent)] = code
        self.n_seen += 1
        self.prev_code = code
        lut = self.lift()
        v = np.empty(2 * self.n_rays, np.float32)
        v[0::2] = np.where(hit, 1.0 - d, 0.0)
        v[1::2] = np.where(hit, lut[codes], 0.0)
        return np.r_[v, np.asarray(o[self.n_vision:], np.float32)].astype(np.float32)

    def _imprint(self):
        if self.YOKED:
            k = min(self.n_seen, len(self.recent))
            code = int(self.recent[self.rng.integers(k)]) if k else -1
        else:
            code = self.prev_code
        if code >= 0:
            self.meal[code] += 1

    def reset(self, **kw):
        o, info = self.env.reset(**kw)
        self.last_meals = info.get("meals")
        return self._see(o), info

    def step(self, action):
        o, r, term, trunc, info = self.env.step(action)
        m = info.get("meals")
        if m is not None and self.last_meals is not None and m > self.last_meals:
            for _ in range(int(m - self.last_meals)):
                self._imprint()
        self.last_meals = m
        return self._see(o), r, term, trunc, info


class YokedMouthEye(MouthEye):
    YOKED = True
