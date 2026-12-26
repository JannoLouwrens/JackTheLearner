"""ORDERS J68 (L7, ruling 260): brain B TOLD the way. Four more inputs, the arrow of the hand memory M.

An answer worked out from the simulator, never his: a learnability check asks whether a learner USES it.

`ToldPlace(env, seed)` appends [cos, sin (body frame), distance / 18 m, "I have one"] of the place
`stage2_venue.MemoryForager` would walk to now: the food in sight it finds worth walking to, else its nearest ripe
remembered place, else four zeros. `scramble=True` is M-x's arrow: every REMEMBERED place replaced by a random one
(food in sight is still pointed at truly, as M-x walks to it truly).

M's table is not one line edited. Its two "I am stuck, try elsewhere" rules are held off, because here M does not
steer: a learner that has not learned to walk would trip them every 10 s and the arrow would go out for 50 s.
`recall_only=True` (prereg/l7_places.md): no arrow while food worth walking to is in sight, so the arrow says only what his
eyes cannot. With `false_places=True` its twin: the SAME table, lit at the same moments of the same walk, but each remembered
place is shown as one random legal spot with no food within CLEAR metres, fixed for as long as it is remembered. Only the
place is false, and it is always false: a lie kept for a whole life that fell beside a food was a true arrow for that life
(timing seed 979, 12-26: 30 % of a twin's looks).
On the step a life ends the arrow is held (the body in the world is already the next one's; nothing learns from it).
"""
from __future__ import annotations

import math

import numpy as np

from experiments.j24_bins_forager import N_BINS, BinsForager
from experiments.pilot_b import _Wrapper
from experiments.stage2_venue import MERGE, MemoryForager

DIST_M = 18.0
N_EXTRA = 4
CLEAR = 1.5        # his food sight in this room; the anchored foods creep only millimetres


class _Saw(BinsForager):
    """Notes which food bin R is sent after (None: nothing worth walking to in sight)."""
    saw = None

    def act(self, o):
        food = np.asarray(o, dtype=float)[:N_BINS]
        self.saw = int(np.argmax(food)) if food.max() > 0.0 else None
        return super().act(o)


class Pointer(MemoryForager, _Saw):          # MemoryForager's super().act is _Saw's
    def where(self, o):
        """(place, "sight" | "recall") M would walk to on this look, or (None, None)."""
        from experiments.fast_sim import body_yaw
        self.goal_best, self.goal_stall = math.inf, 0             # not M's legs: never "stuck"
        self.ignore_food, self.best, self.stall, self.saw = False, 0.0, 0, None
        self.act(o)
        if self.goal is not None:
            return self.goal["use"], "recall"
        if self.saw is None:
            return None, None
        x, y = self.env.w.data.xpos[self.env.w.rover_bid][:2]
        r = (1.0 - float(o[self.saw])) * 8.0
        az = 2 * math.pi * self.saw / N_BINS + body_yaw(self.env.w)
        return (float(x) + r * math.cos(az), float(y) + r * math.sin(az)), "sight"


class ToldPlace(_Wrapper):
    FORWARD_SET = ("_pending_obs", "_truncated", "_died")

    def __init__(self, env, seed: int, scramble: bool = False, recall_only: bool = False, false_places: bool = False):
        super().__init__(env)
        if false_places and (scramble or not recall_only):
            raise ValueError("false_places is recall_only's twin, on the true table")
        self.recall_only = recall_only
        self.fake = np.random.RandomState(seed * 7919 + 41) if false_places else None
        from gymnasium import spaces
        n = env.observation_space.shape[0] + N_EXTRA
        self.observation_space = spaces.Box(-np.inf, np.inf, (n,), np.float32)
        self.m = Pointer(env, seed, scramble=scramble)
        self.last = np.zeros(N_EXTRA, np.float32)
        # the reader refuses a cell whose arrow is not what its arm's name says
        self.told = {"looks": 0, "sight": 0, "recall": 0, "recall_true": 0}

    def __getattr__(self, name):
        if name == "env" or name.startswith("__"):
            raise AttributeError(name)
        return getattr(self.env, name)

    def __setattr__(self, name, value):
        if name in ToldPlace.FORWARD_SET and "env" in self.__dict__:
            setattr(self.env, name, value)
        else:
            object.__setattr__(self, name, value)

    def _arrow(self, o):
        from experiments.fast_sim import body_yaw
        w = self.env.w
        xy, how = self.m.where(o)
        self.told["looks"] += 1
        if how is None or (how == "sight" and self.recall_only):
            self.last = np.zeros(N_EXTRA, np.float32)
            return self.last
        self.told[how] += 1
        if self.fake is not None:
            if "shown" not in self.m.goal:                    # a new place in his table: one lie, kept
                legal = w.legal_spawns()
                foods = np.array([w.data.xpos[w.model.body(n).id][:2] for n in self.env.floor_foods])
                legal = legal[np.linalg.norm(legal[:, None, :2] - foods[None], axis=-1).min(1) > CLEAR]
                self.m.goal["shown"] = tuple(float(v) for v in legal[self.fake.randint(len(legal))])
            xy = self.m.goal["shown"]
        if how == "recall":
            self.told["recall_true"] += any(math.dist(xy, w.data.xpos[w.model.body(n).id][:2]) < MERGE
                                            for n in self.env.floor_foods)
        x, y = w.data.xpos[w.rover_bid][:2]
        b = math.atan2(xy[1] - y, xy[0] - x) - body_yaw(w)
        self.last = np.array([math.cos(b), math.sin(b), math.dist(xy, (x, y)) / DIST_M, 1.0], np.float32)
        return self.last

    def reset(self, **kw):
        o, info = self.env.reset(**kw)
        self.m.new_life()
        return np.concatenate([o, self._arrow(o)]).astype(np.float32), info

    def step(self, action):
        o, r, term, trunc, info = self.env.step(action)
        x = self.last if term else self._arrow(o)
        return np.concatenate([o, x]).astype(np.float32), r, term, trunc, info
