"""J46 (ruling 196): the battery's worlds as gymnasium envs, and the WORLD-SIDE
adapter that lets brain B / B-mem (SAC, Box actions) act in a Discrete(n) world.

Ruling 196: adapt the world, not the brain. `ArgmaxAction` turns a Discrete(n)
action space into Box(-1, 1, (n,)); the world takes argmax of the vector. B's
learner is untouched (no discrete SAC). A (DreamerV3) takes `BsuiteGym`
directly (Discrete native).

`BsuiteGym`: bsuite dm_env -> gymnasium. obs flattened to Box(k,), Discrete
actions, LAST step -> terminated (bsuite episodes have no truncation).
bsuite is NOT in jack-std: the box smoke uses the overlay `/data/tmp/j46/venv`
(appended to sys.path by `overlay()`, so jack-std's own packages win).
"""
from __future__ import annotations

import sys

import gymnasium as gym
import numpy as np

OVERLAY = "/data/tmp/j46/venv/lib/python3.12/site-packages"


def overlay() -> None:
    if OVERLAY not in sys.path:
        sys.path.append(OVERLAY)


class BsuiteGym(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, bsuite_id: str = "memory_len/15", env=None):
        if env is None:
            overlay()
            import bsuite
            env = bsuite.load_from_id(bsuite_id)
        self._e = env
        k = int(np.prod(self._e.observation_spec().shape))
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (k,), np.float32)
        self.action_space = gym.spaces.Discrete(int(self._e.action_spec().num_values))

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        return np.asarray(self._e.reset().observation, np.float32).ravel(), {}

    def step(self, action):
        ts = self._e.step(int(np.asarray(action).reshape(-1)[0]))
        return (np.asarray(ts.observation, np.float32).ravel(), float(ts.reward or 0.0),
                bool(ts.last()), False, {})


class ArgmaxAction(gym.ActionWrapper):
    """Discrete(n) world -> Box(-1, 1, (n,)) for a Box-action brain; acts argmax.
    Ties (measure zero for a continuous policy) break to the lowest index."""

    def __init__(self, env: gym.Env):
        super().__init__(env)
        if not isinstance(env.action_space, gym.spaces.Discrete):
            raise TypeError("ArgmaxAction wraps a Discrete action space only")
        self.n_actions = int(env.action_space.n)  # not `n`: s2_mem reads env.n as a life counter
        self.action_space = gym.spaces.Box(-1.0, 1.0, (self.n_actions,), np.float32)

    def action(self, a):
        a = np.asarray(a, np.float64).reshape(-1)
        if a.shape != (self.n_actions,):
            raise ValueError(f"ArgmaxAction: action shape {a.shape} != ({self.n_actions},)")
        return int(np.argmax(a))


def one_hot(i: int, n: int) -> np.ndarray:
    """The Box action that acts `i` through ArgmaxAction (the scorer's oracle uses it)."""
    v = -np.ones(n, np.float32)
    v[int(i)] = 1.0
    return v
