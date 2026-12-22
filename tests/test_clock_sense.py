"""J63: the clock tells the time and only the time; the world under it is untouched; a cut run's clock goes on.

    PYTHONPATH=. nice -n 19 /data/venvs/jack-std/bin/python tests/test_clock_sense.py
"""
import pickle
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from experiments import stage2_venue as V              # noqa: E402
from experiments import stage2_venue_v6 as V6          # noqa: E402
from experiments.clock_sense import HALF, ClockSense   # noqa: E402

T = lambda n: n / (n + HALF)


class Toy:
    """Meals and deaths where we say."""
    def __init__(self, eat=(), die=(), cut=()):
        from gymnasium import spaces
        self.observation_space, self.action_space = spaces.Box(-1, 1, (3,)), spaces.Box(-1, 1, (1,))
        self.eat, self.die, self.cut, self.n, self.m = eat, die, cut, 0, 0
        self._truncated = self._died = False

    def _meals(self):
        return self.m

    def reset(self, **kw):
        self._truncated = self._died = False
        return np.zeros(3), {}

    def step(self, a):
        self.n += 1
        self.m += self.n in self.eat
        self._died, self._truncated = self.n in self.die, self.n in self.cut
        return np.zeros(3), 0.0, self._died, self._truncated, {}


def toy(**kw):
    import gymnasium as gym
    t = Toy(**kw)
    t.__class__ = type("ToyEnv", (Toy, gym.Env), {})
    return ClockSense(t)


def walk(env, n):
    o, seen = env.reset()[0], []
    for _ in range(n):
        o, _, te, tr, _ = env.step(None)
        seen.append(tuple(o[-2:]))
        if te or tr:
            env.reset()
    return np.array(seen)


def test_counts():
    x = walk(toy(eat=(3,), die=(6,), cut=(9,)), 11)
    born = [1, 2, 3, 4, 5, 6, 1, 2, 3, 4, 5]                 # death at 6 starts a new life; the cut at 9 does not
    fed = [1, 2, 0, 1, 2, 3, 1, 2, 3, 4, 5]
    assert np.allclose(x[:, 0], [T(n) for n in born]) and np.allclose(x[:, 1], [T(n) for n in fed])


def world():
    with V6.world("V6s", V6.GATE["V6s"]):
        return V.make_env("V6s", 4497)


def test_the_world_under_it_is_untouched_and_it_tells_no_place():
    from experiments.e1b_unstuck_ceiling import UnstuckPlanner
    plain, clock = world(), ClockSense(world())
    a, b = plain.reset(seed=4497)[0], clock.reset(seed=4497)[0]
    p, n, last, ate = UnstuckPlanner(plain, 4497), 0, 0, 0
    for n in range(1, 701):
        act, m = p.act(a), plain._meals()
        a, ra, ta, _, _ = plain.step(act)
        b, rb, tb, _, _ = clock.step(act)
        assert np.array_equal(np.asarray(a, np.float32), b[:-2]) and ra == rb and ta == tb
        assert not ta, "pick a seed that lives"
        if plain._meals() > m:
            last, ate = n, ate + 1
        assert np.allclose(b[-2:], [T(n), T(n - last)])
    assert ate >= 2 and clock.observation_space.shape == b.shape


def test_a_cut_run_goes_on():
    """In the life logger the chains wrap every world in, pickled in mid-life."""
    from experiments.forge import r1_run as rr
    e = rr.carried_lives_cls()(ClockSense(world()))
    e.reset(seed=4497)
    rng = np.random.RandomState(0)
    acts = rng.uniform(-1, 1, (120,) + e.action_space.shape).astype(np.float32)
    for x in acts[:60]:
        e.step(x)
    f = pickle.loads(pickle.dumps(e, protocol=pickle.HIGHEST_PROTOCOL))
    for x in acts[60:]:
        o, q = e.step(x)[0], f.step(x)[0]
        assert np.array_equal(o, q)
    assert np.isclose(o[-2], T(120))


if __name__ == "__main__":
    for k, t in list(globals().items()):
        if k.startswith("test_"):
            t()
            print("ok", k, flush=True)
