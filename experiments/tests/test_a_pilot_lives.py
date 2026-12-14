"""J37 pilot build (a_pilot_s2.md "owed before launch"): the life logger, the lr-0 twin overrides,
the late-window reader. The defaults must leave every earlier list byte-equal."""
import json
import os

import gymnasium as gym
import numpy as np

from experiments.brain_a import in_world as W


def _refuses(f):
    try:
        f()
    except ValueError:
        return
    raise AssertionError("not refused")


class _Fake(gym.Env):
    """Dies every `span` steps; eats once every 10 steps of a life."""
    observation_space = gym.spaces.Box(-1, 1, (2,), np.float32)
    action_space = gym.spaces.Box(-1, 1, (2,), np.float32)

    def __init__(self, span):
        self.span, self.k = span, 0

    def reset(self, *, seed=None, options=None):
        self.k = 0
        return np.zeros(2, np.float32), {}

    def step(self, a):
        self.k += 1
        te = self.k >= self.span
        return np.zeros(2, np.float32), 0.0, te, False, {"meals_this_life": self.k // 10,
                                                         "death_cause": "energy" if te else ""}


def _live(tmp, span, steps):
    e = W.LifeLog(_Fake(span), str(tmp))
    e.reset(seed=4101)
    for _ in range(steps):
        _, _, te, _, _ = e.step(np.zeros(2))
        if te:
            e.reset()
    e.close()
    return [json.loads(x) for f in os.listdir(tmp) for x in open(os.path.join(tmp, f))]


def test_logger_writes_each_life_and_the_unfinished_one(tmp_path):
    lives = _live(tmp_path, 100, 250)
    assert [(l["start"], l["decisions"], l["meals"], l["cause"]) for l in lives] == [
        (0, 100, 10, "energy"), (100, 100, 10, "energy"), (200, 50, 5, "unfinished")]
    assert all(l["seed"] == 4101 and l["train"] is False for l in lives)   # main process = test env


def test_reader_late_window_is_total_decisions(tmp_path):
    # 4 envs in lockstep: env step 37,500 = 150k total. One env, lives of 10k env steps (40k total).
    with open(tmp_path / "lives_1_1.jsonl", "w") as f:
        for i in range(8):     # starts 0..70k env steps; meals = i
            f.write(json.dumps({"start": i * 10_000, "decisions": 10_000, "meals": i,
                                "cause": "energy", "seed": 4101}) + "\n")
        f.write(json.dumps({"start": 40_000, "decisions": 5, "meals": 99, "cause": "unfinished",
                            "seed": 4101}) + "\n")
        # sheeprl's end-of-run test episode (main process): a late-looking life that must not count
        f.write(json.dumps({"start": 40_000, "decisions": 1_000, "meals": 500, "cause": "energy",
                            "seed": 4101, "train": False}) + "\n")
    r = W.read_lives(str(tmp_path))
    assert r["test_lives_excluded"] == 1
    # late = start*4 >= 150k and end*4 <= 300k -> starts 40k, 50k, 60k (end 70k*4=280k); 70k ends 80k*4=320k
    assert r["late_lives"] == 3 and abs(r["late_meals_a_life"] - 5.0) < 1e-12
    # MUTANT: reading env-local steps as total decisions would take no life (all end <= 80k < 150k)
    assert W.read_lives(str(tmp_path), n_envs=1)["late_lives"] == 0


def test_reader_refuses_an_empty_log(tmp_path):
    _refuses(lambda: W.read_lives(str(tmp_path)))


def test_defaults_byte_equal_and_options_add_only_their_lines():
    base = W.overrides(600, preset="a2off", world="s2")
    assert not any("life_log" in o or "optimizer.lr" in o for o in base)
    twin = W.overrides(600, preset="a2off", world="s2", lr0=True, life_log="/x")
    assert twin[:len(base)] == base
    assert twin[len(base):] == ["+env.wrapper.life_log=/x", "algo.optimizer.lr=0"]
    _refuses(lambda: W.overrides(600, life_log="/x"))          # pilot world: no logger


def test_make_wraps_only_when_asked():
    plain = W.make(4101, world="s2")
    logged = W.make(4101, world="s2", life_log="/tmp/_jack_lifelog_test")
    assert type(plain).__name__ == "JackEnv" and type(logged).__name__ == "_LifeLog"


def test_pilot_kernel_keeps_the_preamble_and_refuses_off_prereg_seeds():
    flat = W.kernel_body()
    head = flat[: flat.index(W._KERNEL_TAIL)]
    for seed, lr0 in ((4101, False), (4102, False), (4101, True)):
        t = W.pilot_kernel_body(seed, lr0)
        assert t.startswith(head)
        assert f"_NAME, _SEED, _LR0, _WORLD = {W.pilot_name(seed, lr0)!r}, {seed}, {lr0!r}, \"s2\"\n" in t
        assert 'preset="a2off", world=_WORLD, lr0=_LR0, life_log=_LIVES' in t
        compile(t, "job", "exec")
    assert W.PILOT_N == 300_000 and W.PILOT_DEADLINE_S <= 8.5 * 3600
    _refuses(lambda: W.pilot_name(3001))              # a race seed: never
    _refuses(lambda: W.pilot_name(4102, lr0=True))    # the twin is 4101's only


if __name__ == "__main__":       # no pytest in jack-std: python -m experiments.tests.test_a_pilot_lives
    import pathlib
    import tempfile
    for k, f in sorted(globals().items()):
        if k.startswith("test_"):
            if "tmp_path" in f.__code__.co_varnames[:f.__code__.co_argcount]:
                with tempfile.TemporaryDirectory() as d:
                    f(pathlib.Path(d))
            else:
                f()
            print("PASS", k)
