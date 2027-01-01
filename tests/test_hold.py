"""experiments/hold.py. Run: PYTHONPATH=. nice -n 19 /data/venvs/jack-std/bin/python tests/test_hold.py"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from experiments import pilot_b as B
B._single_thread()
import gymnasium as gym                                                     # noqa: E402
import jax                                                                  # noqa: E402
from sbx import SAC                                                         # noqa: E402
from stable_baselines3.common.vec_env import DummyVecEnv                    # noqa: E402
from experiments import hold as L                                           # noqa: E402


class Line(gym.Env):
    """Pay 1 a decision. Dies after `die` decisions, or is cut (never dying) after `cut`."""
    observation_space = gym.spaces.Box(-1, 1, (2,), np.float32)
    action_space = gym.spaces.Box(-1, 1, (1,), np.float32)

    def __init__(self, die=None, cut=None):
        self.die, self.cut, self.lived = die, cut, 0

    def look(self):
        return np.array([self.t / 20 if self.die else 0., 1.], np.float32)

    def reset(self, **k):
        self.t = 0
        return self.look(), {}

    def step(self, a):
        self.t += 1
        self.lived += 1
        return self.look(), 1.0, self.t == self.die, self.t == self.cut, {}


def test_the_hold_by_hand():
    e = L.HeldEnv(Line(die=6), 4, .5)
    e.reset()
    o, r, term, _, i = e.step([0.])
    assert (r, term, i["held"]) == (1.875, False, 4)
    o, r, term, _, i = e.step([0.])
    assert (r, term, i["held"]) == (1.5, True, 2), "death ends the hold"


def value(k, g=.9, T=6_000, **line):
    e = Line(**line)
    m = L.HeldSAC("MlpPolicy", DummyVecEnv([lambda: L.HeldEnv(e, k, g)]), gamma=g, learning_rate=1e-3, learning_starts=200, train_freq=1, gradient_steps=k, batch_size=64,
                  ent_coef=1e-6, tau=.02, policy_kwargs=dict(net_arch=[64, 64]), replay_buffer_class=L.HeldReplay, replay_buffer_kwargs=dict(gamma=g), seed=0)
    m.learn(T)
    assert m.num_timesteps == e.lived, "the clock is decisions lived"
    q = m.policy.qf.apply(m.policy.qf_state.params, np.array([[0., 1.]], np.float32), np.zeros((1, 1), np.float32))
    return float(np.mean(q)), m


def test_the_target_by_hand():
    """What a life is worth does not depend on how long he holds: 18 decisions to the death = (1 - .9^18) / .1; cut every 30, never dying = 1 / .1.
    A memory that forgets how long a hold was gives a wrong worth; planted below."""
    dies, never = (1 - .9 ** 18) / .1, 10.0
    for k in (1, 4):
        a, m = value(k, die=18)
        b, _ = value(k, cut=30)
        print("   hold", k, "worth", round(a, 2), "of", round(dies, 2), "|", round(b, 2), "of 10")
        assert abs(a - dies) < .35 and abs(b - never) < .35
        p = m.replay_buffer.powers[:m.replay_buffer.size(), 0]
        assert set(np.round(np.log(p) / np.log(.9)).astype(int).tolist()) == ({1} if k == 1 else {4, 2})
    class Wrong(L.HeldReplay):
        def add(self, o, n, a, r, d, infos):
            super().add(o, n, a, r, d, [dict(i, held=1) for i in infos])
    own, L.HeldReplay = L.HeldReplay, Wrong
    try:
        assert value(4, cut=30)[0] > 12, "a wrong discount must be caught"
    finally:
        L.HeldReplay = own


def test_hold_1_is_today():
    from experiments import pilot_b2 as B2
    R, made = B2.PILOT_RULE, []
    own_b, own_l = B.make_b, B.PilotLives

    def run(k, size=None):
        def catch(*a, **kw):
            kw = kw if size is None else dict(kw, buffer_size=size)
            made.append((own_b if k is None else L.held_make_b(own_b, k))(*a, **kw))
            return made[-1]
        B.make_b, B.PilotLives = catch, own_l if k is None else L.held_lives(k)
        try:
            return B2.run_pilot_cell("R4-BK1", 7, R["food_floor_only"], T=5_600, eye_frame="body", motor_frame="body", native_substep=True)
        finally:
            B.make_b, B.PilotLives = own_b, own_l
    a, b, c = run(None), run(1), run(4)
    assert a["lives"] == b["lives"] and a["decisions"] == b["decisions"] == 5_600
    same = lambda x, y: all(np.array_equal(p, q) for p, q in zip(jax.tree.leaves(x), jax.tree.leaves(y)))
    for f in ("actor_state", "qf_state"):
        assert same(getattr(made[0].policy, f).params, getattr(made[1].policy, f).params), f
    assert made[0]._n_updates == made[1]._n_updates > 500
    assert not same(made[0].policy.qf_state.params, made[2].policy.qf_state.params)
    # hold 4: the clock, the updates a decision, the lives
    assert 5_600 <= c["decisions"] < 5_632 and sum(x["decisions"] for x in c["lives"]) == c["decisions"]
    assert abs(made[2]._n_updates - made[0]._n_updates) <= 32 and 1_400 <= made[2].replay_buffer.size() <= 1_420
    e = run(64)
    assert 5_600 <= e["decisions"] < 5_664 and sum(x["decisions"] for x in e["lives"]) == e["decisions"] and abs(made[3]._n_updates - made[0]._n_updates) <= 64
    whole = L.gap(made[0], late=3_000)
    assert whole["looks"] > 50
    # J73's first flight: his memory holds exactly the life he lived. Full, nothing lost: the same life, the same numbers. One learning block less room, and it did forget.
    run(None, 5_600), run(None, 5_568)
    assert made[4].replay_buffer.full and made[4].replay_buffer.pos == 0 and L.gap(made[4], late=3_000) == whole
    try:
        L.gap(made[5], late=3_000)
    except ValueError:
        pass
    else:
        raise AssertionError("a memory that forgot must be caught")
    with __import__("tempfile").TemporaryDirectory(dir="/data/tmp") as d:
        made[2].save(d + "/b.zip")
        assert same(SAC.load(d + "/b.zip").policy.qf_state.params, made[2].policy.qf_state.params)


def test_gap():
    from experiments.critic_picks import sixteen
    U = np.random.default_rng(0).uniform(-1, 1, (5, 8))
    assert all(np.allclose(L.headings(U)[i], sixteen(U[i])) for i in range(5))
    q = np.zeros((2, 100, 16))
    q[0, :, 3], q[1, :, 5] = 2, 2
    own = np.stack([np.arange(100.)] * 2)
    assert L.table(q, own)["agree"] == 1 and L.table(q, own)["best_less_worst"] == 0
    q[1, :, 5], q[1, :, 12] = 0, 2
    assert L.table(q, own)["agree"] == 0
    q[1] = q[0]
    assert L.table(q, own)["share"] == round(2 / 89.1, 5)


def test_known():
    rows = lambda a, b: [dict(toy=k, seed=s, decisions=100_000, score=x) for k, v in ((1, a), (3, b)) for s, x in zip((1, 2, 3), v)]
    assert L.known(rows([0, 0, 0], [94, 94, 94]))["KNOWN"] == "HOLDS" and L.known(rows([0, 0, 0], [94, 94, 0]))["KNOWN"] == "HOLDS"
    for a, b in (([0, 0, 0], [94, 0, 0]), ([94, 94, 0], [94, 94, 0]), ([0, 0, 0], [0, 0, 0])):
        assert L.known(rows(a, b))["KNOWN"] == "FAILS"
    assert "WHY" not in L.known(rows([0, 0, 0], [94, 94, 94])) and L.known(rows([0, 0, 0], [0, 0, 0]))["WHY"] == "not recorded"
    met = lambda a, b, w: L.known([dict(r, found_warm=x, found=x + 1) for r, x in zip(rows(a, b), w)])["WHY"]
    assert "wrapper" in met([0, 0, 0], [94, 0, 0], [0, 0, 0, 1, 0, 2]) and "never put" in met([0, 0, 0], [94, 0, 0], [5, 5, 5, 0, 0, 2])      # held 1's finds do not count
    assert "did not part" in met([94, 94, 94], [94, 94, 94], [1] * 6)
    r = L.toy(3, 1, T=1_300, warm=1_000)
    assert r["decisions"] in (1_300, 1_301, 1_302) and 290 <= r["updates"] <= 310, r
    assert L.TOY_WARM == 20_000 and r["found_warm"] <= r["found"]


if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_"):
            f()
            print("ok", n, flush=True)
