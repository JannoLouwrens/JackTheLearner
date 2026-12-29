"""two_ways.py: with the coin off nothing changes; the memory holds the push that was made; the second way takes about its share."""
import numpy as np

from experiments import lab_own_way as W
from experiments import ripe_look as RL
from experiments import two_ways as T


def _stream(env, n, seed=5):
    g, out = np.random.default_rng(seed), []
    o, _ = env.reset(seed=20391)
    for _ in range(n):
        o, r, term, trunc, info = env.step(g.uniform(-1, 1, 8).astype(np.float32))
        out.append((o.copy(), r, term, info.get("pushed")))
        if term or trunc:
            o, _ = env.reset()
    return out


def test_off_is_today():
    a, b = _stream(RL.room(20391), 120), _stream(T.TwoWays(RL.room(20391), "off", 1), 120)
    assert all(np.array_equal(x[0], y[0]) and x[1:3] == y[1:3] for x, y in zip(a, b))


def test_the_memory_holds_the_push_that_was_made():
    from gymnasium import spaces
    b = T.PushedReplay(10, spaces.Box(-1, 1, (2,)), spaces.Box(-1, 1, (8,)), "cpu", n_envs=1)
    z, u = np.zeros((1, 2)), np.full(8, .5, np.float32)
    b.add(z, z, np.zeros((1, 8)), np.zeros(1), np.zeros(1), [dict(pushed=u)])
    b.add(z, z, np.ones((1, 8)), np.zeros(1), np.zeros(1), [{}])
    assert np.array_equal(b.actions[0, 0], u) and (b.actions[1] == 1).all()


def test_he_takes_his_share():
    keep = W.BABBLE, T.EVERY, W.STEPS
    W.BABBLE, T.EVERY, W.STEPS = 200, 200, 5
    try:
        env = T.TwoWays(RL.room(20391), "own", 1)
        S = _stream(env, 2_000)
    finally:
        W.BABBLE, T.EVERY, W.STEPS = keep
    assert .1 < env.turns[1] / 1_800 < .45 and len(env.me.past.look) == 2_000
    assert all(np.allclose(p[3][6:8], q) for p, q in zip(S, env.me.past.push))


def test_hunger_hands_over_and_his_own_choice_drives():
    keep = W.BABBLE, T.EVERY, W.STEPS, T.LOW
    W.BABBLE, T.EVERY, W.STEPS, T.LOW = 200, 200, 5, .9
    try:
        env = T.TwoWays(RL.room(20391), "choice", 1, switch="hunger")
        felt = []
        S = _stream(env, 1_200)
        felt = [float(x[0][T.ENERGY]) for x in S]
    finally:
        W.BABBLE, T.EVERY, W.STEPS, T.LOW = keep
    J, g = env.me, np.random.default_rng(5)
    took = [not np.allclose(g.uniform(-1, 1, 8).astype(np.float32), x[3]) for x in S]
    assert took[201:] == [e < .9 for e in felt[200:-1]] and 0 < sum(took) < 1_000 and not any(took[:200])
    assert len(J.fed) == len(J.marks) == len(J.trip) == len(J.past.look) == 1_200
