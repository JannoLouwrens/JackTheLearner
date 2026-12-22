"""Ruling 253 (4), J66 Do (3): what "frozen twin" means for a brain that resets.

Through the real `pilot_b.make_b` (sbx SAC, gSDE, auto temperature), on a toy world:
  learner == twin B just after every reset (B is handed the learner's own re-drawn nets);
  B's net never moves between resets; A (lr 0, no resets) never moves at all and is born the learner.
  MUTANT: a twin that SKIPS its updates instead of running them at lr 0 does not advance the key
  the reset draws from, so it gets other nets. It must be caught.

    PYTHONPATH=. /data/venvs/jack-std/bin/python tests/test_frozen_twins.py
"""
import gymnasium as gym
import jax
import numpy as np
from stable_baselines3.common.vec_env import DummyVecEnv

import experiments.pilot_b as pb

RESETS, T = [192, 320, 448], 576


def actor(m):
    return np.concatenate([np.ravel(x) for x in jax.tree_util.tree_leaves(m.policy.actor_state.params)])


def live(lr, resets, skip=False):
    """-> [birth, (before, after) each reset ..., end]"""
    m = pb.make_b(DummyVecEnv([lambda: gym.make("Pendulum-v1")]), seed=5, T=T, lr=lr,
                  ent_coef="auto", param_resets=resets, learning_starts=64)
    birth, pairs, reset = actor(m), [], m._maybe_reset_params

    def spy():
        before, i = actor(m), m.reset_idx
        reset()
        if m.reset_idx != i:
            pairs.append((before, actor(m)))
    m._maybe_reset_params = spy
    if skip:
        m.train = lambda gradient_steps, batch_size: m._maybe_reset_params()
    m.learn(T)
    return birth, pairs, actor(m)


def same(x, y):
    return bool(np.array_equal(x, y))


if __name__ == "__main__":
    L, B, A, S = live(3e-4, RESETS), live(0.0, RESETS), live(0.0, None), live(0.0, RESETS, skip=True)
    assert same(L[0], B[0]) and same(L[0], A[0]), "the three are not born the same"
    assert len(L[1]) == len(B[1]) == 3 and not A[1], "the resets did not fire as declared"
    assert all(same(l[1], b[1]) for l, b in zip(L[1], B[1])), "B was not handed the learner's nets"
    assert not same(L[1][0][0], L[0]) and not same(L[2], L[1][-1][1]), "the learner never learned"
    held = [B[0]] + [p[1] for p in B[1]]
    assert all(same(h, x) for h, x in zip(held, [p[0] for p in B[1]] + [B[2]])), "B's net moved at lr 0"
    assert not any(same(held[0], h) for h in held[1:]), "a reset re-drew nothing"
    assert same(A[0], A[2]), "A's net moved"
    assert not any(same(l[1], s[1]) for l, s in zip(L[1], S[1])), "the skip-updates mutant was not caught"
    print("test_frozen_twins: ALL PASS (mutant 'skip updates' gets other nets at 3 of 3 resets)")
