"""J66, LF.04's successor (prereg/lf04b_living_teaches_b.md): the three things its arms add to B+K1.

  net marks   (every arm) at birth and just after each reset: the hash and a fingerprint of the actor's and critics' weights.
  "draw"      (the shuffled learner) each training round's reward and death flag, TOGETHER, are dealt to other rows of the
              whole draw (8,192 rows). The rows, the updates, the resets and every other random stream stay the learner's.
  noise moved (the noise twin) after birth the policy's exploration stream is folded to another; the net is untouched.

`adopt` turns the learner `pilot_b.make_b` built into this class; the marks and the deal ride the ordinary carry.
"""
from __future__ import annotations

import hashlib

import jax
import numpy as np
from sbx import SAC

OUTCOMES = (None, "draw")
NOISE_FOLD = 4601


def net_mark(model) -> dict:
    """{net: [hash, 4 projections, norm]}. The hash is exact; the projections compare nets drawn on two kinds of host."""
    out = {}
    for name, st in (("actor", model.policy.actor_state), ("qf", model.policy.qf_state)):
        w = np.concatenate([np.ravel(np.asarray(x)) for x in jax.tree_util.tree_leaves(st.params)])
        P = np.random.default_rng(0).standard_normal((4, w.size))
        out[name] = [hashlib.sha256(w.tobytes()).hexdigest()[:16], [float(x) for x in P @ w.astype(np.float64)],
                     float(np.linalg.norm(w))]
    return out


def same_net(a: dict, b: dict, tol: float = 1e-4) -> bool:
    """The same net up to float noise. A projection of w is as large as |w|, so another draw of the net is off by ~1 |w|."""
    return all(abs(x - y) <= tol * a[n][2] for n in ("actor", "qf") for x, y in zip(a[n][1], b[n][1]))


def deal(data, seed: int, n_updates: int):
    """Rewards and death flags permuted together over the whole draw. Keyed by (seed, round), so a cut run deals the same."""
    p = np.random.default_rng([int(seed), int(n_updates), 66]).permutation(len(data.rewards))
    return data._replace(rewards=data.rewards[p], dones=data.dones[p])


class _Dealt:
    """The replay for the length of one training round: `sample` deals the outcomes, all else is the replay's own."""

    def __init__(self, rb, seed, n_updates):
        self.rb, self.key = rb, (seed, n_updates)

    def sample(self, n, env=None):
        return deal(self.rb.sample(n, env=env), *self.key)


class LivingSAC(SAC):
    outcomes = None

    def train(self, gradient_steps: int, batch_size: int) -> None:
        rb = self.replay_buffer
        if self.outcomes == "draw":
            self.replay_buffer = _Dealt(rb, self.seed, self._n_updates)
        try:
            super().train(gradient_steps, batch_size)
        finally:
            self.replay_buffer = rb

    def _maybe_reset_params(self) -> None:
        i = self.reset_idx
        if not self.net_marks:
            self._mark()                          # birth: nothing has been trained yet
        super()._maybe_reset_params()
        if self.reset_idx != i:
            self._mark()

    def _mark(self) -> None:
        self.net_marks.append({"t": int(self.num_timesteps), "resets": int(self.reset_idx), **net_mark(self)})


def adopt(model, outcomes=None, noise_moved: bool = False):
    if type(model) is not SAC or outcomes not in OUTCOMES:
        raise ValueError(f"lf04b.adopt: {type(model).__name__}, outcomes {outcomes!r}")
    model.__class__ = LivingSAC
    model.outcomes, model.net_marks = outcomes, []
    if noise_moved:
        model.policy.key = jax.random.fold_in(model.policy.key, NOISE_FOLD)
        model.policy.reset_noise()
    return model
