"""E4 part (a) (J61 step 1): ANF-SAC and its dense twin, built on sbx (our B).

Ported from the published code, `bramgrooten/automatic-noise-filtering` @ 6d3bca27
(read 12-21; the binding table is `docs/research/prereg/e4_learned_eye.md`,
section "the published code, read"). Weights are never borrowed: only the design.

What is built here, setting by setting against that table:
  noise       N(0,1) fake features are appended at SAMPLE time (obs and next_obs
              drawn independently, fresh every update) and at action selection;
              the replay buffer stores only the 17 real dims. Ours: one draw for
              `obs` is shared by the critic and actor losses of one update (theirs:
              one draw per forward).
  mask        input layer only, 80 % sparse: actor Dense_0 (850 x 256) and each
              critic's Dense_0 over concat(obs, act) (856 x 256, action columns
              prunable), one independent mask per critic. Initial mask: exactly
              floor(0.2 * n_in * n_out) active, uniform at random.
  re-mask     weights are zeroed by the mask after every `train()` call (one
              update, gradient_steps=1). Ours: inside one sbx update the actor
              step reads the critic after its step but before re-masking (theirs
              re-mask after each optimiser step); the target critic is
              soft-updated inside the same jit before the re-mask. Both written
              as differences; size: one Adam step on a masked entry (~lr).
  SET         at every update with n_updates % 1000 == 2: prune zeta=0.05 of the
              ACTIVE weights with smallest |w|, regrow as many uniformly among the
              inactive; regrown weights start at 0 (they are zero until the next
              step because the re-mask kept them zero).
  optimiser   coupled L2: optax.chain(add_decayed_weights(2e-4), adam(1e-3)).
  entropy     fixed alpha 0.2. warm-up 25,000 uniform-random actions.
  rest        [256,256] ReLU, batch 100, buffer 1e6, gamma 0.99, tau 0.005,
              1 update a step, no LayerNorm.

`set_step` is a pure numpy function shared by the SAC callback and the planted
test (`tests/test_e4_anf_set.py`), so the test exercises the real code path.
"""
from __future__ import annotations

import numpy as np

N_FAKE_098 = 833  # 17 real / (1 - 0.98) = 850 inputs


def init_mask(rng: np.random.Generator, n_in: int, n_out: int, density: float = 0.2) -> np.ndarray:
    """Exactly floor(density * n_in * n_out) ones, positions uniform at random."""
    n = n_in * n_out
    k = int(np.floor(density * n))
    flat = np.zeros(n, dtype=np.float32)
    flat[rng.choice(n, size=k, replace=False)] = 1.0
    return flat.reshape(n_in, n_out)


def set_step(rng: np.random.Generator, weight: np.ndarray, mask: np.ndarray,
             zeta: float = 0.05, prune_largest: bool = False) -> np.ndarray:
    """One SET topology change (their prune_set_only_active + grow_set).

    Prune zeta of the ACTIVE weights by smallest |w|; regrow the same count
    uniformly at random among the inactive positions. Returns the new mask;
    the active count is preserved. `prune_largest` is the planted MUTANT only.
    """
    m = mask.reshape(-1).astype(bool)
    w = np.abs(np.asarray(weight).reshape(-1))
    active = np.flatnonzero(m)
    n_prune = int(np.ceil(zeta * active.size)) if active.size else 0
    if n_prune == 0:
        return mask.copy()
    order = np.argsort(w[active], kind="stable")
    if prune_largest:
        order = order[::-1]
    pruned = active[order[:n_prune]]
    inactive = np.flatnonzero(~m)
    grown = rng.choice(inactive, size=n_prune, replace=False)
    new = m.copy()
    new[pruned] = False
    new[grown] = True
    return new.reshape(mask.shape).astype(np.float32)


# --------------------------------------------------------------------------
# sbx wiring (imported lazily: sbx lives in /data/venvs/jack-std, the test does not need it)
# --------------------------------------------------------------------------

def _noisy_buffer_class(n_real: int, n_fake: int):
    from stable_baselines3.common.buffers import ReplayBuffer
    from stable_baselines3.common.type_aliases import ReplayBufferSamples
    import torch as th

    class NoisyReplayBuffer(ReplayBuffer):
        """Stores the real dims only; appends fresh N(0,1) at every sample."""

        def __init__(self, buffer_size, observation_space, action_space, *a, **kw):
            import gymnasium as gym
            real_space = gym.spaces.Box(-np.inf, np.inf, (n_real,), np.float32)
            super().__init__(buffer_size, real_space, action_space, *a, **kw)
            self._nrng = np.random.default_rng(kw.get("seed", None))

        def add(self, obs, next_obs, action, reward, done, infos):
            super().add(obs[..., :n_real], next_obs[..., :n_real], action, reward, done, infos)

        def sample(self, batch_size, env=None):
            s = super().sample(batch_size, env)
            b = s.observations.shape[0]
            f1 = th.as_tensor(self._nrng.standard_normal((b, n_fake), dtype=np.float32))
            f2 = th.as_tensor(self._nrng.standard_normal((b, n_fake), dtype=np.float32))
            return ReplayBufferSamples(
                th.cat([s.observations, f1], 1), s.actions,
                th.cat([s.next_observations, f2], 1), s.dones, s.rewards,
                getattr(s, "discounts", None))

    return NoisyReplayBuffer


def make_env(env_id: str = "HalfCheetah-v4", n_fake: int = N_FAKE_098, seed: int = 0):
    """Env whose observations carry n_fake fresh N(0,1) dims (for action selection)."""
    import gymnasium as gym

    class FakeFeatures(gym.ObservationWrapper):
        def __init__(self, e):
            super().__init__(e)
            self.n_real = e.observation_space.shape[0]
            self.rng = np.random.default_rng(seed + 7_919)
            self.observation_space = gym.spaces.Box(-np.inf, np.inf, (self.n_real + n_fake,), np.float32)

        def observation(self, o):
            return np.concatenate([o, self.rng.standard_normal(n_fake)]).astype(np.float32)

    return FakeFeatures(gym.make(env_id))


def build(env, arm: str, seed: int, n_real: int, n_fake: int = N_FAKE_098,
          learning_starts: int = 25_000, verbose: int = 0):
    """arm in {"anf", "dense"}: the same SAC, with or without the sparse input layer."""
    import jax.numpy as jnp
    import optax
    from sbx import SAC

    assert arm in ("anf", "dense")
    buf = _noisy_buffer_class(n_real, n_fake)

    def coupled_l2_adam(learning_rate):
        return optax.chain(optax.add_decayed_weights(2e-4), optax.adam(learning_rate))

    class ANFSAC(SAC):
        def _setup_model(self):
            super()._setup_model()
            self._srng = np.random.default_rng(seed + 104_729)
            self._masks = None
            if arm == "anf":
                ak = self.policy.actor_state.params["params"]["Dense_0"]["kernel"]
                qk = self.policy.qf_state.params["params"]["VmapContinuousCritic_0"]["Dense_0"]["kernel"]
                self._masks = {
                    "actor": init_mask(self._srng, *ak.shape),
                    "qf": np.stack([init_mask(self._srng, *qk.shape[1:]) for _ in range(qk.shape[0])]),
                }
                self._apply_masks()

        def _apply_masks(self):
            p = self.policy
            ap = p.actor_state.params
            ap["params"]["Dense_0"]["kernel"] = ap["params"]["Dense_0"]["kernel"] * jnp.asarray(self._masks["actor"])
            p.actor_state = p.actor_state.replace(params=ap)
            qp = p.qf_state.params
            c = qp["params"]["VmapContinuousCritic_0"]["Dense_0"]
            c["kernel"] = c["kernel"] * jnp.asarray(self._masks["qf"])
            p.qf_state = p.qf_state.replace(params=qp)

        def _set_all(self):
            p = self.policy
            self._masks["actor"] = set_step(
                self._srng, np.asarray(p.actor_state.params["params"]["Dense_0"]["kernel"]), self._masks["actor"])
            qk = np.asarray(p.qf_state.params["params"]["VmapContinuousCritic_0"]["Dense_0"]["kernel"])
            self._masks["qf"] = np.stack([set_step(self._srng, qk[i], self._masks["qf"][i]) for i in range(qk.shape[0])])

        def train(self, gradient_steps, batch_size):
            assert gradient_steps == 1, "the re-mask and SET schedule assume one update a call"
            super().train(gradient_steps, batch_size)
            if self._masks is not None:
                if self._n_updates % 1000 == 2:
                    self._set_all()
                self._apply_masks()

    return ANFSAC(
        "MlpPolicy", env, seed=seed, verbose=verbose,
        learning_rate=1e-3, buffer_size=1_000_000, batch_size=100, tau=0.005, gamma=0.99,
        train_freq=1, gradient_steps=1, learning_starts=learning_starts, ent_coef=0.2,
        replay_buffer_class=buf,
        policy_kwargs=dict(net_arch=[256, 256], optimizer_class=coupled_l2_adam),
    )


def real_column_density(mask: np.ndarray, n_real: int) -> float:
    """Fraction of input-weight slots on the real columns that are active."""
    return float(mask[:n_real].mean())
