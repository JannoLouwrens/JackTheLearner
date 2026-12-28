"""J74 (ruling 305): brain B with an encoder of its own that is also taught to predict his next latent (PUBLISHED_PRIORS section 1, E1). Opt-in; only forge/plate_job's page
"predicts" uses it.

Recipe: Ni et al. 2024 (arXiv 2401.08898), their minimalist "ZP, l2, EMA target"; code twni2016/self-predictive-rl @ dcf9fc7c, mujoco_code/agents/alm.py, models.py, cfgs/agent/alm.yaml.
  sizes    theirs: heads 512, encoder 2 x 512, g 2 x 1024. Ours: half of each, the same proportions to brain B's heads of 256 (at full size a cell would take 12-13 h, past a kernel's cap).
  encoder  z = f(look): 2 x 256 ELU -> 50, orthogonal weights. ONE encoder, owned by the critic; both critics and the actor read it. The slow copy is the critic's own target copy.
  loss     10 x |g(z, push) - slow copy of f(next look)|^2, SUMMED over the 50, mean over the batch; g: 2 x 512 ELU -> 50. No reward head, no planning, no roll-out.
  actor    reads the critic's encoder and cannot move it (as experiments/conv_eye.py; SAC-AE 1910.01741). Theirs lets the actor's loss into the encoder.
  resets   K1 redraws all of it, encoder and g too. Nobody has published that crossing.
Arm P has the loss. Arm E is the same net, same draws, same updates, without it: what is left is one more shared layer block, so P against E is the loss alone.
make(own, weight)   pilot_b.make_b -> that brain; weight 0 = arm E
probe               what the latent is like at the end: how many directions it uses, and whether g beats "nothing changes"
"""
from __future__ import annotations

from typing import Callable, Sequence

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
from sbx import SAC
from sbx.common.policies import ContinuousCritic, SquashedGaussianActor

LATENT, ENC, MODEL, WEIGHT = 50, (256, 256), (512, 512), 10.0
ORTHO = nn.initializers.orthogonal()


class Tower(nn.Module):
    widths: Sequence[int]
    out: int

    @nn.compact
    def __call__(self, x):
        for n in self.widths:
            x = nn.elu(nn.Dense(n, kernel_init=ORTHO)(x))
        return nn.Dense(self.out, kernel_init=ORTHO)(x)


class Critic(nn.Module):
    """sbx's own critic heads on [z, push]. Called with (look, push) like sbx's VectorCritic."""
    net_arch: Sequence[int]
    use_layer_norm: bool = False
    dropout_rate: float | None = None
    n_critics: int = 2
    activation_fn: Callable = nn.relu
    output_dim: int = 1

    def setup(self):
        self.encoder = Tower(ENC, LATENT)
        self.latent = Tower(MODEL, LATENT)
        self.heads = nn.vmap(ContinuousCritic, variable_axes={"params": 0}, split_rngs={"params": True, "dropout": True}, in_axes=None, out_axes=0, axis_size=self.n_critics)(
            use_layer_norm=self.use_layer_norm, dropout_rate=self.dropout_rate, net_arch=self.net_arch, activation_fn=self.activation_fn, output_dim=self.output_dim)

    def encode(self, obs):
        return self.encoder(obs.reshape(obs.shape[0], -1))

    def both(self, obs, action):
        z = self.encode(obs)
        return self.heads(z, action), self.latent(jnp.concatenate([z, action], -1))

    def __call__(self, obs, action):
        if self.is_initializing():
            return self.both(obs, action)[0]
        return self.heads(self.encode(obs), action)


class Actor(nn.Module):
    net_arch: Sequence[int]
    action_dim: int
    log_std_min: float = -20
    log_std_max: float = 2
    activation_fn: Callable = nn.relu

    def get_std(self):
        return jnp.array(0.0)

    @nn.compact
    def __call__(self, x):
        z = jax.lax.stop_gradient(Tower(ENC, LATENT, name="encoder")(x.reshape(x.shape[0], -1)))
        return SquashedGaussianActor(net_arch=self.net_arch, action_dim=self.action_dim, log_std_min=self.log_std_min, log_std_max=self.log_std_max,
                                     activation_fn=self.activation_fn, name="head")(z)


def shared(actor_state, qf_state):
    """The actor's copy of the encoder <- the critic's."""
    p = actor_state.params
    return actor_state.replace(params={**p, "params": {**p["params"], "encoder": qf_state.params["params"]["encoder"]}})


def ahead(qf_state, params, obs, actions, next_obs):
    """(both critics' values, squared miss of the next latent summed over its numbers, mean over the batch). The target is the slow copy's and carries no gradient."""
    q, guess = qf_state.apply_fn(params, obs, actions, method="both")
    aim = jax.lax.stop_gradient(qf_state.apply_fn(qf_state.target_params, next_obs, method="encode"))
    return q, ((guess - aim) ** 2).sum(-1).mean()


class EncoderSAC(SAC):
    """Arm E: sbx's SAC, the actor reading the critic's encoder. Its update is sbx's own."""
    weight = 0.0

    @staticmethod
    @jax.jit
    def update_critic(actor_state, qf_state, *a):
        return SAC.update_critic(shared(actor_state, qf_state), qf_state, *a)

    @classmethod
    def update_actor_and_temperature(cls, actor_state, qf_state, *a):
        return SAC.update_actor_and_temperature.__func__(cls, shared(actor_state, qf_state), qf_state, *a)


def predicting(w):
    """Arm P's class: sbx's critic update with w x the prediction loss added. The random keys are split as sbx splits them, so w = 0 is arm E (tested)."""

    class PredictsSAC(EncoderSAC):
        weight = float(w)

        @staticmethod
        @jax.jit
        def update_critic(actor_state, qf_state, ent_coef_state, obs, actions, next_obs, rewards, dones, discounts, key):
            key, noise_key, _, _ = jax.random.split(key, 4)
            actor_state = shared(actor_state, qf_state)
            dist = actor_state.apply_fn(actor_state.params, next_obs)
            nxt = dist.sample(seed=noise_key)
            alpha = ent_coef_state.apply_fn({"params": ent_coef_state.params})
            q_next = jnp.min(qf_state.apply_fn(qf_state.target_params, next_obs, nxt), axis=0) - alpha * dist.log_prob(nxt)[:, None]
            aim = rewards[:, None] + (1 - dones[:, None]) * discounts[:, None] * q_next

            def loss(params):
                q, miss = ahead(qf_state, params, obs, actions, next_obs)
                td = 0.5 * ((aim - q) ** 2).mean(axis=1).sum()
                return td + w * miss, td
            (_, td), grads = jax.value_and_grad(loss, has_aux=True)(qf_state.params)
            return qf_state.apply_gradients(grads=grads), (td, alpha), key
    return PredictsSAC


POLICY = dict(layer_norm=True, net_arch=[256, 256], actor_class=Actor, vector_critic_class=Critic)


def make(own, weight=WEIGHT):
    """pilot_b.make_b -> the same brain B on its own encoder."""
    def build(venv, *a, **k):
        if k.get("policy_kwargs") is not None or k.get("critic") is not None or k.get("policy", "MlpPolicy") != "MlpPolicy":
            raise ValueError("built on plain brain B only")
        m = own(venv, *a, **{**k, "policy_kwargs": dict(POLICY)})
        if type(m) is not SAC:
            raise ValueError("built on plain brain B only")
        m.__class__ = predicting(weight) if weight else EncoderSAC
        return m
    return build


def rows(model, late=20_000, most=2_000, seed=0):
    """(looks, pushes, next looks) from the last `late` decisions, normalised as he learns from them."""
    b = model.replay_buffer
    n = b.size()
    i = np.sort(np.random.default_rng(seed).choice(np.arange(max(0, n - late), n), min(most, n, late), replace=False))
    norm = model.get_vec_normalize_env().normalize_obs
    return norm(b.observations[i, 0]).astype(np.float32), b.actions[i, 0].astype(np.float32), norm(b.next_observations[i, 0]).astype(np.float32)


def probe(model) -> dict:
    """directions: participation ratio of the latent's covariance, 1..50 (1 = collapsed to a line). miss_ratio: g's squared miss over that of "the latent stays as it is"
    (below 1 = he foresees something); arm E's g was never taught, so only P's is read."""
    o, u, n = rows(model)
    st = model.policy.qf_state
    enc = lambda p, x: np.asarray(st.apply_fn(p, x, method="encode"), float)
    z, aim, stay = enc(st.params, o), enc(st.target_params, n), enc(st.target_params, o)
    guess = np.asarray(st.apply_fn(st.params, o, u, method="both")[1], float)
    ev = np.clip(np.linalg.eigvalsh(np.cov(z.T)), 0, None)
    return dict(directions=round(float(ev.sum() ** 2 / max((ev ** 2).sum(), 1e-30)), 2), size=round(float(z.std(0).mean()), 4),
                miss_ratio=round(float(((guess - aim) ** 2).sum() / max(((stay - aim) ** 2).sum(), 1e-30)), 4))


def pulls(model) -> dict:
    """Length of the critic's and of the (weighted) prediction loss's gradient on the encoder, on one batch: who teaches it. Reads only."""
    d = model.replay_buffer.sample(2_048, env=model.get_vec_normalize_env())
    o, u, n, r, e = (np.asarray(x.numpy(), np.float32) for x in (d.observations, d.actions, d.next_observations, d.rewards, d.dones))
    p, st = model.policy, model.policy.qf_state
    v = np.asarray(p.actor_state.apply_fn(shared(p.actor_state, st).params, n).mode())
    aim = r + (1 - e) * model.gamma * np.asarray(st.apply_fn(st.target_params, n, v)).min(0)
    size = lambda g: float(np.sqrt(sum(float((x ** 2).sum()) for x in jax.tree.leaves(g["params"]["encoder"]))))
    td = jax.grad(lambda q: 0.5 * ((aim - st.apply_fn(q, o, u)) ** 2).mean(axis=1).sum())(st.params)
    pr = jax.grad(lambda q: WEIGHT * ahead(st, q, o, u, n)[1])(st.params)
    return dict(critic=round(size(td), 5), prediction=round(size(pr), 5))
