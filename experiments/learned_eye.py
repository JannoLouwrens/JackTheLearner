"""E4 part (b) (J61, ruling 254; prereg e4_learned_eye.md, part (b) DRAFT): the learned
filters in front of brain B on the namebits eye. Built 12-22: arm D (ray decoder) and arm G
(gate). Learned from scratch inside him; only the DESIGNS are published. Never a claim alone.

D  `ray_dec` — vision obs[:, :1152] -> (128 rays, 9 ch) -> ONE small MLP 9 -> 32 -> 16 (ReLU),
   the same weights on every ray -> pooled over 4 sectors of 32 rays -> 64 numbers,
   concatenated with the body/needs numbers -> sbx's own [256, 256] + LayerNorm MLPs.
   Published shape: a shared per-point MLP then a symmetric pool (PointNet, 1612.00593; its
   ablation: max 87.1, average 83.8 % on ModelNet40), and a pooled <= 64-d ray input
   (2610.31891: rays min-pooled to 64-d 0.299 against 0.020 raw). The draft left the pool open
   ("min/mean"). MAX is used: a min over ReLU outputs is 0 as soon as one ray is silent, and
   max over learned features contains the min over distance (the net may negate a channel).
   Sectors are centred like `fast_sim.bins16`'s: sector 0 is straight ahead +- 45 degrees.
   Ours, not published: hashed names as the input, the sizes, four sectors, actor and critic
   each with their own decoder trained by its own loss (sbx's default; as `conv_eye_s`).

G  `gate` — one logit per input (ALL of them, eye and body: the paper gates the whole state),
   init 0, sigma(phi) * s, temperature 1 (Senapati & Hanna, RLJ 2026 #113, section 4).
   ONE phi shared by actor and critic, trained by the CRITIC loss; the actor reads
   detach(sigma(phi)) * s. Never by both losses: the paper found that degenerate.
   How it is shared here: the critic owns phi; the actor holds a copy, detached, that
   `GateSAC` overwrites with the critic's online phi before every actor step. The actor steps
   right after the critic in every sbx update, so the copy equals phi whenever it is read.
   Two settings copied from the authors' CODE (12-22, github.com/nshmn/
   architectural-bias-for-state-abstraction @ 0a05f587, only_sac_20_20_distractors_critic_attention.py;
   the first build had both wrong): the gate's Adam lr is 1e-3 (it sits in their critic's optimiser;
   paper table 1 says the same), and the TARGET critic reads the live phi, not a Polyak copy.
   Built as: the stored parameter is phi / GATE_K, so Adam at B's 3e-4 moves phi at 1e-3 (Adam ignores
   the scale of a gradient); `GateSAC` writes the live phi into the target before each critic step.
   Ours, not theirs: B's critic stays at 3e-4 with LayerNorm (theirs 1e-3, no norm); the gate is applied
   after VecNormalize (theirs: raw state); K1's resets put phi back to 0 with the rest.

Proof: experiments/tests/test_learned_eye.py; carry identity: tests/test_e4b_chain.py."""
from __future__ import annotations

from typing import Callable, Sequence

import flax.linen as nn
import jax
import jax.numpy as jnp
from sbx import SAC
from sbx.common.policies import ContinuousCritic, Flatten, SquashedGaussianActor

N_RAYS, N_CH = 128, 9          # jack_env row128 + paint="namebits"
VISION_DIMS = N_RAYS * N_CH    # vision is first in jack_env's SENSES order
HIDDEN, FEAT, SECTORS = 32, 16, 4
GATE_K = 1e-3 / 3e-4           # the authors' gate lr over B's lr


class RayDecoder(nn.Module):
    """(..., 1152 + rest) -> (..., SECTORS * FEAT + rest)."""
    sectors: int = SECTORS
    feat: int = FEAT

    @nn.compact
    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        v, rest = x[..., :VISION_DIMS], x[..., VISION_DIMS:]
        r = v.reshape(v.shape[:-1] + (N_RAYS, N_CH))
        r = nn.relu(nn.Dense(HIDDEN, name="ray0")(r))
        r = nn.relu(nn.Dense(self.feat, name="ray1")(r))
        per = N_RAYS // self.sectors
        r = jnp.roll(r, per // 2, axis=-2)          # sector 0 is centred on straight ahead
        r = r.reshape(r.shape[:-2] + (self.sectors, per, self.feat)).max(axis=-2)
        return jnp.concatenate([r.reshape(r.shape[:-2] + (-1,)), rest], -1)


class Gate(nn.Module):
    """(..., n) -> sigma(GATE_K * p) * (..., n); phi = GATE_K * p."""

    @nn.compact
    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        phi = self.param("phi", nn.initializers.zeros_init(), (x.shape[-1],), jnp.float32)
        return nn.sigmoid(GATE_K * phi) * x


class FilterActor(nn.Module):
    net_arch: Sequence[int]
    action_dim: int
    log_std_min: float = -20
    log_std_max: float = 2
    activation_fn: Callable[[jnp.ndarray], jnp.ndarray] = nn.relu
    front: type = RayDecoder
    detach: bool = False

    def get_std(self):
        return jnp.array(0.0)

    @nn.compact
    def __call__(self, x: jnp.ndarray):
        x = Flatten()(x) if x.ndim > 2 else x
        h = self.front(name="front")(x)
        if self.detach:                 # x is data, so this detaches the filter's weights only
            h = jax.lax.stop_gradient(h)
        return SquashedGaussianActor(net_arch=self.net_arch, action_dim=self.action_dim,
                                     log_std_min=self.log_std_min, log_std_max=self.log_std_max,
                                     activation_fn=self.activation_fn, name="head")(h)


class FilterVectorCritic(nn.Module):
    """ONE filter in front of both Q heads (outside the vmap, as conv_eye_s)."""
    net_arch: Sequence[int]
    use_layer_norm: bool = False
    dropout_rate: float | None = None
    n_critics: int = 2
    activation_fn: Callable[[jnp.ndarray], jnp.ndarray] = nn.relu
    output_dim: int = 1
    front: type = RayDecoder

    @nn.compact
    def __call__(self, obs: jnp.ndarray, action: jnp.ndarray):
        obs = Flatten()(obs) if obs.ndim > 2 else obs
        h = self.front(name="front")(obs)
        heads = nn.vmap(ContinuousCritic, variable_axes={"params": 0},
                        split_rngs={"params": True, "dropout": True},
                        in_axes=None, out_axes=0, axis_size=self.n_critics)
        return heads(use_layer_norm=self.use_layer_norm, dropout_rate=self.dropout_rate,
                     net_arch=self.net_arch, activation_fn=self.activation_fn,
                     output_dim=self.output_dim, name="heads")(h, action)


class GateActor(FilterActor):
    front: type = Gate
    detach: bool = True


class GateVectorCritic(FilterVectorCritic):
    front: type = Gate


def sync_gate(actor_state, qf_state):
    """The actor's phi <- the critic's online phi."""
    p = actor_state.params
    p = {**p, "params": {**p["params"], "front": qf_state.params["params"]["front"]}}
    return actor_state.replace(params=p)


def sync_target_gate(qf_state):
    """The target critic's phi <- the online phi (one gate everywhere, as the authors' code)."""
    t = qf_state.target_params
    t = {**t, "params": {**t["params"], "front": qf_state.params["params"]["front"]}}
    return qf_state.replace(target_params=t)


class GateSAC(SAC):
    """sbx's SAC, with one live gate: the critic's phi is written into the target critic before
    each critic step and into the actor before each actor step."""

    @staticmethod
    def update_critic(actor_state, qf_state, *args):
        return SAC.update_critic(actor_state, sync_target_gate(qf_state), *args)

    @classmethod
    def update_actor_and_temperature(cls, actor_state, qf_state, ent_coef_state,
                                     observations, target_entropy, key):
        return SAC.update_actor_and_temperature.__func__(
            cls, sync_gate(actor_state, qf_state), qf_state, ent_coef_state,
            observations, target_entropy, key)


POLICY_KWARGS = {"ray_dec": dict(actor_class=FilterActor, vector_critic_class=FilterVectorCritic),
                 "gate": dict(actor_class=GateActor, vector_critic_class=GateVectorCritic)}
ALGO = {"ray_dec": SAC, "gate": GateSAC}
