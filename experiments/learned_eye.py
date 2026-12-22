"""E4 part (b) (J61, ruling 254; prereg e4_learned_eye.md, part (b) DRAFT): the learned
filters in front of brain B on the namebits eye. Built 12-22: arm D (ray decoder), arm G
(gate) and, after part (a) reproduced (5 of 5 seeds), arm A (sparse input layer). Learned from scratch inside him; only the DESIGNS are published. Never a claim alone.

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

A  `sparse` — ANF (2302.06548): the FIRST layer of the actor and of each critic is 80 % sparse, the
   rest dense; SET every 1000 updates (at update % 1000 == 2) prunes the 5 % of active weights with the
   smallest |w| and regrows as many at random places among those inactive before it. Settings and
   the prune rule are part (a)'s (`e4_anf_sac.py`, the code that reproduced the published row); the
   test holds the two prunes equal. Each critic has its own mask over ALL its inputs, action
   columns too; the target critic is the soft average of the masked one, with no mask of its own.
   The mask is stored beside the kernel as a parameter that no output reads (its gradient is 0), so it is
   saved, carried and redrawn by a K1 reset with everything else. `SparseSAC` re-masks after EVERY
   optimiser step, inside the update: B does 32 updates a call, so part (a)'s once-a-call mask would
   leak. A regrown weight starts at exactly 0. "Update" counts from the last reset.
   Ours, not theirs: B's Adam 3e-4, no weight decay, LayerNorm in the critic, batch 256, learned
   temperature, K1's resets; applied after VecNormalize.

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
DENSITY, ZETA, SET_EVERY, SET_AT = 0.2, 0.05, 1000, 2   # ANF, as e4_anf_sac.py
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


class SparseDense(nn.Module):
    """Dense whose kernel starts with exactly floor(DENSITY * size) entries; `mask` says which."""
    features: int

    @nn.compact
    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        shape = (x.shape[-1], self.features)
        mask = self.param("mask", _init_mask, shape)
        kernel = self.param("kernel", lambda k, s: nn.initializers.lecun_normal()(k, s) * mask, shape)
        return x @ kernel + self.param("bias", nn.initializers.zeros_init(), (self.features,))


def _init_mask(key, shape):
    n = shape[0] * shape[1]
    on = jax.random.permutation(key, n)[:int(DENSITY * n)]
    return jnp.zeros(n, jnp.float32).at[on].set(1.0).reshape(shape)


class SparseActor(nn.Module):
    net_arch: Sequence[int]
    action_dim: int
    log_std_min: float = -20
    log_std_max: float = 2
    activation_fn: Callable[[jnp.ndarray], jnp.ndarray] = nn.relu

    def get_std(self):
        return jnp.array(0.0)

    @nn.compact
    def __call__(self, x: jnp.ndarray):
        x = Flatten()(x) if x.ndim > 2 else x
        h = self.activation_fn(SparseDense(self.net_arch[0], name="input")(x))
        return SquashedGaussianActor(net_arch=self.net_arch[1:], action_dim=self.action_dim,
                                     log_std_min=self.log_std_min, log_std_max=self.log_std_max,
                                     activation_fn=self.activation_fn, name="head")(h)


class SparseCritic(nn.Module):
    """sbx's ContinuousCritic with a sparse first layer."""
    net_arch: Sequence[int]
    use_layer_norm: bool = False
    activation_fn: Callable[[jnp.ndarray], jnp.ndarray] = nn.relu
    output_dim: int = 1

    @nn.compact
    def __call__(self, x: jnp.ndarray, action: jnp.ndarray) -> jnp.ndarray:
        x = jnp.concatenate([Flatten()(x), action], -1)
        for i, n in enumerate(self.net_arch):
            x = SparseDense(n, name="input")(x) if i == 0 else nn.Dense(n)(x)
            x = self.activation_fn(nn.LayerNorm()(x) if self.use_layer_norm else x)
        return nn.Dense(self.output_dim)(x)


class SparseVectorCritic(nn.Module):
    net_arch: Sequence[int]
    use_layer_norm: bool = False
    dropout_rate: float | None = None
    n_critics: int = 2
    activation_fn: Callable[[jnp.ndarray], jnp.ndarray] = nn.relu
    output_dim: int = 1

    @nn.compact
    def __call__(self, obs: jnp.ndarray, action: jnp.ndarray):
        if self.dropout_rate:
            raise ValueError("arm A has no dropout")
        heads = nn.vmap(SparseCritic, variable_axes={"params": 0}, split_rngs={"params": True},
                        in_axes=None, out_axes=0, axis_size=self.n_critics)
        return heads(net_arch=self.net_arch, use_layer_norm=self.use_layer_norm,
                     activation_fn=self.activation_fn, output_dim=self.output_dim,
                     name="input_heads")(obs, action)


def set_step(key, kernel: jnp.ndarray, mask: jnp.ndarray) -> jnp.ndarray:
    """One SET change of one mask (e4_anf_sac.set_step, jitted): the new mask, same count."""
    w, m = jnp.abs(kernel).reshape(-1), mask.reshape(-1) > 0
    n = -(-int(DENSITY * m.size) * int(100 * ZETA) // 100)      # ceil(ZETA * active)
    drop = jax.lax.top_k(jnp.where(m, -w, -jnp.inf), n)[1]
    grow = jax.lax.top_k(jnp.where(m, -1.0, jax.random.uniform(key, m.shape)), n)[1]
    return mask.reshape(-1).at[drop].set(0.0).at[grow].set(1.0).reshape(mask.shape)


def sparsify(state, path: tuple, key):
    """After an optimiser step: re-mask the input layer; at SET's updates, change the mask."""
    p = state.params["params"]
    lay = p[path[0]] if len(path) == 1 else p[path[0]][path[1]]
    mask, kernel = lay["mask"], lay["kernel"] * lay["mask"]
    one = set_step if kernel.ndim == 2 else lambda k, w, m: jax.vmap(set_step)(
        jax.random.split(k, w.shape[0]), w, m)
    mask = jax.lax.cond(state.step % SET_EVERY == SET_AT, one, lambda k, w, m: m, key, kernel, mask)
    lay = {**lay, "mask": mask, "kernel": kernel * mask}
    p = {**p, path[0]: lay if len(path) == 1 else {**p[path[0]], path[1]: lay}}
    return state.replace(params={**state.params, "params": p})


class SparseSAC(SAC):
    """sbx's SAC; each optimiser step ends with `sparsify` on the net it moved."""

    @staticmethod
    def update_critic(actor_state, qf_state, *args):
        qf_state, info, key = SAC.update_critic(actor_state, qf_state, *args)
        key, k = jax.random.split(key)
        return sparsify(qf_state, ("input_heads", "input"), k), info, key

    @staticmethod
    def update_actor(actor_state, *args):
        actor_state, qf_state, loss, key, entropy = SAC.update_actor(actor_state, *args)
        key, k = jax.random.split(key)
        return sparsify(actor_state, ("input",), k), qf_state, loss, key, entropy


POLICY_KWARGS = {"sparse": dict(actor_class=SparseActor, vector_critic_class=SparseVectorCritic),
                 "ray_dec": dict(actor_class=FilterActor, vector_critic_class=FilterVectorCritic),
                 "gate": dict(actor_class=GateActor, vector_critic_class=GateVectorCritic)}
ALGO = {"ray_dec": SAC, "gate": GateSAC, "sparse": SparseSAC}
