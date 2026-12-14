"""J53 step 3 arm S (prereg e2b_why_blind): brain B reading the namebits eye
through a small CIRCULAR 1-D conv encoder over the 128 azimuths. Built 12-14.

Shape = the probe's `e2_diagnosis._conv` that read the eye above chance
(0.247 vs chance 0.160): vision obs[:, :1152] -> (B, 128 rays, 9 ch) [d, 8
name bits per ray, interleaved per ray, `fast_sim` row eye] -> Conv1d(16, k5,
circular) -> ReLU -> Conv1d(16, k5, circular) -> ReLU -> flatten (2,048) ->
concatenated with the body/needs numbers (obs[:, 1152:]) -> sbx's own
actor / critic MLPs unchanged (B's [256, 256] + LayerNorm). The probe's
linear readout is B's first MLP layer; no extra projection.

Encoders: actor and critic EACH have their own (SB3/sbx default
`share_features_extractor=False`), each trained by its own loss; ONE critic
encoder is shared by both Q heads (outside the vmap, as DrQ's
critic.encoder). The target critic's encoder is its Polyak copy (sbx's
soft_update over all critic params).

Deviations from the published family (DrQ / DrQ-v2, SAC-AE), disclosed:
  * no random-shift augmentation: a circular roll of his ring is a TURN with
    the action unmoved (PUBLISHED_PRIORS §27), it would rotate the bearing he
    must learn; left out (prereg "Settings that differ" 4).
  * no n-step 3, no encoder-specific tau / lr: B's update rule is unchanged;
    the ONLY change against arm NB is the encoder in front of the MLPs.
  * actor has its own encoder trained by the actor loss (SB3 default), not
    DrQ's stop-gradient copy of the critic's (J22's `conv_eye.py` did that).
  * inputs are VecNormalize'd per input (B's running-stat norm) before the
    conv, as the probe z-scored them; not pixels / 255.
An arm of a DRAFT prereg; never a claim on its own.
Proof: experiments/tests/test_conv_eye_s.py (circular shift equivariance,
body numbers untouched, actor/critic own encoders, a short sbx learn).
"""
from __future__ import annotations

from typing import Callable, Sequence

import flax.linen as nn
import jax.numpy as jnp
from sbx.common.policies import ContinuousCritic, Flatten, SquashedGaussianActor

N_RAYS, N_CH = 128, 9          # jack_env row128 + paint="namebits"
VISION_DIMS = N_RAYS * N_CH    # vision is first in jack_env's SENSES order
WIDTH, KERNEL = 16, 5          # e2_diagnosis._conv


class CircConv1D(nn.Module):
    """`nn.Conv(features, (k,), padding="CIRCULAR")` as unfold + ONE matmul.

    Same function (outputs equal to float rounding, ~1e-6) and the SAME params:
    names `kernel` (k, in, out) / `bias` (out,), nn.Conv's own initialisers, so
    init under a given key is bit-equal to nn.Conv's (test_conv_eye_s.py).
    Why (12-14, J53, measured pinned on the box): sbx runs its gradient steps
    inside `lax.fori_loop`, and XLA:CPU's conv inside a loop body cost 442.7 ms
    a gradient at batch 256 vs 20.8 ms outside it; this form costs 24.3 ms in
    the loop. With nn.Conv an E2B-S decision ran at 0.92 dec/s (NB 10.19)."""
    features: int
    kernel_size: int

    @nn.compact
    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        cin = x.shape[-1]
        k = self.param("kernel", nn.initializers.lecun_normal(),
                       (self.kernel_size, cin, self.features), jnp.float32)
        b = self.param("bias", nn.initializers.zeros_init(), (self.features,), jnp.float32)
        lo = (self.kernel_size - 1) // 2           # nn.Conv 'CIRCULAR' = SAME + wrap
        cols = jnp.concatenate([jnp.roll(x, lo - i, axis=-2)
                                for i in range(self.kernel_size)], -1)   # (..., R, k*cin)
        return cols @ k.reshape(-1, self.features) + b


class CircRayEncoder(nn.Module):
    """(..., 1152) -> (..., 128 * 16): two circular convs, shared across azimuths."""

    @nn.compact
    def __call__(self, v: jnp.ndarray) -> jnp.ndarray:
        x = v.reshape(v.shape[:-1] + (N_RAYS, N_CH))
        x = nn.relu(CircConv1D(WIDTH, KERNEL, name="conv0")(x))
        x = nn.relu(CircConv1D(WIDTH, KERNEL, name="conv1")(x))
        return x.reshape(x.shape[:-2] + (-1,))


def split(x: jnp.ndarray):
    x = Flatten()(x) if x.ndim > 2 else x
    return x[..., :VISION_DIMS], x[..., VISION_DIMS:]


class ConvSActor(nn.Module):
    net_arch: Sequence[int]
    action_dim: int
    log_std_min: float = -20
    log_std_max: float = 2
    activation_fn: Callable[[jnp.ndarray], jnp.ndarray] = nn.relu

    def get_std(self):
        return jnp.array(0.0)

    @nn.compact
    def __call__(self, x: jnp.ndarray):
        v, rest = split(x)
        f = CircRayEncoder(name="encoder")(v)
        return SquashedGaussianActor(net_arch=self.net_arch, action_dim=self.action_dim,
                                     log_std_min=self.log_std_min, log_std_max=self.log_std_max,
                                     activation_fn=self.activation_fn, name="head")(
            jnp.concatenate([f, rest], -1))


class ConvSVectorCritic(nn.Module):
    net_arch: Sequence[int]
    use_layer_norm: bool = False
    dropout_rate: float | None = None
    n_critics: int = 2
    activation_fn: Callable[[jnp.ndarray], jnp.ndarray] = nn.relu
    output_dim: int = 1

    @nn.compact
    def __call__(self, obs: jnp.ndarray, action: jnp.ndarray):
        v, rest = split(obs)
        h = jnp.concatenate([CircRayEncoder(name="encoder")(v), rest], -1)
        heads = nn.vmap(ContinuousCritic, variable_axes={"params": 0},
                        split_rngs={"params": True, "dropout": True},
                        in_axes=None, out_axes=0, axis_size=self.n_critics)
        return heads(use_layer_norm=self.use_layer_norm, dropout_rate=self.dropout_rate,
                     net_arch=self.net_arch, activation_fn=self.activation_fn,
                     output_dim=self.output_dim, name="heads")(h, action)


POLICY_KWARGS = dict(actor_class=ConvSActor, vector_critic_class=ConvSVectorCritic)
