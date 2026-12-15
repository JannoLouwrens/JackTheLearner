"""E3 (prereg/e3_teacher_labels.md, DRAFT, ruling 227): the kind labels as a TEACHER — the
critic sees them, the actor never does.

Published source (PUBLISHED_PRIORS §5 "Labels as a teacher"): asymmetric actor-critic, Pinto
et al. 2017 (arXiv 1710.06542) — privileged state to the critic, raw senses to the actor; the
unbiased form, Baisero & Amato 2022 (arXiv 2105.11674) — the critic gets the actor's
observation AND the privileged state, not the state alone. This is that SHAPE, built on our
own pieces; no code or weights of theirs.

Built here:
  * `TeacherLabels(env, seed, permuted)`: wraps e2c's `MouthEye` (actor eye H, byte-for-byte:
    the wrapper only APPENDS) and appends `LABEL_DIMS` = 80 numbers LAST — `fast_sim.bins16`
    of the kind-painted row of the SAME decision, rebuilt from the ray cast the namebits eye
    just made (`w._row_dist`, `w._row_gid`, the world's `kind_table`). E3-A: those numbers.
    E3-X (`permuted=True`, the control that must fail): the labels of a DIFFERENT decision —
    a 10k-decision ring, slot n % 10k is emitted as ring[perm[n % 10k]], `perm` a fixed-seed
    derangement (never its own slot), so same width, same marginal scale, nothing about now.
  * `LabelBlindActor`: sbx's own `SquashedGaussianActor` applied to obs[..., :-LABEL_DIMS].
    The critic is sbx's default `VectorCritic` on the whole observation (actor obs + labels).

Differences from the published recipe (stated, not cured):
  * Pinto 2017 hands the critic the full simulator state; ours hands only the kind of what
    each ray hit (bins16, 80 numbers) — the labels E3 asks about, nothing else privileged;
  * the labels pass through the same VecNormalize as the rest of the observation;
  * E3-X's permuted ring is ours (no published control of this shape found).
  * The teacher leaves (draft §"The teacher leaves"): `leaves_at=N` -> from the N-th
    decision on (counted over steps, across lives) the 80 label numbers are emitted as raw
    ZEROS — before VecNormalize, which keeps its running stats and keeps updating (ours: the
    draft says "zeroed" and does not say where; raw zeros is the literal reading, stated here).
    The actor is untouched (it never saw them); the critic keeps its weights and keeps learning.
  * Carry: the ring, its count, the derangement and the teacher clock `t` ride the pickled
    world in a `j24_chain` carry (tests/test_e3_chain.py: cut == whole for A across the
    teacher leaving and for X; a restarted clock / a zeroed ring is caught).
"""
from __future__ import annotations
from typing import Callable, Sequence

import numpy as np

LABEL_DIMS = 80          # fast_sim.BINS (16) x N_KINDS (5)
RING = 10_000


def _derangement(n: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    p = rng.permutation(n)
    fixed = np.flatnonzero(p == np.arange(n))
    for i in fixed:                       # swap each fixed point with its neighbour
        j = (i + 1) % n
        p[i], p[j] = p[j], p[i]
    if (p == np.arange(n)).any():         # n == 1 cannot be deranged
        raise RuntimeError("no derangement")
    return p


def labels_now(w, floor_foods) -> np.ndarray:
    """bins16 of the kind-painted row for the ray cast `w` made at its last look. The kind
    table is built once per world object (a new life may build a new W0)."""
    from experiments import fast_sim as FS
    from experiments import w0 as W
    if w.__dict__.get("_e3_kind_of") is None:
        w._e3_kind_of = FS.kind_table(w, tuple(floor_foods))
    dist, gid = np.asarray(w._row_dist), np.asarray(w._row_gid)
    miss = (dist < 0) | (dist > W.RAY_MAX_RANGE) | (gid < 0)
    row = np.zeros((len(dist), 1 + FS.N_KINDS), np.float32)
    row[:, 0] = np.where(miss, 1.0, dist / W.RAY_MAX_RANGE)
    hit = np.flatnonzero(~miss)
    row[hit, 1 + w._e3_kind_of[gid[hit]]] = 1.0
    return FS.bins16(row.reshape(-1))


from experiments.pilot_b import _Wrapper  # noqa: E402  (gym.Wrapper, as MouthEye)


class TeacherLabels(_Wrapper):
    """MouthEye(H) observation + 80 kind-label numbers LAST (critic-only, see module doc)."""

    def __init__(self, env, seed: int = 0, permuted: bool = False, floor_foods=None,
                 leaves_at: int | None = None):
        import gymnasium as gym
        super().__init__(env)
        self.permuted = bool(permuted)
        self.leaves_at = None if leaves_at is None else int(leaves_at)
        self.t = 0                               # decisions stepped (across lives)
        self._floor_foods = floor_foods
        self.ring = np.zeros((RING, LABEL_DIMS), np.float32)
        self.n = 0
        self.perm = _derangement(RING, int(seed) + 7_013) if self.permuted else None
        sp = env.observation_space
        self.observation_space = gym.spaces.Box(
            np.r_[np.asarray(sp.low, np.float32), np.zeros(LABEL_DIMS, np.float32)],
            np.r_[np.asarray(sp.high, np.float32), np.ones(LABEL_DIMS, np.float32)],
            dtype=np.float32)

    def __getattr__(self, name):
        if name == "env" or name.startswith("__"):
            raise AttributeError(name)
        return getattr(self.env, name)

    def _base(self):
        e = self.env
        while "w" not in e.__dict__:
            e = e.env
        return e

    def _label(self) -> np.ndarray:
        if self.leaves_at is not None and self.t >= self.leaves_at:
            return np.zeros(LABEL_DIMS, np.float32)   # the teacher has left
        b = self._base()
        lab = labels_now(b.w, self._floor_foods if self._floor_foods is not None
                         else b.floor_foods)
        if not self.permuted:
            return lab
        k = self.n % RING
        self.ring[k] = lab
        self.n += 1
        return self.ring[self.perm[k]].copy()

    def reset(self, **kw):
        o, info = self.env.reset(**kw)
        return np.r_[o, self._label()].astype(np.float32), info

    def step(self, action):
        o, r, term, trunc, info = self.env.step(action)
        self.t += 1
        return np.r_[o, self._label()].astype(np.float32), r, term, trunc, info


def _actor_classes():
    import flax.linen as nn
    import jax.numpy as jnp
    from sbx.common.policies import Flatten, SquashedGaussianActor

    class LabelBlindActor(nn.Module):
        """sbx's SquashedGaussianActor on obs[..., :-LABEL_DIMS]: the actor never sees labels."""
        net_arch: Sequence[int]
        action_dim: int
        log_std_min: float = -20
        log_std_max: float = 2
        activation_fn: Callable[[jnp.ndarray], jnp.ndarray] = nn.relu

        def get_std(self):
            return jnp.array(0.0)

        @nn.compact
        def __call__(self, x: jnp.ndarray):
            x = Flatten()(x)[..., :-LABEL_DIMS]
            return SquashedGaussianActor(net_arch=self.net_arch, action_dim=self.action_dim,
                                         log_std_min=self.log_std_min,
                                         log_std_max=self.log_std_max,
                                         activation_fn=self.activation_fn, name="head")(x)
    return LabelBlindActor


def policy_kwargs() -> dict:
    return dict(actor_class=_actor_classes())
