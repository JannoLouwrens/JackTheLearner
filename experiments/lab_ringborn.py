"""LAB 12-27: a brain that is BORN knowing that a turn is a turn. (Learning core; challenger to turned memories, `lab_turned_learn.py` arm T.)

THE BET. T shows him each memory from a random side and he must still learn, weight by weight, that the sixteen bearings are one lesson, and learn it again after
every wipe (each 50,000 decisions). Here the weights of the seat's own net are TIED so that it cannot be otherwise: turn what he sees and how he moves by one
bin and his push turns with it, his value stays the same, from the first weight on and in every room. Every number is still learned from nothing by living;
what is given is the shape, as a body gives a left and a right.

HOW. The seat's nets, 256 + 256 units, LayerNorm in the critic, same sizes, same arithmetic. The 256 units are 16 bearings x 16 kinds (`net_arch` 512: 32 kinds).
A layer's kernel is built from few free weights: eye -> unit depends on (bin - bearing); arrows (his motion, his push) are read in the unit's own bearing;
unit -> unit on the difference of bearings; the push is the sum of the units' own arrows; all else (arms, needs, touch, hearing, value) does not know bearings.
The running mean and spread of his inputs are shared by the 16 bins of a kind and by the two numbers of his motion (mean 0): else the scaling breaks the turn.
Nearly true, as in T: arms, touch and ears do not turn with him, and tanh and noise act on x and y apart.

PRIOR. Wang, Walters, Platt 2203.04439: SAC with the turn built in beats SAC shown turned memories, on robot arms. Park 2411.04225: where the symmetry is only
near, a relaxed net does better than an exact one. Chang 2512.00915: a broken symmetry can poison the value everywhere. None: a needs world, a ring of rays, wiped nets.

ARMS   E  the turn built in     E32  the same with 32 kinds (3-4 x the arithmetic; pilot only)
       Y  TWIN that must fail: sight and motion turn, the push does not (T's twin X, built in)
    python -m experiments.lab_ringborn cell ARM SEED [DECISIONS]
    python -m experiments.lab_ringborn pilot OUTDIR ARM:SEED ...      python -m experiments.lab_ringborn hungry OUTDIR ARM:SEED ...
    python -m experiments.lab_ringborn look OUTDIR

THE PILOT, fixed before any of its lives (12-27): E against T on this box, seeds 2101-2104, the first 49,984 decisions, which end just before the first wipe.
  DEAD   iff E's meals per 1k, four seeds summed, are <= 0.8 x T's, or E is under T on 4 of 4 seeds.     else LIVES: a page of ten seeds x 200,000 on Kaggle.
  Four seeds cannot show a gain here (T's own seeds spread .64 round 1.79 on file); LIVES claims nothing.
  Beside, deciding nothing: each pilot brain, no longer learning, plays 24 births at energy .4 (seeds 30000 + i, the same for all): fed, and the share of looks
  with food in sight where his push lies within 45 deg of the nearest (luck .25).
"""
from __future__ import annotations

import json
import sys
from typing import Callable, Sequence

import flax.linen as nn
import jax.numpy as jnp
import numpy as np
from sbx.common.distributions import TanhTransformedDistribution
from sbx.common.policies import Flatten, tfd
from stable_baselines3.common.running_mean_std import RunningMeanStd

N, KINDS, OBS, ACT = 16, 5, 122, 8
EYE, VEL, PUSH = N * KINDS, (114, 115), (6, 7)
TH = 2 * np.pi * np.arange(N) / N
COS, SIN = np.cos(TH).astype(np.float32), np.sin(TH).astype(np.float32)
DIFF = (np.arange(N)[:, None] - np.arange(N)[None]) % N              # [from, to]: bearing seen from the unit's own


def normal(fan):
    return nn.initializers.normal(1 / np.sqrt(fan))


class Lift(nn.Module):
    """His numbers -> (bearings x kinds). `arrows`: the pairs of columns that turn; every other column after the eye does not."""
    units: int
    arrows: tuple
    norm: bool = False

    @nn.compact
    def __call__(self, x):
        c, d = self.units // N, x.shape[-1]
        eye = self.param("eye", normal(d), (KINDS, N, c))
        K = [eye[:, DIFF].reshape(EYE, N, c)]                        # (kind, bin, bearing, c)
        still = [i for i in range(EYE, d) if not any(i in a for a in self.arrows)]
        w = self.param("still", normal(d), (len(still), c))
        K.append(jnp.broadcast_to(w[:, None], (len(still), N, c)))
        cols = list(range(EYE)) + still
        if self.arrows:
            v = self.param("arrows", normal(d), (len(self.arrows), 2, c))
            for j, a in enumerate(self.arrows):
                K.append(jnp.stack([COS[:, None] * v[j, 0] - SIN[:, None] * v[j, 1], SIN[:, None] * v[j, 0] + COS[:, None] * v[j, 1]]))
                cols += list(a)
        return finish(self, x[..., np.array(cols)] @ jnp.concatenate(K).reshape(d, self.units), c)


class Turn(nn.Module):
    """(bearings x kinds) -> (bearings x kinds)."""
    units: int
    norm: bool = False

    @nn.compact
    def __call__(self, h):
        b, c = h.shape[-1] // N, self.units // N
        w = self.param("kernel", normal(h.shape[-1]), (N, b, c))
        return finish(self, h @ w[DIFF].transpose(0, 2, 1, 3).reshape(N * b, N * c), c)


def finish(m, y, c):
    """Bias and LayerNorm's gain, one per kind, the same for all bearings."""
    tile = lambda p: jnp.tile(p, N)
    y = y + tile(m.param("bias", nn.initializers.zeros_init(), (c,)))
    if m.norm:
        mu, var = y.mean(-1, keepdims=True), y.var(-1, keepdims=True)
        y = (y - mu) / jnp.sqrt(var + 1e-6) * tile(m.param("gain", nn.initializers.ones_init(), (c,))) + tile(m.param("shift", nn.initializers.zeros_init(), (c,)))
    return y


class Still(nn.Module):
    """Numbers that do not know bearings: the same reading of every bearing, summed."""
    out: int

    @nn.compact
    def __call__(self, h):
        w = self.param("kernel", normal(h.shape[-1]), (h.shape[-1] // N, self.out))
        return h @ jnp.tile(w, (N, 1)) + self.param("bias", nn.initializers.zeros_init(), (self.out,))


class Arrow(nn.Module):
    """One arrow: each unit's own, turned to its bearing, summed."""

    @nn.compact
    def __call__(self, h):
        a, b = self.param("kernel", normal(h.shape[-1]), (2, h.shape[-1] // N))
        kx = COS[:, None] * a - SIN[:, None] * b
        ky = SIN[:, None] * a + COS[:, None] * b
        return h @ jnp.stack([kx.reshape(-1), ky.reshape(-1)], -1)


class RingActor(nn.Module):
    net_arch: Sequence[int]
    action_dim: int
    log_std_min: float = -20
    log_std_max: float = 2
    activation_fn: Callable = nn.relu
    push_turns: bool = True

    def get_std(self):
        return jnp.array(0.0)

    @nn.compact
    def __call__(self, x):
        h = Flatten()(x)
        for i, n in enumerate(self.net_arch):
            h = self.activation_fn(Lift(n, (VEL,), name="l0")(h) if i == 0 else Turn(n, name=f"l{i}")(h))
        if self.push_turns:
            mean = jnp.concatenate([Still(PUSH[0], name="arms")(h), Arrow(name="push")(h)], -1)
            s = Still(PUSH[0] + 1, name="log_std")(h)
            s = jnp.concatenate([s, s[..., -1:]], -1)                # one spread for the arrow, whichever way it points
        else:
            mean, s = Still(ACT, name="arms")(h), Still(ACT, name="log_std")(h)
        return TanhTransformedDistribution(tfd.MultivariateNormalDiag(loc=mean, scale_diag=jnp.exp(jnp.clip(s, self.log_std_min, self.log_std_max))))


class RingCritic(nn.Module):
    net_arch: Sequence[int]
    use_layer_norm: bool = False
    activation_fn: Callable = nn.relu
    push_turns: bool = True

    @nn.compact
    def __call__(self, obs, action):
        h = jnp.concatenate([Flatten()(obs), action], -1)
        arrows = (VEL,) + (((OBS + PUSH[0], OBS + PUSH[1]),) if self.push_turns else ())
        for i, n in enumerate(self.net_arch):
            h = self.activation_fn(Lift(n, arrows, self.use_layer_norm, name="l0")(h) if i == 0 else Turn(n, self.use_layer_norm, name=f"l{i}")(h))
        return Still(1, name="value")(h)


class RingVectorCritic(nn.Module):
    net_arch: Sequence[int]
    use_layer_norm: bool = False
    dropout_rate: float | None = None
    n_critics: int = 2
    activation_fn: Callable = nn.relu
    output_dim: int = 1
    push_turns: bool = True

    @nn.compact
    def __call__(self, obs, action):
        assert not self.dropout_rate and self.output_dim == 1
        return nn.vmap(RingCritic, variable_axes={"params": 0}, split_rngs={"params": True}, in_axes=None, out_axes=0, axis_size=self.n_critics)(
            self.net_arch, self.use_layer_norm, self.activation_fn, self.push_turns, name="heads")(obs, action)


class StillActor(RingActor):
    push_turns: bool = False


class StillVectorCritic(RingVectorCritic):
    push_turns: bool = False


class RingStats(RunningMeanStd):
    """SB3's running mean and spread; what is handed out is shared round the ring. The raw count underneath is SB3's own."""

    def __init__(self, rms):
        super().__init__(shape=rms.mean.shape)
        self.raw = rms
        self.share()

    def share(self):
        m, v = self.raw.mean.copy(), self.raw.var.copy()
        ring = m[:EYE].reshape(KINDS, N)
        mm = ring.mean(1, keepdims=True)
        v[:EYE] = np.repeat((v[:EYE].reshape(KINDS, N) + (ring - mm) ** 2).mean(1), N)
        m[:EYE] = np.repeat(mm[:, 0], N)
        a = list(VEL)
        v[a], m[a] = (v[a] + m[a] ** 2).mean(), 0.
        self.mean, self.var, self.count = m, v, self.raw.count

    def update(self, arr):
        self.raw.update(arr)
        self.share()


ARMS = {"E": (RingActor, RingVectorCritic, 256), "E32": (RingActor, RingVectorCritic, 512), "Y": (StillActor, StillVectorCritic, 256)}


def cell(arm, seed, T=200_000, keep=None):
    from experiments import pilot_b as b
    from experiments.pilot_b2 import PILOT_RULE as R, run_pilot_cell
    own, made = b.make_b, []

    def ring(venv, *a, **k):
        assert k.get("policy_kwargs") is None and k.get("critic") is None, "the seat's own learner, only the net changed"
        venv.obs_rms = RingStats(venv.obs_rms)
        actor, critic, n = ARMS[arm]
        k["policy_kwargs"] = dict(layer_norm=True, net_arch=[n, n], actor_class=actor, vector_critic_class=critic)
        made.append(own(venv, *a, **k))
        return made[-1]
    b.make_b = ring
    try:
        r = run_pilot_cell("R4-BK1", seed, R["food_floor_only"], T=T, eye_frame=R["eye_frame"], motor_frame=R["motor_frame"], native_substep=R["native_substep"])
    finally:
        b.make_b = own
    r.pop("trace", None)
    r["policy_kwargs"] = f"ring {ARMS[arm][2]}"
    if keep:
        grown(made[-1], f"{keep}/{arm}_{seed}.npz")
    return dict(r, ring=arm, rc=0)


def grown(model, out):
    """His acting half as plain full kernels, so every reader of saved brains (hungry_strong.Actor) can play it. The tied net IS that plain net, read off by unit vectors."""
    p, rms = model.policy.actor_state.params["params"], model._vec_normalize_env.obs_rms
    if "Dense_0" in p:
        k = {f"{d}_{w}": np.asarray(p[d][w], np.float32) for d in ("Dense_0", "Dense_1", "Dense_2", "Dense_3") for w in ("kernel", "bias")}
    else:
        n, turns = model.policy.net_arch_pi[0], "push" in p
        read = lambda mod, name, width: (lambda b: (np.asarray(mod.apply({"params": p[name]}, jnp.eye(width))) - b, b))(np.asarray(mod.apply({"params": p[name]}, jnp.zeros((1, width))))[0])
        arms, lone = read(Still(PUSH[0] if turns else ACT), "arms", n), read(Still(PUSH[0] + 1 if turns else ACT), "log_std", n)
        if turns:
            way = read(Arrow(), "push", n)
            arms = tuple(np.concatenate(x, -1) for x in zip(arms, way))
            lone = tuple(np.concatenate([x, x[..., -1:]], -1) for x in lone)
        k = {f"Dense_{i}_{w}": v.astype(np.float32) for i, kb in enumerate((read(Lift(n, (VEL,)), "l0", OBS), read(Turn(n), "l1", n), arms, lone)) for w, v in zip(("kernel", "bias"), kb)}
    np.savez(out, mean=rms.mean, var=rms.var, eps=1e-8, clip=10.0, **k)


PILOT_T, PILOT_SEEDS, HUNGRY = 49_984, (2101, 2102, 2103, 2104), range(30000, 30024)


def pilot(out, arm, seed):
    if arm != "T":
        return cell(arm, seed, PILOT_T, out)
    from experiments import lab_turned_learn as L, pilot_b as b
    own, made = b.make_b, []
    b.make_b = lambda *a, **k: made.append(own(*a, **k)) or made[-1]
    try:
        r = L.cell("T", seed, PILOT_T)
    finally:
        b.make_b = own
    grown(made[-1], f"{out}/T_{seed}.npz")
    return r


def look(out):
    from pathlib import Path
    from experiments.stay_alive import meals, starved
    got = {}
    for f in sorted(Path(out).glob("*.json")):
        r = json.loads(f.read_text())
        assert r["rc"] == 0 and r["decisions"] == PILOT_T
        a, s = f.stem.split("_")
        got.setdefault(a, {})[int(s)] = (meals(r["lives"], 0, PILOT_T), starved(r["lives"], 0, PILOT_T))
    assert all(sorted(v) == list(PILOT_SEEDS) for v in got.values()) and {"E", "T"} <= set(got), "not whole"
    s = {a: sum(x[0] for x in v.values()) for a, v in got.items()}
    dead = s["E"] <= .8 * s["T"] or all(got["E"][k][0] < got["T"][k][0] for k in PILOT_SEEDS)
    d = dict(says="DEAD" if dead else "LIVES", ratio=round(s["E"] / s["T"], 3), meals={a: [round(v[k][0], 2) for k in PILOT_SEEDS] for a, v in got.items()},
             starvations={a: [round(v[k][1], 1) for k in PILOT_SEEDS] for a, v in got.items()})
    for f in sorted(Path(out).glob("*.hungry.jsonl")):
        L = [json.loads(x) for x in f.open()]
        d[f.name.split(".")[0]] = f"fed {sum(x['end'] == 'ate' for x in L)}/{len(L)}, aim {sum(x['on'] for x in L) / max(1, sum(x['looks'] for x in L)):.2f} of {sum(x['looks'] for x in L)}"
    return d


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[:1] == ["pilot"]:
        for c in a[2:]:
            arm, seed = c.split(":")
            r = pilot(a[1], arm, int(seed))
            with open(f"{a[1]}/{arm}_{seed}.json", "x") as f:
                f.write(json.dumps(r))
            print(c, "home", r["decisions_per_s"], "decisions a second", flush=True)
        sys.exit(0)
    if a[:1] == ["hungry"]:
        from experiments.lab_turned import life
        for c in a[2:]:
            z = dict(np.load(f"{a[1]}/{c.replace(':', '_')}.npz"))
            with open(f"{a[1]}/{c.replace(':', '_')}.hungry.jsonl", "x") as f:
                for s in HUNGRY:
                    f.write(json.dumps(life(z, s, "W", "W")) + "\n")
        sys.exit(0)
    if a[:1] == ["look"]:
        print(json.dumps(look(a[1]), indent=1))
        sys.exit(0)
    if a[:1] != ["cell"]:
        sys.exit(__doc__)
    print(json.dumps(cell(a[1], int(a[2]), int(a[3]) if len(a) > 3 else 200_000)), flush=True)
