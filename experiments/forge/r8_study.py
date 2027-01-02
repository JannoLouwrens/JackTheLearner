"""Forge pool line P3 (DRAFT, no seed flown): his new nets study his memories before they act. Page: docs/research/prereg/r8_study.md

K1 redraws his actor and critics every 50,000 decisions and sends the newborn nets straight into the world; 49 of the seat's 128 late starvations fall in the next 5,000 decisions.
  S   the seat (B + K1 + turned memories), and after each redraw G updates on his kept memories before the next push
  E   the control: the same number of extra updates, spread evenly over the 50,000 decisions after each redraw. If S is only "more updates", E does as well
  T   the seat
    python -m experiments.forge.r8_study most                 what filling that hole could buy at the most, and how often a rule would see it (round 5's read cells only)
    python -m experiments.forge.r8_study probe OUT LIFE...    does a newborn net that only studied eat? | look OUT

PROBE, rule written 2027-01-02 before its first life. Two lives on file (round 3's B + K1, 1463 and 1464: memories lived by the older learner), cut to their first 450,000 decisions, the moment of a redraw.
One newborn net each studies them, turned, for 20,480 updates; after 1,024, 5,120 and 20,480 it is copied out and lives 4,000 ordinary decisions without learning, in the same world each time.
  STUDY ALONE FEEDS HIM at G   iff both nets together eat at least half of what those two lives ate per 1k decisions, 10,000-50,000 after their last redraw
  G for the page = the smallest that does.  None does -> the page is not proposed on this prior, and the pool line says so.
Limits: two nets, a body that does not learn meanwhile, memories of the older learner. It can size G or stop the idea; it says nothing about Jack.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

CYCLE, GS = 50_000, 32                    # K1's redraw; he learns 32 updates every 32 decisions
SIZES, LIVED, LONG, HALF = (1_024, 5_120, 20_480), 450_000, 4_000, 0.5
DL = Path("/data/jack-logs/forge/r8/probe/dl")
LIVES, WORLD = (1463, 1464), 30600
TENTH = CYCLE // 10


def studying(model, study: int = 0, spread: int = 0):
    """`model` (an sbx SAC with param_resets) made to study: `study` updates right after each redraw, or `spread` updates dealt evenly over the 50,000 decisions after it."""
    if study % GS or spread % GS or (study and spread):
        raise ValueError(f"whole rounds of {GS} updates, and one of the two")
    own = type(model)

    class Studying(own):
        def train(self, gradient_steps, batch_size):
            before = self.reset_idx
            super().train(gradient_steps, batch_size)
            if self.reset_idx > before:                                        # the newborn nets have not acted yet
                self.owed = float(study)
            elif self.reset_idx:
                self.owed += spread * gradient_steps / CYCLE
            while self.owed >= GS:
                super().train(GS, batch_size)
                self.owed -= GS
                self.extra += GS

        def _excluded_save_params(self):
            return [*super()._excluded_save_params(), "owed", "extra"]
    model.__class__ = Studying
    model.owed, model.extra = 0.0, 0
    return model


# ---------------------------------------------------------------- what the hole is worth

def split(lives, lo=250_000, hi=500_000) -> tuple:
    """(meals in the first tenths after a redraw, meals elsewhere, starvations there, starvations elsewhere), late half. A life's meals are spread evenly over it, so the
    first tenth looks better fed than it was."""
    from experiments.stay_alive import meals, starved
    first = [(a, a + TENTH) for a in range(lo, hi, CYCLE)]
    m = sum(meals(lives, a, b) * (b - a) / 1e3 for a, b in first)
    h = sum(starved(lives, a, b) * (b - a) / 1e5 for a, b in first)
    return m, meals(lives, lo, hi) * (hi - lo) / 1e3 - m, h, starved(lives, lo, hi) * (hi - lo) / 1e5 - h


def filled(x) -> np.ndarray:
    """The same seeds if the first tenth were as good as the other nine: meals and starvations at the others' rate."""
    x = np.array(x, float)
    x[:, 0], x[:, 2] = np.maximum(x[:, 0], x[:, 1] / 9), np.minimum(x[:, 2], x[:, 3] / 9)
    return x


def says(s, t) -> dict:
    """Two ways to ask, on paired seeds: round 7's rule on the whole late half, and the hole itself."""
    from experiments.stay_alive import RATIO, flip_p
    sm, tm, sh, th = s[:, 0] + s[:, 1], t[:, 0] + t[:, 1], s[:, 2] + s[:, 3], t[:, 2] + t[:, 3]
    return dict(eats=flip_p(sm - tm) <= .025 and sh.sum() <= th.sum(),
                lives=flip_p(th - sh) <= .025 and sh.sum() <= RATIO * th.sum() and sm.sum() >= tm.sum(),
                hole=flip_p(t[:, 2] - s[:, 2]) <= .025 and s[:, 2].sum() <= HALF * t[:, 2].sum() and sh.sum() <= th.sum() and sm.sum() >= .95 * tm.sum())


def most(sims=400) -> dict:
    from experiments.forge import turned_base as B
    t = np.array([split(c["lives"]) for _, c in sorted(B.load()["T"].items())])
    f, rng = filled(t), np.random.default_rng(0)
    tot = lambda x: (x[:, :2].sum(), x[:, 2:].sum())
    out = dict(seeds=len(t), meals_x=round(tot(f)[0] / tot(t)[0], 3), starvations_x=round(tot(f)[1] / tot(t)[1], 3), first_tenth=[int(t[:, 2].sum()), round(f[:, 2].sum(), 1)], seen={})
    for n in (12, 16, 20):
        for name, arm in (("filled", f), ("half filled", (f + t) / 2), ("nothing", t)):
            hit = dict(eats=0, lives=0, hole=0)
            for _ in range(sims):                                              # not paired: fresh draws for both arms, so a little careful
                j = says(arm[rng.integers(0, len(t), n)], t[rng.integers(0, len(t), n)])
                for k in hit:
                    hit[k] += bool(j[k])
            out["seen"][f"{n} seeds, {name}"] = {k: round(v / sims, 2) for k, v in hit.items()}
    return out


# ---------------------------------------------------------------- the probe

def own_rate(seed) -> float:
    """Meals per 1k decisions of that life itself, 10,000-50,000 after the redraw at 400,000."""
    from experiments.forge.r4_mix_or_loss import rate
    d = json.loads((DL / f"j24_R3-BK1_s{seed}.json").read_text())
    return rate(d["lives"], 410_000, 450_000)


def net_of(m, rms) -> dict:
    p = m.policy.actor_state.params["params"]
    return dict({f"{k}_{w}": np.asarray(p[k][w], float) for k in p for w in ("kernel", "bias")}, mean=rms.mean, var=rms.var, eps=1e-8, clip=10.0)


def probe(out, seeds=LIVES, sizes=SIZES, long=LONG):
    import jax
    from sbx import SAC
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

    from experiments import turned_fair as F
    from experiments.forge import keep_swap as K
    from experiments.lab_turned_learn import TurnedReplay
    from experiments.pilot_b import _single_thread
    _single_thread()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    F.LONG = long
    for s in seeds:
        venv = VecNormalize(DummyVecEnv([lambda: F.world(WORLD + s % 100)]), norm_obs=True, norm_reward=False, clip_obs=10.0, training=False)
        m, rms, meta = K.past(DL / str(s), venv, SAC, {"j24_arm": "R3-BK1", "seed": s})
        venv.obs_rms = rms
        b = m.replay_buffer
        if b.pos < LIVED and not b.full:
            raise SystemExit(f"{s}: only {b.pos} decisions")
        b.pos, b.full, b.__class__ = LIVED, False, TurnedReplay                 # his first 450,000 decisions, turned as the seat turns them
        b.turns, b.push, b.still, b.marks = np.random.default_rng([s, 1226]), True, False, False
        m.param_resets = None
        m.key = m.policy.build(jax.random.fold_in(jax.random.PRNGKey(s), 8), m.lr_schedule, m.qf_learning_rate)
        from stable_baselines3.common.logger import configure
        m.set_logger(configure(None, []))
        done, t0 = 0, time.time()
        for g in sizes:
            while done < g:
                m.train(GS, 256)
                done += GS
            t1 = time.time()
            r = dict(F.ordinary(net_of(m, rms), WORLD + s % 100), life=s, G=g, decisions=long, study_s=round(t1 - t0, 1), alpha=float(np.exp(m.ent_coef_state.params["log_ent_coef"])))
            r["play_s"] = round(time.time() - t1, 1)
            (out / f"{s}_{g}.json").write_text(json.dumps(r))
            print(r, flush=True)
            t0 += time.time() - t1


def verdict(rows, own) -> dict:
    """rows = [{life, G, meals, decisions}], own = {life: meals per 1k}"""
    want = sum(own.values()) / len(own)
    got = {g: 1e3 * sum(r["meals"] for r in rows if r["G"] == g) / sum(r["decisions"] for r in rows if r["G"] == g) for g in sorted({r["G"] for r in rows})}
    ok = [g for g, v in got.items() if v >= HALF * want]
    return dict(says=f"STUDY ALONE FEEDS HIM at G = {ok[0]}" if ok else "STUDY ALONE DOES NOT FEED HIM", meals_per_1k={g: round(v, 2) for g, v in got.items()}, their_own=round(want, 2))


def look(out) -> dict:
    rows = [json.loads((Path(out) / f"{s}_{g}.json").read_text()) for s in LIVES for g in SIZES]
    if any(r["decisions"] != LONG for r in rows):
        raise SystemExit("a life of another length")
    return dict(verdict(rows, {s: own_rate(s) for s in LIVES}), rows=rows)


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[:1] == ["most"]:
        r = most()
        seen = r.pop("seen")
        print(json.dumps(r))
        for k, v in seen.items():
            print(" ", k, v)
    elif a[:1] == ["probe"] and len(a) > 1:
        probe(a[1], tuple(map(int, a[2:])) or LIVES)
    elif a[:1] == ["look"] and len(a) == 2:
        print(json.dumps(look(a[1]), indent=1))
    else:
        sys.exit(__doc__)
