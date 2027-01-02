"""Brain A beside the seat's brain B in A's own room, at 300,000 decisions (page: docs/research/prereg/a_vs_b_h.md, a DRAFT; nothing flies from here yet).

A's half is J69's eight seeing lives (eye H, 300k, four rooms at once: seed s lives in rooms s..s+3). B's half is new: B + K1 + turned memories, the learning-rule
seat of 01-01, on the same eye in the same four rooms, one life-run a room, their mean set against A's one number.
    python -m experiments.a_vs_b_h look              the lives already read, A against plain B on eye H: a look, no verdict
    python -m experiments.a_vs_b_h odds              what the page's rule can show
    python -m experiments.a_vs_b_h cell ARM SEED [DECISIONS]      B turned memories | X its twin that must fail, the push not turned
"""
from __future__ import annotations

import glob
import json
import sys

import numpy as np

from experiments.stay_alive import P_MAX, flip_p, meals, starved

RAYS, EYE, MOVES, P = 128, 256, slice(290, 292), slice(6, 8)      # eye H: 128 bearings x (closeness, lift), side by side; then ear 16, touch 8, body 12 (its last two: his own motion), needs 6
LATE, T = 150_000, 300_000
A_SEEDS = (4111, 4115, 4119, 4123, 4127, 4131, 4135, 4139)
ROOMS = 4
P_EACH, MORE, FEWER, MIN_PAIRS = P_MAX / 2, 1.25, .67, 6
ARMS = {"B": True, "X": False}
SAME_MARKS = True                                                 # the test alone moves the redraws, to have one inside a short life
PLAIN = ("/data/jack-logs/e2c/**/*.json", "/data/jack-logs/e4/r/chains/*.json", "/data/jack-logs/h1m/chains/*.json", "/data/jack-logs/e4/1m/chains/*.json")
A_READ = {4103: (1.552, 16.0), 4104: (2.021, 10.0), 4105: (2.231, 9.3), 4106: (1.881, 18.7)}      # a_pilot_h, a_pilot_h2, counted by decisions lived


def spin(xy, k):
    a = 2 * np.pi * np.asarray(k) / RAYS
    c, s = np.cos(a), np.sin(a)
    return np.stack([c * xy[..., 0] - s * xy[..., 1], s * xy[..., 0] + c * xy[..., 1]], -1)


def turn(o, k):
    """(n, 298) looks through eye H, each turned by its own k (n,) bearings of 128."""
    o, k = np.array(o, np.float32), np.asarray(k)
    at = (np.arange(RAYS)[None] - k[:, None]) % RAYS
    o[:, :EYE] = np.take_along_axis(o[:, :EYE].reshape(len(o), RAYS, 2), at[:, :, None], 1).reshape(len(o), EYE)
    o[:, MOVES] = spin(o[:, MOVES], k)
    return o


def replay_class():
    from stable_baselines3.common.buffers import ReplayBuffer
    from stable_baselines3.common.type_aliases import ReplayBufferSamples

    class TurnedH(ReplayBuffer):
        """lab_turned_learn.TurnedReplay for eye H: what he lived stays as lived, only what a draw hands over is turned; SB3's own dice are left alone."""

        def __init__(self, *a, turn_seed=0, push=True, still=False, **k):
            super().__init__(*a, **k)
            assert self.n_envs == 1 and not self.optimize_memory_usage and self.obs_shape == (298,), "this body, eye H"
            self.turns, self.push, self.still = np.random.default_rng([turn_seed, 1226]), push, still

        def _get_samples(self, batch_inds, env=None):
            np.random.randint(0, high=self.n_envs, size=(len(batch_inds),))
            k = self.turns.integers(0, RAYS, len(batch_inds)) * (not self.still)
            act = np.array(self.actions[batch_inds, 0, :])
            if self.push:
                act[:, P] = np.clip(spin(act[:, P], k), -1, 1)
            done = self.dones[batch_inds, 0] * (1 - self.timeouts[batch_inds, 0])
            data = (self._normalize_obs(turn(self.observations[batch_inds, 0], k), env), act,
                    self._normalize_obs(turn(self.next_observations[batch_inds, 0], k), env), done.reshape(-1, 1),
                    self._normalize_reward(self.rewards[batch_inds, 0].reshape(-1, 1), env))
            return ReplayBufferSamples(*map(self.to_torch, data))
    return TurnedH


def cell(arm, seed, decisions=T, watch=None) -> dict:
    """E2CM-H is the seat's B + K1 but for the eye and the paint (asserted): J69's world, born as its lives are born."""
    from experiments import pilot_b as b, pilot_b2 as b2
    from experiments.forge.plate_job import redraws
    R, own_cfg, own_replay, own_make = b2.PILOT_RULE, b2.arm_cfg, b._replay_kw, b.make_b
    seat, here = own_cfg("R4-BK1"), own_cfg("E2CM-H")
    differs = {k for k in {*seat, *here} if seat.get(k) != here.get(k)} - {"eye", "paint", "mouth_eye", "param_resets"}
    assert not differs and (not SAME_MARKS or here["param_resets"][:9] == seat["param_resets"][:9]), f"not the seat's learner: {differs}"
    made, Turned = [], replay_class()

    def catch(*a, **k):
        made.append(own_make(*a, **k))
        return made[-1]
    b._replay_kw = lambda name, size, s: {"replay_buffer_class": Turned, "replay_buffer_kwargs": {"turn_seed": int(s), "push": ARMS[arm]}}
    b2.arm_cfg = lambda a: dict(own_cfg(a), param_resets=redraws(own_cfg(a)["param_resets"], decisions))
    b.make_b = catch
    try:
        r = b2.run_pilot_cell("E2CM-H", seed, R["food_floor_only"], T=decisions, eye_frame=R["eye_frame"], motor_frame=R["motor_frame"], native_substep=R["native_substep"])
    finally:
        b._replay_kw, b2.arm_cfg, b.make_b = own_replay, own_cfg, own_make
    r.pop("trace", None)
    m = made[-1][0] if isinstance(made[-1], tuple) else made[-1]
    if watch is not None:
        watch.append(m)
    return dict(r, learner=arm, turned=type(m.replay_buffer).__name__ == "TurnedH" and m.replay_buffer.push)


def rule(am, ad, bm, bd) -> dict:
    """Meals per 1k and starvations per 100k of A and of B, by A's seed. Ruling 273: one number sure, the other's sum not against it; each of two numbers gets half of .05 a side."""
    am, ad, bm, bd = (np.asarray(x, float) for x in (am, ad, bm, bd))
    out = {}
    for who, m, d, om, od in (("A", am, ad, bm, bd), ("B", bm, bd, am, ad)):
        food = flip_p(m - om) <= P_EACH and m.sum() >= MORE * om.sum() and d.sum() <= od.sum()
        life = flip_p(od - d) <= P_EACH and d.sum() <= FEWER * od.sum() and m.sum() >= om.sum()
        out[who] = [w for w, ok in (("eats more", food), ("lives longer", life)) if ok]
    assert not (out["A"] and out["B"])
    says = next((f"{who} {' and '.join(w)}" for who, w in out.items() if w), "NOT SHOWN")
    return dict(says=says, meals_A_over_B=round(am.sum() / bm.sum(), 3) if bm.sum() else None, starved_A_over_B=round(ad.sum() / bd.sum(), 3) if bd.sum() else None)


def plain() -> dict:
    """{seed: (meals, starvations)} of plain B + K1 on eye H at 150k-300k, from pages already read; a seed flown twice counts once (its first file)."""
    out = {}
    for f in (x for p in PLAIN for x in sorted(glob.glob(p, recursive=True)) if "segments" not in x):
        try:
            cells = json.load(open(f)).get("cells") or {}
        except (ValueError, AttributeError, UnicodeDecodeError):
            continue
        for name, c in cells.items() if isinstance(cells, dict) else ():
            arm, _, seed = name.rpartition("_s")
            if arm in ("E2CM-H", "H1M-H") and isinstance(c, dict) and sum(int(x["decisions"]) for x in c.get("lives", ())) >= T - 1000:
                out.setdefault(int(seed), (meals(c["lives"], LATE, T), starved(c["lives"], LATE, T)))
    return out


def shuffle_p(a, b, draws=200_000, seed=0) -> float:
    """One-sided: how often a random split of all the lives puts the first group's mean at least as far above the second's."""
    x, rng, n = np.r_[a, b], np.random.default_rng(seed), len(a)
    pick = np.argsort(rng.random((draws, len(x))), 1)[:, :n]
    top = x[pick].sum(1)
    return float((top >= np.sum(a) - 1e-9).mean())


def look() -> dict:
    B, A = np.array(list(plain().values())), np.array(list(A_READ.values()))
    return {"plain B on H, lives": len(B), "A seeing on H, lives": len(A),
            "meals per 1k (mean, sd)": {"A": [round(float(f(A[:, 0])), 2) for f in (np.mean, lambda v: v.std(ddof=1))], "B": [round(float(f(B[:, 0])), 2) for f in (np.mean, lambda v: v.std(ddof=1))]},
            "starvations per 100k (mean, sd)": {"A": [round(float(f(A[:, 1])), 1) for f in (np.mean, lambda v: v.std(ddof=1))], "B": [round(float(f(B[:, 1])), 1) for f in (np.mean, lambda v: v.std(ddof=1))]},
            "p, A eats more": round(shuffle_p(A[:, 0], B[:, 0]), 4), "p, A starves less": round(shuffle_p(-A[:, 1], -B[:, 1]), 4), "B's lives above A's mean": int((B[:, 0] > A[:, 0].mean()).sum())}


def odds(draws=3000, seed=1) -> list:
    """B drawn from plain B's own lives, scaled so that A's mean over B's is the truth in the row (a seed's two numbers stay together); A from his four read lives."""
    from experiments.brain_a.a_eye import SEEN, draw
    pool, rng, rows = np.array(list(plain().values())), np.random.default_rng(seed), []
    for food, death in ((1, 1), (1.25, .8), (1.5, .67), (2, .5), (1 / 1.25, 1 / .8), (1 / 1.5, 1 / .67), (.5, 2)):
        row = {"A over B, meals": round(food, 2), "A over B, starvations": round(death, 2)}
        for rooms in (1, ROOMS):
            hits = []
            for _ in range(draws):
                am, ad = draw(rng, len(A_SEEDS), SEEN["meals"], SEEN["cv"], SEEN["starved"])
                b = pool[rng.integers(0, len(pool), (len(A_SEEDS), rooms))].mean(1)
                hits.append(rule(am, ad, b[:, 0] * SEEN["meals"] / food / pool[:, 0].mean(), b[:, 1] * SEEN["starved"] / 1.5 / death / pool[:, 1].mean())["says"][0])
            row[f"{rooms} of his rooms"] = {"A": round(hits.count("A") / draws, 3), "B": round(hits.count("B") / draws, 3), "not shown": round(hits.count("N") / draws, 3)}
        rows.append(row)
        print(json.dumps(row), flush=True)
    return rows


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[:1] == ["look"]:
        print(json.dumps(look(), indent=1))
    elif a[:1] == ["odds"]:
        odds()
    elif a[:1] == ["cell"]:
        print(json.dumps(cell(a[1], int(a[2]), *map(int, a[3:4]))), flush=True)
    else:
        sys.exit(__doc__)
