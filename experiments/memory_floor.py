"""J34 (2), ruling 144: the dark-eye probe's keep-heading floor and its scorer.

prereg/stage2_a_vs_b.md "The form" / "Score" / "The floor", read literally:

SCORE, per blackout begun with a floor food inside ray range. A window is
the D observations `eye_blackout` hands out dark (jack_env info
`eye_dark_onset` = D on the step whose returned obs is the first dark one).
  - "the food seen at onset": the last LIT observation (the one the onset
    step's action was chosen from) has a non-zero bins16 food channel
    (obs[0:16]), and THAT food = the nearest floor food within
    w0.RAY_MAX_RANGE of the body root (x, y) at the onset obs. No food seen,
    or none in range -> the window is not scored (counted `unseen`).
  - RE-REGISTERED 12-02 (J34 (2) diagnosis, `2edd12bb`): only a food
    EDIBLE at onset (its respawn timer has passed) is a target — an eaten
    food stays where it is on a 66.9 s cooldown and the body cannot eat it,
    so "closing" on it measures nothing. No edible food in range -> `unseen`.
  - d0 = root-to-food distance at the onset obs (the first dark one);
    d_end = the same distance after the D-th dark-chosen action, i.e. at
    the first lit obs again. RE-REGISTERED: the raw (d0 - d_end) / d0 asks
    a body that closes ~0.06 m a decision to close ~5 m in 8-32 decisions —
    no memory can score on it. score = min(1, (d0 - d_end) / reach), reach
    = min(d0 - R_CONTACT, V_STEP * D): the share of the distance the body
    COULD have closed in D decisions (1 = closed as far as this body can;
    <= 0 = moved away). d0 <= R_CONTACT -> not scored (`touching`). THAT
    food eaten inside the window -> 1.0. A life ending inside the window
    -> not scored (counted `cut`). V_STEP and R_CONTACT are measured
    (below) and FROZEN; the raw score is kept on every row beside it.
  - per run: the mean over windows whose onset step is in the LATE half
    (step >= T/2, ruling 65), by D.

FLOOR (must-fail control). `KeepHeading(lit_policy)`: acts as `lit_policy`
while the eye is lit; from the first dark observation on, repeats the last
lit action, no memory of anything else. It is told dark/lit by the env's
info flag (it is a script; brains are not given the flag). Run as a SHADOW:
its own env, same seed, same `eye_blackout`, stepped once for every step of
the brain's env — jack_env draws the onsets from (seed, step count) alone,
so the shadow's windows begin on the brain's frozen onsets. The shadow's
lit policy is the brain's own act() (no learning, no replay writes), so the
two differ only in what is done in the dark. A branch-from-clone floor was
tried first and is impossible today: `copy.deepcopy(JackEnv)` refuses
(native_substep holds C state + a thread lock).

`compare(b, kh)` gives, per D, the two late-half means and B - KH; how
many runs must show what is the prereg's to freeze (`prereg/memory_floor.md`).

Proof: experiments/tests/test_memory_floor.py.
"""
from __future__ import annotations

import math

import numpy as np

FOOD_BINS = slice(0, 16)          # bins16: KINDS[0] = "food", 16 bins first

# FROZEN 12-02 (J34 (2)), measured on J30's sighted cell (cell_kw, no
# blackout), seeds 2101-2103 x 3000 decisions, a script homing on the
# nearest EDIBLE floor food (privileged positions), jack-std, 83 CPU-s:
# V_STEP = median distance closed per decision while the target is 1-8 m
# away and not eaten that step (n 2900; mean 0.092, p10/p90 0.002/0.183;
# root speed median 0.063). R_CONTACT = median root-to-food distance on
# the decision a food is eaten (n 95; p10/p90 0.19/0.79). The earlier
# "0.021 m/step" (2edd12bb) averaged in steps parked against a cooling food.
V_STEP = 0.0635
R_CONTACT = 0.679


def root_xy(env) -> np.ndarray:
    w = env.w
    return np.array(w.data.xpos[w.rover_bid][:2], dtype=float)


def food_xy_named(env) -> dict:
    w = env.w
    return {n: np.array(w.data.xpos[w.model.body(n).id][:2], dtype=float)
            for n in env.floor_foods if n in w.drives._food}


def edible(env, name) -> bool:
    dr = env.w.drives
    return dr.t >= dr._respawn_at[name]


def food_seen(lit_obs) -> bool:
    return bool(np.asarray(lit_obs)[FOOD_BINS].max() > 0.0)


class DarkScorer:
    """Feed every step: `step(env, lit_obs_before, obs, done, info)`, where
    `lit_obs_before` is the obs the action was chosen from. Records one row
    per window begun."""

    def __init__(self):
        from experiments.w0 import RAY_MAX_RANGE
        self.range = float(RAY_MAX_RANGE)
        self.t = 0
        self.rows: list[dict] = []
        self.unseen = 0
        self.cut = 0
        self.touching = 0
        self._win = None

    def step(self, env, obs_before, obs, done, info) -> None:
        onset = int(info.get("eye_dark_onset", 0))
        w = self._win
        if w is not None:
            w["left"] -= 1
            eaten = info["ate_total"].get(w["food"], 0) > w["ate0"]
            if done:
                self.cut += 1
                self._win = None
            elif eaten:
                self._close(w, 1.0, 0.0)
            elif w["left"] == 0:
                d_end = float(np.linalg.norm(root_xy(env) - food_xy_named(env)[w["food"]]))
                reach = min(w["d0"] - R_CONTACT, V_STEP * w["D"])
                self._close(w, min(1.0, (w["d0"] - d_end) / reach), d_end)
        if onset and self._win is None and not done:
            self._open(env, obs_before, onset, info)
        self.t += 1

    def _open(self, env, obs_before, d, info) -> None:
        if not food_seen(obs_before):
            self.unseen += 1
            return
        p = root_xy(env)
        foods = food_xy_named(env)
        dist = {n: float(np.linalg.norm(p - q)) for n, q in foods.items()
                if edible(env, n)}
        near = [n for n in dist if dist[n] <= self.range]
        if not near:
            self.unseen += 1
            return
        n = min(near, key=dist.get)
        if dist[n] <= R_CONTACT:
            self.touching += 1
            return
        # the onset step's obs is the 1st dark one; D dark-chosen actions follow
        self._win = {"t": self.t, "D": d, "food": n, "d0": max(dist[n], 1e-6),
                     "ate0": info["ate_total"].get(n, 0), "left": d}

    def _close(self, w, score, d_end) -> None:
        raw = 1.0 if score == 1.0 and d_end == 0.0 else (w["d0"] - d_end) / w["d0"]
        self.rows.append({"t": w["t"], "D": w["D"], "d0": w["d0"],
                          "d_end": d_end, "score": float(score),
                          "raw": float(raw)})
        self._win = None


def late_means(rows, T: int) -> dict:
    """Per D: mean score over windows with onset step >= T/2 (ruling 65)."""
    out = {}
    for d in sorted({r["D"] for r in rows}):
        s = [r["score"] for r in rows if r["D"] == d and r["t"] >= T // 2]
        out[d] = {"n": len(s), "mean": float(np.mean(s)) if s else math.nan}
    return out


def compare(b: dict, kh: dict) -> dict:
    """Per D: B's and keep-heading's late-half means and B - KH."""
    return {d: {"B": b[d]["mean"], "KH": kh.get(d, {}).get("mean", math.nan),
                "gap": b[d]["mean"] - kh.get(d, {}).get("mean", math.nan),
                "nB": b[d]["n"], "nKH": kh.get(d, {}).get("n", 0)}
            for d in b}


class KeepHeading:
    """Lit: lit_policy(obs). Dark (the obs just handed out was dark): the
    last lit action, repeated."""

    def __init__(self, lit_policy):
        self.lit_policy = lit_policy
        self.last = None

    def act(self, obs, dark: bool):
        if dark and self.last is not None:
            return self.last
        a = np.asarray(self.lit_policy(obs), dtype=float)
        self.last = a
        return a


def run_one(make_env, seed: int, T: int, act) -> DarkScorer:
    """One env, T steps; act(obs, env, dark) -> action, where `dark` says
    the obs just handed out was dark (scripts only)."""
    env = make_env(seed)
    obs, info = env.reset(seed=seed)
    sc = DarkScorer()
    dark = False
    for _ in range(T):
        o2, r, term, trunc, info = env.step(act(obs, env, dark))
        done = bool(term or trunc)
        sc.step(env, obs, o2, done, info)
        dark = bool(info.get("eye_dark", 0))
        obs = o2
        if done:
            # reset() hands out no flag; a window a death cuts is not scored
            obs, _ = env.reset()
            dark = False
    return sc


def keep_heading_act(brain_act):
    """The shadow's actor: brain_act(obs, env) while lit, last lit action
    repeated while dark."""
    st = {"kh": None}

    def act(obs, env, dark):
        if st["kh"] is None:
            st["kh"] = KeepHeading(lambda o: brain_act(o, env))
        return st["kh"].act(obs, dark)
    return act


def run_pair(make_env, seed: int, T: int, brain_act):
    """Brain env + keep-heading shadow env, same seed, T steps each (the
    onsets are frozen by (seed, step count)). Returns (brain, shadow)."""
    b = run_one(make_env, seed, T, lambda o, e, dark: brain_act(o, e))
    k = run_one(make_env, seed, T, keep_heading_act(brain_act))
    return b, k
