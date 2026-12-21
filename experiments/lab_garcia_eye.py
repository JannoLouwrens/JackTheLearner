"""LAB 2026-12-21 — GARCIA EYE: his own sickness un-names a look (no ledger row; a pilot).
Seat: Taste (VACANT; arena TA.03, never built in his world). PUBLISHED_PRIORS §32 leaves open, as E1/E3:
"taste-on + associator cuts toxic meals >= 80% (inferred)" in the world he lives in, and whether taste
POTENTIATES a look (Rusiniak 1979; Rowe & Guilford 1996) — "never in an agent".

WHY THIS ARENA. lab_mouth_taxis (ALIVE 3/3, 12-15): the mouth-named eye H + a fixed approach reflex
eats late as much as the simulator-told ceiling (late meals 127 vs 129 over three seeds) — on a world
where every food is safe. Turn on J40's toxic twin (obj1 feeds like food and, 30 s later, costs
integrity) and H's table names the poison exactly as it names food: his mouth counts a meal as a meal.

THE BET. Keep H's form; add ONE innate, ablatable fast path (aversion.py's windows, not its code): at
the ONSET of malaise (info["toxin_loss"] rising from 0 — his interoception: the integrity he feels
leaving), every meal he ate in the last TASTE_MAX (500 decisions = aversion.TASTE_MAX_S 100 s) whose
look is eligible binds a grudge to that look, one trial, kept for life and across death (as H's
tables are). A look with a grudge has value 0 for the reflex. Nothing about which food is bad is given.

ARMS (world E2NB-B as lab_mouth_taxis + taste=True + toxic=("obj1", DOSE); 20k decisions from birth,
same reflex, same escape, same RNG stream; tables carried across death)
  H    the holder on this ruler: lab_mouth_taxis's H unchanged (it names the poison).
  G    the grudge, TASTE-TAGGED: only meals whose taste was bitter (bitter > .325, the midpoint of
       SAFE .10 and TOXIC .55) are eligible. Taste potentiates the look. LATENT INHIBITION (Lubow
       1973; aversion.py carries it too): a look is averse iff its grudges >= 0.5 x its meals, so a
       novel food is un-named in one trial and a familiar safe one survives a misattributed grudge
       (dev 7301, one-strike form: the safe look took a grudge once and he starved, 3 energy deaths).
  GN   the grudge, NO TASTE: every meal in the window is eligible (credit smears; Kwok & Boakes).
  GR   MUST FAIL (PLACEBO MALAISE): GN's binding, but at G's onset times (same seed) circularly
       shifted by one offset drawn in [2000, n-2000] (RNG seed + 9_013): same count and spacing of
       sickness, which now follows nothing he ate; real malaise binds nothing.
  GY   READ ONLY (what latent inhibition alone buys): G's grudge count and timing (bitter meals in the window at a malaise onset), each
       bound to a look drawn uniformly from ALL his life's meals (own RNG seed + 9_011), not to what
       tasted bitter. (Dev 7301's first form, a random recent decision's look, did not remove the
       information: near a meal every recent look is the food.)
  TOLD ceiling: the reflex told the SAFE food's look only (simulator-named).

METRIC (per arm and seed): toxic meals T, safe meals S, deaths D over 20k decisions.
RULE (in docs/LAB.md, committed BEFORE any judge seed; dev seed 7301 only). Judge seeds 7381-7383.
  CLEAN(X) iff T(X) <= 0.2 x (T(H)+1) AND S(X) >= 0.8 x S(H).
  A seed WINS iff CLEAN(G) AND NOT CLEAN(GR).   ALIVE iff >= 2 of 3 seeds win. DEAD otherwise.
  GN and GY are read, not gated: GN/G answers "does taste potentiate the look", GY "how much does
  latent inhibition alone buy in a two-food world".
  Cannot say: that a learner would use it, or that taste is needed in a world whose two foods
  already wear different looks (GN answers the second only in this world).

    PYTHONPATH=. nice -19 /data/venvs/jack-std/bin/python -m experiments.lab_garcia_eye ARM SEED [N]
    ... -m experiments.lab_garcia_eye tally
writes /data/jack-logs/lab/garcia_eye/<ARM>_s<SEED>.json
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np

from experiments.lab_mouth_taxis import (ANG, ESC, N_RAYS, NEUTRAL, STALL, STALL_V, VEL, _patch_raw,
                                         choose_ray, food_codes)

OUT = "/data/jack-logs/lab/garcia_eye"
ARMS = ("H", "G", "GN", "GY", "GR", "TOLD")
JUDGE = (7381, 7382, 7383)
TOXIC_FOOD = "obj1"
DOSE = 0.15                  # plants.Q_FIRST: one toxic meal costs .2017 integrity, survivable alone
WINDOW = 500                 # aversion.TASTE_MAX_S 100 s at 0.2 s a decision
LATENT = 0.5                 # a look is averse iff grudges >= LATENT x its meals (Lubow 1973)
BITTER = 0.325               # midpoint of SAFE .10 and TOXIC .55 (plants.py)
TASTE_DIM = 5


def _mouth_classes():
    from experiments.mouth_eye import MouthEye

    class GarciaEye(MouthEye):
        MODE = "G"
        FORWARD_SET = MouthEye.FORWARD_SET

        def __init__(self, env, seed=0):
            super().__init__(env, seed)
            object.__setattr__(self, "grudge", np.zeros(256, np.int64))
            object.__setattr__(self, "meals_log", [])        # (decision, code, bitter)
            object.__setattr__(self, "t", 0)
            object.__setattr__(self, "ill_prev", False)
            object.__setattr__(self, "onsets", 0)
            object.__setattr__(self, "ever", [])                # every meal's look, his life
            object.__setattr__(self, "onset_at", [])
            object.__setattr__(self, "placebo", set())         # GR only: the yoked onset times
            object.__setattr__(self, "grng", np.random.default_rng(int(seed) + 9_011))

        def lift(self):
            lut = super().lift()
            if self.MODE != "H":     # latent inhibition: averse iff sick on >= half its meals
                averse = (self.grudge > 0) & (self.grudge >= LATENT * self.meal)
                lut = np.where(averse, 0.0, lut).astype(np.float32)
            return lut

        def step(self, action):
            code_before = self.prev_code
            o, r, term, trunc, info = self.env.step(action)
            self.t += 1
            m = info.get("meals")
            if m is not None and self.last_meals is not None and m > self.last_meals:
                bitter = float(np.asarray(o)[-TASTE_DIM + 1])
                for _ in range(int(m - self.last_meals)):
                    self._imprint()
                    self.meals_log.append((self.t, code_before, bitter))
                    self.ever.append(code_before)
            self.last_meals = m
            ill = float(info.get("toxin_loss", 0.0)) > 0.0
            if self.MODE == "GR":
                if self.t in self.placebo:                   # a malaise that follows nothing
                    self.onsets += 1
                    self.onset_at.append(self.t)
                    self._bind()
            elif ill and not self.ill_prev and self.MODE != "H":
                self.onsets += 1
                self.onset_at.append(self.t)
                self._bind()
            self.ill_prev = ill
            self.meals_log = [x for x in self.meals_log if x[0] > self.t - WINDOW]
            return self._see(o), r, term, trunc, info

        def _bind(self):
            win = [x for x in self.meals_log if x[0] > self.t - WINDOW]
            if self.MODE == "G":
                elig = [c for _, c, b in win if b > BITTER]
            else:                                            # GN, GR: every meal in the window
                elig = [c for _, c, _ in win]
            if self.MODE == "GY":           # G's count and timing; the look drawn from ALL his meals
                elig = [b for _, _, b in win if b > BITTER]
                elig = [int(self.ever[self.grng.integers(len(self.ever))]) for _ in elig]
            for c in elig:
                if c >= 0:
                    self.grudge[c] += 1

    return GarciaEye


def make(arm: str, seed: int, n: int = 20_000):
    import experiments.jack_env as je
    from experiments.pilot_b2 import PILOT_RULE, pilot_world
    base = je.JackEnv
    if not getattr(base, "_garcia", False):
        class ToxicEnv(base):
            _garcia = True

            def __init__(self, *a, **k):
                super().__init__(*a, taste=True, toxic=(TOXIC_FOOD, DOSE), **k)
        je.JackEnv = ToxicEnv
    env = pilot_world("E2NB-B", PILOT_RULE["food_floor_only"], PILOT_RULE["eye_frame"],
                      PILOT_RULE["motor_frame"], PILOT_RULE["native_substep"])(seed)
    G = _mouth_classes()
    e = G(env, seed)
    object.__setattr__(e, "MODE", "H" if arm in ("H", "TOLD") else arm)
    if arm == "GR":
        src = f"{OUT}/G_s{seed}" + ("" if n == 20_000 else f"_n{n}") + ".json"
        if not os.path.exists(src):
            raise SystemExit(f"GR is yoked to G's onsets: run G {seed} first ({src})")
        on = json.load(open(src))["onset_at"]
        off = int(np.random.default_rng(seed + 9_013).integers(2_000, max(2_001, n - 2_000)))
        object.__setattr__(e, "placebo", {(t + off) % n + 1 for t in on})
    return e


def run(arm: str, seed: int, n: int) -> dict:
    t0 = time.process_time()
    env = make(arm, seed, n)
    fc = food_codes(env)
    from experiments.jack_env import FLOOR_FOODS
    safe_code = fc[FLOOR_FOODS.index("obj0")]
    tox_code = fc[FLOOR_FOODS.index(TOXIC_FOOD)]
    told_lut = np.zeros(256, np.float32)
    told_lut[safe_code] = 1e3
    rng = np.random.default_rng(seed + 11)
    o, info = env.reset(seed=seed)
    deaths, causes, tox, meals, tox_at = 0, {}, 0, 0, []
    spd, esc_left, esc = [], 0, None
    for i in range(n):
        a = NEUTRAL.copy()
        a[6:8] = rng.uniform(-1, 1, 2)
        close = np.asarray(o[0:2 * N_RAYS:2], np.float64)
        if arm == "TOLD":
            d, hit, codes = env._rays(env._last_raw)
            lift = np.where(hit, told_lut[codes], 0.0)
        else:
            lift = np.asarray(o[1:2 * N_RAYS:2], np.float64)
        k = choose_ray("H", close, lift)
        spd.append(float(np.hypot(o[VEL], o[VEL + 1])) if k is not None else 9.0)
        if esc_left > 0:
            esc_left -= 1
            a[6:8] = esc
        elif k is not None:
            if len(spd) >= STALL and max(spd[-STALL:]) < 9.0 and np.mean(spd[-STALL:]) < STALL_V:
                th = rng.uniform(0, 2 * np.pi)
                esc, esc_left, spd = np.array([np.cos(th), np.sin(th)]), ESC - 1, []
                a[6:8] = esc
            else:
                a[6:8] = (np.cos(ANG[k]), np.sin(ANG[k]))
        o, _, te, tr, info = env.step(a.astype(np.float32))
        t_new = int(info.get("toxic_meals", 0))
        tox += t_new
        tox_at += [i] * t_new
        if te or tr:
            deaths += 1
            c = str(info.get("cause", info.get("death_cause", "?")))
            causes[c] = causes.get(c, 0) + 1
            o, info = env.reset()
    meals = int(env.meal.sum())        # every meal imprints exactly once in H's table
    lut = env.lift()
    return {"arm": arm, "seed": seed, "n": n, "meals": meals, "toxic": tox, "safe": meals - tox,
            "toxic_first": tox_at[:5], "toxic_late": sum(1 for t in tox_at if t >= n // 2),
            "deaths": deaths, "causes": causes, "onsets": int(env.onsets), "onset_at": list(env.onset_at),
            "grudges": {int(c): int(g) for c, g in enumerate(env.grudge) if g},
            "safe_code": int(safe_code), "toxic_code": int(tox_code),
            "lift_safe_toxic": [round(float(lut[safe_code]), 2), round(float(lut[tox_code]), 2)],
            "cpu_s": round(time.process_time() - t0, 1)}


def tally(seeds=JUDGE) -> dict:
    R = {}
    for a in ARMS:
        for s in seeds:
            p = f"{OUT}/{a}_s{s}.json"
            if os.path.exists(p):
                R[(a, s)] = json.load(open(p))
    need = [f"{a}_s{s}" for a in ARMS for s in seeds if (a, s) not in R]
    if need:
        return {"incomplete": need}
    T = {k: v["toxic"] for k, v in R.items()}
    S = {k: v["safe"] for k, v in R.items()}
    def clean(a, s):
        return T[(a, s)] <= 0.2 * (T[("H", s)] + 1) and S[(a, s)] >= 0.8 * S[("H", s)]
    wins = [clean("G", s) and not clean("GR", s) for s in seeds]
    return {"toxic": {a: [T[(a, s)] for s in seeds] for a in ARMS},
            "safe": {a: [S[(a, s)] for s in seeds] for a in ARMS},
            "deaths": {a: [R[(a, s)]["deaths"] for s in seeds] for a in ARMS},
            "clean": {a: [clean(a, s) for s in seeds] for a in ARMS if a != "H"}, "seed_wins": wins, "verdict": "ALIVE" if sum(wins) >= 2 else "DEAD",
            "GN_over_G": {"toxic": [T[("GN", s)] / max(1, T[("G", s)]) for s in seeds],
                          "safe": [S[("GN", s)] / max(1, S[("G", s)]) for s in seeds]}}


def main(argv) -> int:
    if argv[1] == "tally":
        print(json.dumps(tally(), indent=1, default=str))
        return 0
    arm, seed = argv[1], int(argv[2])
    n = int(argv[3]) if len(argv) > 3 else 20_000
    if arm not in ARMS:
        raise SystemExit(f"arm {arm!r} not in {ARMS}")
    _patch_raw()
    os.makedirs(OUT, exist_ok=True)
    r = run(arm, seed, n)
    tag = f"{arm}_s{seed}" + ("" if n == 20_000 else f"_n{n}")
    json.dump(r, open(os.path.join(OUT, tag + ".json"), "w"), indent=1)
    print(json.dumps(r), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
