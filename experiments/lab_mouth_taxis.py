"""LAB 2026-12-15 — MOUTH TAXIS: an innate approach reflex whose TARGET he learns with his own mouth
(no ledger row; a pilot). Seats: Deliberation / fast path (VACANT) and the run-and-tumble line
(LAB 11-15: `steer` ALIVE with the want GIVEN, 14/40 vs babble 3; `steerwant` DEAD 7/40 vs shuffled 7:
"the gap is the WANT, not direction"). NEW REASON to reopen it: e2c (J53, 12-15) credited the
mouth-named eye H — a want he names from ~5 of his own meals, on the eye that hands nothing.

THE BET. A newborn's reflex is fixed in form (orient, approach); what it approaches is learned
(autoshaping: Brown & Jenkins 1968, approach to a stimulus paired with food after ~50 pairings;
chemotaxis: Berg & Brown 1972). Here: each decision, among the 128 body-frame rays whose look has
LIFT > 1 in his own mouth table (MouthEye, empty at birth, carried across death), push (forward, left)
toward the ray with the largest lift x closeness; if none, babble. Paired with the reversal reflex
(C. elegans reverses when blocked): if his OWN speed sense (proprio root velocity) averages < 2.5 cm/s
over 10 reflex decisions, a random push is held for 15 (e1b's constants; dev 7301 showed the told
reflex pinned 0.6 m from food behind an obstacle for 1,800 decisions without it). Same rule in every
reflex arm. Nothing else is learned or given.
Arms differ ONLY in action[6:8]; action[0:6] is world_card's NEUTRAL in every arm (the hand
foragers' arms-still, adhesion-off), and babble's drive is uniform in [-1, 1]^2.

ARMS (same world `E2NB-B` = J53's namebits eye, body eye + body motor, same seed, 20k decisions from
birth, every life counted, tables carried across death)
  BABBLE   NULL: a fresh random action every decision.
  H        the reflex on MouthEye's lift.
  HY       MUST FAIL: the reflex on YokedMouthEye's lift (same imprint count and timing, the mouth
           did not name it).
  NEAREST  MUST FAIL: the same push toward the nearest hit ray, no names at all ("approach anything").
  TOLD     ceiling of the reflex: lift = 1e3 on the three floor foods' looks (simulator-named).

RULE (written in docs/LAB.md and committed BEFORE any judge seed runs; dev seed 7301 only):
  judge seeds 7351, 7352, 7353. Meals = his meal counter over the 20k decisions.
  ALIVE iff on >= 2 of 3 seeds: H >= 2 x BABBLE AND H >= 2 x HY AND H >= 1.5 x NEAREST
  (each with +1 meal added to the denominator so 0 is not free), AND mean H >= 0.25 x mean TOLD.
  Else DEAD. Cannot say: that B (the learner) would use it — the reflex is a candidate exploration
  prior under B, an arm for the workers only if this lives.

    PYTHONPATH=. nice -19 /data/venvs/jack-std/bin/python -m experiments.lab_mouth_taxis ARM SEED [N]
writes /data/jack-logs/lab/mouth_taxis/<ARM>_s<SEED>.json
"""
from __future__ import annotations
import json
import os
import sys
import time

import numpy as np

OUT = "/data/jack-logs/lab/mouth_taxis"
ARMS = ("BABBLE", "H", "HY", "NEAREST", "TOLD")
N_RAYS = 128
NEUTRAL = np.array([0, 0, 0, 0, -1, -1, 0, 0], float)   # world_card's: arms still, no adhesion
VEL = 2 * N_RAYS + 16 + 8 + 10    # proprio[10:12] in the wrapped obs: his own (forward, left) speed
STALL, STALL_V, ESC = 10, 0.025, 15  # e1b's constants: < 5 cm in 10 decisions -> a held random push x 15
ANG = 2 * np.pi * np.arange(N_RAYS) / N_RAYS          # body frame: ray 0 = forward, CCW = left


def make(arm: str, seed: int):
    from experiments.pilot_b2 import PILOT_RULE, pilot_world
    from experiments.mouth_eye import MouthEye, YokedMouthEye
    env = pilot_world("E2NB-B", PILOT_RULE["food_floor_only"], PILOT_RULE["eye_frame"],
                      PILOT_RULE["motor_frame"], PILOT_RULE["native_substep"])(seed)
    if arm == "HY":
        return YokedMouthEye(env, seed)
    return MouthEye(env, seed)          # BABBLE / NEAREST / TOLD carry the same wrapper (same cost)


def food_codes(env) -> list:
    import mujoco
    from experiments.fast_sim import name_bits
    from experiments.jack_env import FLOOR_FOODS
    w = env.unwrapped.w
    bits = name_bits(w)
    names = [mujoco.mj_id2name(w.model, mujoco.mjtObj.mjOBJ_GEOM, g) for g in range(w.model.ngeom)]
    return [int(sum(int(round(b)) << k for k, b in enumerate(bits[names.index(f)]))) for f in FLOOR_FOODS]


def choose_ray(arm: str, close: np.ndarray, lift: np.ndarray):
    """The reflex: index of the ray to push along, or None (babble)."""
    if arm == "NEAREST":
        return int(np.argmax(close)) if (close > 0).any() else None
    ok = (lift > 1.0) & (close > 0)
    if not ok.any():
        return None
    return int(np.argmax(np.where(ok, lift * close, -1.0)))


def run(arm: str, seed: int, n: int) -> dict:
    t0 = time.process_time()
    env = make(arm, seed)
    told_lut = None
    if arm == "TOLD":
        told_lut = np.zeros(256, np.float32)
        told_lut[food_codes(env)] = 1e3
    rng = np.random.default_rng(seed + 11)
    o, info = env.reset(seed=seed)
    meals0 = int(info.get("meals", 0))
    deaths, reflex, first_meal, meals_at = 0, 0, None, []
    spd, esc_left, esc, escapes = [], 0, None, 0
    for i in range(n):
        a = NEUTRAL.copy()
        a[6:8] = rng.uniform(-1, 1, 2)
        if arm != "BABBLE":
            close = np.asarray(o[0:2 * N_RAYS:2], np.float64)
            if arm == "TOLD":
                d, hit, codes = env._rays(env._last_raw)
                lift = np.where(hit, told_lut[codes], 0.0)
            else:
                lift = np.asarray(o[1:2 * N_RAYS:2], np.float64)
            k = choose_ray(arm, close, lift)
            spd.append(float(np.hypot(o[VEL], o[VEL + 1])) if k is not None else 9.0)
            if esc_left > 0:                       # the escape reflex holds its own push
                esc_left -= 1
                a[6:8] = esc
            elif k is not None:
                if len(spd) >= STALL and max(spd[-STALL:]) < 9.0 and np.mean(spd[-STALL:]) < STALL_V:
                    th = rng.uniform(0, 2 * np.pi)
                    esc, esc_left, spd = np.array([np.cos(th), np.sin(th)]), ESC - 1, []
                    escapes += 1
                    a[6:8] = esc
                else:
                    a[6:8] = (np.cos(ANG[k]), np.sin(ANG[k]))
                    reflex += 1
        o, _, te, tr, info = env.step(a.astype(np.float32))
        m = int(info.get("meals", 0))
        if len(meals_at) < m - meals0:
            meals_at += [i] * (m - meals0 - len(meals_at))
            if first_meal is None:
                first_meal = i
        if te or tr:
            deaths += 1
            o, info = env.reset()
    meals = len(meals_at)
    late = sum(1 for t in meals_at if t >= n // 2)
    lut = env.lift()
    fc = food_codes(env)
    return {"arm": arm, "seed": seed, "n": n, "meals": meals, "late_meals": late, "deaths": deaths,
            "first_meal": first_meal, "reflex_share": round(reflex / n, 3), "escapes": escapes,
            "imprints": int(env.meal.sum()), "food_imprints": int(env.meal[fc].sum()),
            "lift_food": [round(float(lut[c]), 2) for c in fc],
            "cpu_s": round(time.process_time() - t0, 1)}


def _patch_raw():
    """TOLD needs the raw rays of the current observation: keep the last raw obs on the wrapper."""
    from experiments.mouth_eye import MouthEye
    if getattr(MouthEye, "_lab_patched", False):
        return
    see = MouthEye._see

    def _see(self, o):
        object.__setattr__(self, "_last_raw", np.asarray(o, np.float32))
        return see(self, o)
    MouthEye._see = _see
    MouthEye._lab_patched = True


def tally(seeds=(7351, 7352, 7353)) -> dict:
    R = {}
    for a in ARMS:
        for s in seeds:
            p = f"{OUT}/{a}_s{s}.json"
            if os.path.exists(p):
                R[(a, s)] = json.load(open(p))["meals"]
    if len(R) < len(ARMS) * len(seeds):
        return {"incomplete": sorted(f"{a}_s{s}" for a in ARMS for s in seeds if (a, s) not in R)}
    wins = []
    for s in seeds:
        h = R[("H", s)]
        wins.append(h >= 2 * (R[("BABBLE", s)] + 1) and h >= 2 * (R[("HY", s)] + 1)
                    and h >= 1.5 * (R[("NEAREST", s)] + 1))
    mh = np.mean([R[("H", s)] for s in seeds])
    mt = np.mean([R[("TOLD", s)] for s in seeds])
    alive = sum(wins) >= 2 and mh >= 0.25 * mt
    return {"meals": {f"{a}_s{s}": v for (a, s), v in R.items()}, "seed_wins": wins,
            "mean_H": mh, "mean_TOLD": mt, "verdict": "ALIVE" if alive else "DEAD"}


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
