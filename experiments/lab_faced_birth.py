"""LAB 2026-12-16 — FACED BIRTH: a parent's hand walks the newborn INTO one food, his own mouth names it
(no ledger row; a pilot). Seat: Curriculum (how his WORLD and his ADULTS are staged), VACANT; PLAN
"His world, needs and lessons", right column: "the entry settings at which his random movement finds
food". Reopens `fed_once.py` (DEAD 11-24) with the two reasons it left unrun:
  (1) its name was WRONG (8 of 15 hand-fed imprints on food): set down side-on beside a food, he
      babbled into it and the nearest ray at the bite was something else. Here the hand sets him down
      FACING the food and walks him straight in ("the hand feeding him the way he will later eat").
  (2) the name is read through MouthEye's LIFT (meal-nearest / ever-nearest), which e2c and the mouth
      taxis (ALIVE 3/3, 12-15) showed names food from his own meals on the namebits eye.
WHY IT MATTERS: on the mouth-taxis judge seeds his FIRST meal came at decisions 5,299 / 2,309 / 3,520
(dev 1,113) — up to a quarter of a 20k life is spent babbling before anything is named. Every mammal's
first meal is given.

ARMS (world `E2NB-B` exactly as `lab_mouth_taxis`: namebits eye through MouthEye, body motor, 20k
decisions from birth, every decision charged — the hand's included — tables carried across death; every
REBIRTH is the world's own uniform one; the reflex is `lab_mouth_taxis.choose_ray` + its escape reflex)
  BORN      holder (no staging): uniform birth, the mouth-taxis reflex (= lab_mouth_taxis H).
  FACED     first birth only: the hand puts his body at the legal cell nearest the food nearest him,
            turned to face it, and pushes him forward (action[6:8] = (1, 0)) until his own meal counter
            rises (cap HAND_MAX decisions, then it lets go). Then the reflex, exactly as BORN.
  UNNAMED   MUST FAIL: FACED, but the hand-fed meal's imprint is erased the moment it lands (the
            mouth's meal table is zeroed): same placement, same free meal, nothing named.
  SIDEON    information only (fed_once's hand): same cell, body left at the world's default heading,
            the same forward push. Not in the rule.

RULE (written in docs/LAB.md and committed BEFORE any judge seed runs; dev seed 7301 only):
  D5 = the decision index of his 5th meal (the hand's meal counts as meal 1; a life of 20k that never
  reaches 5 meals scores D5 = 20,000). Judge seeds 7361-7365.
  ALIVE iff on >= 4 of 5 seeds:  D5(FACED) <= 0.5 x D5(BORN)  AND  D5(UNNAMED) >= 1.5 x D5(FACED);
  AND mean meals over 20k FACED >= 0.9 x mean BORN (the staging must not cost him later).
  Else DEAD. Cannot say: that a LEARNER (B) gains from it — the reflex is a fixed form with a learned
  target; B on H is the workers' (e2c/E3).

    PYTHONPATH=. nice -19 /data/venvs/jack-std/bin/python -m experiments.lab_faced_birth ARM SEED [N]
    ... -m experiments.lab_faced_birth tally
writes /data/jack-logs/lab/faced_birth/<ARM>_s<SEED>.json
"""
from __future__ import annotations

import json
import math
import os
import sys
import time

import numpy as np

from experiments.lab_mouth_taxis import (ANG, ESC, N_RAYS, NEUTRAL, STALL, STALL_V, VEL, _patch_raw,
                                         choose_ray, food_codes, make)

OUT = "/data/jack-logs/lab/faced_birth"
ARMS = ("BORN", "FACED", "UNNAMED", "SIDEON")
HAND_MAX = 400
JUDGE = (7361, 7362, 7363, 7364, 7365)


def hand_place(env, face: bool) -> dict:
    """The parent's hand: the legal non-penetrating cell nearest the food nearest his body; turned to
    face it if `face`. Acts on the world only (his body's pose), never on his tables."""
    from experiments.jack_env import FLOOR_FOODS
    w = env.unwrapped.w
    me = np.array(w.data.xpos[w.rover_bid][:2])
    foods = {f: np.array(w.data.xpos[w.model.body(f).id][:2]) for f in FLOOR_FOODS}
    name = min(foods, key=lambda f: float(np.linalg.norm(foods[f] - me)))
    food = foods[name]
    legal = w.legal_spawns()
    d = np.linalg.norm(legal - food[None, :], axis=1)
    qa = w.ix["root_qposadr"]
    for k in np.argsort(d):
        x, y = float(legal[k][0]), float(legal[k][1])
        w._place(x, y)
        if face:
            th = math.atan2(food[1] - y, food[0] - x)
            w.data.qpos[qa + 3:qa + 7] = (math.cos(th / 2), 0.0, 0.0, math.sin(th / 2))
        w.mujoco.mj_forward(w.model, w.data)
        if not w._penetrating():
            w.mujoco.mj_rnePostConstraint(w.model, w.data)
            return {"food": name, "dist": round(float(d[k]), 3)}
    raise RuntimeError("no legal cell beside a food")


def run(arm: str, seed: int, n: int) -> dict:
    t0 = time.process_time()
    env = make("H", seed)
    rng = np.random.default_rng(seed + 11)          # the same stream as lab_mouth_taxis
    o, info = env.reset(seed=seed)
    meals0 = int(info.get("meals", 0))
    hand = None
    hand_left = 0
    if arm != "BORN":
        hand = hand_place(env, face=(arm != "SIDEON"))
        hand_left = HAND_MAX
    deaths, reflex, meals_at = 0, 0, []
    spd, esc_left, esc, escapes, hand_used, hand_fed = [], 0, None, 0, 0, False
    for i in range(n):
        a = NEUTRAL.copy()
        a[6:8] = rng.uniform(-1, 1, 2)
        by_hand = hand_left > 0
        if by_hand:
            hand_left -= 1
            hand_used += 1
            a[6:8] = (1.0, 0.0)
        else:
            close = np.asarray(o[0:2 * N_RAYS:2], np.float64)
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
                    escapes += 1
                    a[6:8] = esc
                else:
                    a[6:8] = (np.cos(ANG[k]), np.sin(ANG[k]))
                    reflex += 1
        o, _, te, tr, info = env.step(a.astype(np.float32))
        m = int(info.get("meals", 0))
        if len(meals_at) < m - meals0:
            meals_at += [i] * (m - meals0 - len(meals_at))
            if by_hand:
                hand_fed = True
                hand_left = 0
                if arm == "UNNAMED":                  # the name is erased; the meal stays his
                    env.meal[:] = 0
                    o = np.array(o, np.float32)
                    o[1:2 * N_RAYS:2] = 0.0          # lift() of an empty table is 0 everywhere
        if te or tr:
            deaths += 1
            hand_left = 0
            o, info = env.reset()
    meals = len(meals_at)
    d5 = meals_at[4] if meals >= 5 else n
    fc = food_codes(env)
    return {"arm": arm, "seed": seed, "n": n, "meals": meals, "D5": d5, "deaths": deaths,
            "first_meal": meals_at[0] if meals_at else None, "second_meal": meals_at[1] if meals > 1 else None,
            "hand": hand, "hand_used": hand_used, "hand_fed": hand_fed,
            "reflex_share": round(reflex / n, 3), "escapes": escapes,
            "imprints": int(env.meal.sum()), "food_imprints": int(env.meal[fc].sum()),
            "cpu_s": round(time.process_time() - t0, 1)}


def tally(seeds=JUDGE) -> dict:
    R = {}
    for a in ("BORN", "FACED", "UNNAMED"):
        for s in seeds:
            p = f"{OUT}/{a}_s{s}.json"
            if os.path.exists(p):
                R[(a, s)] = json.load(open(p))
    need = [f"{a}_s{s}" for a in ("BORN", "FACED", "UNNAMED") for s in seeds if (a, s) not in R]
    if need:
        return {"incomplete": need}
    wins = [R[("FACED", s)]["D5"] <= 0.5 * R[("BORN", s)]["D5"]
            and R[("UNNAMED", s)]["D5"] >= 1.5 * R[("FACED", s)]["D5"] for s in seeds]
    mf = float(np.mean([R[("FACED", s)]["meals"] for s in seeds]))
    mb = float(np.mean([R[("BORN", s)]["meals"] for s in seeds]))
    alive = sum(wins) >= 4 and mf >= 0.9 * mb
    return {"D5": {f"{a}_s{s}": r["D5"] for (a, s), r in R.items()},
            "meals": {f"{a}_s{s}": r["meals"] for (a, s), r in R.items()},
            "seed_wins": wins, "mean_meals_FACED": mf, "mean_meals_BORN": mb,
            "verdict": "ALIVE" if alive else "DEAD"}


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
