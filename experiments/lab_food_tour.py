"""LAB 2026-12-21 — FOOD TOUR: a parent's hand walks the newborn into EACH floor food once; his own mouth
names them (no ledger row; a pilot). Seat: Curriculum (VACANT). Reopens `lab_faced_birth` (DEAD 1/5,
12-16) on the reason it left unrun: "one named meal does not make the next one quick — on namebits each
food wears its OWN look, so one meal names one food" (the 2nd meal still took 492-3,007 decisions).
This world (E2NB-B, food_floor_only) has TWO floor foods (obj0, obj1; `food_codes` returns 2 codes).

ARMS (world, eye, body, reflex, RNG stream: exactly `lab_faced_birth` / `lab_mouth_taxis` H; 20k
decisions from birth, every hand decision charged, tables carried across death)
  BORN    holder, no staging (must equal lab_faced_birth BORN byte-for-byte on the same seed).
  FACED   lab_faced_birth's hand: one food, the nearest (must equal its FACED on the same seed).
  TOUR    first birth: the hand faces him to the nearest food and pushes until he eats (cap 400), then
          sets him down facing the OTHER food and pushes until he eats (cap 400). Then the reflex.
  TOURX   MUST FAIL: TOUR, but each hand meal's imprint is erased the moment it lands.

METRIC: D3 = decision index of his 3rd OWN meal (a meal that lands while the hand is not pushing); a
life that never gets 3 own meals in 20k scores 20,000. Hand meals are excluded, so TOUR is not paid for
being fed more.
RULE (in docs/LAB.md, committed BEFORE any judge seed; dev seed 7301 only). Judge seeds 7371-7375.
  A seed WINS iff D3(TOUR) <= 0.5 x D3(BORN) AND D3(TOUR) <= 0.75 x D3(FACED)
                 AND D3(TOURX) >= 1.5 x D3(TOUR).
  ALIVE iff >= 4 of 5 seeds win AND mean meals TOUR >= 0.9 x mean meals BORN. Else DEAD.
  Cannot say: that a learner (B) gains from it — the reflex is a fixed form with a learned target.

    PYTHONPATH=. nice -19 /data/venvs/jack-std/bin/python -m experiments.lab_food_tour ARM SEED [N]
    ... -m experiments.lab_food_tour tally
writes /data/jack-logs/lab/food_tour/<ARM>_s<SEED>.json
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

OUT = "/data/jack-logs/lab/food_tour"
ARMS = ("BORN", "FACED", "TOUR", "TOURX")
HAND_MAX = 400
JUDGE = (7371, 7372, 7373, 7374, 7375)


def _foods(w) -> dict:
    from experiments.jack_env import FLOOR_FOODS
    return {f: np.array(w.data.xpos[w.model.body(f).id][:2]) for f in FLOOR_FOODS}


def hand_place(env, name: str | None) -> dict:
    """lab_faced_birth.hand_place(face=True), but to a NAMED food (None = the nearest one)."""
    w = env.unwrapped.w
    me = np.array(w.data.xpos[w.rover_bid][:2])
    foods = _foods(w)
    if name is None:
        name = min(foods, key=lambda f: float(np.linalg.norm(foods[f] - me)))
    food = foods[name]
    legal = w.legal_spawns()
    d = np.linalg.norm(legal - food[None, :], axis=1)
    qa = w.ix["root_qposadr"]
    for k in np.argsort(d):
        x, y = float(legal[k][0]), float(legal[k][1])
        w._place(x, y)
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
    rng = np.random.default_rng(seed + 11)
    o, info = env.reset(seed=seed)
    meals0 = int(info.get("meals", 0))
    w = env.unwrapped.w
    plan = {"BORN": 0, "FACED": 1, "TOUR": 2, "TOURX": 2}[arm]
    hands, hand_left, fed = [], 0, set()
    if plan:
        hands.append(hand_place(env, None))
        hand_left = HAND_MAX
    deaths, meals_at, own_at, own_food = 0, [], [], []
    spd, esc_left, esc, escapes, hand_used = [], 0, None, 0, 0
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
        o, _, te, tr, info = env.step(a.astype(np.float32))
        m = int(info.get("meals", 0))
        if len(meals_at) < m - meals0:
            new = m - meals0 - len(meals_at)
            meals_at += [i] * new
            me = np.array(w.data.xpos[w.rover_bid][:2])
            fd = _foods(w)
            near = min(fd, key=lambda f: float(np.linalg.norm(fd[f] - me)))
            if by_hand:
                fed.add(hands[-1]["food"])
                hand_left = 0
                if arm == "TOURX":                      # the name is erased; the meal stays his
                    env.meal[:] = 0
                    o = np.array(o, np.float32)
                    o[1:2 * N_RAYS:2] = 0.0
                if len(fed) < plan and not (te or tr):  # the tour's next stop: the food not yet fed
                    rest = [f for f in fd if f not in fed]
                    hands.append(hand_place(env, rest[0]))
                    hand_left = HAND_MAX       # the hand pushes blind; the next step re-renders
            else:
                own_at += [i] * new
                own_food += [near] * new
        if te or tr:
            deaths += 1
            hand_left = 0
            o, info = env.reset()
    meals = len(meals_at)
    d3 = own_at[2] if len(own_at) >= 3 else n
    fc = food_codes(env)
    lut = env.lift()
    return {"arm": arm, "seed": seed, "n": n, "meals": meals, "own_meals": len(own_at), "D3": d3,
            "D5_all": meals_at[4] if meals >= 5 else n, "deaths": deaths,
            "first_own": own_at[:5], "own_food_first10": own_food[:10],
            "own_food_counts": {f: own_food.count(f) for f in sorted(set(own_food))},
            "hands": hands, "hand_used": hand_used, "hand_fed": sorted(fed), "escapes": escapes,
            "imprints": int(env.meal.sum()), "food_imprints": int(env.meal[fc].sum()),
            "lift_food": [round(float(lut[c]), 2) for c in fc],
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
    D = {k: v["D3"] for k, v in R.items()}
    wins = [D[("TOUR", s)] <= 0.5 * D[("BORN", s)] and D[("TOUR", s)] <= 0.75 * D[("FACED", s)]
            and D[("TOURX", s)] >= 1.5 * D[("TOUR", s)] for s in seeds]
    mt = float(np.mean([R[("TOUR", s)]["meals"] for s in seeds]))
    mb = float(np.mean([R[("BORN", s)]["meals"] for s in seeds]))
    alive = sum(wins) >= 4 and mt >= 0.9 * mb
    return {"D3": {a: [D[(a, s)] for s in seeds] for a in ARMS},
            "meals": {a: [R[(a, s)]["meals"] for s in seeds] for a in ARMS},
            "deaths": {a: [R[(a, s)]["deaths"] for s in seeds] for a in ARMS},
            "seed_wins": wins, "mean_meals_TOUR": mt, "mean_meals_BORN": mb,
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
