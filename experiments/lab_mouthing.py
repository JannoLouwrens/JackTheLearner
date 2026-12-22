"""LAB 2026-12-22 — MOUTHING: a look is worth what chasing it has PAID, and an untried look is worth a try
(no ledger row; a pilot). Seats: Curiosity signal / the want under the fast path (holder on this ruler:
lab_mouth_taxis H, ALIVE 3/3, 12-15).

WHY. Two faults of H's LIFT = P(look nearest | meal) / P(look nearest), measured on dev traces:
  (a) it is 0 for every look until the first meal, which babble finds after 165-7,083 decisions;
  (b) it DILUTES: as he learns to stay by food the base rate rises, and the food's lift falls from
      ~20 (babbling) to ~1.7 (eating) - the signal fades because it worked.
  (`trace` below re-records the traces. Naming the look nearest over the last 3 frames, the after-frame
  included, is right .75 of meals against H's .65, on the two foods scored then; M, MX and N use it.)

THE BET. Keep H's reflex (push toward one look, reverse when blocked). Replace the lift by a return
rate per look, counted from his own life and carried across death:
      V(look) = (meals credited + M0) / (decisions spent chasing it + E0)
An untried look starts at M0/E0 (optimistic), so he goes and tries every look he can see, and gives each
up once its price passes what food pays. Nothing says which look is food. V does not divide by how
often he SEES a look, so eating well does not erase it.
The target is the nearest ray of the look with the largest V x closeness-weight (1 - d + NEAR).

ARMS (world of lab_mouth_taxis: E2NB-B, three ground foods; 20k decisions from birth; same reflex, same
escape, same babble stream; tables carried across death)
  H     the holder, unchanged.
  M     the bet.
  MX    MUST FAIL: M, but each meal is credited to a look drawn uniformly from the looks he has chased
        (own RNG seed + 9_021): same optimism, effort and number of credits; the payoff is not the look's.
  N     MUST FAIL: M with no credit ever: trying things in turn, never learning what paid.
  TOLD  the reflex told the three foods' looks: the ceiling (read only).

    PYTHONPATH=. nice -19 /data/venvs/jack-std/bin/python -m experiments.lab_mouthing ARM SEED [N]
    ... -m experiments.lab_mouthing trace H|BABBLE SEED        ... -m experiments.lab_mouthing tally
The rule is in docs/LAB.md, committed before any judge seed.
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np

from experiments import lab_mouth_taxis as mt
from experiments.lab_mouth_taxis import ANG, ESC, N_RAYS, NEUTRAL, STALL, STALL_V, VEL, choose_ray

OUT = "/data/jack-logs/lab/mouthing"
ARMS = ("H", "M", "MX", "N", "TOLD")
JUDGE = (7391, 7392, 7393, 7394, 7395)
M0, E0 = 0.2, 10.0           # one try-out is worth a fifth of a meal over ten decisions
NEAR = 0.25                  # closeness weight 1 - d + NEAR: a far look is worth less, never nothing
BACK = 3                     # a meal names the look nearest over the last 3 frames, after-frame included


def edible_codes(env) -> list:
    """Looks of every ground thing that feeds him: obj0, obj1 AND the ball obj2 (jack_env's FLOOR_FOODS
    lists two; mt.food_codes and so every earlier TOLD left the ball out)."""
    import mujoco
    from experiments.fast_sim import name_bits
    w = env.unwrapped.w
    bits = name_bits(w)
    g = [mujoco.mj_name2id(w.model, mujoco.mjtObj.mjOBJ_GEOM, f) for f in w.drives.ate_total if f != "apple"]
    return [int(sum(int(round(b)) << k for k, b in enumerate(bits[i]))) for i in g]


class Worth:
    """What each look has paid per decision of chasing it."""

    def __init__(self, arm: str, seed: int):
        self.arm = arm
        self.meals, self.effort = np.zeros(256), np.zeros(256)
        self.rng = np.random.default_rng(seed + 9_021)

    def value(self) -> np.ndarray:
        return (self.meals + M0) / (self.effort + E0)

    def choose(self, d, hit, codes):
        if not hit.any():
            return None
        return int(np.argmax(np.where(hit, self.value()[codes] * (1.0 - d + NEAR), -1.0)))

    def credit(self, look: int) -> None:
        if self.arm == "N" or look < 0:
            return
        if self.arm == "MX":
            tried = np.nonzero(self.effort)[0]
            if not len(tried):
                return
            look = int(tried[self.rng.integers(len(tried))])
        self.meals[look] += 1


def nearest(d, hit, codes):
    if not hit.any():
        return 9.0, -1
    k = int(np.argmin(np.where(hit, d, 9.0)))
    return float(d[k]), int(codes[k])


def run(arm: str, seed: int, n: int, trace: bool = False) -> dict:
    t0 = time.process_time()
    env = mt.make(arm, seed)
    fc = edible_codes(env)
    told = np.zeros(256)
    told[fc] = 1e3
    worth = Worth(arm, seed) if arm in ("M", "MX", "N") else None
    rng = np.random.default_rng(seed + 11)
    o, info = env.reset(seed=seed)
    m_prev = int(info.get("meals", 0))
    meals_at, right, deaths, spd, esc_left, esc = [], [], 0, [], 0, None
    recent, keep = [], {k: [] for k in ("D", "C", "A", "E", "xi", "xD", "xC")}
    for i in range(n):
        d, hit, codes = env._rays(env._last_raw)
        recent = (recent + [nearest(d, hit, codes)])[-(BACK - 1):]
        a = NEUTRAL.copy()
        a[6:8] = rng.uniform(-1, 1, 2)
        k = None
        if worth is not None:
            k = worth.choose(d, hit, codes)
            if k is not None:
                worth.effort[codes[k]] += 1
        elif arm == "TOLD":
            k = choose_ray("H", np.where(hit, 1.0 - d, 0.0), np.where(hit, told[codes], 0.0))
        elif arm == "H":
            k = choose_ray("H", np.asarray(o[0:2 * N_RAYS:2], float), np.asarray(o[1:2 * N_RAYS:2], float))
        if arm != "BABBLE":                    # lab_mouth_taxis.run's reflex and escape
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
        ate = dict(env.unwrapped.w.drives.ate_total)
        o, _, te, tr, info = env.step(a.astype(np.float32))
        m = int(info.get("meals", 0))
        d2, hit2, codes2 = env._rays(env._last_raw)       # dying body's own frame if he died
        for _ in range(m - m_prev):
            meals_at.append(i)
            look = min(recent + [nearest(d2, hit2, codes2)])[1]
            right.append(int(look in fc))
            if worth is not None:
                worth.credit(look)
        if trace:
            keep["D"].append(np.where(hit, d, 9.0).astype(np.float16))
            keep["C"].append(codes.astype(np.uint8))
            keep["A"].append(a[6:8].astype(np.float32))
            now = env.unwrapped.w.drives.ate_total
            keep["E"].append([now[f] - ate[f] for f in now])
            if m > m_prev:
                keep["xi"].append(i)
                keep["xD"].append(np.where(hit2, d2, 9.0))
                keep["xC"].append(codes2)
        m_prev = m
        if te or tr:
            deaths += 1
            recent = []
            o, info = env.reset()
    if trace:
        np.savez_compressed(f"{OUT}/trace_{arm}_s{seed}.npz", fc=np.array(fc), **{k: np.array(v) for k, v in keep.items()})
    at = lambda j: meals_at[j - 1] if len(meals_at) >= j else n          # censored at n
    r = {"arm": arm, "seed": seed, "n": n, "meals": len(meals_at), "late_meals": sum(t >= n // 2 for t in meals_at),
         "D1": at(1), "D5": at(5), "deaths": deaths, "named_a_food": round(float(np.mean(right)), 3) if right else None,
         "food_codes": fc, "cpu_s": round(time.process_time() - t0, 1)}
    if worth is not None:
        v = worth.value()
        r["table"] = {int(c): [round(float(worth.meals[c]), 1), int(worth.effort[c]), round(float(v[c]), 5)]
                      for c in np.argsort(-worth.effort)[:12] if worth.effort[c]}
    return r


def tally(seeds=JUDGE) -> dict:
    R, miss = {}, []
    for a in ARMS:
        for s in seeds:
            p = f"{OUT}/{a}_s{s}.json"
            if os.path.exists(p):
                R[a, s] = json.load(open(p))
            else:
                miss.append(f"{a}_s{s}")
    if miss:
        return {"incomplete": miss}
    get = lambda key: {a: [R[a, s][key] for s in seeds] for a in ARMS}
    m, late, d5 = get("meals"), get("late_meals"), get("D5")
    k = range(len(seeds))
    early = [d5["M"][i] < d5["H"][i] for i in k]
    half = float(np.median(d5["M"])) <= 0.5 * float(np.median(d5["H"]))
    learns = {c: [late["M"][i] >= 1.5 * (late[c][i] + 1) for i in k] for c in ("MX", "N")}
    keeps = sum(late["M"]) >= 0.9 * sum(late["H"])
    alive = sum(early) >= 4 and half and all(sum(v) >= 4 for v in learns.values()) and keeps
    return {"meals": m, "late": late, "D1": get("D1"), "D5": d5, "deaths": get("deaths"),
            "named_a_food": get("named_a_food"), "A_early": early, "A_median_half": half, "B_learns": learns, "C_keeps": keeps,
            "verdict": "ALIVE" if alive else "DEAD"}


def main(argv) -> int:
    os.makedirs(OUT, exist_ok=True)
    if argv[1] == "tally":
        print(json.dumps(tally(), indent=1))
        return 0
    trace = argv[1] == "trace"
    argv = argv[1:] if trace else argv
    arm, seed = argv[1], int(argv[2])
    n = int(argv[3]) if len(argv) > 3 else 20_000
    if arm not in ARMS + (("BABBLE",) if trace else ()):
        raise SystemExit(f"arm {arm!r} not in {ARMS}")
    mt._patch_raw()
    r = run(arm, seed, n, trace)
    if not trace:
        json.dump(r, open(f"{OUT}/{arm}_s{seed}" + ("" if n == 20_000 else f"_n{n}") + ".json", "w"), indent=1)
    print(json.dumps(r), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
