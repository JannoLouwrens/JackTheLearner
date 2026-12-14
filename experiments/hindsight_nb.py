"""LAB 2026-12-14 — THE MOUTH NAMES IT, ON THE EYE THAT HANDS NOTHING (no ledger row; a pilot).
Seat: Vision encoder (BY DEFAULT for the race's unlabelled eye); PLAN "Eye"/"Learning to eat" right
column ("can distance rays tell food from a wall?"). Follow-up to `hindsight_eye.py` (ALIVE as a probe
11-21, CLOSED 12-05 in the race: on the KIND paint the eye already hands the kind, so imprinting had
no room to win). NEW REASON: on the unlabelled eye (J53, `paint="namebits"`) the kind is NOT handed —
a ridge probe reads food's bearing at 0.308 vs bins16 0.566 (chance 0.160), because every one of 128
rays needs its own weights to learn "this code = food".

THE BET. At each meal (his own meal counter rises) he imprints the 8-bit look of his NEAREST ray. A
per-ray channel h_i = share of imprints wearing ray i's look (0 on a miss) then stands beside each
ray's closeness. 128 x 9 = 1152 numbers become 128 x 2 = 256, and the food channel is learned from
his own mouth in a handful of meals, not by weights over 1M decisions. Nothing pretrained, nothing
from the simulator: the look and the meal are both his own senses.

ARMS (features for the same held-out ridge probe as J53's `e2_diagnosis`; vision only)
  NB     the raw namebits eye (1152) — J53's 0.308, reproduced here as the bar to beat.
  H      [closeness, h] per ray, table from meals in the TRAINING 70 % only.
  YOKED  MUST FAIL: same, but each imprint is the nearest ray's look at a RANDOM non-meal decision of
         the training 70 % (same number of imprints; the mouth did not name it).
  TOLD   ceiling of this representation: h = 1 on the two floor foods' looks (simulator-named).
  BINS16 the kind-handed eye on the same lives (0.566 at 7301).

  HL / YOKED_L  the JUDGED form (chosen on dev seed 7301 only, before any judge seed): h = LIFT =
         P(look at mouth | meal) / P(look nearest | any training decision) — a look that is at his
         mouth when he eats more often than it is near him at all. Dev 7301: NB .308, H .340, YOKED
         .192, HL .428, YOKED_L .328, TOLD .667, BINS16 .566.

RULE (declared in docs/LAB.md and committed before the judge seeds are collected; dev = 7301 only):
  judge seeds 7341, 7342, 7343, 20k random-policy decisions each, J53's split and label.
  ALIVE iff on >= 2 of 3 seeds: HL >= NB + 0.10 AND HL >= YOKED_L + 0.10; and the mean of HL >= 0.45
  (the bar written before dev; dev's .428 would miss it — kept, not lowered).
  VOID on a seed with < 3 imprints in its training 70 %. Else DEAD.
  Cannot say: that B USES it (that is an arm in J53's family, the workers' run), nor anything about a
  policy that is not random.

    PYTHONPATH=. nice -19 /data/venvs/jack-std/bin/python -m experiments.hindsight_nb SEED [N]
writes /data/jack-logs/lab/hindsight_nb/s<SEED>.json
"""
from __future__ import annotations  # `X | None` on the 3.9 box venv (S35 b)
import json
import os
import sys
import time

import numpy as np

from experiments.e2_diagnosis import BINS, _bearing_bin, _ridge

OUT = "/data/jack-logs/lab/hindsight_nb"
NB = 8           # namebits per ray
CH = 1 + NB


def collect(seed: int, n: int, world: str):
    from experiments.pilot_b2 import PILOT_RULE, pilot_world
    from experiments.brain_a import in_world as iw
    if world == "e2nb":
        env = pilot_world("E2NB-B", PILOT_RULE["food_floor_only"], PILOT_RULE["eye_frame"],
                          PILOT_RULE["motor_frame"], PILOT_RULE["native_substep"])(seed)
    else:
        env = iw.make(seed, world=world)
    u = env.unwrapped
    env.action_space.seed(seed)
    o, info = env.reset(seed=seed)
    vw = int(np.asarray(u.w.observe()["vision"]).size)
    V, Y = np.zeros((n, vw), np.float32), np.zeros(n, np.int64)
    meal = np.zeros(n, bool)
    deaths, last = 0, None
    for i in range(n):
        V[i], Y[i] = o[:vw], _bearing_bin(u)
        o, _, te, tr, info = env.step(env.action_space.sample())
        m = int(info.get("meals", 0))
        if last is not None and m > last:
            meal[i] = True                    # the look BEFORE the step that ate
        last = m
        if te or tr:
            deaths += 1
            o, info = env.reset()
            last = int(info.get("meals", last)) if "meals" in info else None
    extra = {}
    if world == "e2nb":
        from experiments.fast_sim import name_bits
        import mujoco
        m_ = u.w.model
        bits = name_bits(u.w)
        names = [mujoco.mj_id2name(m_, mujoco.mjtObj.mjOBJ_GEOM, g) or f"#{g}" for g in range(m_.ngeom)]
        extra = {"code_names": {}, "food_codes": []}
        for g, nm in enumerate(names):
            extra["code_names"].setdefault(_key(bits[g]), []).append(nm)
        from experiments.jack_env import FLOOR_FOODS
        extra["food_codes"] = [_key(bits[names.index(f)]) for f in FLOOR_FOODS]
    return V, Y, meal, deaths, extra


def _key(bits) -> int:
    return int(sum(int(round(b)) << k for k, b in enumerate(bits)))


def ray_codes(V: np.ndarray):
    R = V.reshape(len(V), -1, CH)
    d = R[:, :, 0]
    hit = d < 1.0
    codes = (np.rint(R[:, :, 1:]).astype(np.int64) << np.arange(NB)).sum(2)
    return d, hit, codes


def imprint(d, hit, codes, idx) -> dict:
    table = {}
    for i in idx:
        if not hit[i].any():
            continue
        r = int(np.argmin(np.where(hit[i], d[i], 9.0)))
        c = int(codes[i, r])
        table[c] = table.get(c, 0) + 1
    return table


def h_feats(d, hit, codes, table: dict, base: dict | None = None) -> np.ndarray:
    """h = share of imprints wearing the look; with `base` (the nearest-ray look counts over every
    training decision) h = LIFT: P(look at mouth | meal) / P(look nearest | any decision)."""
    tot = max(sum(table.values()), 1)
    btot = max(sum(base.values()), 1) if base else 1
    lut = np.zeros(1 << NB, np.float32)
    for c, k in table.items():
        lut[c] = k / tot if base is None else (k / tot) / max(base.get(c, 0) / btot, 1e-4)
    h = np.where(hit, lut[codes], 0.0)
    close = np.where(hit, 1.0 - d, 0.0)
    return np.concatenate([close, h], axis=1).astype(np.float32)


def score(F, Y, cut, keep) -> float:
    Fk, Yk = F[keep], Y[keep]
    c = int(keep[:cut].sum())
    return float((_ridge(Fk[:c], Yk[:c], Fk[c:]) == Yk[c:]).mean())


def run(seed: int, n: int) -> dict:
    t0 = time.process_time()
    V, Y, meal, deaths, extra = collect(seed, n, "e2nb")
    cut = int(0.7 * n)
    keep = Y >= 0
    d, hit, codes = ray_codes(V)
    meals_tr = np.flatnonzero(meal[:cut])
    rng = np.random.default_rng(seed)
    pool = np.setdiff1d(np.arange(cut), meals_tr)
    yoked_idx = rng.choice(pool, size=len(meals_tr), replace=False) if len(meals_tr) else []
    T_h, T_y = imprint(d, hit, codes, meals_tr), imprint(d, hit, codes, yoked_idx)
    T_t = {c: 1 for c in extra["food_codes"]}
    T_base = imprint(d, hit, codes, np.arange(cut))       # every training look's nearest ray
    Yk = Y[keep]
    c = int(keep[:cut].sum())
    r = {"seed": seed, "n": n, "deaths": deaths, "meals_total": int(meal.sum()),
         "imprints_train": int(len(meals_tr)),
         "chance_majority": float(np.bincount(Yk[c:], minlength=BINS).max() / len(Yk[c:])),
         "table_H": {str(k): [v, extra["code_names"].get(k)] for k, v in T_h.items()},
         "table_YOKED": {str(k): [v, extra["code_names"].get(k)] for k, v in T_y.items()},
         "food_codes": extra["food_codes"],
         "NB": score(V, Y, cut, keep),
         "H": score(h_feats(d, hit, codes, T_h), Y, cut, keep),
         "YOKED": score(h_feats(d, hit, codes, T_y), Y, cut, keep),
         "HL": score(h_feats(d, hit, codes, T_h, T_base), Y, cut, keep),
         "YOKED_L": score(h_feats(d, hit, codes, T_y, T_base), Y, cut, keep),
         "TOLD": score(h_feats(d, hit, codes, T_t), Y, cut, keep)}
    perm = Y.copy()
    perm[np.flatnonzero(keep[:cut])] = np.random.default_rng(seed + 1).permutation(Y[np.flatnonzero(keep[:cut])])
    r["H_control_permuted"] = score(h_feats(d, hit, codes, T_h), perm, cut, keep)
    Vb, Yb, _, _, _ = collect(seed, n, "s2")
    assert (Yb == Y).all(), "bins16 lives differ from namebits lives"
    r["BINS16"] = score(Vb, Yb, cut, Yb >= 0)
    r["void"] = len(meals_tr) < 3
    r["cpu_s"] = round(time.process_time() - t0, 1)
    return r


def main(argv) -> int:
    seed = int(argv[1])
    n = int(argv[2]) if len(argv) > 2 else 20_000
    os.makedirs(OUT, exist_ok=True)
    r = run(seed, n)
    tag = f"s{seed}" + ("" if n == 20_000 else f"_n{n}")
    json.dump(r, open(os.path.join(OUT, tag + ".json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in r.items() if not k.startswith("table")}), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
