"""LAB 2026-12-23 — TWO-SIDED LEDGER: what a look has paid, minus what it has cost him (no ledger row; a pilot).
Seat: Taste (VACANT; TA.03) + the want under the fast path (lab_mouthing M, ALIVE 12-22).

NEW REASON to touch the dead Garcia eye (12-21, 1/3). It died of two named faults: its hand-made grudge
zeroed the only looks the reflex had, so he stopped feeding; and its bar sat under the poison a TOLD
forager touches by accident. Mouthing tries every untried look, so an un-named look leaves him others.

THE BET. One table, one currency, nothing about poison in it:
      V(look) = (energy it gave - integrity it cost, in meals + M0) / (decisions chasing it + E0)
A meal gives needs.NU_FLOORFOOD = .08 of a need: that is 1. Integrity he FEELS leaving (info toxin_loss)
is charged at the same rate (loss / .08), shared equally among the meals of the last 500 decisions that
tasted bitter. No onset rule, no grudge, no latent-inhibition threshold: a familiar safe look survives a
wrong charge because it has paid much, a new one does not. A look with V <= 0 is not chased.

ARMS (world and toxic twin of lab_garcia_eye; reflex, escape and babble stream of lab_mouthing; 20k decisions)
  M     the holder: mouthing, which counts what a look paid and never what it cost.
  B     the bet.
  BP    MUST FAIL (placebo): B's own felt losses, same sizes and order, moved in time by one offset (RNG
        seed + 9_013) and shared among ANY meals of the window: the same suffering, following nothing.
  BN    read only: B without the taste tag (loss shared among every meal of the window).
  TOLD  the reflex told the two SAFE foods' looks: the floor of accidental poison, the ceiling of eating.
  G     read only: the dead arm on the same seeds (run it from lab_garcia_eye).

    PYTHONPATH=. python -m experiments.lab_two_sided ARM SEED [N]   |   ... tally
The rule is in docs/LAB.md, committed before any judge seed. LAB_OUT moves the output folder.
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np

from experiments import lab_garcia_eye as ge
from experiments.lab_mouth_taxis import ANG, ESC, N_RAYS, NEUTRAL, STALL, STALL_V, VEL, _patch_raw, choose_ray
from experiments.lab_mouthing import BACK, E0, M0, NEAR, edible_codes, nearest

OUT = os.environ.get("LAB_OUT", "/data/jack-logs/lab/two_sided")
ge.OUT = OUT                                     # G's cells beside ours
ARMS = ("M", "B", "BP", "BN", "TOLD")
JUDGE = tuple(range(7401, 7409))
NU = 0.08                                        # drives.NU_FLOORFOOD: one meal, in fractions of a need


def share(paid, log, t, loss, bitter_only):
    """Charge a felt loss to the looks eaten in the window, equally. log: (decision, look, bitter)."""
    win = [c for i, c, b in log if t - ge.WINDOW < i <= t and c >= 0 and (b > ge.BITTER or not bitter_only)]
    for c in win:
        paid[c] -= loss / NU / len(win)


def run(arm: str, seed: int, n: int) -> dict:
    t0 = time.process_time()
    env = ge.make("H", seed, n)                  # toxic world; the wrapper itself binds nothing in mode H
    fc = edible_codes(env)
    from experiments.lab_mouth_taxis import food_codes
    from experiments.jack_env import FLOOR_FOODS
    tox_code = food_codes(env)[FLOOR_FOODS.index(ge.TOXIC_FOOD)]
    told = np.zeros(256)
    told[[c for c in fc if c != tox_code]] = 1e3
    placebo = None
    if arm == "BP":
        src = f"{OUT}/B_s{seed}" + ("" if n == 20_000 else f"_n{n}") + ".json"
        off = int(np.random.default_rng(seed + 9_013).integers(2_000, max(2_001, n - 2_000)))
        placebo = {(t + off) % n: x for t, x in json.load(open(src))["losses"]}
    paid, effort = np.zeros(256), np.zeros(256)
    rng = np.random.default_rng(seed + 11)
    o, info = env.reset(seed=seed)
    m_prev = int(info.get("meals", 0))
    log, losses, meals_at, tox_at, causes = [], [], [], [], {}
    deaths, spd, esc_left, esc, recent = 0, [], 0, None, []
    for i in range(n):
        d, hit, codes = env._rays(env._last_raw)
        recent = (recent + [nearest(d, hit, codes)])[-(BACK - 1):]
        a = NEUTRAL.copy()
        a[6:8] = rng.uniform(-1, 1, 2)
        k = None
        if arm == "TOLD":
            k = choose_ray("H", np.where(hit, 1.0 - d, 0.0), np.where(hit, told[codes], 0.0))
        elif hit.any():
            v = np.where(hit, ((paid + M0) / (effort + E0))[codes] * (1.0 - d + NEAR), -np.inf)
            k = int(np.argmax(v))
            k = k if v[k] > 0 else None
        if k is not None:
            effort[codes[k]] += 1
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
        m = int(info.get("meals", 0))
        d2, hit2, codes2 = env._rays(env._last_raw)
        for _ in range(m - m_prev):
            look = min(recent + [nearest(d2, hit2, codes2)])[1]
            meals_at.append(i)
            log.append((i, look, float(np.asarray(o)[-ge.TASTE_DIM + 1])))
            if look >= 0:
                paid[look] += 1
        m_prev = m
        tox_at += [i] * int(info.get("toxic_meals", 0))
        loss = float(info.get("toxin_loss", 0.0))
        if loss > 0:
            losses.append([i, loss])
        if arm in ("B", "BN") and loss > 0:
            share(paid, log, i, loss, arm == "B")
        elif arm == "BP" and i in placebo:
            share(paid, log, i, placebo[i], False)
        log = [x for x in log if x[0] > i - ge.WINDOW]
        if te or tr:
            deaths += 1
            c = str(info.get("cause", info.get("death_cause", "?")))
            causes[c] = causes.get(c, 0) + 1
            recent = []
            o, info = env.reset()
            m_prev = int(info.get("meals", 0))
    v = (paid + M0) / (effort + E0)
    return {"arm": arm, "seed": seed, "n": n, "meals": len(meals_at), "toxic": len(tox_at),
            "safe": len(meals_at) - len(tox_at), "toxic_at": tox_at, "deaths": deaths, "causes": causes,
            "loss_sum": round(sum(x for _, x in losses), 4), "losses": losses,
            "food_codes": fc, "toxic_code": int(tox_code),
            "table": {int(c): [round(float(paid[c]), 2), int(effort[c]), round(float(v[c]), 5)]
                      for c in np.argsort(-effort)[:12] if effort[c]},
            "cpu_s": round(time.process_time() - t0, 1)}


def verdict(tox: dict, safe: dict) -> dict:
    """tox/safe: arm -> one number a seed. Sums decide (a vote over seeds is a coin), votes guard them."""
    ex = {a: [t - f for t, f in zip(tox[a], tox["TOLD"])] for a in tox}       # poison beyond the accidental
    k = range(len(tox["M"]))
    cut = lambda a: sum(ex[a]) <= 0.2 * sum(ex["M"])
    A = cut("B") and sum(tox["B"][i] < 0.5 * tox["M"][i] for i in k) >= 0.75 * len(k)
    # By sum, no vote: a placebo charge lands on the poison look about one time in three, so one seed is a coin
    P = sum(ex["BP"]) >= 0.5 * sum(ex["M"])
    S = sum(safe["B"]) >= 0.8 * sum(safe["TOLD"])
    venue = sum(ex["M"]) >= 5 * len(tox["M"])                                 # the holder must eat poison
    return {"excess": ex, "venue": venue, "A_poison_cut": A, "P_placebo_fails": P, "S_still_eats": S,
            "verdict": "VOID" if not venue else "ALIVE" if A and P and S else "DEAD"}


def tally(seeds=JUDGE) -> dict:
    R = {}
    for a in ARMS + ("G",):
        for s in seeds:
            p = f"{OUT}/{a}_s{s}.json"
            if not os.path.exists(p):
                return {"incomplete": p}
            R[a, s] = json.load(open(p))
    get = lambda key: {a: [R[a, s][key] for s in seeds] for a in ARMS + ("G",)}
    return {"toxic": get("toxic"), "safe": get("safe"), "deaths": get("deaths"), "causes": get("causes"),
            **verdict(get("toxic"), get("safe"))}


def main(argv) -> int:
    os.makedirs(OUT, exist_ok=True)
    if argv[1] == "tally":
        print(json.dumps(tally(tuple(int(x) for x in argv[2:]) or JUDGE)))
        return 0
    arm, seed = argv[1], int(argv[2])
    n = int(argv[3]) if len(argv) > 3 else 20_000
    _patch_raw()
    if arm == "G":
        return ge.main(["", "G", str(seed), str(n)])
    if arm not in ARMS:
        raise SystemExit(f"arm {arm!r} not in {ARMS}")
    r = run(arm, seed, n)
    json.dump(r, open(f"{OUT}/{arm}_s{seed}" + ("" if n == 20_000 else f"_n{n}") + ".json", "w"))
    print(json.dumps({k: v for k, v in r.items() if k != "losses"}), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
