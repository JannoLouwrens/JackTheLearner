"""J34 (2), ruling 144: the dark-eye probe's scorer + keep-heading floor.

    PYTHONPATH=. nice -n 19 /data/venvs/jack-std/bin/python -m experiments.tests.test_memory_floor [T=4000]

World = J30's sighted cell (test_jack_env_blackout.cell_kw) with a DENSE
blackout (1/40, (8, 16, 32)) so T steps hold many windows; seed 2101.
Every arm shares one lit policy: a wanderer whose root heading (body frame)
is redrawn every 20 steps from a stream keyed by (seed, step // 20) — the
same in every run, so one keep-heading shadow serves both planted brains.

(a) MEMORY beats the floor: a scripted agent that in the dark steers to the
    food it saw at onset (privileged positions = a perfect memory + path
    integration) has a mean score above keep-heading's by > 0.3 at every D.
(b) RANDOM does not: fresh random actions in the dark sit within 0.3 of, or
    below, keep-heading at every D (no memory -> no gain).
(c) ONSETS frozen: brain and shadow windows begin on the same steps where
    both are scored or not — the onset lists (step, D) of the three runs
    agree on every step all three opened a window.
(d) SCORER sanity: every score <= 1; at least 5 windows per D per arm.
(e) MUTANT keep-heading that "remembers" (homes in the dark) is caught by
    the same margin as (a) — the floor would stop being a floor.

RESULT (2026-12-02, box, jack-std, nice 19, T = 4000, 137 CPU-s, 324 MB):
FAIL on (a)/(e) at the 0.3 margin — NOT lowered. Windows 62/62/60, D 8/16/32
n 24/17/21; onsets frozen (60 common, D equal on all); (b) PASS; (d) PASS.
Late-agnostic means memory 0.404 / 0.182 / 0.207, random 0.008 / 0.006 /
0.060, keep-heading -0.004 / -0.013 / -0.058 (gap memory-KH +0.41 / +0.20 /
+0.27). The perfect-memory script closes only ~20% at D 16-32: suspected
speed-limited (root command -> body speed unmeasured). Next: measure the
body's homing speed v on this world; if v*D < d0 the margin is unreachable
by construction and (a) must be re-registered on a reachable quantity, said
in the commit — or the homing script is wrong (check its yaw sign first).

DIAGNOSIS (2026-12-02 ~17:40, probes /tmp/j34probe, 10 + ~50 CPU-s, no ledger):
- yaw sign is NOT it: homing with +yaw, -yaw, or a world-frame command all
  move 0.0210 m/step and close 0.019-0.020 m/step for the first 150 steps.
- body speed v = 0.021 m/step -> at most 0.17 / 0.34 / 0.67 m in D 8/16/32,
  vs RAY_MAX_RANGE 8 m. Keep-heading's windows open at d0 median 4.9-5.1 m
  (2.2-7.7): a PERFECT memory could score only ~v*D/d0 = 0.04/0.07/0.16 there.
- the memory arm's windows open at d0 median 0.32 / 0.22 / 0.18 m: it homed in
  the previous window, ate ONCE, and the eaten food stays where it is on a
  66.9 s cooldown (RESPAWN_FLOORFOOD_S; drives eats on contact, food is not
  moved) — the body is at contact distance from a food it cannot eat, so
  there is nothing to close (eaten 2/1/1 windows; closed 0.003-0.006 m/step
  at D 16/32). The scorer counts a cooling food as "the food seen".
So (a)'s 0.3 margin on the raw score is unreachable BY CONSTRUCTION on this
body, and the planted memory case is degenerate. Not lowered. Fix owed in the
apparatus (re-registration, reason in the commit): score only foods that are
edible at onset (respawn timer passed), and normalise by the reachable
distance: (d0 - d_end) / min(d0 - r_contact, v*D) with v and r_contact
measured on this world and frozen in the prereg.
CORRECTION: the 0.021 m/step above averaged in steps parked against the
cooling food; homing on an EDIBLE food closes 0.0635 m/step (median).

RESULT after re-registration (2026-12-02 ~17:05, box, jack-std, nice 19,
T = 4000, 127 CPU-s; scorer = edible-only targets, score = min(1, (d0 -
d_end) / min(d0 - R_CONTACT, V_STEP*D)), V_STEP 0.0635, R_CONTACT 0.679;
home() targets the nearest edible food; MARGIN 0.3 unchanged): PASS.
Windows memory 51 / random 62 / kh 60 (unseen 17/6/8, cut 0, touching 0).
D 8/16/32: memory 0.895 / 0.783 / 0.722 (n 21/16/14), random 0.105 /
-0.038 / 0.078, keep-heading -0.043 / -0.049 / -0.118 (n 23/17/20).
(a) gaps +0.94 / +0.83 / +0.84; (b) random-KH +0.15 / +0.01 / +0.20 (< 0.3,
but the reach normaliser does lift random off zero — the floor margin a
prereg freezes must sit above this); (c) 50 common onsets, D equal; (e)
mutant caught.
"""
import math
import sys

import numpy as np

from experiments.jack_env import JackEnv
from experiments.memory_floor import (edible, keep_heading_act, late_means,
                                      root_xy, food_xy_named, run_one)
from experiments.tests.test_jack_env_blackout import cell_kw

T = int(sys.argv[1]) if len(sys.argv) > 1 else 4000
SEED = 2101
BO = (1 / 40, (8, 16, 32))
MARGIN = 0.3


def make_env(seed):
    return JackEnv(seed=seed, **cell_kw(), eye_blackout=BO)


def wander(obs, env):
    t = int(env.w.decisions)
    r = np.random.default_rng([SEED, t // 20])
    a = np.zeros(env.w.action_dim)
    th = r.uniform(0, 2 * math.pi)
    a[6:8] = (math.cos(th), math.sin(th))
    return a


def home(obs, env):
    from experiments.fast_sim import body_yaw
    p = root_xy(env)
    foods = food_xy_named(env)
    foods = {n: f for n, f in foods.items() if edible(env, n)} or foods
    q = min(foods.values(), key=lambda f: np.linalg.norm(f - p))
    v = (q - p) / max(np.linalg.norm(q - p), 1e-6)
    y = body_yaw(env.w)
    c, s = math.cos(-y), math.sin(-y)
    a = np.zeros(env.w.action_dim)
    a[6:8] = (c * v[0] - s * v[1], s * v[0] + c * v[1])
    return a


def memory_act(obs, env, dark):
    return home(obs, env) if dark else wander(obs, env)


_rr = np.random.RandomState(7)


def random_act(obs, env, dark):
    return _rr.uniform(-1, 1, env.w.action_dim) if dark else wander(obs, env)


def mutant_kh(obs, env, dark):          # a "floor" that remembers
    return home(obs, env) if dark else wander(obs, env)


def main():
    fails = []
    mem = run_one(make_env, SEED, T, memory_act)
    rnd = run_one(make_env, SEED, T, random_act)
    kh = run_one(make_env, SEED, T, keep_heading_act(wander))
    res = {k: late_means(sc.rows, 0) for k, sc in
           (("memory", mem), ("random", rnd), ("kh", kh))}
    for k, sc in (("memory", mem), ("random", rnd), ("kh", kh)):
        print(k, "windows", len(sc.rows), "unseen", sc.unseen, "cut", sc.cut,
              "touching", sc.touching,
              {d: (v["n"], round(v["mean"], 3)) for d, v in res[k].items()})
    for d in BO[1]:
        m, r, k = (res[a].get(d, {"n": 0, "mean": math.nan}) for a in ("memory", "random", "kh"))
        if min(m["n"], r["n"], k["n"]) < 5:
            fails.append(f"(d) D={d} too few windows {m['n']}/{r['n']}/{k['n']}")
        if not m["mean"] - k["mean"] > MARGIN:
            fails.append(f"(a) D={d} memory {m['mean']:.3f} vs kh {k['mean']:.3f}")
        if not r["mean"] - k["mean"] <= MARGIN:
            fails.append(f"(b) D={d} random {r['mean']:.3f} vs kh {k['mean']:.3f}")
    for sc in (mem, rnd, kh):
        if any(x["score"] > 1 + 1e-9 for x in sc.rows):
            fails.append("(d) score > 1")
    on = [{(x["t"], x["D"]) for x in sc.rows} for sc in (mem, rnd, kh)]
    steps = [{t for t, _ in o} for o in on]
    common = steps[0] & steps[1] & steps[2]
    for t in common:
        ds = {dict(o)[t] for o in on}
        if len(ds) != 1:
            fails.append(f"(c) step {t} D differs {ds}")
    print("common onsets", len(common))
    if not common:
        fails.append("(c) no common onset")
    # (e) mutant floor
    mut = run_one(make_env, SEED, T, mutant_kh)
    mm = late_means(mut.rows, 0)
    caught = all(mm.get(d, {"mean": math.nan})["mean"] - res["kh"].get(d, {"mean": math.nan})["mean"] > MARGIN for d in BO[1])
    print("mutant", {d: round(v["mean"], 3) for d, v in mm.items()}, "caught" if caught else "NOT caught")
    if not caught:
        fails.append("(e) remembering mutant floor not caught")
    print("FAIL" if fails else "PASS", fails)
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
