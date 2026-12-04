"""TA.03 E1 OPEN 6 footnote: do the foods keep fixed places within a life
(relocate_after_meal off)? World = ta03_e1 venue (cell_kw + taste + toxic obj1 .15)."""
import sys, json, numpy as np
sys.path.insert(0, "/home/opc/jackthelearner")
from experiments.jack_env import JackEnv
from experiments.w0 import random_action
from experiments.tests.test_jack_env_blackout import cell_kw
out = []
for seed in (7101, 7102, 7103):
    env = JackEnv(seed=seed, **cell_kw(), taste=True, toxic=("obj1", 0.15))
    rng = np.random.RandomState(seed)
    env.reset(seed=seed)
    names = [n for n in env.floor_foods if n in env.w.drives._food]
    def xy(): return {n: env.w.data.xpos[env.w.model.body(n).id][:2].copy() for n in names}
    lives, start, cur_max, meals, tox = [], xy(), {n: 0.0 for n in names}, 0, 0
    steps = 0
    for k in range(3000):
        o, r, te, tr, info = env.step(random_action(rng)); steps += 1
        meals += 0; tox += int(info.get("toxic_meals", 0))
        p = xy()
        for n in names: cur_max[n] = max(cur_max[n], float(np.linalg.norm(p[n]-start[n])))
        if te or tr:
            lives.append(dict(steps=steps, max_drift=dict(cur_max), start={n: start[n].round(2).tolist() for n in names}, end_reason="dead" if te else "trunc"))
            env.reset(); start = xy(); cur_max = {n: 0.0 for n in names}; steps = 0
    drifts = {n: [l["max_drift"][n] for l in lives] for n in names}
    # across lives: does obj1 land at the same cell each life?
    s1 = np.array([l["start"]["obj1"] for l in lives]); s0 = np.array([l["start"]["obj0"] for l in lives])
    rec = dict(seed=seed, foods=names, lives=len(lives), toxic_meals=tox, meals=int(env._meals()),
               life_len_median=float(np.median([l["steps"] for l in lives])) if lives else None,
               drift_median={n: round(float(np.median(v)),3) for n, v in drifts.items()},
               drift_p90={n: round(float(np.percentile(v,90)),3) for n, v in drifts.items()},
               obj1_distinct_start_cells=len({tuple(x) for x in s1.tolist()}),
               obj0_obj1_start_sep_median=round(float(np.median(np.linalg.norm(s1-s0,axis=1))),2))
    print(json.dumps(rec)); out.append(rec)
json.dump(out, open("/data/tmp/ta03_place/result.json","w"), indent=1)

# RESULT 2026-12-04 (box, jack-std, nice 19): see docs/research/prereg/ta03_e1.md OPEN 6.
# Per-step jump/creep check: /data/tmp/ta03_place/jumps.py -> every food 0.0 m creep,
# 0 jumps > 0.5 m within a life; one jump per food at each death (re-lay).
# [
#  {
#   "seed": 7101,
#   "foods": [
#    "obj0",
#    "obj1",
#    "obj2"
#   ],
#   "lives": 1,
#   "toxic_meals": 0,
#   "meals": 1,
#   "life_len_median": 1385.0,
#   "drift_median": {
#    "obj0": 3.764,
#    "obj1": 8.859,
#    "obj2": 7.45
#   },
#   "drift_p90": {
#    "obj0": 3.764,
#    "obj1": 8.859,
#    "obj2": 7.45
#   },
#   "obj1_distinct_start_cells": 1,
#   "obj0_obj1_start_sep_median": 7.33
#  },
#  {
#   "seed": 7102,
#   "foods": [
#    "obj0",
#    "obj1",
#    "obj2"
#   ],
#   "lives": 2,
#   "toxic_meals": 1,
#   "meals": 1,
#   "life_len_median": 1415.0,
#   "drift_median": {
#    "obj0": 1.902,
#    "obj1": 5.705,
#    "obj2": 6.24
#   },
#   "drift_p90": {
#    "obj0": 2.928,
#    "obj1": 6.403,
#    "obj2": 8.222
#   },
#   "obj1_distinct_start_cells": 2,
#   "obj0_obj1_start_sep_median": 4.52
#  },
#  {
#   "seed": 7103,
#   "foods": [
#    "obj0",
#    "obj1",
#    "obj2"
#   ],
#   "lives": 1,
#   "toxic_meals": 1,
#   "meals": 1,
#   "life_len_median": 1745.0,
#   "drift_median": {
#    "obj0": 4.034,
#    "obj1": 5.322,
#    "obj2": 9.783
#   },
#   "drift_p90": {
#    "obj0": 4.034,
#    "obj1": 5.322,
#    "obj2": 9.783
#   },
#   "obj1_distinct_start_cells": 1,
#   "obj0_obj1_start_sep_median": 6.51
#  }
# ]
