"""E4 part (b), a sizing probe for arm D (J61, 12-22). No learner, no claim about Jack.

D pools 128 rays into 4 sectors, so what reaches B says "food in this quarter", not where in it.
Can a creature told only that find food at all? The hand forager of `j24_bins_forager` (walk at
the closest food seen, wander when none) is run with its food closeness max-pooled over S sectors
centred like D's, walking at the sector's centre. S = 16 is its own eye; S = 0 is no eye (it only
wanders), the floor. World = B20-bins16's (the pilot world of e2b, kind paint so the hand rule
can name food). A learner may do better: it can turn and use the edge between two sectors.

    PYTHONPATH=. /data/venvs/jack-std/bin/python -m experiments.e4_sector_probe OUT.json N_DEC [fresh] S [S ...]"""
import json
import sys
import time
from pathlib import Path

import numpy as np

from experiments.j24_bins_forager import BinsForager

SEEDS = (4491, 4492, 4493)          # the first look; no prereg uses them
FRESH = (4481, 4482, 4483, 4484, 4485, 4486)   # the draft's rule for D's sectors reads these


def pool(row, s: int) -> np.ndarray:
    """(128, 1 + kinds) row -> 16 numbers: sector k's closest food at the bin of its centre."""
    r = np.asarray(row, dtype=float).reshape(128, -1)
    c = np.roll((1.0 - r[:, 0]) * r[:, 1], (128 // s) // 2).reshape(s, -1).max(1)
    out = np.zeros(16)
    out[:: 16 // s] = c
    return out


def run(s: int, seed: int, n_dec: int) -> dict:
    from experiments.pilot_b2 import PILOT_RULE as R, pilot_world
    t0 = time.process_time()
    env = pilot_world("B20-bins16", R["food_floor_only"], R["eye_frame"], R["motor_frame"],
                      R["native_substep"])(seed)
    o, info = env.reset(seed=seed)
    pol, total, meals, deaths = BinsForager(seed), 0, 0, 0
    pol.new_life()
    ate = dict(info["ate_total"])
    while total < n_dec:
        if s == 16:                 # the pooled look IS bins16's food block (planted check)
            assert np.allclose(pool(env.w._row_last, 16), np.asarray(o)[:16], atol=1e-5)
        o, _, term, _, info = env.step(pol.act(np.zeros(16) if s == 0 else pool(env.w._row_last, s)))
        total += 1
        if term or total == n_dec:
            now = info["ate_total"]
            meals += sum(int(now.get(k, 0)) - int(ate.get(k, 0)) for k in ("obj0", "obj1"))
            if term:
                deaths += 1
                o, info = env.reset()
                pol.new_life()
                ate = dict(info["ate_total"])
    return {"sectors": s, "seed": seed, "decisions": total, "floor_meals": meals, "deaths": deaths,
            "per_1k": round(1000 * meals / total, 3), "cpu_s": round(time.process_time() - t0, 1)}


if __name__ == "__main__":
    out, n = Path(sys.argv[1]), int(sys.argv[2])
    rows, rest = [], sys.argv[3:]
    fresh = rest[0] == "fresh"
    for seed in FRESH if fresh else SEEDS:
        for s in map(int, rest[fresh:]):
            rows.append(run(s, seed, n))
            print(json.dumps(rows[-1]), flush=True)
            out.write_text(json.dumps(rows) + "\n")
