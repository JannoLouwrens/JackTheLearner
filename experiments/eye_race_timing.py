"""J38 owed item 4 (prereg/eye_race.md): the box timing cell (ruling 99).

One short cell of an eye-race arm through `pilot_b2.run_pilot_cell` exactly as
a race kernel would run it (PILOT_RULE frames), timed in CPU-s, so the race is
priced on a measured rate before any kernel is bought. Arms: `C-hind` (both
new options ON: relocate_after_meal + hindsight="live") vs `B20-bins16`
(J30's cell, both OFF; identical to the race's learner at < 500k decisions).

Also counts, for `C-hind`, what each of the learner's OWN meals imprinted
(food / water / obstacle / wall / panel / nothing lit) — J38's 18:50 finding:
a meal forced by dropping the body ON a food imprints wall/obstacle 4/4,
because the food under him is outside the rays. If a learner's own meals
mostly imprint non-food, the hindsight channel names the wrong kind and the
race's challenger is a different sense than the prereg describes. The count
is read from the env's own `_hind_update` by wrapping it in THIS process
only (a probe; jack_env is not changed).

A pilot: one seed (SMOKE 3299, outside the race's 3201-3220), 20,000
decisions — inside SAC's first 15k of learning. It prices and it describes;
it judges nothing.

    python -m experiments.eye_race_timing ARM [T] OUT.json
"""
import json
import resource
import sys
import time
from pathlib import Path

SMOKE = 3299


def _cpu_s() -> float:
    r = resource.getrusage(resource.RUSAGE_SELF)
    return r.ru_utime + r.ru_stime


def main(arm: str, T: int, out: Path) -> dict:
    from experiments import pilot_b2 as P
    from experiments.fast_sim import KINDS
    from experiments.jack_env import JackEnv
    tally = {k: 0 for k in KINDS}
    tally["none"] = 0
    orig = JackEnv._hind_update

    def counted(self, eats):
        before = dict(self._hind_table)
        orig(self, eats)
        if eats > 0:
            after = self._hind_table
            up = [k for k in after if after[k] > before.get(k, 0)]
            if up:
                tally[KINDS[up[0]]] += 1
            else:
                tally["none"] += 1

    JackEnv._hind_update = counted
    R = P.PILOT_RULE
    c0, w0 = _cpu_s(), time.time()
    rec = P.run_pilot_cell(arm, SMOKE, R["food_floor_only"], T=T,
                           eye_frame=R["eye_frame"], motor_frame=R["motor_frame"],
                           native_substep=R["native_substep"])
    cpu, wall = _cpu_s() - c0, time.time() - w0
    lives = rec.get("lives", [])
    meals = sum(int(l.get("floor_meals", 0)) + int(l.get("apples", 0)) for l in lives)
    res = {"arm": arm, "seed": SMOKE, "T": T, "cpu_s": round(cpu, 1),
           "wall_s": round(wall, 1), "cpu_ms_per_decision": round(1000 * cpu / T, 2),
           "lives": len(lives), "meals_in_lives": meals,
           "imprints": tally if P.arm_cfg(arm).get("hindsight") else None,
           "relocate_after_meal": rec.get("relocate_after_meal"),
           "hindsight": rec.get("hindsight"),
           "price_500k_cell_cpu_h": round(cpu / T * 500_000 / 3600, 2),
           "note": "pilot: one smoke seed, 20k; prices and describes, judges nothing"}
    out.write_text(json.dumps(res, indent=1))
    (out.with_suffix(".rec.json")).write_text(json.dumps(rec, default=str))
    print(json.dumps(res, indent=1))
    return res


if __name__ == "__main__":
    a = sys.argv[1]
    t = int(sys.argv[2]) if len(sys.argv) > 3 else 20_000
    main(a, t, Path(sys.argv[-1]))
