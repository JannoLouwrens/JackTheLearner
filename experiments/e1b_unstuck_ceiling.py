"""LAB 12-09 (World / Curriculum seat): E1's told planner, but one that cannot stay stuck.

J49 E1 (`e1_planner_ceiling.py`, read `708952b4`) found the race task "saturated":
a planner TOLD the food's positions ate 3.067 floor meals per 1k decisions
against B's 3.40. An instrumented replay of its seed 4302 showed lives where food
was ready the whole life 3.1 m away and the body moved 0.007 m per 100
decisions: pinned on an obstacle. This arm is E1's PlannerForager byte for byte
plus an escape — the bet and its kill are in docs/LAB.md (committed `ed40a855`
before this ran):
  no progress (< PROG_M toward ANY position) over STUCK_N decisions -> a random
  heading for ESC_N decisions; ESC_MAX escapes on one target -> skip that target
  for SKIP_N decisions (next nearest).
Same world (`j31_bins_ceiling.make_env`), same seeds 4301-4303, 100k decisions,
same ruler (obj0+obj1 floor meals per 1k). An adult of his world: scored and
ineligible, never a part of him. Kill: per_1k < 6.80 (2 x B) -> saturation stands.

    PYTHONPATH=. /data/venvs/jack-std/bin/python -m experiments.e1b_unstuck_ceiling run
"""
import json
import math
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from experiments.e1_planner_ceiling import B_PER_1K, B_LATE_A_LIFE, SEEDS, N_DEC, PlannerForager

OUT = Path("/data/jack-logs/lab/e1b_unstuck")
STUCK_N, PROG_M, ESC_N, ESC_MAX, SKIP_N = 10, 0.05, 15, 3, 200


class UnstuckPlanner(PlannerForager):
    def new_life(self):
        super().new_life()
        self.hist, self.esc_left, self.esc_ang = [], 0, 0.0
        self.tgt, self.tgt_escapes, self.skip = None, 0, {}
        self.n = 0
        self.escapes = 0

    def act(self, o):
        from experiments import eye_forager as EF
        from experiments import world_card as WC
        from experiments.fast_sim import body_yaw
        from experiments.handed_sense import uneaten_food_xy
        self.n += 1
        w = self.env.w
        a = WC.NEUTRAL.copy()
        body = np.array(w.data.xpos[w.rover_bid][:2], dtype=float)
        self.hist = (self.hist + [body])[-(STUCK_N + 1):]
        if self.esc_left > 0:
            self.esc_left -= 1
            return EF.a_set(a, self.esc_ang)
        f = uneaten_food_xy(self.env)
        keep = [i for i in range(len(f))
                if self.skip.get(tuple(np.round(f[i], 2)), -1) < self.n]
        if not keep:
            return super().act(o)          # E1's wander (no food ready / all skipped)
        f = f[keep]
        t = f[np.argmin(((f - body) ** 2).sum(1))]
        key = tuple(np.round(t, 2))
        if key != self.tgt:
            self.tgt, self.tgt_escapes = key, 0
        if len(self.hist) > STUCK_N and np.linalg.norm(self.hist[-1] - self.hist[0]) < PROG_M:
            self.tgt_escapes += 1
            self.escapes += 1
            self.hist = [body]
            if self.tgt_escapes >= ESC_MAX:
                self.skip[key] = self.n + SKIP_N
                self.tgt = None
            self.esc_ang = float(self.rng.uniform(0, 2 * math.pi))
            self.esc_left = ESC_N - 1
            return EF.a_set(a, self.esc_ang)
        self.wander_left = 0
        ang = math.atan2(t[1] - body[1], t[0] - body[0]) - body_yaw(w)
        return EF.a_set(a, ang)


def run_cell(seed, n_dec=N_DEC):
    from experiments.j31_bins_ceiling import make_env
    f = OUT / f"e1b_s{seed}_n{n_dec}.jsonl"
    if f.exists():
        return str(f)
    env = make_env(seed)
    o, info = env.reset(seed=seed)
    pol = UnstuckPlanner(env, seed)
    out, total, life = [], 0, 0
    while total < n_dec:
        pol.new_life()
        ate0 = dict(info["ate_total"])
        n, cause, term = 0, "censored", False
        while total + n < n_dec:
            o, r, term, trunc, info = env.step(pol.act(o))
            n += 1
            if term:
                cause = info["death_cause"]
                break
        ate = {k: info["ate_total"][k] - ate0.get(k, 0) for k in info["ate_total"]}
        out.append({"seed": seed, "life": life, "decisions": n, "cause": cause,
                    "floor_meals": int(ate.get("obj0", 0) + ate.get("obj1", 0)),
                    "all_meals": int(sum(ate.values())), "escapes": pol.escapes})
        total += n
        life += 1
        if not term:
            break
        o, info = env.reset()
    OUT.mkdir(parents=True, exist_ok=True)
    tmp = f.with_suffix(".tmp")
    tmp.write_text("".join(json.dumps(x) + "\n" for x in out))
    tmp.replace(f)
    return str(f)


def score(n_dec=N_DEC) -> dict:
    lv = [json.loads(l) for s in SEEDS
          for l in (OUT / f"e1b_s{s}_n{n_dec}.jsonl").read_text().splitlines()]
    meals = sum(x["floor_meals"] for x in lv)
    dec = sum(x["decisions"] for x in lv)
    per_1k = 1000 * meals / dec
    return {"lives": len(lv), "decisions": dec, "per_1k": round(per_1k, 3),
            "meals_a_life": round(meals / len(lv), 2),
            "decisions_a_life": round(dec / len(lv)),
            "zero_meal_lives": sum(x["floor_meals"] == 0 for x in lv),
            "per_seed_per_1k": {s: round(1000 * sum(x["floor_meals"] for x in lv if x["seed"] == s)
                                         / sum(x["decisions"] for x in lv if x["seed"] == s), 3)
                                for s in SEEDS},
            "causes": sorted({x["cause"] for x in lv}),
            "E1_per_1k": 3.067, "B_per_1k": B_PER_1K, "B_late_a_life": B_LATE_A_LIFE,
            "ratio_per_1k_vs_B": round(per_1k / B_PER_1K, 2),
            "verdict": "headroom" if per_1k >= 2 * B_PER_1K else "saturation stands"}


def main(argv):
    n = int(argv[1]) if len(argv) > 1 else N_DEC
    if argv[0] == "run":
        with Pool(3) as p:
            print(p.starmap(run_cell, [(s, n) for s in SEEDS]), flush=True)
        print(json.dumps(score(n), indent=1), flush=True)
    elif argv[0] == "score":
        print(json.dumps(score(n), indent=1))


if __name__ == "__main__":
    main(sys.argv[1:])
