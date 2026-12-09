"""J49 E1 (ruling 199): the race task's ceiling, with the food's positions handed over.

PLAN stage 2, part "His brain + Eye", step 1 -> 4 (a prior for the race itself; it
names no brain). A BOX ROW, NOT a learner, NOT a ledger spec: a privileged
planner — an adult of his world, scored-and-ineligible, never a part of him.

Policy  each decision: nearest UNEATEN floor food by true world position
        (`handed_sense.uneaten_food_xy`), bearing in the BODY frame
        (`fast_sim.body_yaw`), `eye_forager.a_set` — the motor command every
        hand forager uses on this body. No food ready -> hold a random heading
        (the BinsForager's wander, same hold). It ignores the eye entirely.
World   the stage-2 race's own world, as J31 (b) built it:
        `j31_bins_ceiling.make_env` (S2-B, food floor only, body eye + motor,
        native substep, dark spells — the planner does not look, so the dark
        costs it nothing).
Seeds   4301, 4302, 4303 (pilot seeds, never race seeds); 100,000 decisions a
        seed, lives as they come (death -> respawn, run_seed's loop).
Printed floor meals per 1,000 decisions, meals a life, decisions a life, causes
        of death; beside B's 3.40 per 1k / 33.11 late meals a life. Branch
        (J49): ceiling < 2 x B -> "bins16 primary saturated"; >= 2 x -> headroom.

    PYTHONPATH=. /data/venvs/jack-std/bin/python -m experiments.e1_planner_ceiling run [N]
    PYTHONPATH=. /data/venvs/jack-std/bin/python -m experiments.e1_planner_ceiling score
"""
import json
import math
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

OUT = Path("/data/jack-logs/e1/planner_ceiling")
SEEDS = (4301, 4302, 4303)
N_DEC = 100_000
B_PER_1K, B_LATE_A_LIFE = 3.40, 33.11
WANDER_HOLD = 20


class PlannerForager:
    """Walks straight at the nearest uneaten floor food it is TOLD about."""

    def __init__(self, env, seed):
        self.env = env
        self.rng = np.random.RandomState(seed * 7919 + 3)
        self.new_life()

    def new_life(self):
        self.wander_left, self.wander_ang = 0, 0.0

    def act(self, o):
        from experiments import eye_forager as EF
        from experiments import world_card as WC
        from experiments.fast_sim import body_yaw
        from experiments.handed_sense import uneaten_food_xy
        w = self.env.w
        a = WC.NEUTRAL.copy()
        body = np.array(w.data.xpos[w.rover_bid][:2], dtype=float)
        f = uneaten_food_xy(self.env)
        if len(f):
            self.wander_left = 0
            t = f[np.argmin(((f - body) ** 2).sum(1))]
            ang = math.atan2(t[1] - body[1], t[0] - body[0]) - body_yaw(w)
            return EF.a_set(a, ang)
        if self.wander_left <= 0:
            self.wander_ang = float(self.rng.uniform(0, 2 * math.pi))
            self.wander_left = WANDER_HOLD
        self.wander_left -= 1
        return EF.a_set(a, self.wander_ang)


def run_cell(seed, n_dec=N_DEC):
    """eye_forager.run_seed's life loop, stopped at n_dec decisions in all."""
    from experiments.j31_bins_ceiling import make_env
    f = OUT / f"e1_s{seed}_n{n_dec}.jsonl"
    if f.exists():
        return str(f)
    env = make_env(seed)
    o, info = env.reset(seed=seed)
    pol = PlannerForager(env, seed)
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
                    "floor_meals": int(ate.get("obj0", 0) + ate.get("obj1", 0))})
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
          for l in (OUT / f"e1_s{s}_n{n_dec}.jsonl").read_text().splitlines()]
    meals = sum(x["floor_meals"] for x in lv)
    dec = sum(x["decisions"] for x in lv)
    per_1k = 1000 * meals / dec
    return {"lives": len(lv), "decisions": dec, "per_1k": round(per_1k, 3),
            "meals_a_life": round(meals / len(lv), 2),
            "decisions_a_life": round(dec / len(lv)),
            "per_seed_per_1k": {s: round(1000 * sum(x["floor_meals"] for x in lv if x["seed"] == s)
                                         / sum(x["decisions"] for x in lv if x["seed"] == s), 3)
                                for s in SEEDS},
            "causes": sorted({x["cause"] for x in lv}),
            "B_per_1k": B_PER_1K, "B_late_a_life": B_LATE_A_LIFE,
            "ratio_per_1k_vs_B": round(per_1k / B_PER_1K, 2),
            "branch": "headroom" if per_1k >= 2 * B_PER_1K else "saturated"}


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
