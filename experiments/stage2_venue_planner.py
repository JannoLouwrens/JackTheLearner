"""J63, after the V6 read: what does PLANNING pay in the room, over walking to the nearest food that is up?

L is P (`UnstuckPlanner`, told where every floor food is) with one thing changed: which food he walks to. P takes the nearest
one that is up. L is also told when each grows back, tries every order of his next DEPTH meals, and walks the best one; he
may go to a food that is not up yet and wait there. Walking, escapes and wander are P's. An adult of his world, scored and
ineligible. `docs/research/prereg/stage2_venue_planner.md` says how it is read; it cannot pass a venue or move a bar.

    python -m experiments.stage2_venue_planner smoke SEED N          P and L on a sizing seed
    python -m experiments.stage2_venue_planner run OUTDIR WORKERS
    python -m experiments.stage2_venue_planner read PLANNER.json GATE.json
    python -m experiments.stage2_venue_planner run OUTDIR WORKERS 1        L1: looks ONE meal ahead (goes to what he can eat soonest)
    python -m experiments.stage2_venue_planner split L1.json PLANNER.json GATE.json
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

from experiments import stage2_venue as V
from experiments import stage2_venue_v6 as V6
from experiments.e1b_unstuck_ceiling import (ESC_MAX, ESC_N, PROG_M, SKIP_N, STUCK_N, UnstuckPlanner)

DEPTH = 5                     # meals looked ahead
GAMMA = 0.995                 # a meal later is worth less: brain B's own discount in this world
REGROW = 0.75 * V.FULL_REGROW_S / V.DECISION_S   # d = 0.75, both worlds
SPEED = 0.07                  # m a decision, closing on a food: P on sizing seeds 4497, 4498 (0.053, 0.080)
NEAR = 1.0                    # m: waiting beside a food that is not up is not being stuck
BAR, NEED = V.CONTROL, V.NEED # 1.2 x on 4 of 5: the gate's own "no better than" line
WORLDS = ("V0", "V6")         # P never looks, so its V6 cell is V6s's too
SUMMARY = "stage2_venue_planner.json"


def best_first(me, foods, ready, regrow: float, speed: float, depth: int = DEPTH) -> int:
    """The food to walk to now: first of the order of `depth` meals with the most discounted meals. Times in decisions."""
    n = len(foods)
    leg = [[math.dist(a, b) / speed for b in foods] for a in foods]
    start = [math.dist(me, f) / speed for f in foods]

    def rest(at, t, up, k):
        if k == 0:
            return 0.0
        top = 0.0
        for j in range(n):
            eat = max(t + leg[at][j], up[j], t + 1)
            top = max(top, GAMMA ** eat + rest(j, eat, up[:j] + (eat + regrow,) + up[j + 1:], k - 1))
        return top

    def worth(i):
        eat, up = max(start[i], ready[i], 0.0), tuple(ready)
        return GAMMA ** eat + rest(i, eat, up[:i] + (eat + regrow,) + up[i + 1:], depth - 1)
    return max(range(n), key=lambda i: (worth(i), -start[i]))


class Planner(UnstuckPlanner):
    """P's `act`, line for line, but for the choice of target and for waiting beside a food."""

    def __init__(self, env, seed, choose=None):
        self.regrow = (env.difficulty or 1.0) * V.FULL_REGROW_S / V.DECISION_S
        self.choose = choose or (lambda me, f, r: best_first(me, f, r, self.regrow, SPEED))
        super().__init__(env, seed)

    def foods(self):
        """Every floor food: where it is, and in how many decisions it is up (0 = now)."""
        from experiments.handed_sense import _floor_names
        w, dl = self.env.w, self.env.w.drives
        now, names = dl.t + dl._dt_acc, _floor_names(self.env)
        return (np.array([w.data.xpos[w.model.body(n).id][:2] for n in names], dtype=float).reshape(-1, 2),
                [max(0.0, (dl._respawn_at[n] - now) / V.DECISION_S) for n in names])

    def act(self, o):
        from experiments import eye_forager as EF
        from experiments import world_card as WC
        from experiments.e1_planner_ceiling import PlannerForager
        from experiments.fast_sim import body_yaw
        self.n += 1
        w = self.env.w
        a = WC.NEUTRAL.copy()
        body = np.array(w.data.xpos[w.rover_bid][:2], dtype=float)
        self.hist = (self.hist + [body])[-(STUCK_N + 1):]
        if self.esc_left > 0:
            self.esc_left -= 1
            return EF.a_set(a, self.esc_ang)
        f, ready = self.foods()
        keep = [i for i in range(len(f)) if self.skip.get(tuple(np.round(f[i], 2)), -1) < self.n]
        i = self.choose(body, f[keep], [ready[k] for k in keep]) if keep else None
        if i is None:
            return PlannerForager.act(self, o)
        t, wait = f[keep][i], ready[keep[i]]
        key = tuple(np.round(t, 2))
        if key != self.tgt:
            self.tgt, self.tgt_escapes = key, 0
        waiting = wait > 0 and np.linalg.norm(t - body) < NEAR
        if waiting:
            self.hist = [body]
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
        return EF.a_set(a, math.atan2(t[1] - body[1], t[0] - body[0]) - body_yaw(w))


def nearest_up(me, f, ready):
    """P's own choice. A Planner with this must BE P (tests)."""
    up = [i for i in range(len(f)) if ready[i] <= 0]
    return min(up, key=lambda i: ((f[i] - me) ** 2).sum()) if up else None


def cell(w: str, s: int, n: int = V.N_DEC, choose=None) -> dict:
    held = V.make_forager
    V.make_forager = lambda name, env, seed: Planner(env, seed, choose)
    try:
        with V6.world(w, V6.GATE[w]):
            return V.run_cell(w, "L", s, n)
    finally:
        V.make_forager = held


def todo() -> list:
    return [(w, s) for s in V6.SEEDS for w in WORLDS]


class Ahead:
    """`best_first` at another depth."""

    def __init__(self, depth: int):
        self.depth = depth

    def __call__(self, me, f, r):
        return best_first(me, f, r, REGROW, SPEED, self.depth)


def _one(a):
    return cell(*a)


def run(outdir: str, workers: int, depth: int = DEPTH, n: int = V.N_DEC) -> dict:
    import multiprocessing as mp
    out, cells = Path(outdir), {}
    f = out / SUMMARY
    if f.exists():
        raise SystemExit(f"already flown: {f}")
    out.mkdir(parents=True, exist_ok=True)
    with mp.get_context("spawn").Pool(workers) as p:
        for r in p.imap_unordered(_one, [(w, s, n, None if depth == DEPTH else Ahead(depth)) for w, s in todo()]):
            cells[f"{r['world']}|L|{r['seed']}"] = r
            print("CELL", r["world"], r["seed"], r["decisions"], "decisions", r["cpu_s"], "cpu-s", flush=True)
    f.write_text(json.dumps({"cells": cells, "depth": depth}))              # whole or not at all
    return cells


def judge(mine: dict, gate: dict) -> dict:
    want = {f"{w}|L|{s}" for w, s in todo()}
    if set(mine) != want or any(c["decisions"] != V.N_DEC for c in mine.values()):
        raise V.Refused("not the ten whole cells")
    out = {}
    for w in WORLDS:
        rows = [(mine[f"{w}|L|{s}"]["all_per_1k"], gate[f"{w}|P|{s}"]["all_per_1k"]) for s in V6.SEEDS]
        n, ratio = sum(a >= BAR * b for a, b in rows), sum(a for a, _ in rows) / sum(b for _, b in rows)
        out[w] = {"L_P": rows, "seeds": n, "summed": round(ratio, 3),
                  "line": "PLANNING PAYS" if n >= NEED else "LITTLE" if ratio < BAR else "NOT SETTLED"}
    return out


def split(one: dict, mine: dict, gate: dict) -> dict:
    """Is L's gain over P knowing WHEN food is ripe (one meal ahead) or looking further? Summed meals, 1.05 x: described, no gate."""
    judge(one, gate), judge(mine, gate)                     # whole or refused
    out = {}
    for w in WORLDS:
        a, b, p = (sum(c[f"{w}|{k}|{s}"]["all_per_1k"] for s in V6.SEEDS) for c, k in ((one, "L"), (mine, "L"), (gate, "P")))
        out[w] = {"L1_P": round(a / p, 3), "L_L1": round(b / a, 3),
                  "line": "LOOKING FURTHER ADDS" if b >= 1.05 * a else "TIMING" if a >= 1.05 * p else "NEITHER"}
    return out


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "smoke":
        for nm, ch in (("P", nearest_up), ("L", None)):
            r = cell("V6", int(a[1]), int(a[2]), ch)
            print(nm, r["all_per_1k"], r["cpu_s"], flush=True)
    elif a[0] == "run":
        run(a[1], int(a[2]), *map(int, a[3:]))
    elif a[0] == "split":
        one = json.loads(Path(a[1]).read_text())
        assert one["depth"] == 1
        print(json.dumps(split(one["cells"], *(json.loads(Path(x).read_text())["cells"] for x in a[2:4])), indent=1))
    else:
        print(json.dumps(judge(*(json.loads(Path(x).read_text())["cells"] for x in a[1:3])), indent=1))
