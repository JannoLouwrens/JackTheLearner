"""J63, after `stage2_venue_planner.md` read LITTLE: is there a room of this kind where planning pays? Arithmetic, no physics.

A point walks at P's speed among foods it is told of (place, worth, time until ripe). Two foods are one kind; food 0 may be RICH
(worth more) and SLOW (grows back later): PRIORS §36's candidate 2. The planner is compared with NEAREST (what the gate's P does)
and with the BEST SIMPLE RULE: a learner without imagination can learn a rule, so only the gap over the best rule is planning's.
The best rule is picked in hindsight per world, which favours the rules. Score: worth eaten, undiscounted.

    python -m experiments.venue_planning_toy
"""
from __future__ import annotations

import itertools
import math

import numpy as np

REGROW, SPEED, N = 251.0, 0.07, 20_000
LAYOUTS = 20
GAMMAS = (0.995, 0.999)
INF = float("inf")


def _pick(score, ok):
    s = np.where(ok, score, -INF)
    return int(np.argmax(s)) if ok.any() else None


# d: decisions to walk to each food; r: decisions until it is ripe; w: worth. None = stand still until something ripens.
RULES = {
    "nearest up": lambda d, r, w: _pick(-d, r <= 0),
    "nearest up, else soonest": lambda d, r, w: _pick(-d, r <= 0) if (r <= 0).any() else _pick(-np.maximum(d, r), r < INF),
    "richest up, then nearest": lambda d, r, w: _pick(w * 1e6 - d, r <= 0),
    "worth per wait": lambda d, r, w: _pick(w / (np.maximum(d, r) + 20.0), r < INF),
    "discounted worth, one meal": lambda d, r, w: _pick(w * 0.995 ** np.maximum(d, r), r < INF),
}


class Plan:
    """Tries every order of the next `depth` meals; the first food of the best one."""

    def __init__(self, xy, w, regrow, gamma, speed, depth=5):
        self.seq = np.array(list(itertools.product(range(len(w)), repeat=depth)))
        self.leg = np.linalg.norm(xy[:, None] - xy[None], axis=2) / speed
        self.w, self.regrow, self.g = w, regrow, gamma

    def __call__(self, d, r, _w):
        q, rows = self.seq, np.arange(len(self.seq))
        up = np.repeat(np.maximum(r, 0.0)[None], len(q), 0)
        t = np.maximum(d[q[:, 0]], up[rows, q[:, 0]])
        total = np.zeros(len(q))
        for k in range(q.shape[1]):
            j = q[:, k]
            if k:
                t = np.maximum(np.maximum(t + self.leg[q[:, k - 1], j], up[rows, j]), t + 1)
            total += self.w[j] * self.g ** t
            up[rows, j] = t + self.regrow[j]
        return int(q[np.argmax(total), 0])


def live(choose, xy, w, regrow, speed=SPEED, n=N, hold=False) -> tuple:
    """(worth eaten, meals) in n decisions. Re-chooses when he eats or a food ripens; `hold`: only when he eats."""
    me, up, t, got, meals = np.zeros(2), np.zeros(len(w)), 0.0, 0.0, 0
    goal = None
    while t < n:
        d, r = np.linalg.norm(xy - me, axis=1) / speed, np.maximum(up - t, 0.0)
        if goal is None or not hold:
            goal = choose(d, r, w)
        ripens = min([x for x in r if x > 0], default=INF)
        if goal is None:
            t += ripens
            continue
        eat = max(d[goal], r[goal])
        if eat <= ripens or hold:
            if t + eat > n:
                break
            t += max(eat, 1.0)
            me, up[goal], got, meals, goal = xy[goal].copy(), t + regrow[goal], got + w[goal], meals + 1, None
        else:
            go = min(ripens, d[goal])
            me = me + (xy[goal] - me) * (go / d[goal] if d[goal] > 0 else 0.0)
            t += ripens
    return got, meals


def world(n_food, side, worth, slow, speed=SPEED, layouts=LAYOUTS) -> dict:
    tot = {k: [] for k in (*RULES, "plan")}
    meals = {k: 0 for k in tot}
    w, regrow = np.ones(n_food), np.full(n_food, REGROW)
    w[0], regrow[0] = worth, REGROW * slow
    for s in range(layouts):
        half = side / 2 - 1.0
        xy = np.random.RandomState(9000 + s).uniform(-half, half, (n_food, 2))
        for k, f in RULES.items():
            g, m = live(f, xy, w, regrow, speed)
            tot[k].append(g)
            meals[k] += m
        g, m = max(live(Plan(xy, w, regrow, y, speed), xy, w, regrow, speed, hold=True) for y in GAMMAS)
        tot["plan"].append(g)
        meals["plan"] += m
    best = max(RULES, key=lambda k: sum(tot[k]))
    a, near, rule = (np.array(tot[k]) for k in ("plan", "nearest up", best))
    return {"over_nearest": a.sum() / near.sum(), "over_rule": a.sum() / rule.sum(), "rule": best,
            "layouts_1.2": int((a >= 1.2 * rule).sum()), "near_per_1k": 1000 * meals["nearest up"] / (layouts * N)}


def main():
    print("foods side worth slow speed | plan/nearest  plan/best rule  (layouts of 20 at 1.2 x)  nearest's meals per 1k  best rule")
    grid = [(3, 12, 1, 1, SPEED), (3, 18, 1, 1, SPEED), (3, 18, 1, 1, 0.053), (5, 18, 1, 1, SPEED)]
    grid += [(n, side, w, slow, SPEED) for n in (3, 5) for side in (18, 27) for w in (3, 6, 12) for slow in (1, 3, 10)]
    for g in grid:
        r = world(*g)
        print("%d %3d %3d %3d %.3f | %.2f  %.2f  (%2d)  %5.2f  %s" % (
            *g, r["over_nearest"], r["over_rule"], r["layouts_1.2"], r["near_per_1k"], r["rule"]), flush=True)


if __name__ == "__main__":
    main()
