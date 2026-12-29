"""J75 (1): the published known answer for lab_own_way.Way, the learner itself (PUBLISHED_PRIORS 41; PointReach, random data, 2202.04478 Table 1: 30.8 +- 1.7 of 50).

World as published: a point in a 10 x 10 box moves by its push (each axis at most 1); start and goal drawn anywhere; 50 steps; 1 a step within 1 of the goal.
Lessons: 2,000 random lives of 50 steps; Way.learn is called ONCE as it is (250 updates; its own horizon 3-25, weight, batch 256, turning, net 2 x 128).
The adapter only reshapes. In: where the point stands is told as his eye would, the distance to the box's walls on 16 bearings (row 1 of 5, 1 - d/8); no felt speed, as the
published net gets none; the places are handed over as they were. Out: Way.push itself, one call a step, which always pushes with length 1.

RULE, fixed before any run (12-29, order J75): seeds 0-4, 1,000 judged trips a seed. HOLDS iff the mean is >= 29.1 (published less one spread) AND the same net with shuffled
lessons (Way's own `wrong`) stays below 29.1. Else FAILS. Beside, no part of the rule: straight at the goal with a push of length 1, 46.3.
Said before: about 44 (RESEARCH's rewrite with our horizon, weight and unit push: 44.9). So the bar is easy: it catches a broken learner, it does not rank a good one.
The point has no speed of its own and its pushes are not held: this says nothing on either.

    PYTHONPATH=. nice -n 19 /data/venvs/jack-std/bin/python -m experiments.lab_way_known
"""
import json
from types import SimpleNamespace

import numpy as np

from experiments import lab_own_way as W

LIVES, STEPS, BOX, BAR, SEEDS, TRIPS = 2_000, 50, 5., 29.1, range(5), 1_000
_D = np.stack([np.cos(W.AZ), np.sin(W.AZ)], -1)


def eye(p):
    with np.errstate(divide="ignore"):
        d = np.where(np.abs(_D) > 1e-9, (BOX * np.sign(_D) - p[:, None]) / np.where(np.abs(_D) > 1e-9, _D, 1), np.inf).min(-1)
    look = np.zeros((len(p), 80), np.float32)
    look[:, 16:32] = np.maximum(0, 1 - d / W.RANGE)
    return look


def move(p, u):
    return np.clip(p + np.clip(u, -1, 1), -BOX, BOX)


def lived(rng):
    p = rng.uniform(-BOX, BOX, (LIVES, 2))
    P, U = [p], []
    for _ in range(STEPS):
        U.append(rng.uniform(-1, 1, (LIVES, 2)))
        P.append(move(P[-1], U[-1]))
    P, U = np.stack(P, 1).reshape(-1, 2), np.stack([*U, np.zeros((LIVES, 2))], 1).reshape(-1, 2)     # the last place of a life has no push; no lesson starts there
    life = np.repeat(np.arange(LIVES), STEPS + 1)
    return SimpleNamespace(look=eye(P), v=np.zeros_like(P), push=U, lessons=lambda: (P, np.zeros(len(P)), life, len(P) - W.SPAN[1]))


def score(push, rng):
    p, g, got = rng.uniform(-BOX, BOX, (TRIPS, 2)), rng.uniform(-BOX, BOX, (TRIPS, 2)), 0.
    for _ in range(STEPS):
        L = eye(p)
        p = move(p, np.array([push(o, w) for o, w in zip(np.concatenate([L, np.zeros((TRIPS, 60))], 1), g - p)]))
        got += (np.linalg.norm(p - g, axis=1) <= 1).mean()
    return round(float(got), 2)


def one(seed, wrong):
    way = W.Way(seed, wrong)
    way.learn(lived(np.random.default_rng([seed, 7])))
    return score(way.push, np.random.default_rng([seed, 8]))


if __name__ == "__main__":
    r = {k: [one(s, w) for s in SEEDS] for k, w in (("way", False), ("shuffled", True))}
    m = {k: round(float(np.mean(v)), 2) for k, v in r.items()}
    print(json.dumps(dict(KNOWN="HOLDS" if m["way"] >= BAR > m["shuffled"] else "FAILS", mean=m, sd={k: round(float(np.std(v, ddof=1)), 2) for k, v in r.items()}, by_seed=r,
                          straight=score(lambda o, w: w / max(np.linalg.norm(w), 1e-6), np.random.default_rng(8)))))
