"""LAB 12-26: he should not have to learn "food is there, push there" sixteen times, once per bearing. (Learning core.)

THE BET. His eye is a ring of 16 bins in his body's frame and his push is an arrow in the same frame. Turn the whole look by one bin and
the right push turns with it. Brain B does not know this: it learns every bearing on its own, and starving with food in sight its push
points at the food no more than by luck (24 % within 45 deg; 41 % in lives that ended in a meal; PRIORS §38, 12-26).
What turns: vision (5 kinds x 16 bins), his own velocity (114, 115), his push (action 6, 7). What does not: sound, touch, arms, needs.
The arms and the shape of his body break the symmetry a little: it is a leaning, not a law.

STAGE 1, no training (this file). A saved brain is asked the same moment turned 16 ways, each push is turned back, and the pushes are
averaged: what it knows about ANY bearing serves this one. Size of the push = the mean size of the sixteen. His noise stays.
    python -m experiments.lab_turned play BRAIN OUT.jsonl
    python -m experiments.lab_turned read OUT.jsonl ...
The 24 dry lives and 15 births of hand_over.py, lived again to the moment they went dry, then by turns
  WB  as he is (must repeat the life on file, else VOID)     TB  the turned average
  QB  TWIN that must fail: the same sixteen pushes, each turned back by a WRONG angle, dealt fresh every decision
and, from birth at energy .4 on brains 1461-1468 and 1470 (63 births; 1469 is a newborn net), W on file against T and Q.

Fixed before any of these lives was flown (12-26). Unit = the birth, exact one-sided sign test (hungry_strong.tail).
  ALIVE   iff TB feeds more than WB at p < .05 AND more than QB at p < .05
  DEAD    iff TB feeds no more lives than WB, or no more than QB
  else    THIN
  beside  first meals from birth: births T fed and W did not, and the reverse; decisions to the meal, paired; the share of looks with
          food in sight where the push lies within 45 deg of the nearest. They decide nothing.
Nine brains of one arm, today's room. ALIVE says the saved net holds knowledge that bearing hides; only a learner run says he learns faster.
"""
import json
import sys

import numpy as np

from experiments import hand_over as t
from experiments import hungry_strong as h

N, V, P = 16, slice(114, 116), slice(6, 8)
BORN = tuple(b for b in h.BRAINS if b != 1469)


def spin(xy, k):
    """Turn arrows (..., 2) by k bins, k broadcast over the leading shape."""
    a = 2 * np.pi * np.asarray(k) / N
    c, s = np.cos(a), np.sin(a)
    return np.stack([c * xy[..., 0] - s * xy[..., 1], s * xy[..., 0] + c * xy[..., 1]], -1)


def turned(o):
    """(122,) -> (16, 122): the same moment with everything around him turned by k bins."""
    O = np.repeat(np.asarray(o, float)[None], N, 0)
    ring = O[0, :80].reshape(5, N)
    for k in range(N):
        O[k, :80] = np.roll(ring, k, 1).ravel()
    O[:, V] = spin(O[:, V], np.arange(N))
    return O


class Turned(h.Actor):
    """Brain B's push, averaged over the sixteen turns of the moment. wrong=True: each is turned back by a wrong, fresh angle."""

    def __init__(self, z, rng, wrong=None):
        super().__init__(z, rng)
        self.wrong = wrong

    def act(self, o):
        z = self.z
        x = np.clip((turned(o) - z["mean"]) / np.sqrt(z["var"] + z["eps"]), -z["clip"], z["clip"])
        for k in ("Dense_0", "Dense_1"):
            x = np.maximum(x @ z[k + "_kernel"] + z[k + "_bias"], 0)
        M, S = (x @ z[f"Dense_{i}_kernel"] + z[f"Dense_{i}_bias"] for i in (2, 3))
        back = np.arange(N) if self.wrong is None else self.wrong.permutation(N)
        u = spin(np.tanh(M[:, P]), -back)
        way = u.mean(0)
        way = way / max(np.hypot(*way), 1e-9) * np.hypot(u[:, 0], u[:, 1]).mean()
        m = M[0].copy()
        m[P] = np.arctanh(np.clip(way, -.999, .999))
        if self.n % 32 == 0:
            self.e = self.rng.standard_normal(m.shape)
        self.n += 1
        return np.tanh(m + np.exp(np.clip(S[0], -20, 2)) * self.e).astype(np.float32)


def life(z, seed, of, how, dry=None, cap=h.CAP):
    """hungry_strong.life's own loop with a brain swapped in at `dry` (None = from birth). how: T, Q, W."""
    make, box, trace = h.Actor, {}, []

    class Swap(make):
        def __init__(s, zz, rng):
            super().__init__(zz, rng)
            box["a"], s.t, s.now = s, 0, None

        def act(s, o):
            if s.now is None and (dry is None or s.t >= dry) and how != "W":
                s.now = Turned(s.z, s.rng, np.random.default_rng([seed, 9]) if how == "Q" else None)
                s.now.n = s.n
                if s.n % 32:
                    s.now.e = s.e
            s.t += 1
            return (s.now.act(o) if s.now else super().act(o))
    h.Actor = Swap
    try:
        # then="WB" restarts his noise at the dry decision; hungry_strong sets a.rng and a.n, which the swap reads at that same decision
        r = h.life(z, seed, of, then="WB" if dry is not None else None, trace=trace, cap=cap)
    finally:
        h.Actor = make
    a = [(o[:N], u) for (o, _), (_, u) in zip(trace[dry or 0:], trace[(dry or 0) + 1:])]
    off = [abs((np.arctan2(u[7], u[6]) - 2 * np.pi * np.argmax(f) / N + np.pi) % (2 * np.pi) - np.pi) for f, u in a if f.max() > 0]
    return dict(r, arm=how + ("B" if dry is not None else ""), looks=len(off), on=int(sum(x < np.pi / 4 for x in off)))


def play(b, out):
    z = dict(np.load(f"{t.FILED}/brains/{b}.npz", allow_pickle=False))
    old = {k: r for k, r in t.filed().items() if k[0] == b} if b in t.BRAINS else {}
    with open(out, "x") as f:
        jobs = [(s, of, x, r["dry"]) for (_, s, of), r in old.items() for x in "WTQ"] + [(s, "W", x, None) for s in h.births(b) for x in "WTQ"]
        for s, of, x, dry in jobs:
            f.write(json.dumps(dict(life(z, s, of, x, dry), brain=b)) + "\n")
            f.flush()


def by_birth(rows, x, y):
    def share(a):
        g = {}
        for r in rows:
            if r["arm"] == a:
                g.setdefault((r["brain"], r["seed"]), []).append(r["end"] == "ate")
        return {k: np.mean(v) for k, v in g.items()}
    X, Y = share(x), share(y)
    if X.keys() != Y.keys():
        raise ValueError("unpaired lives")
    a, c = sum(X[k] > Y[k] for k in X), sum(Y[k] > X[k] for k in X)
    return dict(births=len(X), first=int(a), second=int(c), p=round(h.tail(int(a), int(a + c)), 5))


def read(rows, old, born=None):
    keys = [(r["brain"], r["seed"], r["of"], r["arm"]) for r in rows]
    want = {k + (x,) for k in old for x in ("WB", "TB", "QB")} | {(b, s, "W", x) for b, s in
            (born if born is not None else [(b, s) for b in BORN for s in h.births(b)]) for x in "WTQ"}
    if len(keys) != len(set(keys)) or set(keys) != want:
        raise ValueError("lives missing, doubled or not asked for")
    got = dict(zip(keys, rows))
    void = [k for k in old if any(got[k + ("WB",)][f] != old[k][f] for f in ("end", "n", "dry"))]
    fed = {x: sum(r["end"] == "ate" for r in rows if r["arm"] == x) for x in ("WB", "TB", "QB", "W", "T", "Q")}
    a, q = by_birth(rows, "TB", "WB"), by_birth(rows, "TB", "QB")
    out = dict(dry_lives=len(old), fed=fed, TB_WB=a, TB_QB=q, T_W=by_birth(rows, "T", "W"), T_Q=by_birth(rows, "T", "Q"))
    out["READ"] = ("VOID: the lives on file did not repeat" if void else "ALIVE" if a["p"] < .05 and q["p"] < .05 else
                   "DEAD" if fed["TB"] <= max(fed["WB"], fed["QB"]) else "THIN")
    for x in ("WB", "TB", "QB", "W", "T", "Q"):
        L = [r for r in rows if r["arm"] == x]
        out[x] = dict(aimed=round(sum(r["on"] for r in L) / max(1, sum(r["looks"] for r in L)), 3), ends={e: sum(r["end"] == e for r in L) for e in sorted({r["end"] for r in L})},
                      median_to_meal_or_end=float(np.median([r["n"] for r in L])))
    return out


if __name__ == "__main__":
    if sys.argv[1] == "play":
        play(int(sys.argv[2]), sys.argv[3])
    else:
        print(json.dumps(read([json.loads(x) for p in sys.argv[2:] for x in open(p)], t.filed()), indent=1))
