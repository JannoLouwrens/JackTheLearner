"""E1's second known answer, PROPOSED (page: docs/research/prereg/e1_known_again.md, DRAFT; ruling 295's three demands). Rule and odds only: it lives no life.

    PYTHONPATH=. nice -n 19 /data/venvs/jack-std/bin/python -m experiments.critic_known odds
"""
from __future__ import annotations

import sys

import numpy as np

PER_BRAIN, BRAINS, P_MAX = 30, 4, .05
WAS = (.43, .29, .86, .71)               # share of the 7 filed births a brain fed himself on before he went dry (1464, 1465, 1466, 1468), W arm


def flip(d2) -> float:
    """Exact one-sided sign-flip p of a sum of whole numbers (stay_alive.flip_p doubles its list per life; here there are 120)."""
    d2 = np.asarray(d2, int)
    m = np.abs(d2[d2 != 0])
    way = np.ones(1)                     # way[k]: share of flips whose sum is 2k - sum(m)
    for x in m:
        new = np.zeros(len(way) + x)
        new[:len(way)] += way / 2
        new[x:] += way / 2
        way = new
    return float(way[(int(d2.sum()) + int(m.sum())) // 2:].sum())


def judge(w, c, r) -> dict:
    """w, c, r: 0/1 per birth, fed before dry; he himself, the critic's pick, the pick on scores dealt out afresh."""
    w, c, r = (np.asarray(x, int) for x in (w, c, r))
    if not len(w) == len(c) == len(r) == PER_BRAIN * BRAINS:
        raise ValueError("births missing")
    room, half = flip(w - r), flip(2 * c - w - r)
    says = "CANNOT TELL: eating here needs no heading" if room > P_MAX else "PASS" if half <= P_MAX else "MISS"
    return dict(says=says, fed=[int(x.sum()) for x in (w, c, r)], p_room=round(room, 4), p_half=round(half, 4))


def odds(sims=2000):
    g = np.random.default_rng(0)
    own = np.repeat(WAS, PER_BRAIN)
    draw = lambda p: g.random(len(own)) < p
    out = {}
    for luck in (.1, .2, .3):            # the twin's share fed, unknown until it is lived; lives of one birth drawn apart (careful)
        r = np.minimum(own, luck)
        for name, keep in (("sound: feeds him as often as he does", 1.), ("keeps 3/4 of his lead over the twin", .75),
                           ("keeps half", .5), ("the twin itself", 0.)):
            v = [judge(draw(own), draw(r + keep * (own - r)), draw(r))["says"].split(":")[0] for _ in range(sims)]
            out[luck, name] = {k: v.count(k) / sims for k in ("PASS", "MISS", "CANNOT TELL")}
    return out


if __name__ == "__main__":
    if sys.argv[1:] != ["odds"]:
        sys.exit(__doc__)
    for k, v in odds().items():
        print("twin feeds", k[0], "·", k[1], v)
