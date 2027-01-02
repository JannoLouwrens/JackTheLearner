"""The eye he learns wholly by himself (D, learned_eye's ray decoder on 128 unlabelled rays), its memories turned as the seat's are (page: docs/research/prereg/own_eye.md).

The seat's eye is 16 bins, each saying WHICH KIND of thing is there: a label we hand him. D sees 128 rays, each a distance and eight numbers that mean nothing until he learns them.
TurnedRays is lab_turned_learn's memory for that look: one of the same 16 angles (8 rays a bin), his motion and his push turned with it.
    python -m experiments.own_eye look | odds [SEEDS ...]       look: both eyes on runs already read, other seeds, no verdict
"""
from __future__ import annotations

import glob
import json
import sys

import numpy as np

from experiments.lab_turned import N, spin
from experiments.lab_turned_learn import TurnedReplay

RAYS, CH = 128, 9                                               # learned_eye.N_RAYS, N_CH
SIGHT, PER = RAYS * CH, RAYS // N
SIZE, V = SIGHT + 42, slice(SIGHT + 34, SIGHT + 36)             # the 42 numbers behind the look are the seat's own; his motion is 114-115 of its 122
EYE = dict(eye="row128", paint="namebits", critic="ray_dec")    # all that parts E41M-D (the eye that beat H) from the seat's settings
KEEP, MORE = 0.9, 1.5                                           # rule 1's margins: meals above .9 x the labelled eye's, starvations at most 1.5 x


def turn(o, k):
    """(n, SIZE) looks, each turned by its own k (n,) bins."""
    o = np.array(o, np.float32)
    at = (np.arange(RAYS)[None] - PER * np.asarray(k)[:, None]) % RAYS
    o[:, :SIGHT] = np.take_along_axis(o[:, :SIGHT].reshape(len(o), RAYS, CH), at[:, :, None], 1).reshape(len(o), SIGHT)
    o[:, V] = spin(o[:, V], k)
    return o


class TurnedRays(TurnedReplay):
    SIZE = SIZE

    def look(self, o, k):
        return turn(o, k)


def keeps_up(own, labelled, p=None) -> dict:
    """(seeds, 2) arrays of (meals per 1k, starvations per 100k), paired. Both halves, or no."""
    from experiments.stay_alive import flip_p
    a, b = np.asarray(own, float), np.asarray(labelled, float)
    A, B = a.sum(0), b.sum(0)
    q = (p or flip_p)(a[:, 0] - KEEP * b[:, 0])
    return dict(yes=bool(q <= .025 and A[1] <= MORE * B[1]), p_meals_above_nine_tenths=round(float(q), 4), meals=round(float(A[0] / B[0]), 3), starved=round(float(A[1] / B[1]), 3) if B[1] else None)


def says(own, labelled, unturned, p=None) -> dict:
    """Rule 1: his own eye keeps up with the labelled one, and the control (the same eye, memories not turned) does not. Rule 2: turning serves his own eye."""
    from experiments.ripe_page import over
    from experiments.stay_alive import flip_p
    p = p or flip_p
    one, control, two = keeps_up(own, labelled, p), keeps_up(unturned, labelled, p), over(own, unturned, p)
    behind = over(labelled, own, p)
    return dict(says="THE CONTROL DID NOT FAIL: NO YES" if control["yes"] else "HIS OWN EYE KEEPS UP" if one["yes"]
                else "HIS OWN EYE IS BEHIND" if behind["eats"] or behind["lives"] else "NOT SHOWN",
                own_against_labelled=one, control_against_labelled=control, labelled_over_own=behind, own_over_labelled=over(own, labelled, p),
                turning_serves_his_own_eye=bool(two["eats"] or two["lives"]), own_over_unturned=two)


LOGS = "/data/jack-logs/"
FILES = {"own eye": [("e4/1m/chains/*.json", "E41M-D")],
         "labelled eye": [("forge/r3/chains/*.json", "R3-BK1"), ("forge/r4/chains/*.json", "R4-BK1"), ("forge/r4/rerun/chains/*.json", "R4-BK1")]}


def runs(name) -> dict:
    """{seed: lives} of whole cells on the old learner (B + K1, memories not turned), at least 500,000 decisions."""
    out = {}
    for pattern, arm in FILES[name]:
        for f in sorted(glob.glob(LOGS + pattern)):
            for k, c in json.load(open(f))["cells"].items():
                a, _, s = k.rpartition("_s")
                if a == arm and c.get("rc") == 0 and not c.get("error") and c["decisions"] >= 500_000:
                    out[int(s)] = c["lives"]
    return out


def score(got, lo, hi):
    from experiments.stay_alive import meals, starved
    return np.array([(meals(x, lo, hi), starved(x, lo, hi)) for _, x in sorted(got.items()) if sum(v["decisions"] for v in x) >= hi])


def apart(a, b, draws=20_000):
    """Two groups of seeds, not paired: two-sided share of random regroupings whose means lie at least as far apart."""
    g, both, d = np.random.default_rng(0), np.r_[a, b], abs(a.mean() - b.mean())
    far = 0
    for _ in range(draws):
        x = g.permutation(both)
        far += abs(x[:len(a)].mean() - x[len(a):].mean()) >= d - 1e-12
    return (far + 1) / (draws + 1)


def look() -> list:
    a, b, out = runs("own eye"), runs("labelled eye"), []
    for lo, hi in ((0, 50_000), (50_000, 150_000), (150_000, 300_000), (250_000, 500_000), (500_000, 1_000_000)):
        x, y = score(a, lo, hi), score(b, lo, hi)
        out.append(dict(decisions=[lo, hi], seeds=[len(x), len(y)], **{k: dict(own=round(float(x[:, i].mean()), 2), labelled=round(float(y[:, i].mean()), 2), ratio=round(float(x[:, i].mean() / y[:, i].mean()), 2),
                        p=round(apart(x[:, i], y[:, i]), 4)) for i, k in enumerate(("meals_per_1k", "starved_per_100k"))}))
        print(json.dumps(out[-1]), flush=True)
    return out


TRUTHS = (((1, 1), (.55, 4)), ((1, 1.25), (.55, 4)), ((1.1, .9), (.55, 4)), ((.95, 1.1), (.55, 4)), ((.9, 1), (.55, 4)), ((.9, 1.25), (.55, 4)), ((.8, 1.5), (.55, 4)), ((1, 1), (.8, 1.5)), ((1, 1), (1, 1)))


def odds(sizes=(17, 12, 10), sims=2000) -> list:
    """Drawn from the seat's twenty runs on file; the factors of his own eye and of the control on (meals, starvations); not paired."""
    from experiments.forge.plate_job import seat
    pool, g, out = seat(), np.random.default_rng(0), []
    for n in sizes:
        flips = g.choice([-1., 1.], (4000, n))
        quick = lambda d: float((flips @ np.asarray(d) >= np.sum(d) - 1e-9).mean())
        draw = lambda k: pool[g.integers(0, len(pool), n)] * k
        for o, u in TRUTHS:
            hit = {}
            for _ in range(sims):
                v = says(draw(o), draw((1, 1)), draw(u), quick)
                for k in (v["says"], *(["turning serves"] if v["turning_serves_his_own_eye"] else [])):
                    hit[k] = hit.get(k, 0) + 1
            out.append(dict(seeds=n, own=o, unturned=u, **{k: round(c / sims, 3) for k, c in sorted(hit.items())}))
            print(json.dumps(out[-1]), flush=True)
    return out


if __name__ == "__main__":
    a = sys.argv[1:]
    if a == ["look"]:
        look()
    elif a[:1] == ["odds"]:
        odds(tuple(map(int, a[1:])) or (17, 12, 10))
    else:
        sys.exit(__doc__)
