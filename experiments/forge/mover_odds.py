"""Sizing only (J75's branch: his mover alone is owed a page on the new seat). Flies nothing, judges nothing: runs already read, drawn again with replacement.
  python -m experiments.forge.mover_odds        by age, seat against the mover alone; then the odds of ripe_page.judge at 17 and 20 seeds
  python -m experiments.forge.mover_odds draft  the odds of prereg/two_ways_seat.md's rule
Seat = r5_turned's T, 1481-1500; movers = page ways' A, O, F, S, 1761-1780. Other seeds and other births (ways is born_free), so a hint about size, not a comparison."""
from __future__ import annotations

import json

import numpy as np

from experiments import ripe_page as P
from experiments.forge.plate_job import load, seat
from experiments.forge.r5_turned import OUT as AT, UNITS as SIX
from experiments.stay_alive import meals, starved

T = 300_000


def main(sims=1000):
    ways = load("ways")
    runs = {a: [r["lives"] for (b, _), r in sorted(ways.items()) if b == a] for a in "SOFA"}
    runs["seat"] = [c["lives"] for u in SIX for k, c in sorted(json.loads((AT / f"r5_turned_{u}.json").read_text())["cells"].items()) if k.startswith("T|")]
    assert all(len(v) == 20 for v in runs.values()), {k: len(v) for k, v in runs.items()}
    for a, rs in runs.items():
        print(a, "by 50k: meals per 1k", [round(float(np.mean([meals(x, t, t + 50_000) for x in rs])), 2) for t in range(0, T, 50_000)],
              "| starvations per 100k", [round(float(np.mean([starved(x, t, t + 50_000) for x in rs])), 2) for t in range(0, T, 50_000)], flush=True)
    N = {a: np.array([(meals(x, P.LATE, T), starved(x, P.LATE, T)) for x in rs]) for a, rs in runs.items()}
    base, g = seat(), np.random.default_rng(0)
    assert np.allclose(sorted(base[:, 0]), sorted(N["seat"][:, 0]))
    lift = lambda a: N[a].mean(0) / N["S"].mean(0)             # what the mover did to the old seat, as factors
    cases = {"mover alone over seat, twin alone like page ways' F": (N["A"], (1, 1), N["F"], (1, 1)),
             "mover alone over seat, twin alone as good": (N["A"], (1, 1), N["A"], (1, 1)),
             "seat + mover 1.2/.5, wrong mover 1/1": (base, (1.2, .5), base, (1, 1)),
             "seat + mover 1.2/.5, wrong mover 1/.7": (base, (1.2, .5), base, (1, .7)),
             "seat + mover 1/.3, wrong mover 1/.7": (base, (1, .3), base, (1, .7)),
             "seat + mover AS ON THE OLD SEAT, wrong mover too": (base, lift("O"), base, lift("F")),
             "nothing at all": (base, (1, 1), base, (1, 1))}
    for n in (17, 20):
        flips = g.choice([-1., 1.], (4000, n))
        quick = lambda d: float((flips @ np.asarray(d) >= np.sum(d) - 1e-9).mean())
        draw = lambda pool, k=(1, 1): pool[g.integers(0, len(pool), n)] * np.asarray(k)
        for name, (x, kx, w, kw) in cases.items():
            hit = dict(yes=0, beats_seat=0, seat_beats_it=0, twin_beats_seat=0)
            for _ in range(sims):
                today = draw(base)
                v, back = (lambda a, b: (P.judge(a, today, b, n, quick), P.over(today, a, quick)))(draw(x, kx), draw(w, kw))
                hit["yes"] += v["says"].startswith(("EATS", "LIVES"))
                for k, r in (("beats_seat", v["over_today"]), ("seat_beats_it", back), ("twin_beats_seat", v["twin_over_today"])):
                    hit[k] += bool(r["eats"] or r["lives"])
            print(n, "seeds |", name, {k: round(c / sims, 3) for k, c in hit.items()}, flush=True)


def helps(x, today, wrong, blank, p) -> tuple:
    """The DRAFT rule of prereg/two_ways_seat.md. (1) a second way he taught himself helps: G over T and over N on the same number, N not shown over T. (2), asked only after (1): the choice adds, G over W."""
    v = P.judge(x, today, blank, len(x), p)
    if v["twin_over_today"]["eats"] or v["twin_over_today"]["lives"]:
        return "control did not fail", False
    if not v["says"].startswith(("EATS", "LIVES")):
        return "no yes", False
    w = P.over(x, wrong, p)
    return "yes", bool(w["eats"] or w["lives"])


def draft(sims=1000):
    """G seat + mover, W seat + mover that chooses wrongly, N seat + a mover taught nothing true; factors on the seat's (meals, starvations)."""
    base, g = seat(), np.random.default_rng(0)
    cases = [((1, 1), (1, 1), (1, 1)), ((1, 1), (1, 1), (.9, 1.3)), ((1.04, .3), (1, .7), (1, 1)), ((1.04, .3), (1, .7), (.9, 1.3)), ((1.04, .3), (1.04, .3), (1, 1)), ((1.04, .5), (1, .7), (1, 1)),
             ((1.1, .5), (1, .7), (1, 1)), ((1.2, .5), (1.1, .7), (1, 1)), ((1.04, .3), (1, .7), (1, .6)), ((.96, .3), (.9, .7), (1, 1))]
    for n in (17, 20):
        flips = g.choice([-1., 1.], (4000, n))
        quick = lambda d: float((flips @ np.asarray(d) >= np.sum(d) - 1e-9).mean())
        draw = lambda k: base[g.integers(0, 20, n)] * np.asarray(k)
        for G, W, Z in cases:
            got = [helps(draw(G), draw((1, 1)), draw(W), draw(Z), quick) for _ in range(sims)]
            print(n, f"seeds | G {G} W {W} N {Z}:", {k: round(sum(a == k for a, _ in got) / sims, 3) for k in ("yes", "no yes", "control did not fail")}, "and the choice adds", round(sum(b for _, b in got) / sims, 3), flush=True)


if __name__ == "__main__":
    import sys
    draft() if sys.argv[1:] == ["draft"] else main()
