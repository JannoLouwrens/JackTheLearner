"""J64 / FORGE F3: what does a climb in round 4 MEAN? Decides nothing, reads no entrant.

Round 4's draft rule is `climb()` alone: top third, strictly above the seat, its twin and plain
variation. This plays the REAL `climb()` on made-up rounds whose truth is known: arms drawn from the
seat holder's own ten scores at 500k (r4_base; no entrant's record is opened), one arm (P6) shifted
by a known gap. It prints how often a rule names an arm that is no better, how often it names the
one that is, and the cells it costs. Noise is unpaired: `pairing()` prints why.

    nice -n 19 python -m experiments.forge.r4_power [--sims 2000]
"""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import numpy as np

from experiments.forge import climb
from experiments.forge.metric import sustained_rate

SPEC = Path(__file__).parent / "rounds/r4/spec.json"
T, ALPHA, CELL_KH = 500_000, 0.05, 144 / 60     # the draft's own price a cell
BETTER = "P6"                                    # the arm that carries the planted gap
TWIN = 0.004


def seat_scores(length: int = T) -> list:
    from experiments.forge.r4_base import BASES, load, rows
    pat, seat, _ = BASES["bins16, d 0.75 (r3 M)"]
    return [sustained_rate(rows(c), length) for _, c in sorted(load(pat, seat).items())]


def draw(rng, pool, n, gap=0.0, widen=1.0):
    """n scores of an arm whose true mean is the seat's + gap. sqrt(k/(k-1)) undoes the
    shrinkage of resampling k points, so the noise has the sample sd (x `widen`)."""
    pool = np.asarray(pool, float)
    k, m = len(pool), pool.mean()
    dev = (rng.choice(pool, n) - m) * np.sqrt(k / (k - 1)) * widen
    return np.clip(m + gap + dev, 0.0, 1.0)


def perm_p(a, b, rng, n_perm=1000) -> float:
    """One-sided permutation p that a's mean is above b's."""
    x = np.concatenate([a, b])
    obs = x[:len(a)].sum()
    order = rng.random((n_perm, len(x))).argsort(axis=1)[:, :len(a)]
    return (1 + int((x[order].sum(axis=1) >= obs - 1e-12).sum())) / (1 + n_perm)


def round_spec(n_seeds: int) -> dict:
    s = copy.deepcopy(json.loads(SPEC.read_text()))
    s["rungs"]["S"]["seeds"] = list(range(n_seeds))
    return s


def new_arms(spec) -> list:
    return [c["id"] for c in spec["candidates"] if c["source"] != "control"]


def play(spec, scores: dict) -> list:
    """The real climb() on planted scores; plain variation may 'climb' but is never a winner."""
    h = spec["outcome"]["metric_sha256"]
    rows = [{"arm": a, "rung": "S", "seed": i, "score": float(v), "metric_sha256": h}
            for a, vs in scores.items() for i, v in enumerate(vs)]
    got = climb(spec, rows, "S", code_hash=h).climbers
    return [a for a in got if a in new_arms(spec)]


# rule name: (seeds in the round, test beside climb?, fresh seeds for a rerun of climbers + seat)
RULES = {
    "climb() alone, 10 seeds (the draft)": (10, False, 0),
    "climb() + test, 10 seeds": (10, True, 0),
    "climb() + test, 20 seeds": (20, True, 0),
    "climb() 10, then rerun 10 fresh, test": (10, False, 10),
    "climb() 10, then rerun 20 fresh, test": (10, False, 20),
}


def one(rule, spec, pool, gap, rng, widen=1.0):
    """-> (arms the rule names, cells it cost)."""
    n, test, fresh = RULES[rule]
    arms = [spec["baseline"], *[c["id"] for c in spec["candidates"]]]
    g = lambda a: gap if a == BETTER else 0.0  # noqa: E731
    sc = {a: draw(rng, pool, n, g(a), widen) for a in arms}
    sc[spec["twins"][0]] = np.full(n, TWIN)
    named, cells = play(spec, sc), n * len(sc)
    alpha = ALPHA / len(new_arms(spec))          # three arms could be the false one
    if test:
        named = [a for a in named if perm_p(sc[a], sc[spec["baseline"]], rng) <= alpha]
    if fresh and named:
        cells += fresh * (1 + len(named))
        base = draw(rng, pool, fresh, 0.0, widen)
        named = [a for a in named
                 if perm_p(draw(rng, pool, fresh, g(a), widen), base, rng) <= ALPHA / len(named)]
    return named, cells


def rates(rule, pool, gap, sims, seed=0, widen=1.0) -> dict:
    rng, spec = np.random.default_rng(seed), round_spec(RULES[rule][0])
    wrong = right = cells = 0
    for _ in range(sims):
        named, c = one(rule, spec, pool, gap, rng, widen)
        wrong += any(gap == 0 or a != BETTER for a in named)
        right += gap > 0 and BETTER in named
        cells += c
    return {"wrong": wrong / sims, "right": right / sims, "cells": cells / sims}


def pairing() -> str:
    """Do two arms on one seed share their luck? r3's rung M, already read and on the board."""
    from experiments.forge import r3_read as R
    named = {f"{a}_s{s}" for a in R.ARM_ID for s in range(1461, 1471)}
    files = sorted(Path("/data/jack-logs/forge/r3/chains").glob("r3_s*.json"))
    rows, _, _ = R.rows_from(files, named, "M", 1_000_000, "x")
    by = {}
    for r in rows:
        by.setdefault(r["arm"], {})[r["seed"]] = r["score"]
    b = by["B+K1"]
    return ", ".join(f"{a} {np.corrcoef([b[s] for s in sorted(b)], [v[s] for s in sorted(b)])[0, 1]:+.2f}"
                     for a, v in sorted(by.items()) if a not in ("B+K1", "B+K1-lr0"))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--sims", type=int, default=2000)
    sims = ap.parse_args(argv).sims
    pool = seat_scores()
    print(f"seat holder at {T}: n {len(pool)}, mean {np.mean(pool):.3f}, sd {np.std(pool, ddof=1):.3f}")
    print("same-seed correlation with the seat, r3 rung M:", pairing())
    for widen in (1.0, 1.5):
        gaps = (0.06, 0.12, 0.18, 0.24) if widen == 1.0 else (0.12, 0.18)
        print(f"\nnoise x{widen} | sims {sims} | names a no-better arm when all are equal | "
              f"names the better arm at gap {gaps} | kernel-h (all equal / gap 0.18)")
        for rule in RULES:
            null = rates(rule, pool, 0.0, sims, 1, widen)
            hit = {g: rates(rule, pool, g, sims, 2, widen) for g in gaps}
            print(f"{rule} | {null['wrong']:.3f} | "
                  + " ".join(f"{hit[g]['right']:.2f}" for g in gaps)
                  + f" | {null['cells'] * CELL_KH:.0f} / {hit[0.18]['cells'] * CELL_KH:.0f}")


if __name__ == "__main__":
    main()
