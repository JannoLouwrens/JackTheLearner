"""eye_race_read — the ONE reader of `docs/research/prereg/eye_race.md` (J38).

Reads the rule lines 1-5 of the prereg in their written order, once:
  1. VOID       a cell missing/not whole, or relocations != meal steps by the
                living body (`meal_steps_alive`) in a cell — DRAFT reading of
                the prereg's "relocation count != its meal count", see below
  2. NOT JUDGED (ruler)   F-blind mean late rate >= 0.5 x H-bins16 mean (3201-3205)
  3. NOT JUDGED (budget)  H-bins16 > F-blind on < 4 of 5 shared seeds,
                          or H-bins16 mean < 2 x F-blind mean
  4. NOT SHOWN (width)    C-hind beats T-randlit on < 4 of 5 shared seeds
  5. primary    C-hind vs H-bins16, two-sided unpaired permutation test on the
                difference of means, alpha 0.05, 100,000 resamples, seed fixed
                -> HINDSIGHT_TAKES_SEAT / BINS16_HOLDS_TABLE_HURTS / NOT_DISTINGUISHED
T-noext is printed beside and decides nothing.

Refuses (never judges): an unfrozen prereg; a seed outside 3201-3220; a twin
or floor cell outside 3201-3205; a missing cell; main arms with unequal seed
sets. A cell file is `er_<arm>_s<seed>.json` with keys
`late_rate` (meals / 1,000 decisions over decisions >= 250,000),
`meals`, `relocations`, `meal_steps_alive`, `complete` (bool), written by
`j24_chain.er_cell` (`j24_launch --variant race export`).

Why meal STEPS by the LIVING body (12-03, before any freeze): the world
relocates once per decision in which he ate and did not die
(`jack_env.step`). Two foods eaten in one decision are 2 meals, 1
relocation; a meal on the decision he dies is followed by rebirth, not a
relocation. Comparing raw meals would VOID the race on either event, a
clause firing on the world's legal behaviour. The prereg's OPEN 7 carries
this for the sitting; a record without `meal_steps_alive` falls back to
`meals` (the literal clause).

Built on synthetic cells only. Nothing here has read a real race cell.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

PREREG = Path(__file__).resolve().parents[1] / "docs/research/prereg/eye_race.md"
MAIN = ("H-bins16", "C-hind")
SHARED = ("T-randlit", "T-noext", "F-blind")
ALL_SEEDS = tuple(range(3201, 3221))
SHARED_SEEDS = tuple(range(3201, 3206))
ALPHA = 0.05
N_RESAMPLES = 100_000
PERM_SEED = 3201


class Refused(Exception):
    pass


def prereg_frozen(path: Path = PREREG) -> bool:
    for line in path.read_text().splitlines():
        if line.startswith("**STATUS:"):
            return line.startswith("**STATUS: FROZEN")
    return False


def _check_shape(cells: dict) -> list[int]:
    """cells: {arm: {seed: cell}}. Returns the main seed list or raises Refused."""
    for arm in MAIN + SHARED:
        if arm not in cells or not cells[arm]:
            raise Refused(f"arm {arm} has no cells")
    extra = set(cells) - set(MAIN + SHARED)
    if extra:
        raise Refused(f"unknown arms {sorted(extra)}")
    main_seeds = sorted(cells["H-bins16"])
    if sorted(cells["C-hind"]) != main_seeds:
        raise Refused("main arms do not share one seed set")
    for s in main_seeds:
        if s not in ALL_SEEDS:
            raise Refused(f"seed {s} outside 3201-3220")
    if not set(SHARED_SEEDS) <= set(main_seeds):
        raise Refused("main arms must include the shared seeds 3201-3205")
    for arm in SHARED:
        got = sorted(cells[arm])
        for s in got:
            if s not in SHARED_SEEDS:
                raise Refused(f"{arm} seed {s} outside 3201-3205")
        if got != list(SHARED_SEEDS):
            raise Refused(f"{arm} missing cells: has {got}")
    return main_seeds


def _perm_p(a: list[float], b: list[float]) -> float:
    from scipy.stats import permutation_test

    res = permutation_test(
        (np.asarray(a, float), np.asarray(b, float)),
        lambda x, y: np.mean(x) - np.mean(y),
        permutation_type="independent", alternative="two-sided",
        n_resamples=N_RESAMPLES, random_state=PERM_SEED)
    return float(res.pvalue)


def judge(cells: dict) -> dict:
    """The rule, lines 1-5 in order. Pure: no files, no freeze check."""
    main_seeds = _check_shape(cells)
    rate = {arm: {s: float(c["late_rate"]) for s, c in cells[arm].items()} for arm in cells}
    beside = {"T-noext_mean": float(np.mean(list(rate["T-noext"].values())))}
    out = {"main_seeds": main_seeds, "beside": beside,
           "means": {a: float(np.mean(list(rate[a].values()))) for a in rate}}
    # 1. VOID
    bad = [f"{a}/s{s}" for a in cells for s, c in cells[a].items()
           if not c.get("complete")
           or int(c["relocations"]) != int(c.get("meal_steps_alive", c["meals"]))]
    if bad:
        return {**out, "verdict": "VOID", "line": 1, "why": f"not whole / relocations != living meal steps: {bad}"}
    H = [rate["H-bins16"][s] for s in SHARED_SEEDS]
    F = [rate["F-blind"][s] for s in SHARED_SEEDS]
    C5 = [rate["C-hind"][s] for s in SHARED_SEEDS]
    R = [rate["T-randlit"][s] for s in SHARED_SEEDS]
    mH, mF = float(np.mean(H)), float(np.mean(F))
    # 2. ruler broken
    if mF >= 0.5 * mH:
        return {**out, "verdict": "NOT_JUDGED_RULER", "line": 2,
                "why": f"F-blind mean {mF:.3f} >= 0.5 x H-bins16 mean {mH:.3f} on 3201-3205"}
    # 3. learnability
    above = sum(h > f for h, f in zip(H, F))
    if above < 4 or mH < 2 * mF:
        return {**out, "verdict": "NOT_JUDGED_BUDGET", "line": 3,
                "why": f"H-bins16 above F-blind on {above}/5, mean {mH:.3f} vs 2 x {mF:.3f}"}
    # 4. twin gate
    beats = sum(c > r for c, r in zip(C5, R))
    if beats < 4:
        return {**out, "verdict": "NOT_SHOWN_WIDTH", "line": 4,
                "why": f"C-hind beat T-randlit on {beats}/5 shared seeds"}
    # 5. primary
    a = [rate["C-hind"][s] for s in main_seeds]
    b = [rate["H-bins16"][s] for s in main_seeds]
    p = _perm_p(a, b)
    diff = float(np.mean(a) - np.mean(b))
    if p < ALPHA and diff > 0:
        v = "HINDSIGHT_TAKES_SEAT"
    elif p < ALPHA and diff < 0:
        v = "BINS16_HOLDS_TABLE_HURTS"
    else:
        v = "NOT_DISTINGUISHED"
    return {**out, "verdict": v, "line": 5, "p": p, "diff": diff, "n": len(a),
            "why": f"C-hind - H-bins16 = {diff:+.3f}, p {p:.4f} (alpha {ALPHA})"}


def load(raw_dir: Path) -> dict:
    cells: dict = {}
    for f in sorted(Path(raw_dir).glob("er_*_s*.json")):
        stem = f.stem[3:]
        arm, _, seed = stem.rpartition("_s")
        cells.setdefault(arm, {})[int(seed)] = json.loads(f.read_text())
    return cells


def read(raw_dir: Path, prereg: Path = PREREG) -> dict:
    if not prereg_frozen(prereg):
        raise Refused("prereg eye_race.md is not FROZEN: nothing is judged")
    return judge(load(raw_dir))


if __name__ == "__main__":
    try:
        print(json.dumps(read(Path(sys.argv[1])), indent=1))
    except Refused as e:
        print(f"REFUSED: {e}")
        sys.exit(2)
