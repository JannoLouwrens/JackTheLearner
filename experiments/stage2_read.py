"""stage2_read — the ONE reader of stage 2's eating race (J31 (3)).

`docs/research/prereg/stage2_a_vs_b.md` is a DRAFT (ruling 168: built before
the freeze, moves no term). This reads the "Primary outcome and test" and
the eating lines of the "Decision table" in their written order, with the
lane's PROPOSED DEFAULTS for the OPEN lines (S1, S9; look sizes and test
form below). Every default is named; a sitting that rules otherwise changes
the constant here, not the data.

Reading order (one look, once):
  0. REFUSE    an unfrozen prereg; a look already read; a seed outside
               3001-3021 (S9); a missing run (main arms need every seed of
               the look; floor arms their own list); a run not whole.
  1. VOID      any floor arm "eats" in more than one run in total
               (Decision table: "Any floor arm succeeds more than once").
  2. bar       θ_late = 2 x the F-blind floor's mean late meals a life,
               computed from the floor BEFORE any main arm is touched
               (S1 default; J32's bar shape).
               A run EATS iff its late meals a life > θ_late.
  3. FUTILE    look 1 only: <= 1 run eats in A AND <= 1 in B
               -> "not learnable to the end at this budget".
  4. primary   A vs B on per-run late meals a life, two-sided unpaired
               permutation test on the difference of means, alpha 0.025
               a look, 100,000 resamples, seed fixed.
     -> A_AHEAD / B_AHEAD / NOT_DISTINGUISHED; if neither arm has an eating
        run: NEITHER_EATS ("on this world, at this budget, as configured").
  Beside (decide nothing here): B-mem vs B the same test; Boschloo on
  eating-run counts A vs B; per-arm eats k/n; REACHED_AND_LOST runs (best
  window over θ, late half not) — named, counted as NOT eating.

Ruling 137: this is the eating race ONLY. The verdict on the seat reads it
beside the battery's memory/delayed rows and the dark-eye condition in the
same report; this reader never seats a brain (`seat` is always None).

Defaults to rule at the freeze (each changes a constant, not the data):
  LOOK_SEEDS  look 1 = first 10 seeds (floor(21/2)), look 2 = all 21.
  TEST        permutation on the per-run value (the draft's OPEN also names
              "Boschloo on runs that eat" — printed beside).
  FLOOR_SEEDS F-blind on 3001-3005 (5 runs, J32's twin count).
If A misses gate 2 (J37), A's cells are absent: `main_arms` then has no A
and the reader refuses — stage 2's shape without A is a sitting's line.

A run with no finished life starting >= 500,000 (one life outlived the whole
late half) has no late value: REFUSED, OPEN S21 (the draft), never invented.

Cell file `s2_<arm>_s<seed>.json` (written by `j24_launch --variant stage2
export`, `j24_chain.s2_cell`): keys `late_meals_per_life` (meals a
life over lives STARTING at decision >= 500,000), `late_lives` (int),
`best_window_meals_per_life` (beside), `complete` (bool).
Built on synthetic cells only. Nothing here has read a real stage-2 run.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

PREREG = Path(__file__).resolve().parents[1] / "docs/research/prereg/stage2_a_vs_b.md"
READS = Path("/data/jack-logs/stage2/reads.jsonl")
MAIN = ("A", "B")
BESIDE = ("B-mem",)
FLOOR = ("F-blind",)
ALL_SEEDS = tuple(range(3001, 3022))
LOOK_SEEDS = {1: ALL_SEEDS[:10], 2: ALL_SEEDS}
FLOOR_SEEDS = tuple(range(3001, 3006))
ALPHA = 0.025
N_RESAMPLES = 100_000
PERM_SEED = 3001
BAR_MULT = 2.0


class Refused(Exception):
    pass


def prereg_frozen(path: Path = PREREG) -> bool:
    for line in path.read_text().splitlines():
        if line.startswith("**STATUS:"):
            return line.startswith("**STATUS: FROZEN")
    return False


def _check(cells: dict, look: int) -> tuple[int, ...]:
    if look not in LOOK_SEEDS:
        raise Refused(f"look {look} is not 1 or 2")
    for arm, runs in cells.items():
        if arm not in MAIN + BESIDE + FLOOR:
            raise Refused(f"unknown arm {arm}")
        off = sorted(s for s in runs if s not in ALL_SEEDS)
        if off:
            raise Refused(f"{arm}: seeds outside 3001-3021: {off}")
    seeds = LOOK_SEEDS[look]
    for arm in MAIN:
        if arm not in cells:
            raise Refused(f"main arm {arm} absent (A not cleared? a sitting's line)")
    for arm in MAIN + tuple(a for a in BESIDE if a in cells):
        miss = [s for s in seeds if s not in cells[arm]]
        if miss:
            raise Refused(f"{arm}: missing runs {miss} for look {look}")
    for arm in FLOOR:
        miss = [s for s in FLOOR_SEEDS if s not in cells.get(arm, {})]
        if miss:
            raise Refused(f"floor {arm}: missing runs {miss}")
    for arm, runs in cells.items():
        use = FLOOR_SEEDS if arm in FLOOR else seeds
        bad = [s for s in use if s in runs and not runs[s].get("complete")]
        if bad:
            raise Refused(f"{arm}: runs not whole {bad}")
        nolate = [s for s in use if s in runs
                  and not np.isfinite(float(runs[s].get("late_meals_per_life", float("nan"))))]
        if nolate:   # OPEN S21: a life spanning the whole late half has no late value
            raise Refused(f"{arm}: no finished life starts in the late half {nolate} "
                          f"(OPEN S21 — a sitting rules how such a run reads; never invented)")
    return seeds


def _perm_p(a, b) -> float:
    from scipy.stats import permutation_test

    res = permutation_test(
        (np.asarray(a, float), np.asarray(b, float)),
        lambda x, y: np.mean(x) - np.mean(y),
        permutation_type="independent", alternative="two-sided",
        n_resamples=N_RESAMPLES, random_state=PERM_SEED)
    return float(res.pvalue)


def _boschloo_p(ka: int, na: int, kb: int, nb: int) -> float:
    from scipy.stats import boschloo_exact

    return float(boschloo_exact([[ka, kb], [na - ka, nb - kb]]).pvalue)


def judge(cells: dict, look: int) -> dict:
    """The reading order above. Pure: no files, no freeze check."""
    seeds = _check(cells, look)
    val = lambda arm, ss: [float(cells[arm][s]["late_meals_per_life"]) for s in ss]
    # 2 (computed first, from the floor only): the bar
    floor_vals = {a: val(a, FLOOR_SEEDS) for a in FLOOR}
    theta = BAR_MULT * float(np.mean(floor_vals["F-blind"]))
    out: dict = {"look": look, "n": len(seeds), "theta_late": theta, "seat": None}
    # 1. VOID: a floor arm eating more than once
    floor_eats = sum(v > theta for vs in floor_vals.values() for v in vs)
    out["floor_eats"] = floor_eats
    if floor_eats > 1:
        return {**out, "verdict": "VOID", "line": 1,
                "why": f"floor runs eating {floor_eats} > 1 at θ {theta:.3f}"}
    arms = MAIN + tuple(a for a in BESIDE if a in cells)
    v = {a: val(a, seeds) for a in arms}
    eats = {a: sum(x > theta for x in v[a]) for a in arms}
    lost = {a: [s for s in seeds
                if float(cells[a][s].get("best_window_meals_per_life", 0)) > theta
                and float(cells[a][s]["late_meals_per_life"]) <= theta] for a in arms}
    out.update(eats={a: f"{eats[a]}/{len(seeds)}" for a in arms},
               means={a: float(np.mean(v[a])) for a in arms},
               reached_and_lost={a: lost[a] for a in arms if lost[a]})
    n = len(seeds)
    out["beside"] = {"boschloo_eats_A_vs_B": _boschloo_p(eats["A"], n, eats["B"], n)}
    if "B-mem" in v:
        out["beside"]["perm_Bmem_vs_B"] = _perm_p(v["B-mem"], v["B"])
    # 3. futility at look 1
    if look == 1 and eats["A"] <= 1 and eats["B"] <= 1:
        return {**out, "verdict": "FUTILE", "line": 3,
                "why": "<= 1 run eats in its late half in both A and B: not learnable to the end at this budget"}
    if eats["A"] == 0 and eats["B"] == 0:
        return {**out, "verdict": "NEITHER_EATS", "line": 4,
                "why": "no run of A or B eats: on this world, at this budget, as configured"}
    # 4. primary
    p = _perm_p(v["A"], v["B"])
    diff = float(np.mean(v["A"]) - np.mean(v["B"]))
    verdict = ("A_AHEAD" if diff > 0 else "B_AHEAD") if p < ALPHA else "NOT_DISTINGUISHED"
    return {**out, "verdict": verdict, "line": 4, "p": p, "diff": diff,
            "why": f"A - B late meals/life {diff:+.3f}, p {p:.4f} (alpha {ALPHA} a look)"}


def load(raw_dir: Path) -> dict:
    cells: dict = {}
    for f in sorted(Path(raw_dir).glob("s2_*_s*.json")):
        arm, _, seed = f.stem[3:].rpartition("_s")
        cells.setdefault(arm, {})[int(seed)] = json.loads(f.read_text())
    return cells


def read(raw_dir: Path, look: int, prereg: Path = PREREG, reads: Path = READS) -> dict:
    if not prereg_frozen(prereg):
        raise Refused("prereg stage2_a_vs_b.md is not FROZEN: nothing is judged")
    if reads.exists():
        for line in reads.read_text().splitlines():
            if line.strip() and json.loads(line).get("look") == look:
                raise Refused(f"look {look} was already read: {reads}")
    res = judge(load(raw_dir), look)
    reads.parent.mkdir(parents=True, exist_ok=True)
    with reads.open("a") as fh:
        fh.write(json.dumps(res) + "\n")
    return res


if __name__ == "__main__":
    try:
        print(json.dumps(read(Path(sys.argv[1]), int(sys.argv[2])), indent=1))
    except (Refused, IndexError, ValueError) as e:
        print(f"REFUSED: {e}  (usage: stage2_read RAW_DIR LOOK)")
        sys.exit(2)
