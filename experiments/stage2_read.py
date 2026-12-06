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
  A_LOOK_SEEDS A's seeds a look; default = LOOK_SEEDS (n 21 a arm, S2). A
              sitting that cuts A's n (S2: 21 A lives ~ 13 quota-weeks) sets
              this AND must set PRIMARY_TEST = "welch". The reader REFUSES
              unequal n under any other test.
  PRIMARY_TEST "perm" (draft) | "welch" (Welch t, scipy ttest_ind
              equal_var=False) | "welch_perm" (permutation of the Welch t;
              equal n only). Known-answer check, `python -m
              experiments.stage2_read --typeI 2000` (12-06, normal values,
              true null, alpha 0.025, 2000 sims x 999 perms):
                n 21 v 21 sd 1:1  perm 0.025  welch_perm 0.025  welch 0.024
                n 21 v 21 sd 3:1  perm 0.031  welch_perm 0.031  welch 0.032
                n 10 v 21 sd 3:1  perm 0.086  welch_perm 0.057  welch 0.025
                n  5 v 21 sd 3:1  perm 0.152  welch_perm 0.099  welch 0.029
              PUBLISHED_PRIORS §8 offered "Welch t, or permutation of the
              Welch statistic" as equals; measured, only the first holds at
              unequal n (studentized permutation is valid only
              asymptotically, Chung & Romano 2013). Normal values only:
              skewed meal counts are not checked here (Colas 2022: ~0.07 at
              0.05 for skewed + unequal sd).
If A misses gate 2 (J37), A's cells are absent: `main_arms` then has no A
and the reader refuses — stage 2's shape without A is a sitting's line.

A run with no finished life starting >= 500,000 (one life outlived the whole
late half) has no late value: REFUSED, OPEN S21 (the draft), never invented.

Cell file `s2_<arm>_s<seed>.json` (written by `j24_launch --variant stage2
export`, `j24_chain.s2_cell`): keys `late_meals_per_life` (meals a
life over lives STARTING at decision >= 500,000), `late_lives` (int),
`best_window_meals_per_life` (beside), `complete` (bool).
B's half alone (J31 Read, before A's arm exists): `python -m
experiments.stage2_read --b-half RAW_DIR LOOK` — the same checks and bar,
B's eats k/n and per-run values, no test, no brain named; written once a
look to `reads_b_half.jsonl`, never to READS (the A-vs-B look stays unread).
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
A_LOOK_SEEDS = LOOK_SEEDS          # S2 default: A runs B's seeds (n 21)
PRIMARY_TEST = "perm"              # "perm" | "welch_perm" (RESEARCH §8)


class Refused(Exception):
    pass


def prereg_frozen(path: Path = PREREG) -> bool:
    for line in path.read_text().splitlines():
        if line.startswith("**STATUS:"):
            return line.startswith("**STATUS: FROZEN")
    return False


def _check(cells: dict, look: int, main: tuple = MAIN) -> tuple[int, ...]:
    if look not in LOOK_SEEDS:
        raise Refused(f"look {look} is not 1 or 2")
    for arm, runs in cells.items():
        if arm not in MAIN + BESIDE + FLOOR:
            raise Refused(f"unknown arm {arm}")
        off = sorted(s for s in runs if s not in ALL_SEEDS)
        if off:
            raise Refused(f"{arm}: seeds outside 3001-3021: {off}")
    seeds = LOOK_SEEDS[look]
    a_seeds = A_LOOK_SEEDS[look]
    if PRIMARY_TEST not in ("perm", "welch_perm", "welch"):
        raise Refused(f"unknown PRIMARY_TEST {PRIMARY_TEST}")
    if "A" in main and len(a_seeds) != len(seeds) and PRIMARY_TEST != "welch":
        raise Refused(f"A has n {len(a_seeds)} vs B's {len(seeds)} at look {look}: "
                      f"{PRIMARY_TEST} is not valid at unequal n (type I 0.10-0.15 at "
                      f"nominal 0.025, 5 v 21 sd 3:1; --typeI) — freeze PRIMARY_TEST='welch'")
    for arm in main:
        if arm not in cells:
            raise Refused(f"main arm {arm} absent (A not cleared? a sitting's line)")
    for arm in main + tuple(a for a in BESIDE if a in cells):
        need = a_seeds if arm == "A" else seeds
        miss = [s for s in need if s not in cells[arm]]
        if miss:
            raise Refused(f"{arm}: missing runs {miss} for look {look}")
    for arm in FLOOR:
        miss = [s for s in FLOOR_SEEDS if s not in cells.get(arm, {})]
        if miss:
            raise Refused(f"floor {arm}: missing runs {miss}")
    for arm, runs in cells.items():
        use = FLOOR_SEEDS if arm in FLOOR else a_seeds if arm == "A" else seeds
        bad = [s for s in use if s in runs and not runs[s].get("complete")]
        if bad:
            raise Refused(f"{arm}: runs not whole {bad}")
        nolate = [s for s in use if s in runs
                  and not np.isfinite(float(runs[s].get("late_meals_per_life", float("nan"))))]
        if nolate:   # OPEN S21: a life spanning the whole late half has no late value
            raise Refused(f"{arm}: no finished life starts in the late half {nolate} "
                          f"(OPEN S21 — a sitting rules how such a run reads; never invented)")
    return seeds


def _diff(x, y, axis=-1):
    return np.mean(x, axis=axis) - np.mean(y, axis=axis)


def _welch_t(x, y, axis=-1):
    se = np.sqrt(np.var(x, axis=axis, ddof=1) / x.shape[axis]
                 + np.var(y, axis=axis, ddof=1) / y.shape[axis])
    return _diff(x, y, axis) / np.maximum(se, 1e-12)


def _perm_p(a, b, test: str | None = None, n_resamples: int | None = None,
            seed: int = PERM_SEED) -> float:
    from scipy.stats import permutation_test, ttest_ind

    if (test or PRIMARY_TEST) == "welch":
        return float(ttest_ind(np.asarray(a, float), np.asarray(b, float),
                               equal_var=False).pvalue)
    stat = _welch_t if (test or PRIMARY_TEST) == "welch_perm" else _diff
    res = permutation_test(
        (np.asarray(a, float), np.asarray(b, float)), stat, vectorized=True,
        permutation_type="independent", alternative="two-sided",
        n_resamples=n_resamples or N_RESAMPLES, random_state=seed)
    return float(res.pvalue)


def _boschloo_p(ka: int, na: int, kb: int, nb: int) -> float:
    from scipy.stats import boschloo_exact

    return float(boschloo_exact([[ka, kb], [na - ka, nb - kb]]).pvalue)


def _bar(cells: dict) -> tuple[float, int]:
    """θ_late from the floor only (S1), and how many floor runs clear it.
    One function for the full read and B's half, so the bar cannot drift."""
    floor_vals = [float(cells[a][s]["late_meals_per_life"]) for a in FLOOR for s in FLOOR_SEEDS]
    theta = BAR_MULT * float(np.mean([float(cells["F-blind"][s]["late_meals_per_life"])
                                      for s in FLOOR_SEEDS]))
    return theta, int(sum(v > theta for v in floor_vals))


def judge_b_half(cells: dict, look: int) -> dict:
    """B's half (J31 Read; prereg "What B's half can and cannot say alone"):
    the floor's bar, the VOID line, B's per-run late meals, eats k/n and
    reached-and-lost — the SAME checks and bar as `judge`. No A-vs-B test
    runs, no alpha is spent, no brain is named; A's and B-mem's cells are
    ignored (their arms are not frozen). Pure."""
    seeds = _check({a: r for a, r in cells.items() if a in ("B",) + FLOOR}, look, main=("B",))
    theta, floor_eats = _bar(cells)
    vals = {s: float(cells["B"][s]["late_meals_per_life"]) for s in seeds}
    out = {"half": "B", "look": look, "n": len(seeds), "theta_late": theta,
           "floor_eats": floor_eats, "seat": None, "test": None}
    if floor_eats > 1:
        return {**out, "verdict": "VOID", "line": 1,
                "why": f"floor runs eating {floor_eats} > 1 at θ {theta:.3f}"}
    eats = [s for s in seeds if vals[s] > theta]
    lost = [s for s in seeds if s not in eats
            and float(cells["B"][s].get("best_window_meals_per_life", 0)) > theta]
    return {**out, "verdict": "B_HALF", "line": None, "per_run": vals,
            "eats": f"{len(eats)}/{len(seeds)}", "eating_runs": eats,
            "mean": float(np.mean(list(vals.values()))), "reached_and_lost": lost,
            "why": f"B: {len(eats)}/{len(seeds)} runs over θ_late {theta:.3f} "
                   f"(2 x F-blind's mean); names no brain"}


def read_b_half(raw_dir: Path, look: int, prereg: Path = PREREG, reads: Path = None) -> dict:
    """B's half ONCE a look, into its own file — never `READS`, so the A-vs-B
    look stays unread."""
    reads = reads or READS.with_name("reads_b_half.jsonl")
    if not prereg_frozen(prereg):
        raise Refused("prereg stage2_a_vs_b.md is not FROZEN: nothing is judged")
    if reads.exists():
        for line in reads.read_text().splitlines():
            if line.strip() and json.loads(line).get("look") == look:
                raise Refused(f"B's half at look {look} was already read: {reads}")
    res = judge_b_half(load(raw_dir), look)
    reads.parent.mkdir(parents=True, exist_ok=True)
    with reads.open("a") as fh:
        fh.write(json.dumps(res) + "\n")
    return res


def judge(cells: dict, look: int) -> dict:
    """The reading order above. Pure: no files, no freeze check."""
    seeds = _check(cells, look)
    a_seeds = A_LOOK_SEEDS[look]
    ss_of = lambda arm: a_seeds if arm == "A" else seeds
    val = lambda arm, ss: [float(cells[arm][s]["late_meals_per_life"]) for s in ss]
    # 2 (computed first, from the floor only): the bar
    theta, floor_eats = _bar(cells)
    out: dict = {"look": look, "n": len(seeds), "n_A": len(a_seeds), "test": PRIMARY_TEST,
                 "theta_late": theta, "seat": None}
    # 1. VOID: a floor arm eating more than once
    out["floor_eats"] = floor_eats
    if floor_eats > 1:
        return {**out, "verdict": "VOID", "line": 1,
                "why": f"floor runs eating {floor_eats} > 1 at θ {theta:.3f}"}
    arms = MAIN + tuple(a for a in BESIDE if a in cells)
    v = {a: val(a, ss_of(a)) for a in arms}
    eats = {a: sum(x > theta for x in v[a]) for a in arms}
    lost = {a: [s for s in ss_of(a)
                if float(cells[a][s].get("best_window_meals_per_life", 0)) > theta
                and float(cells[a][s]["late_meals_per_life"]) <= theta] for a in arms}
    out.update(eats={a: f"{eats[a]}/{len(ss_of(a))}" for a in arms},
               means={a: float(np.mean(v[a])) for a in arms},
               reached_and_lost={a: lost[a] for a in arms if lost[a]})
    out["beside"] = {"boschloo_eats_A_vs_B": _boschloo_p(eats["A"], len(a_seeds),
                                                          eats["B"], len(seeds))}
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


def type_i(n_a: int, n_b: int, sd_ratio: float, test: str, sims: int = 2000,
           n_resamples: int = 999, seed: int = 0) -> float:
    """Known-answer check (§8): rejection rate at ALPHA under a true null
    (equal means), A's sd = sd_ratio x B's, normal values. Synthetic only."""
    rng = np.random.default_rng(seed)
    rej = 0
    for i in range(sims):
        a = rng.normal(0.0, sd_ratio, n_a)
        b = rng.normal(0.0, 1.0, n_b)
        rej += _perm_p(a, b, test=test, n_resamples=n_resamples, seed=i) < ALPHA
    return rej / sims


if __name__ == "__main__":
    if sys.argv[1:2] == ["--typeI"]:
        sims = int(sys.argv[2]) if len(sys.argv) > 2 else 2000
        for na, nb, r in ((21, 21, 1.0), (21, 21, 3.0), (10, 21, 3.0), (5, 21, 3.0)):
            print(f"n {na} v {nb} sd {r:g}:1  " + "  ".join(
                f"{t} {type_i(na, nb, r, t, sims):.3f}" for t in ("perm", "welch_perm", "welch"))
                + f"  (alpha {ALPHA}, {sims} sims x 999 perms)", flush=True)
        sys.exit(0)
    try:
        if sys.argv[1:2] == ["--b-half"]:
            print(json.dumps(read_b_half(Path(sys.argv[2]), int(sys.argv[3])), indent=1))
        else:
            print(json.dumps(read(Path(sys.argv[1]), int(sys.argv[2])), indent=1))
    except (Refused, IndexError, ValueError) as e:
        print(f"REFUSED: {e}  (usage: stage2_read [--b-half] RAW_DIR LOOK)")
        sys.exit(2)
