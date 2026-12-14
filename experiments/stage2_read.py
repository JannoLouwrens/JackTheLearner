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
VOID by name (J31 branch "a cell not whole after its relaunch -> that seed
is VOID by name, the read says n"): `--void ARM:SEED` (repeatable, B's half
only). REFUSED unless the cell file EXISTS for that look, is `complete:
false`, and carries `relaunch_of` (the export's receipt that its ONE relaunch
came home — the race variant's mark, `export_race`). A voided main seed drops
from n (printed); a voided floor seed drops from the bar, which is computed
over the floor seeds left — refused below MIN_FLOOR (the order's "bar from
4"). The full A-vs-B read refuses any void (unequal n: a sitting's line).
B-mem's half (J48 (3), ruling 198's stamp): `python -m experiments.stage2_read
--bmem-half BMEM_DIR B_DIR LOOK` — B-mem vs B on the same seeds, same bar, the
primary test's form printed beside; seats nothing; `reads_bmem_half.jsonl`.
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
S2_T = 1_000_000   # decisions a stage-2 life-run (J31: 21 lives of 1,000,000 decisions)
N_RESAMPLES = 100_000
PERM_SEED = 3001
BAR_MULT = 2.0
A_LOOK_SEEDS = LOOK_SEEDS          # S2 default: A runs B's seeds (n 21)
PRIMARY_TEST = "perm"              # "perm" | "welch_perm" (RESEARCH §8)
MIN_FLOOR = 4                      # J31: a voided floor seed -> bar from the 4 left, no fewer


class Refused(Exception):
    pass


def prereg_frozen(path: Path = PREREG) -> bool:
    """B's arms: the first `**STATUS:` line begins `**STATUS: FROZEN`."""
    for line in path.read_text().splitlines():
        if line.startswith("**STATUS:"):
            return line.startswith("**STATUS: FROZEN")
    return False


A_STAMP = "**STATUS-A:"   # A's own stamp line (mirrors j24_launch's STATUS-BMEM)


def a_frozen(path: Path = PREREG) -> bool:
    """The full A-vs-B read needs A's arm frozen too. Ruling 185 froze B's arms
    ONLY (`**STATUS: FROZEN — B's ARMS ONLY …`), and A is stamped by a later
    sitting (gate 4, J37). So: B frozen AND either the main STATUS line is an
    unscoped freeze (no "ONLY") or a `**STATUS-A: FROZEN` line exists. Before
    12-07 the full read accepted the B-only stamp as a whole freeze."""
    if not prereg_frozen(path):
        return False
    for line in path.read_text().splitlines():
        if line.startswith(A_STAMP):
            return line.startswith(A_STAMP + " FROZEN")
    for line in path.read_text().splitlines():
        if line.startswith("**STATUS:"):
            return "ONLY" not in line.upper()
    return False


def _floor_seeds(void=()) -> tuple[int, ...]:
    void = set(void)
    return tuple(s for s in FLOOR_SEEDS if ("F-blind", s) not in void)


def _check_void(cells: dict, look: int, void, main: tuple) -> set:
    """Each (arm, seed) to VOID must name an existing, not-whole cell of this
    look that carries its one relaunch's receipt (`relaunch_of`)."""
    void = {(str(a), int(s)) for a, s in void}
    for arm, s in sorted(void):
        if arm not in main + FLOOR:
            raise Refused(f"void {arm}:{s}: arm not read here")
        use = (FLOOR_SEEDS if arm in FLOOR else A_LOOK_SEEDS[look] if arm == "A"
               else LOOK_SEEDS[look])
        if s not in use:
            raise Refused(f"void {arm}:{s}: seed not in look {look}")
        rec = cells.get(arm, {}).get(s)
        if rec is None:
            raise Refused(f"void {arm}:{s}: cell absent — a missing run is never voided")
        if rec.get("complete"):
            raise Refused(f"void {arm}:{s}: run is whole — a whole run is never voided")
        if rec.get("relaunch_of") is None:
            raise Refused(f"void {arm}:{s}: no relaunch_of — VOID only after its ONE relaunch")
    left = _floor_seeds(void)
    if len(left) < MIN_FLOOR:
        raise Refused(f"floor seeds left {list(left)} < {MIN_FLOOR}: the bar is a sitting's line")
    return void


def _check(cells: dict, look: int, main: tuple = MAIN, void=()) -> tuple[int, ...]:
    if look not in LOOK_SEEDS:
        raise Refused(f"look {look} is not 1 or 2")
    void = _check_void(cells, look, void, main)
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
        miss = [s for s in need if s not in cells[arm] and (arm, s) not in void]
        if miss:
            raise Refused(f"{arm}: missing runs {miss} for look {look}")
    for arm in FLOOR:
        miss = [s for s in FLOOR_SEEDS if s not in cells.get(arm, {}) and (arm, s) not in void]
        if miss:
            raise Refused(f"floor {arm}: missing runs {miss}")
    for arm, runs in cells.items():
        use = FLOOR_SEEDS if arm in FLOOR else a_seeds if arm == "A" else seeds
        use = tuple(s for s in use if (arm, s) not in void)
        bad = [s for s in use if s in runs and not runs[s].get("complete")]
        if bad:
            raise Refused(f"{arm}: runs not whole {bad}")
        # `complete` means all of the cell's OWN T; a whole smoke cell (T 576)
        # is not a stage-2 life. Where T is written it must be stage 2's T.
        short = [s for s in use if s in runs and runs[s].get("T") is not None
                 and int(runs[s]["T"]) != S2_T]
        if short:
            raise Refused(f"{arm}: runs not {S2_T:,} decisions {short}")
        nolate = [s for s in use if s in runs
                  and not np.isfinite(float(runs[s].get("late_meals_per_life", float("nan"))))]
        if nolate:   # OPEN S21: a life spanning the whole late half has no late value
            raise Refused(f"{arm}: no finished life starts in the late half {nolate} "
                          f"(OPEN S21 — a sitting rules how such a run reads; never invented)")
    return tuple(s for s in seeds if ("B", s) not in void)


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


def _bar(cells: dict, void=()) -> tuple[float, int]:
    """θ_late from the floor only (S1), and how many floor runs clear it.
    One function for the full read and B's half, so the bar cannot drift.
    Over the floor seeds left after a checked VOID (`_check_void`)."""
    fs = _floor_seeds(void)
    floor_vals = [float(cells[a][s]["late_meals_per_life"]) for a in FLOOR for s in fs]
    theta = BAR_MULT * float(np.mean([float(cells["F-blind"][s]["late_meals_per_life"])
                                      for s in fs]))
    return theta, int(sum(v > theta for v in floor_vals))


def judge_b_half(cells: dict, look: int, void=()) -> dict:
    """B's half (J31 Read; prereg "What B's half can and cannot say alone"):
    the floor's bar, the VOID line, B's per-run late meals, eats k/n and
    reached-and-lost — the SAME checks and bar as `judge`. No A-vs-B test
    runs, no alpha is spent, no brain is named; A's and B-mem's cells are
    ignored (their arms are not frozen). Pure."""
    void = sorted({(str(a), int(s)) for a, s in void})
    seeds = _check({a: r for a, r in cells.items() if a in ("B",) + FLOOR}, look,
                   main=("B",), void=void)
    theta, floor_eats = _bar(cells, void)
    vals = {s: float(cells["B"][s]["late_meals_per_life"]) for s in seeds}
    out = {"half": "B", "look": look, "n": len(seeds), "theta_late": theta,
           "n_floor": len(_floor_seeds(void)), "void": [f"{a}:{s}" for a, s in void],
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


def read_b_half(raw_dir: Path, look: int, prereg: Path = PREREG, reads: Path = None,
                void=()) -> dict:
    """B's half ONCE a look, into its own file — never `READS`, so the A-vs-B
    look stays unread."""
    reads = reads or READS.with_name("reads_b_half.jsonl")
    if not prereg_frozen(prereg):
        raise Refused("prereg stage2_a_vs_b.md is not FROZEN: nothing is judged")
    if reads.exists():
        for line in reads.read_text().splitlines():
            if line.strip() and json.loads(line).get("look") == look:
                raise Refused(f"B's half at look {look} was already read: {reads}")
    res = judge_b_half(load(raw_dir), look, void=void)
    reads.parent.mkdir(parents=True, exist_ok=True)
    with reads.open("a") as fh:
        fh.write(json.dumps(res) + "\n")
    return res


BMEM_STAMP = "**STATUS-BMEM:"   # ruling 198's stamp line (j24_launch refuses without it too)
BMEM_READS = Path("/data/jack-logs/stage2mem/reads_bmem_half.jsonl")
# Ruling 209 (12-14): B-mem units 1/2 (seeds 3001-3006) COUNT — both losses were
# machine faults killing every cell alike before any read. The read also PRINTS
# its statistic without them, labelled so; it decides nothing.
RULED_209_SEEDS = tuple(range(3001, 3007))
SENSITIVITY_LABEL = "sensitivity, decides nothing"


def bmem_frozen(path: Path = PREREG) -> bool:
    """B-mem's half needs B's arms frozen AND its own `**STATUS-BMEM: FROZEN`
    line (ruling 198). B's stamp alone (ruling 185) never freezes B-mem."""
    if not prereg_frozen(path):
        return False
    for line in path.read_text().splitlines():
        if line.startswith(BMEM_STAMP):
            return line.startswith(BMEM_STAMP + " FROZEN")
    return False


def judge_bmem_half(cells: dict, look: int, void=()) -> dict:
    """B-mem's half (J48 (3); prereg reader line "Beside: B-mem vs B the same
    test"): B-mem's look seeds against B's SAME seeds (paired by world seed,
    `j24_launch.SEEDS` for stage2mem), the same floor bar as B's half (F-blind
    3001-3005, computed before any arm), per-arm eats k/n, reached-and-lost,
    Boschloo on eating counts, and the primary test's form (PRIMARY_TEST, alpha
    ALPHA a look). `seat` is always None (ruling 137: B-mem is read beside B,
    it seats nothing). VOID by name: B-mem seeds only (its ONE relaunch came
    home not whole); a voided B-mem seed drops B's same seed too, so n stays
    equal and paired. B's and the floor's cells were read whole in B's half —
    voiding them here is refused. A's cells are ignored. Pure."""
    void = sorted({(str(a), int(s)) for a, s in void})
    other = [f"{a}:{s}" for a, s in void if a != "B-mem"]
    if other:
        raise Refused(f"void {other}: only B-mem seeds are voided in B-mem's half "
                      "(B and the floor were read in B's half)")
    use = {a: r for a, r in cells.items() if a in ("B-mem", "B") + FLOOR}
    if "B-mem" not in use:
        raise Refused("B-mem's cells absent")
    _check(use, look, main=("B-mem", "B"), void=void)
    gone = {s for _, s in void}
    seeds = tuple(s for s in LOOK_SEEDS[look] if s not in gone)
    theta, floor_eats = _bar(cells)
    out = {"half": "B-mem", "look": look, "n": len(seeds), "theta_late": theta,
           "n_floor": len(FLOOR_SEEDS), "void": [f"{a}:{s}" for a, s in void],
           "floor_eats": floor_eats, "seat": None, "test": PRIMARY_TEST}
    if floor_eats > 1:
        return {**out, "verdict": "VOID", "line": 1,
                "why": f"floor runs eating {floor_eats} > 1 at θ {theta:.3f}"}
    v = {a: [float(cells[a][s]["late_meals_per_life"]) for s in seeds] for a in ("B-mem", "B")}
    eats = {a: [s for s, x in zip(seeds, v[a]) if x > theta] for a in v}
    lost = [s for s, x in zip(seeds, v["B-mem"]) if x <= theta
            and float(cells["B-mem"][s].get("best_window_meals_per_life", 0)) > theta]
    p = _perm_p(v["B-mem"], v["B"])
    diff = float(np.mean(v["B-mem"]) - np.mean(v["B"]))
    cmp_ = ("BMEM_AHEAD" if diff > 0 else "B_AHEAD") if p < ALPHA else "NOT_DISTINGUISHED"
    # Ruling 209: units 1/2 (3001-3006) COUNT. The same statistic with them left
    # out is PRINTED beside it — "sensitivity, decides nothing": no field of the
    # verdict, comparison or seat reads it.
    keep = [i for i, s in enumerate(seeds) if s not in RULED_209_SEEDS]
    sens = {"label": SENSITIVITY_LABEL, "left_out": list(RULED_209_SEEDS), "n": len(keep)}
    if len(keep) >= 2:
        vs = {a: [v[a][i] for i in keep] for a in v}
        sp = _perm_p(vs["B-mem"], vs["B"])
        sd_ = float(np.mean(vs["B-mem"]) - np.mean(vs["B"]))
        sens.update(p=sp, diff=sd_, seeds=[seeds[i] for i in keep],
                    eats={a: f"{sum(x > theta for x in vs[a])}/{len(keep)}" for a in vs},
                    comparison_if_it_decided=(("BMEM_AHEAD" if sd_ > 0 else "B_AHEAD")
                                              if sp < ALPHA else "NOT_DISTINGUISHED"))
    return {**out, "verdict": "BMEM_HALF", "line": None, "comparison": cmp_, "p": p,
            "sensitivity": sens,
            "diff": diff, "per_run": {s: x for s, x in zip(seeds, v["B-mem"])},
            "per_run_B": {s: x for s, x in zip(seeds, v["B"])},
            "eats": {a: f"{len(eats[a])}/{len(seeds)}" for a in v},
            "eating_runs": eats["B-mem"], "means": {a: float(np.mean(v[a])) for a in v},
            "reached_and_lost": lost,
            "beside": {"boschloo_eats_Bmem_vs_B": _boschloo_p(
                len(eats["B-mem"]), len(seeds), len(eats["B"]), len(seeds))},
            "why": f"B-mem - B late meals/life {diff:+.3f}, p {p:.4f} ({PRIMARY_TEST}, "
                   f"alpha {ALPHA} a look, paired seeds {seeds[0]}-{seeds[-1]}); "
                   f"B-mem {len(eats['B-mem'])}/{len(seeds)} over θ_late {theta:.3f}; seats nothing"}


def read_bmem_half(bmem_dir: Path, b_dir: Path, look: int, prereg: Path = PREREG,
                   reads: Path = None, void=()) -> dict:
    """B-mem's half ONCE a look, into its own file (never READS or B's half's).
    B-mem's cells from its own export (`stage2mem/chains/cells`), B's and the
    floor's from stage 2's (`stage2/chains/cells`) — each dir gives only its
    own arms, so a stray copy cannot stand in for the other's run."""
    reads = reads or BMEM_READS
    if not bmem_frozen(prereg):
        raise Refused("prereg stage2_a_vs_b.md has no `**STATUS-BMEM: FROZEN` line "
                      "(or B's arms are not frozen): B-mem's half is not judged")
    if reads.exists():
        for line in reads.read_text().splitlines():
            if line.strip() and json.loads(line).get("look") == look:
                raise Refused(f"B-mem's half at look {look} was already read: {reads}")
    cm, cb = load(bmem_dir), load(b_dir)
    cells = {"B-mem": cm.get("B-mem", {}), **{a: r for a, r in cb.items() if a in ("B",) + FLOOR}}
    res = judge_bmem_half(cells, look, void=void)
    reads.parent.mkdir(parents=True, exist_ok=True)
    with reads.open("a") as fh:
        fh.write(json.dumps(res) + "\n")
    return res


def judge(cells: dict, look: int, void=()) -> dict:
    """The reading order above. Pure: no files, no freeze check."""
    if void:
        raise Refused("void in the A-vs-B read: unequal n and a floor bar from fewer "
                      "seeds are a sitting's line (B's half takes --void)")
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
    """A cell's own `arm`/`seed` fields, where written (the stage-2 export
    writes both), must name its file: a renamed or mis-copied cell would
    otherwise be judged as another seed's run. REFUSED by name."""
    cells: dict = {}
    for f in sorted(Path(raw_dir).glob("s2_*_s*.json")):
        arm, _, seed = f.stem[3:].rpartition("_s")
        rec = json.loads(f.read_text())
        if rec.get("arm") is not None and rec["arm"] != arm:
            raise Refused(f"{f.name}: cell says arm {rec['arm']!r}, file says {arm!r}")
        if rec.get("seed") is not None and int(rec["seed"]) != int(seed):
            raise Refused(f"{f.name}: cell says seed {rec['seed']}, file says {seed}")
        cells.setdefault(arm, {})[int(seed)] = rec
    return cells


def read(raw_dir: Path, look: int, prereg: Path = PREREG, reads: Path = READS) -> dict:
    if not prereg_frozen(prereg):
        raise Refused("prereg stage2_a_vs_b.md is not FROZEN: nothing is judged")
    if not a_frozen(prereg):
        raise Refused("prereg stage2_a_vs_b.md freezes B's arms only — A's arm is "
                      "not FROZEN (no `**STATUS-A: FROZEN` line): the A-vs-B read "
                      "waits for A's stamp; B's half is `--b-half`")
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
        argv, void = sys.argv[1:], []
        while "--void" in argv:
            i = argv.index("--void")
            arm, _, sd = argv[i + 1].rpartition(":")
            void.append((arm, int(sd)))
            del argv[i:i + 2]
        if argv[:1] == ["--bmem-half"]:
            res = read_bmem_half(Path(argv[1]), Path(argv[2]), int(argv[3]), void=void)
            print(json.dumps(res, indent=1))
            sn = res.get("sensitivity")
            if sn:   # ruling 209: printed beside the read, never part of it
                print(f"SENSITIVITY ({sn['label']}): without {sn['left_out'][0]}-"
                      f"{sn['left_out'][-1]}, n {sn['n']}: "
                      + (f"B-mem - B {sn['diff']:+.3f}, p {sn['p']:.4f}, eats {sn['eats']}"
                         if "p" in sn else "too few seeds left to compute"))
        elif argv[:1] == ["--b-half"]:
            print(json.dumps(read_b_half(Path(argv[1]), int(argv[2]), void=void), indent=1))
        elif void:
            raise Refused("--void is a half's only (--b-half / --bmem-half)")
        else:
            print(json.dumps(read(Path(argv[0]), int(argv[1])), indent=1))
    except (Refused, IndexError, ValueError) as e:
        print(f"REFUSED: {e}  (usage: stage2_read [--b-half [--void ARM:SEED ...]] RAW_DIR LOOK | --bmem-half [--void B-mem:SEED ...] BMEM_DIR B_DIR LOOK)")
        sys.exit(2)
