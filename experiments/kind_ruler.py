"""LAB — A RULER THAT CAN FAIL ON THE KIND EYE (no ledger row; a ruler
proof. Seat: Vision encoder, BY DEFAULT for the hindsight eye's entry;
ruling 134 / 140 and ORDERS "the lab's next unit (box-minutes, no
learner)").

WHY. `own_kind.py` (11-26, DEAD BY ITS RULE) showed that on `paint="kind"`
the must-fail twin does not fail: an imprint drawn from a look 200-1,000
decisions old, plus going-unfed crossing wrong names off, ate 57 against
the mouth's 73 because BOTH sit on the regrow ceiling (~9-10 meals in the
2,500 decisions after the first). Ruling 134: the hindsight eye is raced
against bins16 only with (a) a no-unlearning twin and (b) a measure below
the ceiling — decisions from the first meal to the fifth — and only once
that ruler is shown able to FAIL.

WHAT "ABLE TO FAIL" MEANS HERE. A ruler can fail an arm only if it
separates the arm that KNOWS the paying kind from the arm that guesses and
crosses off. So the proof uses the two arms whose answer is known before
the run, not the arm under test:
  told    the yardstick: from the first meal the table is {food: 1} by
          hand (the simulator's truth), no imprint, no extinction.
  yoked   MUST FAIL: own_kind's twin unchanged (closest kind in one of his
          OWN looks 200-1,000 decisions earlier, with extinction).
If `told` cannot beat `yoked` on this measure, nothing can, and the ruler
is dead before any eye is raced on it.

MEASURE. RELOCATED SEARCHES. From the first meal on, every meal is followed
by a forced respawn (e = 1e-4, the mechanism `test_jack_env_layout` proves):
the body is redrawn >= 1.55 m from food and every food re-laid
(random_layout), so each later meal is a fresh search by the eye's name.
T5 = decisions from the first meal (t1, held8's, identical in every arm
until it — asserted) to the FIFTH meal of the run (the fourth search).
Not reached by t1 + AFTER (2,500) -> censored at AFTER + 1 (medians and
paired comparisons only, no mean).
WHY RELOCATED — DEV FINDING, 12-02, before any rule was frozen: without it
(world 1101) EVERY arm, the must-fail twins included, ate at exactly
251-decision spacing (T5 = 1003 for all six): after the first meal he is
parked on the item he ate (obj0 every time) and it regrows under him, so
"first to fifth" measures the regrow timer. Relocated (dev 1101 / 1103):
told T5 889 / 738 (9 / 14 meals), yoked and babble 0-1 meals (censored).

ARMS (same world, seed, babble stream; `own_kind.cell` — additive change
12-02 only: it returns `meal_at` / `meal_item`, accepts `yoked-noext` and
`relocate` (default off); with relocate off the frozen arms' paths are
untouched):
  held8, told, yoked                       (the proof)
  yoked-noext   the no-unlearning twin of the control (ruling 134 (a))
  live, live-noext                         beside: the mouth's own table
PINS. own_kind's / live_eye's, unmoved: NEAR .13, PATIENCE 400, AFTER
2,500, CAP 9,000. Dev worlds 1101-1106 for bugs only. VALIDATION worlds
3101-3108: never lived on the kind eye by any lab file. The judge worlds
1401-1408 are NOT used (own_kind lived them on this eye). The race itself,
when ordered, must use worlds neither file has lived.

RULE — DECLARED BEFORE ANY VALIDATION WORLD IS LIVED (this commit).
  VOID if < 6 of 8 worlds ignite (held8's t1 <= CAP - AFTER) or any arm's
  t1 differs from held8's.
  The ruler CAN FAIL iff all three hold on the ignited worlds:
   (V1) told's T5 < yoked's T5 on >= 3/4 of ignited worlds (ties count
        against), AND median(yoked T5) >= 1.5 x median(told T5);
   (V2) told's T5 < held8's T5 on >= 3/4 of ignited worlds;
   (V3) below the ceiling: told reaches the fifth meal (uncensored) on
        >= 3/4 of ignited worlds.
  Else CANNOT FAIL: the hindsight eye is not raced on T5, and the line goes
  to the Director with the number. No extension, no second set of worlds.
  Beside, gating nothing: yoked-noext's T5 and how many worlds it locks
  out; live and live-noext's T5 against told and yoked (a preview, NOT a
  verdict on the hindsight eye: that race is a learner's, on fresh worlds).
  Cannot say: anything about bins16 or a learner; that T5 is the right
  measure for a camera eye.

RESULT — 2026-12-02 23:55 UTC, rule frozen at `6e9b2155` (pushed before
the run), the one read (`/data/jack-logs/kind_ruler/validate.json`,
1,938 CPU-s). THE RULER CAN FAIL: V1, V2, V3 all hold; 8 of 8 ignite, t1
equal in every arm.
  T5 (decisions, first meal to fifth, censored 2,501), worlds 3101-3108:
    told   383 / 2501 / 575 / 644 / 752 / 753 / 567 / 615   median 630
    yoked, yoked-noext, held8: 2501 on all 8 (meals after t1: 0-1 each)
  Beside, gating nothing: live (his mouth's table) 2501 / 2501 / 575 / 644 /
  752 / 753 / 2501 / 856, median 805, censored 3; equals told on 4 worlds.
  live-noext median 1,627, censored 4 (3108: 1 meal against live's 14 —
  unlearning pays once). live's first imprint on food 6 of 8; 3101 named
  the wall, struck it, and never ate again in the window.
  CAVEAT, said plainly: yoked's imprints were on food 0 of 10 (on own_kind's
  unrelocated judge 22 of 65) — after a respawn a look 200-1,000 decisions
  old is from another layout. So yoked here is an easy must-fail. The race
  should carry a harder twin as well: a uniformly random LIT kind at the bite.

    python -m experiments.kind_ruler dev [workers] [seeds...]
    python -m experiments.kind_ruler validate [workers]
"""
from __future__ import annotations

import json
import math
import statistics
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from experiments import own_kind as ok  # noqa: E402

OUT = Path("/data/jack-logs/kind_ruler")
ARMS = ("held8", "told", "yoked", "yoked-noext", "live", "live-noext")
VALID_SEEDS = tuple(range(3101, 3109))
DEV_SEEDS = ok.DEV_SEEDS
AFTER, CAP = ok.AFTER, ok.CAP


def t5(row: dict, after: int = AFTER) -> int:
    """Decisions from t1 to the fifth meal; AFTER + 1 if not reached."""
    m, t1 = row["meal_at"], row["t1"]
    if t1 is None or len(m) < 5 or m[4] > t1 + after:
        return after + 1
    return m[4] - t1


def judge_rows(rows, seeds, after=AFTER, cap=CAP) -> dict:
    R = {(r["arm"], r["seed"]): r for r in rows}
    ign = [s for s in seeds if R[("held8", s)]["t1"] is not None
           and R[("held8", s)]["t1"] <= cap - after]
    void = []
    if len(ign) < 6:
        void.append(f"{len(ign)} of {len(seeds)} worlds ignite (< 6)")
    if not all(R[(a, s)]["t1"] == R[("held8", s)]["t1"] for a in ARMS for s in seeds):
        void.append("an arm's first meal is not at held8's t1")
    T = {a: [t5(R[(a, s)], after) for s in ign] for a in ARMS}
    med = {a: (statistics.median(v) if v else None) for a, v in T.items()}
    need = math.ceil(0.75 * len(ign)) if ign else 1
    cens = after + 1
    cl = {
        f"V1 told < yoked on >= {need}": sum(a < b for a, b in zip(T["told"], T["yoked"])) >= need,
        "V1 median yoked >= 1.5x told": bool(ign) and med["yoked"] >= 1.5 * med["told"],
        f"V2 told < held8 on >= {need}": sum(a < b for a, b in zip(T["told"], T["held8"])) >= need,
        f"V3 told uncensored on >= {need}": sum(v < cens for v in T["told"]) >= need,
    }
    verdict = "VOID" if void else "CAN FAIL" if all(cl.values()) else "CANNOT FAIL"
    beside = {
        "censored": {a: sum(v >= cens for v in T[a]) for a in ARMS},
        "live < yoked worlds": sum(a < b for a, b in zip(T["live"], T["yoked"])),
        "live <= told worlds": sum(a <= b for a, b in zip(T["live"], T["told"])),
        "meals_after": {a: [R[(a, s)]["meals_after"] for s in ign] for a in ARMS},
        "first_imprint_live": {str(s): R[("live", s)]["first_imprint"] for s in seeds},
        "first_imprint_yoked": {str(s): R[("yoked", s)]["first_imprint"] for s in seeds},
    }
    return {"ruler": verdict, "void": void, "clauses": cl, "ignited": ign,
            "t1": {str(s): R[("held8", s)]["t1"] for s in seeds},
            "T5": T, "median_T5": med, "censor_at": cens, "beside": beside,
            "pins": {"AFTER": after, "CAP": cap, "NEAR": ok.NEAR,
                     "PATIENCE": ok.PATIENCE},
            "cpu_s": round(sum(r["cpu_s"] for r in rows), 1)}


def _cell(args):
    r = ok.cell(*args, relocate=True)
    print(json.dumps(r), file=sys.stderr, flush=True)
    return r


def run(seeds, workers=1, after=AFTER, cap=CAP) -> dict:
    jobs = [(a, s, after, cap) for s in seeds for a in ARMS]
    if workers > 1:
        import multiprocessing as mp
        with mp.get_context("spawn").Pool(workers) as p:
            rows = p.map(_cell, jobs, chunksize=1)
    else:
        rows = [_cell(j) for j in jobs]
    r = judge_rows(rows, seeds, after, cap)
    r["rows"] = rows
    return r


def main(argv):
    cmd = argv[0] if argv else "dev"
    workers = int(argv[1]) if len(argv) > 1 else 1
    if cmd == "dev":
        seeds = tuple(int(s) for s in argv[2:]) or DEV_SEEDS[:2]
        r = run(seeds, workers)
    elif cmd == "validate":
        r = run(VALID_SEEDS, workers)
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / "validate.json").write_text(json.dumps(r, indent=1))
    else:
        raise SystemExit(__doc__)
    r.pop("rows", None)
    print(json.dumps(r, indent=1))


if __name__ == "__main__":
    main(sys.argv[1:])
