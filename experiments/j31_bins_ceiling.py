"""J31 (b): the hand forager's ceiling on the stage-2 race's OWN eye and world.

PLAN stage 1 -> 2, part "His brain" (the freeze sheet), step 4. A BOX ROW, a
pilot: it decides no verdict. ORDERS J31 (b): the arms table's `forager-f4`
row lives on the row128 eye (WORLD_CARD J12 (2'), 20/20, 7.53 floor meals a
life at d 0.75); "no 16-ray body-frame forager row exists". This prints one.

NOT A LEARNER, NOT A LEDGER SPEC. The ruler is `j24_bins_forager.BinsForager`
UNCHANGED (reads only the 16 food bins, vision[0:16]); an adult of his world,
scored-and-ineligible, never a part of him.

World   `s2_mem.s2_world`'s world WITHOUT the life logger: `pilot_world("S2-B",
        PILOT_RULE...)` — bins16 / kind paint, body eye + body motor, native
        substep, food floor only, move-cost dial, dark spells (eye_blackout
        0.002, D 8/16/32/64 — the forager wanders in the dark). jack-std venv.
Seeds   4201, 4202, 4203 (pilot seeds, never race seeds). 3 lives a seed,
        cap 9,000 decisions — eye_forager.run_seed's life loop, unchanged.
Rows    f6s  the ruler;
        g6s  must-fail twin: food bins permuted every decision, 1 life a seed.
Printed floor meals a life (obj0 + obj1, run_seed's count) and floor meals
        per 1,000 decisions; beside row128 f4's 7.53 a life. Order branch:
        f6s < half of 7.53 a life -> INBOX first line (the sitting decides).

    PYTHONPATH=. /data/venvs/jack-std/bin/python -m experiments.j31_bins_ceiling run
    PYTHONPATH=. /data/venvs/jack-std/bin/python -m experiments.j31_bins_ceiling score
"""
import json
import sys
from multiprocessing import Pool
from pathlib import Path

from experiments import eye_forager as EF
from experiments.j24_bins_forager import BinsForager

OUT = Path("/data/jack-logs/j31/bins_ceiling")
SEEDS = (4201, 4202, 4203)
LIVES = {"f6s": 3, "g6s": 1}
F4_ROW128 = 7.53


def make_env(seed, d=None, eye=None, row=None):
    from experiments.pilot_b2 import PILOT_RULE, pilot_world
    return pilot_world("S2-B", PILOT_RULE["food_floor_only"], PILOT_RULE["eye_frame"],
                       PILOT_RULE["motor_frame"], PILOT_RULE["native_substep"])(seed)


def run_cell(cell):
    row, seed = cell
    f = OUT / f"{row}_s{seed}.jsonl"
    if f.exists():
        return str(f)
    EF.make_env = make_env
    lives = EF.run_seed(row, seed, None, lives=LIVES[row],
                        policy=BinsForager(seed, shuffle_bins=(row == "g6s")))
    tmp = f.with_suffix(".tmp")
    tmp.write_text("".join(json.dumps(x) + "\n" for x in lives))
    tmp.replace(f)
    return str(f)


def score() -> dict:
    res = {}
    for row in LIVES:
        lv = [json.loads(l) for s in SEEDS
              for l in (OUT / f"{row}_s{s}.jsonl").read_text().splitlines()]
        meals = sum(x["floor_meals"] for x in lv)
        dec = sum(x["decisions"] for x in lv)
        res[row] = {"lives": len(lv), "meals_a_life": round(meals / len(lv), 2),
                    "per_1k": round(1000 * meals / dec, 3), "decisions": dec,
                    "per_seed_a_life": {s: round(sum(x["floor_meals"] for x in lv if x["seed"] == s)
                                                 / LIVES[row], 2) for s in SEEDS},
                    "causes": sorted({x["cause"] for x in lv})}
    res["f4_row128_a_life"] = F4_ROW128
    res["half_f4_branch_fires"] = res["f6s"]["meals_a_life"] < F4_ROW128 / 2
    return res


def main(argv):
    if argv[:1] == ["run"]:
        OUT.mkdir(parents=True, exist_ok=True)
        cells = [(r, s) for r in LIVES for s in SEEDS]
        with Pool(2) as p:
            for f in p.imap_unordered(run_cell, cells):
                print("home", f, flush=True)
    res = score()
    print(json.dumps(res, indent=1))
    (OUT / "score.json").write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    main(sys.argv[1:])
