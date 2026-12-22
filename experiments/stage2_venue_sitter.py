"""J63 V6, after its read: does a forager that just STAYS where he ate do as well as the one that remembers places?

S is R (the reactive hand forager) plus one timer. With food in sight he is R, action for action. With none in
sight and his last meal under 1.5 regrowths ago he pushes nothing. He holds no place and is told none: he is handed the
meal count and the regrowth time, as M is, and never the simulator. Added to the gate's own seeds and machine so
that R and M are the held cells; `docs/research/prereg/stage2_venue_sitter.md` says how it is read. It cannot
pass a venue or change the V6 read.

    python -m experiments.stage2_venue_sitter run OUTDIR WORKERS
    python -m experiments.stage2_venue_sitter read SITTER.json GATE.json
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

from experiments import stage2_venue as V
from experiments import stage2_venue_v6 as V6
from experiments.j24_bins_forager import N_BINS, BinsForager
from experiments.world_card import NEUTRAL

STAY = 1.5                    # regrowths: long enough to see the next one, then he gives the place up
BAR, NEED = 1.5, 4            # the gate's own clause (b) ratio and seed count
WORLDS = ("V6", "V6s")
SUMMARY = "stage2_venue_sitter.json"


class Sitter(BinsForager):
    def __init__(self, meals, difficulty: float, seed: int):
        self.count = meals                                  # a callable: how many meals so far. Nothing else.
        self.regrow = int(math.ceil(difficulty * V.FULL_REGROW_S / V.DECISION_S))
        super().__init__(seed)

    def new_life(self):
        super().new_life()
        self.meals, self.since, self.recalls = None, math.inf, 0

    def act(self, o):
        n = self.count()
        self.since = 0 if self.meals is not None and n > self.meals else self.since + 1
        self.meals = n
        if max(o[:N_BINS]) <= 0.0 and self.since < STAY * self.regrow:
            self.recalls += 1                               # decisions spent sitting
            self.best, self.stall, self.ignore_food, self.wander_left = 0.0, 0, False, 0
            return NEUTRAL.copy()
        return super().act(o)


def cell(w: str, s: int, n: int = V.N_DEC) -> dict:
    held = V.make_forager
    V.make_forager = lambda name, env, seed: Sitter(env._meals, env.difficulty or 1.0, seed)
    try:
        with V6.world(w, V6.GATE[w]):
            return V.run_cell(w, "S", s, n)
    finally:
        V.make_forager = held


def todo() -> list:
    return [(w, s) for s in V6.SEEDS for w in WORLDS]


def _one(a):
    return cell(*a)


def run(outdir: str, workers: int, n: int = V.N_DEC) -> dict:
    import multiprocessing as mp
    out, cells = Path(outdir), {}
    f = out / SUMMARY
    if f.exists():
        raise SystemExit(f"already flown: {f}")
    out.mkdir(parents=True, exist_ok=True)
    with mp.get_context("spawn").Pool(workers) as p:
        for r in p.imap_unordered(_one, [(w, s, n) for w, s in todo()]):
            cells[f"{r['world']}|S|{r['seed']}"] = r
            print("CELL", r["world"], r["seed"], r["decisions"], "decisions", r["cpu_s"], "cpu-s", flush=True)
    f.write_text(json.dumps({"cells": cells}))              # whole or not at all
    return cells


def judge(sit: dict, gate: dict) -> dict:
    want = {f"{w}|S|{s}" for w, s in todo()}
    if set(sit) != want or any(c["decisions"] != V.N_DEC for c in sit.values()):
        raise V.Refused("not the ten whole cells")
    out = {}
    for w, ruler in ((w, r) for w in WORLDS for r in ("per_1k", "all_per_1k")):
        # per_1k counts obj0 and obj1, the gate's ruler; at d = 0.75 obj2 is a floor food too, and he may settle on it
        rows = [tuple(c[ruler] for c in (sit[f"{w}|S|{s}"], gate[f"{w}|R|{s}"], gate[f"{w}|M|{s}"])) for s in V6.SEEDS]
        stays = sum(S >= BAR * R for S, R, M in rows)
        places = sum(M >= BAR * S for S, R, M in rows)
        out[w if ruler == "per_1k" else w + " all meals"] = {"S_R_M": rows, "staying_pays_seeds": stays, "places_pay_over_staying_seeds": places,
                  "line": ("both" if places >= NEED else "NO PLACE NEEDED") if stays >= NEED
                  else "PLACES NEEDED" if places >= NEED else "NOT SETTLED"}
    return out


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "run":
        run(a[1], int(a[2]))
    else:
        print(json.dumps(judge(*(json.loads(Path(x).read_text())["cells"] for x in a[1:3])), indent=1))
