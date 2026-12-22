"""J63, ruling 255 (3) + (5): the candidate venue's repeat, and beside it M on his own senses.

One job, one machine, seeds 4511-4515, 40,000 decisions a cell, two once-only reads that never mix:

  venue   P, R, M, M-x, W in the candidate the first V6 read named (prereg/stage2_venue_v6.md, "The
          repeat"). Same bars, 4 of 5. Reads 25 cells and looks at nothing else.
  own     Mo, Mg, Mt and their scrambled twins (prereg/stage2_venue_own.md) against the SAME cells' R
          and M. Refuses until the venue read is on disk. It cannot fail the venue.

    python -m experiments.stage2_venue_repeat run OUTDIR WORKERS WORLD [venue]    'venue': 25 cells only
    python -m experiments.stage2_venue_repeat read venue | read own
"""
import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from experiments import stage2_venue as V
from experiments import stage2_venue_own as O
from experiments import stage2_venue_v6 as V6

SEEDS = (4511, 4512, 4513, 4514, 4515)
OUT = Path("/data/jack-logs/j63_venue_repeat")
SUMMARY = "stage2_venue_repeat.json"
OWN_PREREG = "docs/research/prereg/stage2_venue_own.md"


def candidate(first: Path = V6.OUT) -> str:
    """V6 if it passed, else V6s: the frozen rule, taken from the first gate's own read."""
    f = Path(first) / "read.json"
    if not f.exists():
        raise V.Refused("the first V6 gate has not been read")
    venues = json.loads(f.read_text())["venues"]
    if not venues:
        raise V.Refused("no candidate: the first gate passed nothing, so nothing is repeated")
    return "V6" if "V6" in venues else venues[0]


def cells(own: bool = True) -> list:
    return [(f, s) for s in SEEDS for f in V.FORAGERS + (O.ARMS if own else ())]


def one(world: str, f: str, s: int, n: int) -> dict:
    if world not in ("V6", "V6s"):
        raise V.Refused(f"{world} is not a candidate")
    if f in O.ARMS:
        return dict(O.cell(f, s, n, V6.GATE[world]["sight_range"]), world=world)
    return V6.gate_cell(world, f, s, n)


def run(outdir: str, workers: int, world: str, own: bool = True, todo=None, n_dec: int = V.N_DEC) -> dict:
    """Every cell its own process; written after each one; an error is a record, not a lost job."""
    todo, out, t0 = todo or cells(own), {}, time.time()

    def go(c):
        p = subprocess.run([sys.executable, "-m", "experiments.stage2_venue_repeat", "cell", world,
                            *map(str, c), str(n_dec)], cwd=V.ROOT, stdout=subprocess.PIPE,
                           stderr=subprocess.STDOUT, text=True)
        try:
            return json.loads(p.stdout.strip().splitlines()[-1])
        except (ValueError, IndexError):
            return {"error": p.stdout[-800:], "rc": p.returncode}

    with ThreadPoolExecutor(workers) as ex:
        jobs = {ex.submit(go, c): "|".join(map(str, c)) for c in todo}
        for j in as_completed(jobs):
            k = jobs[j]
            out[k] = j.result()
            print(f"TIMING {len(out)}/{len(todo)} {k} cpu {out[k].get('cpu_s')} s, wall "
                  f"{time.time() - t0:.0f} s", flush=True)
            Path(outdir, SUMMARY).write_text(json.dumps({"world": world, "cells": out}))
    return out


def load(f: Path, world: str, arms) -> dict:
    raw, out, bad = json.loads(Path(f).read_text()), {}, []
    if raw["world"] != world:
        raise V.Refused(f"flown in {raw['world']}, the candidate is {world}")
    for fo in arms:
        for s in SEEDS:
            r = raw["cells"].get(f"{fo}|{s}")
            if not r or r.get("error") or r.get("decisions") != V.N_DEC \
                    or (r["world"], r["forager"], r["seed"]) != (world, fo, s):
                bad.append(f"{fo}|{s}")
                continue
            out[(fo, s)] = r["per_1k"]
    if bad:
        raise V.Refused(f"{len(bad)} of {len(arms) * len(SEEDS)} cells not whole: {bad[:6]}")
    return out


def remembers(v, arm: str, seeds) -> dict:
    """Clause (b), word for word: arm >= 1.5 R, and its scrambled twin < 1.2 R, each on >= 4 of 5."""
    n = {"pays": sum(v(arm, s) > 0 and v(arm, s) >= V.MEMORY * v("R", s) for s in seeds),
         "scrambled_fails": sum(v(arm + "-x", s) < V.CONTROL * v("R", s) for s in seeds)}
    return {"seeds": n, "holds": min(n.values()) >= V.NEED}


def judge_venue(c: dict, seeds=SEEDS) -> dict:
    v = lambda f, s: c[(f, s)]
    a = sum(v("P", s) > 0 and v("P", s) >= V.HEADROOM * v("R", s) for s in seeds)
    b = remembers(v, "M", seeds)
    alive = sum(v("R", s) > 0 and v("R", s) >= V.ALIVE * v("W", s) for s in seeds)
    return {"seeds": {"a": a, "b": b["seeds"]["pays"], "b_control": b["seeds"]["scrambled_fails"], "c": alive},
            "a": a >= V.NEED, "b": b["holds"], "c": alive >= V.NEED,
            "passes": a >= V.NEED and b["holds"] and alive >= V.NEED, "mean": means(c, V.FORAGERS)}


def means(c: dict, arms) -> dict:
    return {f: round(sum(c[(f, s)] for s in SEEDS) / len(SEEDS), 3) for f in arms} if (arms[0], SEEDS[0]) in c else {}


def judge_own(c: dict) -> dict:
    v = lambda f, s: c[(f, s)]
    told = remembers(v, "M", SEEDS)
    own = {k: remembers(v, k, SEEDS) for k in O.EARS}
    if not told["holds"]:
        says = "NOT ANSWERED: memory does not pay here even when he is told his place"
    else:
        says = next((t for k, t in (
            ("Mo", "TODAY'S SENSES ARE ENOUGH: no new sense is needed before a memory race"),
            ("Mg", "HE NEEDS THE BALANCE SENSE: gravity 3 + gyro 3 before any memory race"),
            ("Mt", "THE PUBLISHED BALANCE SENSE IS NOT ENOUGH by adding up alone: he must know his turns better, "
                   "or fix his place by what he sees")) if own[k]["holds"]),
            "ADDING UP FELT SPEED IS NOT ENOUGH, even with his turns known")
    ratio = {k: [round(v(k, s) / v("R", s), 3) if v("R", s) else None for s in SEEDS] for k in ("M",) + O.ARMS}
    n = own["Mg"]["seeds"]["pays"]
    return {"told_M": told, "own": own, "says": says, "mean": means(c, V.FORAGERS + O.ARMS), "ratio_to_R": ratio,
            "Mg_note": "did not reach the bar, close to it; not proof the balance sense is useless" if n in (2, 3)
            else f"{n} of 5 seeds at the bar"}


def scope(res: dict, world: str, venue_passed: bool) -> dict:
    """Ruling 256, points 2 and 3: what this one read may be said to be about. It changes no answer."""
    res["scope"] = [t for ok, t in (
        (world != "V6s", "he sees food at 1.5 m here: the smoke and the drift table (2.5 m) predict nothing"),
        (venue_passed, "the repeat FAILED the venue: this describes that room only; nothing is built on it "
                       "before a sitting rules")) if not ok]
    return res


def read(which: str, out: Path = OUT, first: Path = V6.OUT, prereg=None) -> dict:
    """The first gate's once-only door (`V.read`), a room of its own for each reading."""
    out, world = Path(out), candidate(first)
    if which == "venue":
        return door(out, "read_venue.json", prereg or V.ROOT / V6.PREREG, world, V.FORAGERS, judge_venue)
    if not (out / "read_venue.json").exists():
        raise V.Refused("the venue is read first")
    passed = json.loads((out / "read_venue.json").read_text())["passes"]
    return door(out, "read_own.json", prereg or V.ROOT / OWN_PREREG, world, V.FORAGERS + O.ARMS,
                lambda c: scope(judge_own(c), world, passed))


def door(out: Path, once: str, prereg: Path, world: str, arms, judger) -> dict:
    import os
    if not V.frozen(Path(prereg).read_text()):
        raise V.Refused("prereg is not FROZEN")
    if (out / once).exists():
        raise V.Refused(f"already read once: {out / once}")
    if not (out / SUMMARY).exists():
        raise V.Refused("not home")
    res = dict(judger(load(out / SUMMARY, world, arms)), world=world,
               read_at=time.strftime("%FT%TZ", time.gmtime()))
    with os.fdopen(os.open(out / once, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644), "w") as fh:
        fh.write(json.dumps(res, indent=1) + "\n")
    return res


if __name__ == "__main__":
    a = sys.argv[1:]
    try:
        if a[0] == "cell":
            print(json.dumps(one(a[1], a[2], int(a[3]), int(a[4]))), flush=True)
        elif a[0] == "run":
            run(a[1], int(a[2]), a[3], own="venue" not in a[4:])
        elif a[0] == "read":
            print(json.dumps(read(a[1]), indent=1))
    except V.Refused as e:
        print("REFUSED:", e, flush=True)
        sys.exit(2)
