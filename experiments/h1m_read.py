"""J65's ONE reader (prereg/h_1m.md): does B eat reliably through eye H at 1,000,000 decisions?

An EYE question. Names no brain, enters no race, moves no seat.
Per seed 3201-3205: H "eats" iff late meals a life (finished lives STARTING >= 500,000,
`jc.s2_cell`, S1's form) > 2 x its own seed's Z.
  VOID      Z >= 20.18 (the lowest of bins16's 21 seeds at 1M) on >= 2 of 5 seeds: the blind eats.
  RELIABLE  H eats on >= 4 of 5 seeds.     COIN  on <= 3.
A seed where either arm has no finished late life counts as NOT eating and is named.
Beside, deciding nothing: late meals per 1k decisions, every life prorated (LESSONS 7b).

Reads the raw unit files (`j24_launch --variant h1m`), never an export. Judges only when all
ten cells are home, whole, 1M, one pin; ONCE (reads.jsonl); only a FROZEN prereg.

    python -m experiments.h1m_read once | wait [--poll 900] [--until EPOCH]
"""
import json
import math
import os
import sys
import time
from pathlib import Path

from experiments import j24_chain as jc
from experiments.b_late_rate_probe import probe

ROOT = Path(__file__).resolve().parents[1]
PREREG = ROOT / "docs/research/prereg/h_1m.md"
CHAINS = Path("/data/jack-logs/h1m/chains")
READS = Path("/data/jack-logs/h1m/reads.jsonl")
SEEDS = (3201, 3202, 3203, 3204, 3205)
T, LATE_FROM = 1_000_000, 500_000
EATS_MULT, NEED = 2.0, 4
VOID_Z, VOID_NEED = 20.18, 2


class Refused(RuntimeError):
    pass


def load(chains: Path) -> dict:
    """{(arm, seed): {late, lives, rate}}; Refused, by name, unless all ten are whole."""
    out, bad, pins = {}, [], set()
    for u, s in enumerate(SEEDS, 1):
        f = Path(chains) / f"h1m_s{u}.json"
        if not f.exists():
            bad.append(f"unit {u} (s{s}) not home")
            continue
        raw = json.loads(f.read_text())
        pins.add(raw.get("pin"))
        for a in ("Z", "H"):
            rec = raw["cells"].get(f"H1M-{a}_s{s}")
            c = jc.s2_cell(rec) if rec else {"complete": False}
            if not c["complete"] or c["T"] != T or c["late_from"] != LATE_FROM \
                    or c["arm"] != a or int(c["seed"]) != s:
                bad.append(f"{a} s{s} not whole at {T:,}: {str((rec or {}).get('error'))[:120]}")
                continue
            out[(a, s)] = {"late": float(c["late_meals_per_life"]), "lives": c["late_lives"],
                           "rate": probe(rec)["late_rate_per_1k"]}
    if len(pins) > 1:
        bad.append(f"units ran on {len(pins)} pins")
    if bad:
        raise Refused("; ".join(bad))
    return out


def judge(cells: dict) -> dict:
    per, eats, void, named = {}, 0, 0, []
    for s in SEEDS:
        h, z = cells[("H", s)], cells[("Z", s)]
        none = [a for a, c in (("H", h), ("Z", z)) if not c["lives"] or not math.isfinite(c["late"])]
        named += [f"{a} s{s}: no finished late life -> seed counted NOT eating" for a in none]
        ok = not none and h["late"] > EATS_MULT * z["late"]
        eats += ok
        void += "Z" not in none and z["late"] >= VOID_Z
        per[s] = {"H": h, "Z": z, "eats": bool(ok)}
    verdict = "VOID" if void >= VOID_NEED else "RELIABLE" if eats >= NEED else "COIN"
    return {"verdict": verdict, "eats": eats, "z_like_bins16": void, "per_seed": per, "named": named}


def frozen(path: Path) -> bool:
    for line in Path(path).read_text().splitlines():
        if line.startswith("**STATUS:"):
            return line.startswith("**STATUS: FROZEN")
    return False


def read(chains: Path = CHAINS, prereg: Path = PREREG, reads: Path = READS) -> dict:
    if not frozen(prereg):
        raise Refused(f"{Path(prereg).name} is not FROZEN")
    if Path(reads).exists():
        raise Refused(f"already read once: {reads}")
    out = judge(load(chains))
    out["read_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    fd = os.open(reads, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    with os.fdopen(fd, "w") as fh:
        fh.write(json.dumps(out) + "\n")
    return out


def show(o: dict) -> None:
    for s, p in o["per_seed"].items():
        print(f"s{s}: H {p['H']['late']:.2f} ({p['H']['lives']} lives) vs Z {p['Z']['late']:.2f} "
              f"({p['Z']['lives']}) -> {'EATS' if p['eats'] else 'no'}   "
              f"[per 1k, beside: {p['H']['rate']:.3f} vs {p['Z']['rate']:.3f}]")
    for n in o["named"]:
        print(n)
    print(f"{o['verdict']}: H eats on {o['eats']} of 5 (need {NEED}); Z like bins16 on "
          f"{o['z_like_bins16']}", flush=True)


def main(argv) -> int:
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["once", "wait"])
    p.add_argument("--poll", type=float, default=900)
    p.add_argument("--until", type=float, default=time.time() + 6 * 86400)
    a = p.parse_args(argv)
    last = None
    while True:
        try:
            show(read())
            return 0
        except Refused as e:
            if str(e) != last:
                last = str(e)
                print(time.strftime("%FT%TZ", time.gmtime()), "WAIT:" if a.cmd == "wait" else
                      "REFUSED:", e, flush=True)
            if a.cmd == "once" or "already read once" in str(e):
                return 2
        if time.time() + a.poll > a.until:
            print("GIVE UP: nothing read", flush=True)
            return 1
        time.sleep(a.poll)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
