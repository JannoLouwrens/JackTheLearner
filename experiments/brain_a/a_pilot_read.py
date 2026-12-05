"""J37 — brain A's pilot read (`docs/research/prereg/a_pilot_s2.md`, FROZEN): the three printed reads,
one command, once, when the pilot's lives are home. Built AHEAD of the harvest so no score is looked
at before the arithmetic is fixed (philosophy 4).

    python -m experiments.brain_a.a_pilot_read            # read what is home, write read.json ONCE
    python -m experiments.brain_a.a_pilot_read --dry DIR  # same arithmetic on DIR, writes nothing

Inputs (harvested by `in_world kernel --pilot SEED [--lr0]` to `in_world.OUT`):
  a_pilot_s2_s4101.json, a_pilot_s2_s4102.json, a_pilot_s2_s4101_lr0.json — each the kernel's run
  record + `lives` (one dict per life, the world's own meal counter), `seed`, `lr0`, `read`.

The prereg's reads, printed, deciding nothing:
  1. late-half meals a life per seed — `in_world.read_lives` on the record's raw lives (recomputed
     here; it must equal the kernel's embedded `read`, else the file is refused, not trusted);
  2. beside it, J32's B+K1 at the same 300k by the same rule: 13.5 late meals a life;
  3. the twin's late meals a life.
A file is REFUSED (counted as lost, never read) when its seed / lr0 / identity disagree with its
name. A missing life is "lost" — the prereg: a session lost is not re-bought; read what is home.

Branch labels: the frozen prereg names its branches in words ("the twin eats like the learner",
"A eats late") with no number. This reader prints them ONLY as `branch(proposed)` under the default
put to the Director (INBOX QUESTION 12-05 20:45): VOID if the twin's late meals a life >= seed
4101's; "eats late" on a seed = its late meals a life > the twin's. The numbers print regardless.
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

from experiments.brain_a import in_world as W

B_BESIDE = {"late_meals_a_life": 13.5, "late_sustained": 0.352, "runs": 20,
            "src": "J32 B+K1 cut at 300k, experiments/forge/r2_ruler.py, metric ff3b46358c5b"}
LIVES = {"s4101": (4101, False), "s4102": (4102, False), "twin_s4101": (4101, True)}
READ_DIR = Path("/data/jack-logs/brain_a/a_pilot/read")


def _fname(seed: int, lr0: bool) -> str:
    return W.pilot_name(seed, lr0) + ".json"


def read_one(src: Path, seed: int, lr0: bool) -> dict:
    f = src / _fname(seed, lr0)
    if not f.exists():
        return {"state": "lost", "why": f"{f.name} not home"}
    rec = json.loads(f.read_text())
    bad = []
    if rec.get("seed") != seed:
        bad.append(f"seed {rec.get('seed')} != {seed}")
    if bool(rec.get("lr0")) != lr0:
        bad.append(f"lr0 {rec.get('lr0')} != {lr0}")
    for k, want in (("world", "s2"), ("preset", "a2off"), ("total", W.PILOT_N)):
        if k in rec and rec[k] != want:
            bad.append(f"{k} {rec[k]!r} != {want!r}")
    if not isinstance(rec.get("lives"), list):
        bad.append("no raw lives list")
    if bad:
        return {"state": "refused", "why": "; ".join(bad)}
    with tempfile.TemporaryDirectory() as d:
        with open(Path(d) / "lives_harvest.jsonl", "w") as fh:
            for life in rec["lives"]:
                fh.write(json.dumps(life) + "\n")
        try:
            r = W.read_lives(d)
        except ValueError as e:
            return {"state": "refused", "why": str(e)}
    emb = rec.get("read") or {}
    if "error" not in emb and emb and any(emb.get(k) != r[k] for k in r):
        return {"state": "refused", "why": f"recomputed read {r} != kernel's {emb}"}
    return {"state": "home", "read": r, "cut": rec.get("cut"), "last_step": rec.get("last_step"),
            "rc": rec.get("rc")}


def branches(got: dict) -> list:
    """Proposed labels only (see module doc); never a verdict."""
    def late(k):
        g = got[k]
        return g["read"]["late_meals_a_life"] if g["state"] == "home" else None
    tw, a1, a2 = late("twin_s4101"), late("s4101"), late("s4102")
    out = []
    if tw is None:
        out.append("twin not home: VOID gate cannot be read; seeds printed only")
        return out
    if a1 is not None and tw >= a1:
        out.append("branch(proposed): VOID — the twin eats like the learner (twin >= s4101)")
        return out
    eats = {k: (v is not None and v > tw) for k, v in (("s4101", a1), ("s4102", a2))}
    if a2 is None:
        out.append("branch(proposed): one seed — S2 not answered (ruling 177)"
                   + ("; s4101 eats late" if eats["s4101"] else "; s4101 does not eat late"))
    elif all(eats.values()):
        out.append("branch(proposed): A eats late on both seeds -> S2 answered 'A learns here'")
    else:
        out.append("branch(proposed): A does not eat late on both seeds -> written as the pilot's "
                   "reading, NOT a verdict on A; curves to INBOX")
    return out


def read(src: Path) -> dict:
    got = {k: read_one(src, s, l) for k, (s, l) in LIVES.items()}
    return {"lives": got, "beside_B": B_BESIDE, "branches": branches(got),
            "prereg": "docs/research/prereg/a_pilot_s2.md (FROZEN)"}


def _print(res: dict) -> None:
    for k, g in res["lives"].items():
        if g["state"] == "home":
            r = g["read"]
            print(f"{k:11s} late meals a life {r['late_meals_a_life']}  (late lives {r['late_lives']}"
                  f" of {r['lives']}; cut {g['cut']}, last_step {g['last_step']})")
        else:
            print(f"{k:11s} {g['state'].upper()}: {g['why']}")
    print(f"beside: B+K1 @300k {B_BESIDE['late_meals_a_life']} late meals a life "
          f"({B_BESIDE['runs']} runs)")
    for b in res["branches"]:
        print(b)


def main(argv) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry", type=Path, default=None, help="read DIR's files; write nothing, no once-guard")
    ap.add_argument("--out", type=Path, default=READ_DIR)
    ap.add_argument("--src", type=Path, default=Path(W.OUT), help=argparse.SUPPRESS)   # tests only
    ap.add_argument("--accept-lost", action="append", default=[], choices=sorted(LIVES),
                    help="a life whose session is LOST (Kaggle error/refusal/never seated in W49), "
                         "named so the once-read may go ahead without it")
    a = ap.parse_args(argv[1:])
    if a.dry is not None:
        _print(read(a.dry))
        return 0
    rec = a.out / "read.json"
    if rec.exists():
        print("REFUSED: the pilot was already read (%s). The read happens once." % rec)
        return 2
    res = read(a.src)
    waiting = [k for k, g in res["lives"].items() if g["state"] == "lost" and k not in a.accept_lost]
    if waiting or all(g["state"] != "home" for g in res["lives"].values()):
        print("INCOMPLETE: not home %s (name a LOST one with --accept-lost); nothing written" % waiting)
        _print(res)
        return 3
    a.out.mkdir(parents=True, exist_ok=True)
    rec.write_text(json.dumps(res, indent=1, default=str))
    _print(res)
    print("WROTE", rec)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
