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
"A eats late") with no number; ruling 182 (12-05 20:56Z, before any life was home) numbered them:
VOID iff the twin's late meals a life >= seed 4101's; a seed "eats late" iff its late meals a life
>= 2 x the twin's AND >= the twin's + 1.0; between = "does not eat late" (a reading, not a verdict);
a seed with no complete late life = "not readable", never "does not eat". The prereg is not edited.
Labels print as `branch (ruling 182)`; the numbers print regardless.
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


RULING = "branch (ruling 182)"


def seed_label(v, tw) -> str:
    """Ruling 182: a seed "eats late" iff its late meals a life >= 2 x the twin's AND >= the twin's
    + 1.0; a seed with no complete late life is "not readable", never "does not eat"."""
    if v is None:
        return "not readable"
    return "eats late" if (v >= 2.0 * tw and v >= tw + 1.0) else "does not eat late"


def branches(got: dict) -> list:
    """Ruling 182's labels (set 20:56Z 12-05, before any pilot life was home). A reading, never a
    verdict: the frozen prereg's pilot decides nothing."""
    def late(k):
        g = got[k]
        return g["read"]["late_meals_a_life"] if g["state"] == "home" else None
    tw, a1, a2 = late("twin_s4101"), late("s4101"), late("s4102")
    if tw is None:
        why = "not home" if got["twin_s4101"]["state"] != "home" else "no complete late life"
        return [f"{RULING}: not readable — twin {why}: the VOID gate cannot be read; numbers printed only"]
    if a1 is None:
        why = "not home" if got["s4101"]["state"] != "home" else "no complete late life"
        return [f"{RULING}: not readable — s4101 {why}: the VOID gate cannot be read; numbers printed only"]
    if tw >= a1:
        return [f"{RULING}: VOID — the twin eats like the learner (twin {tw} >= s4101 {a1}); "
                "world leaks reward -> INBOX first line"]
    l1 = seed_label(a1, tw)
    if got["s4102"]["state"] != "home":
        return [f"{RULING}: one seed — S2 not answered (ruling 177); s4101 {l1}"]
    l2 = seed_label(a2, tw)
    each = f"s4101 {l1}, s4102 {l2}"
    if l1 == l2 == "eats late":
        return [f"{RULING}: A eats late on both seeds -> S2 answered 'A learns here' ({each})"]
    if "does not eat late" in (l1, l2):
        return [f"{RULING}: A does not eat late on both seeds -> written as the pilot's reading, "
                f"NOT a verdict on A; curves to INBOX ({each})"]
    return [f"{RULING}: not readable — S2 not answered ({each})"]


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
