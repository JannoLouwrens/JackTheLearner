"""J37 — brain A's pilot read (`docs/research/prereg/a_pilot_s2.md`, FROZEN): the three printed reads,
one command, once, when the pilot's lives are home. Built AHEAD of the harvest so no score is looked
at before the arithmetic is fixed (philosophy 4).

    python -m experiments.brain_a.a_pilot_read            # read what is home, write read.json ONCE
    python -m experiments.brain_a.a_pilot_read --dry DIR  # same arithmetic on DIR, writes nothing
    python -m experiments.brain_a.a_pilot_read --pilot e2 # J54: a_pilot_e2.md (4103, 4104, twin 4103,
                                                          # world e2nb) -> /data/jack-logs/brain_a/a_pilot_e2/read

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
from experiments.brain_a.a_pilot_rate_probe import rate as _rate

B_BESIDE = {"late_meals_a_life": 13.5, "late_sustained": 0.352, "runs": 20,
            "src": "J32 B+K1 cut at 300k, experiments/forge/r2_ruler.py, metric ff3b46358c5b"}
LIVES = {"s4101": (4101, False), "s4102": (4102, False), "twin_s4101": (4101, True)}
READ_DIR = Path("/data/jack-logs/brain_a/a_pilot/read")

# J54 (3) — `docs/research/prereg/a_pilot_e2.md` (FROZEN 12-14): a_pilot_s2's shape and bar, ONLY the
# world differs (e2nb). Built 12-14 ~22:30Z, before any e2 life was home. Its read 2 prints E2-B (B on
# `name`), E2-B's eye-zeroed twin, A on bins16 s4101 and B+K1 @300k; the bar (ruling 182) is unchanged,
# the first learner seed gating VOID exactly as 4101 did. `--pilot s2` (the default) reads as before.
PILOT_CFG = {
    "s2": {"lives": LIVES, "world": "s2", "first": "s4101", "second": "s4102", "twin": "twin_s4101",
           "read_dir": READ_DIR, "beside": {"B+K1 @300k": [B_BESIDE["late_meals_a_life"]]},
           "prereg": "docs/research/prereg/a_pilot_s2.md (FROZEN)"},
    "e2": {"lives": {"s4103": (4103, False), "s4104": (4104, False), "twin_s4103": (4103, True)},
           "world": "e2nb", "first": "s4103", "second": "s4104", "twin": "twin_s4103",
           "read_dir": Path("/data/jack-logs/brain_a/a_pilot_e2/read"),
           "beside": {"E2-B (B, name eye) s3101-3103": [0.69, 0.57, 1.30],
                      "E2-B eye-zeroed twin s3101-3103": [5.84, 9.55, 12.20],
                      "A on bins16 s4101 (a_pilot_s2)": [8.0],
                      "B+K1 @300k on bins16": [B_BESIDE["late_meals_a_life"]]},
           "prereg": "docs/research/prereg/a_pilot_e2.md (FROZEN)"},
    # J58 — `a_pilot_h.md` (DRAFT 12-16, built before any h life flew): the e2 pilot with ONLY the eye
    # moved to e2c's H. Ruling 219 (c): VOID is read FIRST and ALONE against a twin floor fixed in the
    # text (2.84 = 2 x the highest prior lr-0 A twin, 1.42 on namebits), never against a learner seed.
    "h": {"lives": {"s4103": (4103, False), "s4104": (4104, False), "twin_s4103": (4103, True)},
          "world": "e2h", "first": "s4103", "second": "s4104", "twin": "twin_s4103",
          "void_floor": 2.84,
          "read_dir": Path("/data/jack-logs/brain_a/a_pilot_h/read"),
          "beside": {"B on H (E2CM-H) s3101-3103": [9.54, 1.24, 10.92],
                     "B blind (E2CM-Z) s3101-3103": [2.91, 1.21, 1.65],
                     "A on bins16 s4101 (a_pilot_s2)": [8.0],
                     "A on namebits (a_pilot_e2, VOID) s4103/s4104/twin": [0.93, 1.49, 1.42]},
          "prereg": "docs/research/prereg/a_pilot_h.md (DRAFT until stamped)"},
    # J60 (c) A-H2 — `a_pilot_h2.md` (DRAFT 12-22, built before any h2 life flew): the h pilot on seeds
    # 4105/4106, nothing else moved. No twin of its own: the twin, 4103 and 4104 are taken from the h
    # pilot's ONCE-read record (exact values; refused if it is missing or does not say what the text
    # says). A seed eats late by ruling 182 against that twin; A eats on H iff >= 3 of the 4 seeds do.
    "h2": {"lives": {"s4105": (4105, False), "s4106": (4106, False)},
           "world": "e2h", "prior_read": Path("/data/jack-logs/brain_a/a_pilot_h/read/read.json"),
           "prior_text": {"twin_s4103": 1.37, "s4103": 1.75, "s4104": 21.82}, "need": 3,
           # J62 / ruling 241: R2 decides — late meals per 1k decisions in 150k-300k, EVERY training life
           # prorated to the window (unfinished included); a seed eats iff >= 2 x the twin's rate by this
           # code on the twin's once-read record. Bar printed in the frozen text: 0.18843 (2 x 0.094216).
           "r2_twin_rec": Path("/data/jack-logs/brain_a/in_world/a_pilot_h_s4103_lr0.json"),
           "r2_twin_text": 0.094216, "r2_bar_text": 0.18843,
           "read_dir": Path("/data/jack-logs/brain_a/a_pilot_h2/read"),
           "beside": {"B on H (E2CM-H) s3101-3103": [9.54, 1.24, 10.92],
                      "B blind (E2CM-Z) s3101-3103": [2.91, 1.21, 1.65]},
           "prereg": "docs/research/prereg/a_pilot_h2.md (DRAFT until stamped)"},
    # A blind on H (`a_pilot_hz.md`, DRAFT 12-23, built before it flew): one life, 4105, eye zeroed; read by
    # late_rate against the four SEEING lives' rates as printed in a_pilot_h2.md (recomputed or refused).
    "hz": {"lives": {"z4105": (4105, False)}, "world": "e2hz", "min_late_decisions": 100_000,
           "sighted": {"a_pilot_h_s4103.json": 0.388, "a_pilot_h_s4104.json": 0.505,
                       "a_pilot_h2_s4105.json": 0.558, "a_pilot_h2_s4106.json": 0.470},
           "sighted_dir": Path("/data/jack-logs/brain_a/in_world"),
           "read_dir": Path("/data/jack-logs/brain_a/a_pilot_hz/read"),
           "beside": {"late meals per 1k, B blind on E2CM-Z s3101-3103": [0.689, 0.349, 0.447],
                      "late meals per 1k, A never trains s4103": [0.094]},
           "prereg": "docs/research/prereg/a_pilot_hz.md (DRAFT until stamped)"},
}


def late_decisions(lives: list) -> int:
    """4 x the decisions lived inside PILOT_LATE (a whole run says 600,000): hz's floor as it was read; use a_v7.late_lived."""
    n, (lo, hi) = W.NUM_ENVS, W.PILOT_LATE
    return sum(max(0, min(n * (l["start"] + l["decisions"]), hi) - max(n * l["start"], lo))
               for l in lives if l.get("train", True) and l["cause"] != "cut")


def branches_hz(got: dict, C: dict) -> list:
    """a_pilot_hz.md: can the claim "A eats THROUGH H" survive a blind A? One life can sink it, never prove it."""
    see = {}
    for f, want in C["sighted"].items():
        p = Path(C["sighted_dir"]) / f
        v = late_rate(json.loads(p.read_text())["lives"]) if p.exists() else None
        if v is None or round(v, 3) != want:
            return [f"REFUSED — {f}: {v} is not the text's {want}"]
        see[f] = v
    g = got["z4105"]
    if g["state"] != "home" or g["late_decisions"] < C["min_late_decisions"]:
        return ["not answered — the blind life is not readable (a_pilot_hz.md)"]
    z, low = g["late_rate_per_1k"], min(see.values())
    tail = f" (blind {z:.3f} late meals per 1k decisions; seeing {', '.join(f'{v:.3f}' for v in see.values())})"
    if z >= low:
        return ["SUNK: a blind A eats like a seeing one -> 'through H' is withdrawn" + tail]
    if 2 * z <= low:
        return ["SURVIVES: all four seeing lives eat >= 2 x the blind one; one seed, not proof" + tail]
    return ["NOT SETTLED: blind below every seeing life, but not by 2 x" + tail]


def prior_h(C: dict) -> dict:
    """The h pilot's once-read late meals a life (exact), checked against the numbers the h2 text names."""
    f = C["prior_read"]
    if not Path(f).exists():
        raise ValueError(f"prior read {f} missing: h2 has no twin without it")
    lives = json.loads(Path(f).read_text())["lives"]
    out = {}
    for k, want in C["prior_text"].items():
        g = lives.get(k, {})
        v = g.get("read", {}).get("late_meals_a_life") if g.get("state") == "home" else None
        if v is None or round(v, 2) != want:
            raise ValueError(f"prior read {k} = {v} != the text's {want}")
        out[k] = v
    return out


_H2 = {"yes": "A eats on H at 300k ({n} of 4 seeds eat late, B's 2-of-3 rate or better) -> INBOX first "
              "line; an A arm at 1M is worth pricing (the sitting)",
       "coin": "A as reliable as a coin on H at 300k (2 of 4) — no arm",
       "no": "A is not raced on H at 300k ({n} of 4 eat late)",
       "short": "not answered — {miss} not readable (a_pilot_h2.md; not re-bought)"}


def late_rate(lives: list):
    """R2 (a_pilot_h2.md, J62): late meals per 1,000 decisions in PILOT_LATE over EVERY training life,
    each life's meals prorated to the decisions that fall in the window — an unfinished life counts. A
    "cut" prefix a later segment recorded whole is dropped (as read_lives does). None = no decision in
    the window (not readable)."""
    tr = [l for l in lives if l.get("train", True)]
    whole = {(l.get("seed"), l["start"], l.get("segment", 0)) for l in tr if l["cause"] != "cut"}
    tr = [l for l in tr if not (l["cause"] == "cut" and any(
        k[:2] == (l.get("seed"), l["start"]) and k[2] > l.get("segment", 0) for k in whole))]
    # the frozen h2 / hz texts' unit: per 4,000 decisions lived, called "per 1k" there. Their lines are ratios of A to A.
    r = _rate(tr, *W.PILOT_LATE, n=W.NUM_ENVS)
    return None if r is None else r / W.NUM_ENVS


def r2_bar(C: dict) -> tuple:
    """(twin rate, bar) from the twin's once-read record, refused unless it says what the text prints."""
    f = C["r2_twin_rec"]
    if not Path(f).exists():
        raise ValueError(f"twin record {f} missing: R2 has no bar without it")
    tw = late_rate(json.loads(Path(f).read_text())["lives"])
    if tw is None or round(tw, 6) != C["r2_twin_text"] or round(2 * tw, 5) != C["r2_bar_text"]:
        raise ValueError(f"twin rate {tw} / bar {None if tw is None else 2 * tw} != the text's "
                         f"{C['r2_twin_text']} / {C['r2_bar_text']}")
    return tw, 2 * tw


_R2 = {"yes": "A eats on H at 300k (R2: 4105 AND 4106 both eat late) -> INBOX first line; next slot "
              "prices A's arm in stage2_race_h.md (the sitting chooses the length)",
       "coin": "a coin on H at 300k (R2: 1 of 2 new seeds eats) — no A arm; the sitting weighs E4's eye",
       "no": "A is not raced on H at 300k (R2: neither new seed eats)",
       "short": "not answered — {miss} not readable by R2 (a_pilot_h2.md; not re-bought)"}


def branches_r2(got: dict, C: dict) -> str:
    try:
        tw, bar = r2_bar(C)
    except ValueError as e:
        return f"R2 (decides): REFUSED — {e}"
    lab = {}
    for k in C["lives"]:
        v = got[k].get("late_rate_per_1k") if got[k]["state"] == "home" else None
        lab[k] = "not readable" if v is None else ("eats late" if v >= bar else "does not eat late")
    each = ", ".join(f"{k} {got[k].get('late_rate_per_1k')} {v}" for k, v in lab.items())
    miss = [k for k, v in lab.items() if v == "not readable"]
    tail = f" ({each}; twin rate {tw:.6f}, bar {bar:.5f} late meals per 1k decisions)"
    if miss:
        return "R2 (decides): " + _R2["short"].format(miss=miss) + tail
    n = sum(v == "eats late" for v in lab.values())
    return "R2 (decides): " + _R2["yes" if n == 2 else ("coin" if n == 1 else "no")] + tail


def branches_h2(got: dict, C: dict) -> list:
    """a_pilot_h2.md's rule. Each seed: ruling 182 against the h twin; count over 4103-4106."""
    try:
        pr = prior_h(C)
    except ValueError as e:
        return [f"{RULING}: REFUSED — {e}"]
    tw = pr["twin_s4103"]
    lab = {"s4103": seed_label(pr["s4103"], tw), "s4104": seed_label(pr["s4104"], tw)}
    for k in C["lives"]:
        g = got[k]
        lab[k] = seed_label(g["read"]["late_meals_a_life"], tw) if g["state"] == "home" else "not readable"
    each = ", ".join(f"{k} {v}" for k, v in lab.items())
    miss = [k for k, v in lab.items() if v == "not readable"]
    if miss:
        return [f"{RULING}: " + _H2["short"].format(miss=miss) + f" ({each}; twin {tw:.2f})"]
    n = sum(v == "eats late" for v in lab.values())
    key = "yes" if n >= C["need"] else ("coin" if n == 2 else "no")
    return [f"{RULING}: " + _H2[key].format(n=n) + f" ({each}; twin {tw:.2f})"]


def _fname(seed: int, lr0: bool, pilot: str = "s2") -> str:
    return W.pilot_name(seed, lr0, pilot) + ".json"


def read_one(src: Path, seed: int, lr0: bool, pilot: str = "s2") -> dict:
    f = src / _fname(seed, lr0, pilot)
    if not f.exists():
        return {"state": "lost", "why": f"{f.name} not home"}
    rec = json.loads(f.read_text())
    bad = []
    if rec.get("seed") != seed:
        bad.append(f"seed {rec.get('seed')} != {seed}")
    if bool(rec.get("lr0")) != lr0:
        bad.append(f"lr0 {rec.get('lr0')} != {lr0}")
    for k, want in (("world", PILOT_CFG[pilot]["world"]), ("preset", "a2off"), ("total", W.PILOT_N)):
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
    out = {"state": "home", "read": r, "cut": rec.get("cut"), "last_step": rec.get("last_step"),
           "rc": rec.get("rc")}
    if "r2_twin_rec" in PILOT_CFG[pilot]:
        out["late_rate_per_1k"] = late_rate(rec["lives"])
    if "sighted" in PILOT_CFG[pilot]:
        out["late_rate_per_1k"] = late_rate(rec["lives"])
        out["late_decisions"] = late_decisions(rec["lives"])
    return out


RULING = "branch (ruling 182)"


def seed_label(v, tw) -> str:
    """Ruling 182: a seed "eats late" iff its late meals a life >= 2 x the twin's AND >= the twin's
    + 1.0; a seed with no complete late life is "not readable", never "does not eat"."""
    if v is None:
        return "not readable"
    return "eats late" if (v >= 2.0 * tw and v >= tw + 1.0) else "does not eat late"


# what each branch says, per pilot (the e2 words are a_pilot_e2.md's "Branches", frozen 12-14)
_SAYS = {
    "s2": {"one": "one seed — S2 not answered (ruling 177)",
           "both": "A eats late on both seeds -> S2 answered 'A learns here'",
           "falls": "A does not eat late on both seeds -> written as the pilot's reading, "
                    "NOT a verdict on A; curves to INBOX",
           "unclear": "not readable — S2 not answered"},
    "e2": {"one": "one seed — not answered (a_pilot_e2.md; not re-bought)",
           "both": "A eats late on both seeds, twin does not -> INBOX first line 'A eats where B fell'",
           "falls": "A does not eat late on both seeds -> read beside J53's three-arm read "
                    "(e2b_why_blind); the pilot's reading, NOT a verdict on A",
           "unclear": "not readable — not answered"},
    "h": {"one": "one seed — not answered (a_pilot_h.md; not re-bought)",
          "both": "A eats late on both seeds -> INBOX first line 'A eats through H'; the sitting drafts "
                  "stage2_race_e2.md on H",
          "falls": "A below B's 2-of-3 on H at 300k (pilot) — no verdict; the sitting weighs 1M",
          "unclear": "not readable — not answered"},
}


def branches(got: dict, pilot: str = "s2") -> list:
    """Ruling 182's labels (set 20:56Z 12-05, before any pilot life was home). A reading, never a
    verdict: the frozen prereg's pilot decides nothing. pilot="e2": the same rule on 4103/4104/twin 4103."""
    if "sighted" in PILOT_CFG[pilot]:
        return branches_hz(got, PILOT_CFG[pilot])
    if "prior_read" in PILOT_CFG[pilot]:
        C = PILOT_CFG[pilot]
        r1 = branches_h2(got, C)
        if "r2_twin_rec" in C:           # J62: R2 decides; R1 printed beside, deciding nothing
            return [branches_r2(got, C)] + ["R1 (beside, decides nothing): " + b for b in r1]
        return r1
    C, say = PILOT_CFG[pilot], _SAYS[pilot]
    k1, k2, kt = C["first"], C["second"], C["twin"]

    def late(k):
        g = got[k]
        return g["read"]["late_meals_a_life"] if g["state"] == "home" else None
    tw, a1, a2 = late(kt), late(k1), late(k2)
    if tw is None:
        why = "not home" if got[kt]["state"] != "home" else "no complete late life"
        return [f"{RULING}: not readable — twin {why}: the VOID gate cannot be read; numbers printed only"]
    if "void_floor" in C:             # ruling 219 (c): the twin alone, against a floor fixed before launch
        if tw >= C["void_floor"]:
            return [f"{RULING}: VOID — the twin's own late meals a life {tw} >= the fixed floor "
                    f"{C['void_floor']}: the world leaks reward -> INBOX first line (no learner branch)"]
        ls = {k: seed_label(late(k), tw) for k in (k1, k2) if got[k]["state"] == "home"}
        each = ", ".join(f"{k} {v}" for k, v in ls.items())
        if len(ls) < 2:
            return [f"{RULING}: {say['one']}; {each or 'no learner seed home'}"]
        if all(v == "eats late" for v in ls.values()):
            return [f"{RULING}: {say['both']} ({each})"]
        if "does not eat late" in ls.values():
            return [f"{RULING}: {say['falls']} ({each})"]
        return [f"{RULING}: {say['unclear']} ({each})"]
    if a1 is None:
        why = "not home" if got[k1]["state"] != "home" else "no complete late life"
        return [f"{RULING}: not readable — {k1} {why}: the VOID gate cannot be read; numbers printed only"]
    if tw >= a1:
        return [f"{RULING}: VOID — the twin eats like the learner (twin {tw} >= {k1} {a1}); "
                "world leaks reward -> INBOX first line"]
    l1 = seed_label(a1, tw)
    if got[k2]["state"] != "home":
        return [f"{RULING}: {say['one']}; {k1} {l1}"]
    l2 = seed_label(a2, tw)
    each = f"{k1} {l1}, {k2} {l2}"
    if l1 == l2 == "eats late":
        return [f"{RULING}: {say['both']} ({each})"]
    if "does not eat late" in (l1, l2):
        return [f"{RULING}: {say['falls']} ({each})"]
    return [f"{RULING}: {say['unclear']} ({each})"]


def read(src: Path, pilot: str = "s2") -> dict:
    C = PILOT_CFG[pilot]
    got = {k: read_one(src, s, l, pilot) for k, (s, l) in C["lives"].items()}
    out = {"lives": got, "beside_B": B_BESIDE, "branches": branches(got, pilot), "prereg": C["prereg"]}
    if pilot != "s2":
        out["pilot"], out["beside"] = pilot, C["beside"]
    return out


def _print(res: dict) -> None:
    for k, g in res["lives"].items():
        if g["state"] == "home":
            r = g["read"]
            print(f"{k:11s} late meals a life {r['late_meals_a_life']}  (late lives {r['late_lives']}"
                  f" of {r['lives']}; cut {g['cut']}, last_step {g['last_step']})"
                  + (f"  | R2 late meals per 1k decisions {g['late_rate_per_1k']}"
                     if "late_rate_per_1k" in g else ""))
        else:
            print(f"{k:11s} {g['state'].upper()}: {g['why']}")
    if "beside" in res:
        for name, v in res["beside"].items():
            print(f"beside: {name}: {' / '.join(str(x) for x in v)} late meals a life")
    else:
        print(f"beside: B+K1 @300k {B_BESIDE['late_meals_a_life']} late meals a life "
              f"({B_BESIDE['runs']} runs)")
    for b in res["branches"]:
        print(b)


def main(argv) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry", type=Path, default=None, help="read DIR's files; write nothing, no once-guard")
    ap.add_argument("--pilot", choices=sorted(PILOT_CFG), default="s2",
                    help="s2 = a_pilot_s2.md (read 12-06); e2 = a_pilot_e2.md (J54, the fixed eye)")
    ap.add_argument("--out", type=Path, default=None, help="default: the pilot's own read dir")
    ap.add_argument("--src", type=Path, default=Path(W.OUT), help=argparse.SUPPRESS)   # tests only
    ap.add_argument("--accept-lost", action="append", default=[],
                    choices=sorted({k for C in PILOT_CFG.values() for k in C["lives"]}),
                    help="a life whose session is LOST (Kaggle error/refusal/never seated in W49), "
                         "named so the once-read may go ahead without it")
    a = ap.parse_args(argv[1:])
    C = PILOT_CFG[a.pilot]
    bad = [k for k in a.accept_lost if k not in C["lives"]]
    if bad:
        print(f"REFUSED: --accept-lost {bad} is not a life of the {a.pilot} pilot {sorted(C['lives'])}")
        return 2
    if a.dry is not None:
        _print(read(a.dry, a.pilot))
        return 0
    if a.out is None:
        a.out = C["read_dir"]
    rec = a.out / "read.json"
    if rec.exists():
        print("REFUSED: the pilot was already read (%s). The read happens once." % rec)
        return 2
    res = read(a.src, a.pilot)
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
