"""ORDERS J69 (prereg/a_eye_paired.md): does brain A do better on H because he sees? Eight pairs, a seeing and a blind life each, one read.

    python -m experiments.brain_a.a_eye odds       how often the rule says yes, simulated; flies and reads nothing
    python -m experiments.brain_a.a_eye may
    python -m experiments.brain_a.a_eye fly 4      the first four pairs (one GPU week), then stops WITHOUT opening them
    python -m experiments.brain_a.a_eye fly 8      the rest, then the one read. Detach either from a clean worktree at the frozen pin
    python -m experiments.brain_a.a_eye read [LOST ...]     once; refuses while a life is away, unless it is named as lost
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

from experiments.brain_a import a_v7 as A, in_world as W
from experiments.brain_a.a_pilot_rate_probe import probe
from experiments.stay_alive import flip_p

PREREG = A.ROOT / "docs/research/prereg/a_eye_paired.md"
SRC, OUT = A.SRC, Path("/data/jack-logs/brain_a/a_eye")
SEEDS, SEES, BLIND = W.EYE_SEEDS, "eh", "ehz"
P_MAX, MORE_FOOD, FEWER_DEATHS, MIN_PAIRS = 0.05, 1.25, 0.67, 6


def lives(pairs: int = len(SEEDS)) -> list:
    return [(p, s) for i, s in enumerate(SEEDS[:pairs]) for p in ((SEES, BLIND) if i % 2 == 0 else (BLIND, SEES))]


def rule(ms, mb, ds, db) -> dict:
    """Meals per 1k and starvations per 100k, seeing and blind, by pair. One of the two must be sure, the other's sum must not point the other way (ruling 273)."""
    ms, mb, ds, db = (np.asarray(x, float) for x in (ms, mb, ds, db))
    p_food, p_life = flip_p(ms - mb), flip_p(db - ds)
    food = bool(p_food <= P_MAX and ms.sum() > 0 and ms.sum() >= MORE_FOOD * mb.sum())
    life = bool(p_life <= P_MAX and db.sum() > 0 and ds.sum() <= FEWER_DEATHS * db.sum())
    if food and ds.sum() > db.sum() or life and ms.sum() < mb.sum():
        says = "NOT SHOWN: food and staying alive point opposite ways"
    elif food or life:
        says = "SEEING HELPS A ON H: he " + " and ".join(w for w, ok in (("eats more", food), ("starves less", life)) if ok)
    else:
        says = "NOT SHOWN"
    return {"says": says, "p": {"meals": round(p_food, 4), "starvations": round(p_life, 4)},
            "seeing over blind": {k: round(a.sum() / b.sum(), 3) if b.sum() else None for k, a, b in (("meals", ms, mb), ("starvations", ds, db))}}


def judge(recs: dict) -> dict:
    rows, lost = {}, {}
    for s in SEEDS:
        why = {p: w for p in (SEES, BLIND) if (w := A.fault(recs.get((p, s)), p, s))}
        if why:
            lost[s] = why
            continue
        rows[s] = {p: (probe(recs[(p, s)])["late_rate_per_1k"], A.late_starved(recs[(p, s)]["lives"])) for p in (SEES, BLIND)}
    if len(rows) < MIN_PAIRS:
        res = {"says": f"NOT ANSWERED: {len(rows)} whole pairs, {MIN_PAIRS} needed"}
    else:
        res = rule(*([r[p][k] for r in rows.values()] for k in (0, 1) for p in (SEES, BLIND)))
    return dict(res, pairs={s: {p: {"meals per 1k": round(m, 3), "starved per 100k": round(d, 1)} for p, (m, d) in r.items()} for s, r in rows.items()},
                lost=lost)


def why_not(prereg: Path = PREREG, other: Path = A.PREREG, other_read: Path = A.OUT / "read.json") -> str | None:
    if not A.frozen(prereg):
        return "the page is not FROZEN"
    if A.frozen(other) and not Path(other_read).exists():
        return "a_pilot_v7.md is FROZEN and not read: the week's hours are its"
    return None


def read(src: Path = SRC, out: Path = OUT, prereg: Path = PREREG, lost=()) -> dict:
    if not A.frozen(prereg):
        raise SystemExit("REFUSED: the page is not FROZEN")
    once = Path(out) / "read.json"
    if once.exists():
        raise SystemExit(f"REFUSED: already read once: {once}")
    recs = {(p, s): A.record(p, s, src) for p, s in lives()}
    away = [n for (p, s), x in recs.items() if x is None and (n := W.pilot_name(s, False, p)) not in lost]
    if away or not any(recs.values()):
        raise SystemExit(f"REFUSED: not home: {away}. Name a life that is LOST after `read`; the read happens once")
    res = dict(judge(recs), read_at=time.strftime("%FT%TZ", time.gmtime()))
    Path(out).mkdir(parents=True, exist_ok=True)
    with open(once, "x") as h:
        h.write(json.dumps(res, indent=1) + "\n")
    return res


def fly(pairs: int, **k) -> int:
    k = {"src": SRC, "out": OUT, "may": why_not, "prereg": PREREG, "days": 9, **k}
    return A.fly(todo=lives(pairs), reader=read if pairs == len(SEEDS) else False, **k)


# ---- odds: what the rule can show. Seeing A from his four read lives on H; his blind twin is ONE life, so its scatter is a guess, given twice
SEEN = dict(meals=1.92, cv=0.15, starved=20.25, extra=0.255, rho=-0.7)      # 1.55/2.02/2.23/1.88 meals; 24/15/14/28 starvations in 150,000 decisions


def draw(rng, n, meals, cv, starved, extra=SEEN["extra"], rho=SEEN["rho"]):
    """n seeds: meals normal (never below 0), starvations Poisson round a rate that is lower where he eats more."""
    a, b = rng.standard_normal((2, n))
    b = rho * a + np.sqrt(1 - rho * rho) * b
    return np.maximum(0, meals * (1 + cv * a)), rng.poisson(starved * np.exp(extra * b - extra ** 2 / 2)) / 1.5


def odds(n_draws: int = 4000, pairs=(6, 8), seed: int = 1) -> list:
    rng, rows = np.random.default_rng(seed), []
    for food, death in ((1, 1), (1.25, .85), (1.5, .75), (2, .68), (2.2, .68), (1, .5), (1.5, 1), (1.5, 1.2)):
        row = {"true meals x": food, "true starvations x": death}
        for n in pairs:
            for cv in (0.15, 0.35):
                hits = []
                for _ in range(n_draws):
                    (ms, ds), (mb, db) = draw(rng, n, SEEN["meals"], SEEN["cv"], SEEN["starved"]), draw(rng, n, SEEN["meals"] / food, cv, SEEN["starved"] / death)
                    hits.append(rule(ms, mb, ds, db)["says"])
                row[f"{n} pairs, blind scatter {cv}"] = {"yes": round(np.mean([h.startswith("SEEING") for h in hits]), 3),
                                                         "by meals": round(np.mean(["eats more" in h for h in hits]), 3),
                                                         "by lives": round(np.mean(["starves less" in h for h in hits]), 3)}
        rows.append(row)
        print(json.dumps(row), flush=True)
    return rows


def main(a) -> int:
    if a[:1] == ["odds"]:
        return 0 if odds() else 1
    if a[:1] == ["may"]:
        print(why_not() or "it may fly", "| GPU hours left:", A.quota_left(), "| a life needs", A.LEFT_H)
        return 0
    if a[:1] == ["fly"] and a[1:] in (["4"], ["8"]):
        return fly(int(a[1]))
    if a[:1] == ["read"]:
        print(json.dumps(read(lost=a[1:]), indent=1))
        return 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
