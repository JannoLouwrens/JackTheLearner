"""Which of his senses feed him? Each is hidden while he plays. Page: docs/research/prereg/senses_hidden.md (rule, odds, limits). A look: no learner, no seat.

    /data/venvs/jack-std/bin/python -m experiments.senses_hidden play BRAIN OUT.jsonl     one brain's 7 births x 8 arms
    ... -m experiments.senses_hidden read FOLDER                                          once
    ... -m experiments.senses_hidden odds
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from experiments import hungry_strong as h

BRAINS, BIRTHS, CAP = tuple(range(1461, 1471)), 7, 450          # 450: the decision at which an unfed life born at .4 goes dry
FILED = "/data/jack-research/sec38_pay/ours/hungry_strong"
SENSE = dict(eye=(0, 80), ear=(80, 96), touch=(96, 104), motion=(104, 116), needs=(116, 122))
HIDE = {"T": (), "T2": (), **{s: (s,) for s in SENSE}, "three": ("ear", "touch", "needs")}
P = .01                                                          # .05 over the five senses


def births(b):
    return range(23100 + 20 * (b - 1461), 23100 + 20 * (b - 1461) + BIRTHS)


def hide(o, arm, donor):
    """donor: one whole look of another of his lives. Only the named senses are taken from it."""
    o = np.array(o, float)
    for s in HIDE[arm]:
        i, j = SENSE[s]
        o[i:j] = donor[i:j]
    return o


def life(z, seed, arm, bank=None, cap=CAP) -> tuple:
    """(row, looks as they truly were). bank: looks of his OTHER births in order, played on from a random place, so a false sense still changes as a true one does."""
    from experiments import drives
    from experiments.pilot_b2 import PILOT_RULE as R, pilot_world
    env = pilot_world("R3-BK1", R["food_floor_only"], R["eye_frame"], R["motor_frame"], R["native_substep"])(seed)
    env.reset(seed=seed)
    je = env.unwrapped
    w = je.w
    i = w.drives.state.i
    w.drives.state, w._prev_drive = drives.DriveState(e=h.E0, i=i), drives.DriveState(e=h.E0, i=i)
    o = np.asarray(je._obs(w.observe()), float)
    if o.shape != (122,):
        raise ValueError("not the room's senses")
    a, end, looks = h.Actor(z, np.random.default_rng([seed, int(arm == "T2")])), "cap", []
    at = int(np.random.default_rng([seed, 7]).integers(len(bank))) if HIDE[arm] else 0
    for t in range(cap):
        looks.append(o)
        x = hide(o, arm, bank[(at + t) % len(bank)]) if HIDE[arm] else o
        o, _, term, _, info = env.step(a.act(x))
        o = np.asarray(o, float)
        if info["meals_this_life"] > 0 or term:
            end = "ate" if info["meals_this_life"] > 0 else str(info.get("death_cause"))
            break
    return dict(seed=seed, arm=arm, end=end, n=t + 1), np.array(looks)


def play(b, out):
    z = dict(np.load(f"{FILED}/brains/{b}.npz", allow_pickle=False))
    with open(out, "x") as f:
        def put(r):
            f.write(json.dumps(dict(r, brain=b)) + "\n")
            f.flush()
        true = {}
        for s in births(b):
            r, true[s] = life(z, s, "T")
            put(r)
        for s in births(b):
            bank = np.concatenate([true[k] for k in true if k != s])
            for arm in HIDE:
                if arm != "T":
                    put(life(z, s, arm, bank)[0])


def wait(r) -> int:
    """Decisions he went without food, of 450. A life that ended unfed went without to the end."""
    return r["n"] if r["end"] == "ate" else CAP


def flip(d) -> float:
    """Exact one-sided sign-flip p that the sum of d is this large."""
    d = np.asarray(d, int)
    way = np.ones(1)
    for x in np.abs(d):
        way = np.convolve(way, np.r_[.5, np.zeros(x - 1), .5] if x else [1.0])
    return float(way[(int(d.sum()) + int(np.abs(d).sum())) // 2:].sum())


def judge(W) -> dict:
    """W: {arm: [summed wait of each brain]}."""
    d = {a: np.array(W[a], int) - np.array(W["T"], int) for a in HIDE}
    p = {a: flip(d[a]) for a in HIDE if a != "T"}
    out = dict(p={a: round(v, 4) for a, v in p.items()}, p_eats_sooner={a: round(flip(-d[a]), 4) for a in p},
               mean_wait={a: round(float(np.mean(W[a])) / BIRTHS, 1) for a in HIDE}, more_by_brain={a: [int(x) for x in d[a]] for a in p})
    if 2 * min(p["T2"], flip(-d["T2"])) < .02:
        return dict(out, says="VOID: two lives with nothing hidden differ")
    if p["eye"] > P:
        return dict(out, says="CANNOT TELL: even the eye is not shown to feed him here")
    return dict(out, says={s: "HE USES IT" if p[s] <= P else "NOT SHOWN" for s in SENSE})


def read_rows(rows) -> dict:
    got = {(r["brain"], r["seed"], r["arm"]): r for r in rows}
    if len(got) != len(rows) or set(got) != {(b, s, a) for b in BRAINS for s in births(b) for a in HIDE}:
        return dict(says="VOID: lives missing, doubled or not asked for")
    out = judge({a: [sum(wait(got[b, s, a]) for s in births(b)) for b in BRAINS] for a in HIDE})
    return dict(out, fed_of_70={a: sum(r["end"] == "ate" for k, r in got.items() if k[2] == a) for a in HIDE})


def read(folder) -> dict:
    d = Path(folder)
    if (d / "read.json").exists():
        raise SystemExit("REFUSED: read once already")
    r = read_rows([json.loads(x) for b in BRAINS for x in open(d / f"{b}.jsonl")])
    (d / "read.json").write_text(json.dumps(r, indent=1))
    return r


def odds(draws=2000):
    """His own 14 filed lives a brain (W, W2), drawn again. Hidden: a share of the lives he would have fed in end unfed instead."""
    pool = {b: [wait(dict(end=r["end"] if r["n"] <= CAP else "cap", n=r["n"])) for r in map(json.loads, open(f"{FILED}/{b}.jsonl")) if r["arm"] in ("W", "W2")] for b in BRAINS}
    g = np.random.default_rng(0)
    draw = lambda lost=0.: [int(np.where(g.random(BIRTHS) < lost, CAP, g.choice(pool[b], BIRTHS)).sum()) for b in BRAINS]
    for lost in (0., .1, .2, .3, .5):
        print(f"{lost:.0%} of his meals lost: shown {np.mean([flip(np.subtract(draw(lost), draw())) <= P for _ in range(draws)]):.3f}", flush=True)


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[:1] == ["play"]:
        play(int(a[1]), a[2])
    elif a[:1] == ["read"]:
        print(json.dumps(read(a[1]), indent=1))
    elif a[:1] == ["odds"]:
        odds()
    else:
        sys.exit(__doc__)
