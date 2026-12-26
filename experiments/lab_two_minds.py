"""LAB 12-26: two nets in one body, the wheel passing between them. Is a jam at a wall one net's fault, or every net's? (Learning core.)

THE BET. Brain B's nets are wiped every 50,000 decisions and one net drives alone. Starving with food in sight it pushes at a wall till it
dies: 3 of 24 such lives eat, a hand rule feeds 18 (hand_over.py). If each grown net jams in places of its OWN, two nets that take turns
at the wheel free each other, with no detector, no critic and no hand rule. If they all jam in the SAME places, a second net is
wasted work and what is missing is lessons from there (PUBLISHED_PRIORS §21, candidate 2).

PRIOR. RDE (2310.20287): N SAC agents on one memory, wiped in turn, the critics' softmax picks who acts; at our 1 update a step wiping
hardly paid there. AltNet (2512.01034): two nets, one acts, one learns, swapped at each wipe. SAVO (2410.11833): several actors under one
critic beat one. Nobody asks whether grown nets jam in the same places, and none hands over by the clock. PRIORS §21 leaves it open.

STAGE 1, no training (this file): nets grown in DIFFERENT lives. Two nets in one Jack would share a memory and be more alike, so a yes here is the
most that can be hoped for and must be asked again on one memory; a no closes the idea.
    python -m experiments.lab_two_minds play BRAIN OUT.jsonl
    python -m experiments.lab_two_minds read OUT.jsonl ...
The 24 dry lives (15 births) of hand_over.py, lived again push for push to the moment they went dry, then by turns
  PB  the wheel passes every 50 decisions (10 s): the other net first, then his own, and so on
  OB  the other net keeps the wheel
  NB  TWIN that must fail: PB, but the other net is 1469, saved at a wipe, a newborn
  WB  he goes on as he is: on file, and repeated on this box by lab_turned.py today, 24 of 24
and from birth at energy .4, lives nobody picked for his failing: P (his own net first) beside W on file, 63 births.
The other net is the next grown one round the ring 1461-1468, 1470: fixed here, one a brain.

Fixed before any of these lives was flown. Unit = the birth, exact one-sided sign test (hungry_strong.tail).
  ALIVE  iff PB feeds more than WB at p < .05 AND more than NB at p < .05 AND P feeds at least as many births as W
  DEAD   iff PB feeds no more dry lives than WB, or no more than NB
  else   THIN
  beside, on whose fault it is: OWN iff OB beats WB at p < .05 and feeds >= 12 of 24; SHARED iff OB feeds <= 8; else BETWEEN
  WB was picked for having gone dry under his own net, so OB and PB start with that much luck; P against W does not.
Predicted before the flight: SHARED (60 %).
"""
import json
import sys

import numpy as np

from experiments import hand_over as t
from experiments import hungry_strong as h
from experiments.lab_turned import BORN, by_birth

TURN, NEWBORN = 50, 1469


def net(b):
    return dict(np.load(f"{t.FILED}/brains/{b}.npz", allow_pickle=False))


def other(b):
    return BORN[(BORN.index(b) + 1) % len(BORN)]


def at_wheel(how, k):
    """k decisions after the hand-over: does the other net push?"""
    turn = (k // TURN) % 2
    return {"O": True, "P": turn == 0, "N": turn == 0, "born": turn == 1}[how]


def life(z, z2, seed, of, how, dry=None, cap=h.CAP):
    """hungry_strong.life's own loop; from `dry` on (None = birth) the net under the hand is changed, his noise is not."""
    make, trace = h.Actor, []

    class Two(make):
        def __init__(s, zz, rng):
            super().__init__(zz, rng)
            s.t = 0

        def act(s, o):
            k = s.t - (dry or 0)
            s.z = z2 if k >= 0 and at_wheel(how if dry is not None else "born", k) else z
            s.t += 1
            return super().act(o)
    h.Actor = Two
    try:
        r = h.life(z, seed, of, then="WB" if dry is not None else None, trace=trace, cap=cap)
    finally:
        h.Actor = make
    a = [(o[:16], u) for (o, _), (_, u) in zip(trace[dry or 0:], trace[(dry or 0) + 1:]) if o[:16].max() > 0]
    off = [abs((np.arctan2(u[7], u[6]) - np.pi * np.argmax(f) / 8 + np.pi) % (2 * np.pi) - np.pi) for f, u in a]
    return dict(r, arm=how + ("B" if dry is not None else ""), looks=len(off), on=int(sum(x < np.pi / 4 for x in off)))


def play(b, out):
    z, z2, z0 = net(b), net(other(b)), net(NEWBORN)
    old = {k: r for k, r in t.filed().items() if k[0] == b} if b in t.BRAINS else {}
    with open(out, "x") as f:
        jobs = [(s, of, x, r["dry"]) for (_, s, of), r in old.items() for x in "PON"] + [(s, "W", "P", None) for s in h.births(b)]
        for s, of, x, dry in jobs:
            f.write(json.dumps(dict(life(z, z0 if x == "N" else z2, s, of, x, dry), brain=b)) + "\n")
            f.flush()


def born_filed():
    rows = [json.loads(x) for b in BORN for x in open(f"{t.FILED}/{b}.jsonl")]
    return [r for r in rows if r["arm"] == "W"]


def read(rows, old, born):
    keys = [(r["brain"], r["seed"], r["of"], r["arm"]) for r in rows]
    want = {k + (x,) for k in old for x in ("PB", "OB", "NB")} | {(r["brain"], r["seed"], "W", "P") for r in born}
    if len(keys) != len(set(keys)) or set(keys) != want:
        raise ValueError("lives missing, doubled or not asked for")
    if any(r["dry"] != old[(r["brain"], r["seed"], r["of"])]["dry"] for r in rows if r["arm"] != "P"):
        raise ValueError("a branch is not the life it came from")
    A = rows + list(old.values()) + born
    fed = {x: sum(r["end"] == "ate" for r in A if r["arm"] == x) for x in ("WB", "PB", "OB", "NB", "W", "P")}
    c = {f"{x}_{y}": by_birth(A, x, y) for x, y in (("PB", "WB"), ("PB", "NB"), ("OB", "WB"), ("NB", "WB"), ("P", "W"))}
    out = dict(dry_lives=len(old), born=len(born), fed=fed, **c)
    out["READ"] = ("ALIVE" if c["PB_WB"]["p"] < .05 and c["PB_NB"]["p"] < .05 and fed["P"] >= fed["W"] else
                   "DEAD" if fed["PB"] <= max(fed["WB"], fed["NB"]) else "THIN")
    out["FAULT"] = ("OWN" if c["OB_WB"]["p"] < .05 and 2 * fed["OB"] >= len(old) else "SHARED" if 3 * fed["OB"] <= len(old) else "BETWEEN")
    for x in ("PB", "OB", "NB", "P"):
        L = [r for r in rows if r["arm"] == x]
        out[x] = dict(aimed=round(sum(r["on"] for r in L) / max(1, sum(r["looks"] for r in L)), 3),
                      by_brain={b: f"{sum(r['end'] == 'ate' for r in L if r['brain'] == b)}/{sum(r['brain'] == b for r in L)}" for b in sorted({r["brain"] for r in L})},
                      to_the_meal=sorted(r["n"] - (r["dry"] if x != "P" else 0) for r in L if r["end"] == "ate"))
    return out


if __name__ == "__main__":
    if sys.argv[1] == "play":
        play(int(sys.argv[2]), sys.argv[3])
    else:
        print(json.dumps(read([json.loads(x) for p in sys.argv[2:] for x in open(p)], t.filed(), born_filed()), indent=1))
