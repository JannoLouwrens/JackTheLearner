"""Stuck and starving: is it his body and the place, or his brain's pushes? PUBLISHED_PRIORS §38; a look in size, decides nothing.

hungry_strong.py (12-23) left this open: of the dry lives of saved B+K1 brains (energy under .25 before any meal), 3 of 35 ate when they
simply went on, 13 of 35 with their strength back, so 22 of 35 starved even strong, mostly pushing at a wall. Either no pushes would
have got that body to food in time (the world's or the body's fault) or other pushes would have (the brain's fault).

    python -m experiments.hand_over play BRAIN OUT.jsonl
    python -m experiments.hand_over read OUT.jsonl ...

Each dry life on file is lived again, push for push, to the decision at which it went dry, in today's weak body. Then, by turns:
  WB  he goes on as he is, fresh noise: must repeat the life on file (same end, same length), else VOID
  HB  a hand-written rule takes over the pushes: j24_bins_forager.BinsForager, reads only the 16 food bins he himself has, walks at the
      nearest food, wanders when it sees none, gives up on one it cannot reach. An adult of his world, never a part of him
  XB  the same rule with its 16 bins shuffled every decision: other pushes, no sight
  H   the same rule from birth on the same births, energy .4: can the rule live here at all?

Fixed before any of these lives was flown (12-26): the 24 dry lives (15 births) of brains 1464, 1465, 1466, 1468. The 11 of 1469 stay out:
that copy was saved at a reset and is a newborn net (§38). No extension. The unit is the BIRTH: a birth's score in an arm is the share
of its dry lives that ate; exact one-sided sign test on the births where two arms differ.
  FREED   "other pushes would have fed him: the fault is in his brain"  iff HB beats WB at p < .05 AND HB fed at least 12 of the 24
  HELD    "the weak body in that place holds even the hand rule"        iff HB fed at most 8 of 24 AND H fed at least 10 of the 15 births
  else    "between: both have a share, or cannot tell"
  beside  HB against XB at p < .05: it was seeing the food; if not, "any other pushes" is all that may be said
Four brains of one arm, in today's room; the hand rule is one rule, so HELD would not say that no rule can.
"""
import glob
import json
import sys

import numpy as np

from experiments import hungry_strong as h

FILED = "/data/jack-research/sec38_pay/ours/hungry_strong"
BRAINS = (1464, 1465, 1466, 1468)
THEN = ("WB", "HB", "XB")


def filed():
    rows = [json.loads(x) for b in BRAINS for x in open(f"{FILED}/{b}.jsonl")]
    return {(r["brain"], r["seed"], r["of"]): r for r in rows if r["arm"] == "WB"}


def read(rows, old):
    got = {}
    for r in rows:
        k = (r["brain"], r["seed"], r["of"], r["arm"])
        if k in got:
            raise ValueError(f"lived twice: {k}")
        got[k] = r
    births = sorted({k[:2] for k in old})
    if set(got) != {k + (x,) for k in old for x in THEN} | {b + ("H", "H") for b in births}:
        raise ValueError("lives missing or not asked for")
    if any(got[k + (x,)]["dry"] != old[k]["dry"] for k in old for x in THEN):
        raise ValueError("a branch is not the life it came from")
    moved = [k for k in old if any(got[k + ("WB",)][f] != old[k][f] for f in ("end", "n"))]
    fed = {x: sum(got[k + (x,)]["end"] == "ate" for k in old) for x in THEN}
    fed["H"] = sum(got[b + ("H", "H")]["end"] == "ate" for b in births)

    def share(x):
        return {b: np.mean([got[k + (x,)]["end"] == "ate" for k in old if k[:2] == b]) for b in births}

    def versus(x, y):
        X, Y = share(x), share(y)
        a, c = int(sum(X[b] > Y[b] for b in births)), int(sum(Y[b] > X[b] for b in births))
        return dict(births=len(births), first=a, second=c, p=round(h.tail(a, a + c), 5))
    out = dict(lives=len(old), fed=fed, HB_WB=versus("HB", "WB"), HB_XB=versus("HB", "XB"), XB_WB=versus("XB", "WB"))
    out["read"] = ("VOID: the lives on file did not repeat" if moved else
                   "FREED" if out["HB_WB"]["p"] < .05 and 2 * fed["HB"] >= len(old) else
                   "HELD" if 3 * fed["HB"] <= len(old) and 3 * fed["H"] >= 2 * len(births) else "BETWEEN")
    out["by_seeing"] = bool(out["HB_XB"]["p"] < .05)
    for x in THEN + ("H",):
        L = [r for k, r in got.items() if k[3] == x]
        out[x] = dict(fed_by_brain={b: f"{sum(r['end'] == 'ate' for r in L if r['brain'] == b)}/{sum(r['brain'] == b for r in L)}" for b in BRAINS},
                      ends={e: sum(r["end"] == e for r in L) for e in sorted({r["end"] for r in L})},
                      decisions_to_the_meal=sorted(r["n"] - (r["dry"] if x != "H" else 0) for r in L if r["end"] == "ate"))
    return out


if __name__ == "__main__":
    cmd, a = sys.argv[1], sys.argv[2:]
    if cmd == "play":
        b = int(a[0])
        z = dict(np.load(f"{FILED}/brains/{b}.npz", allow_pickle=False))
        old = [k for k in filed() if k[0] == b]
        with open(a[1], "x") as f:
            for L in ([h.life(z, s, of, then=x) for x in THEN] for _, s, of in old):
                f.write("".join(json.dumps(dict(r, brain=b)) + "\n" for r in L))
                f.flush()
            for s in sorted({k[1] for k in old}):
                f.write(json.dumps(dict(h.life(z, s, "H"), brain=b)) + "\n")
                f.flush()
    elif cmd == "read":
        print(json.dumps(read([json.loads(x) for p in a for x in open(p)], filed()), indent=1))
