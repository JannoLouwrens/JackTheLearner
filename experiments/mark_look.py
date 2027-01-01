"""The scout's look on J71 (prereg/own_mark.md, "Beside"): does a grown O brain's PUSH use the mark on food he emptied? No learner. It decides nothing and seats nothing.

    python -m experiments.mark_look live UNIT N OUTDIR [WORLD_BASE]      one O brain lives N decisions (his own noise, his own mark); his looks are stored
    python -m experiments.mark_look scales OUTDIR           gate: is a brain played on borrowed scales still itself?
    python -m experiments.mark_look read OUTDIR             once

HIS SCALES WERE NOT KEPT. SB3's zip leaves out the running mean and variance of his senses. So (a) his 122 old senses take the mean over ten filed B brains of the
same room (sd: their geometric mean); (b) each of the 16 marks' scales come from the zip itself: a mark that was 0 at his last look left -mean/sd behind, and a mark's
age is taken as even over its 500 decisions (mean .55, mean square .33 while shown). A bin whose mark was not 0 then takes the median of his other bins.

RULE, committed before any O brain was played or read.
Looks: brains of seeds 1721-1740, each alone in world 20600 + unit, N = 1,000 decisions. Used: every look with a marked food bin and an unmarked food bin.
  i = the nearest marked food bin, j = the nearest unmarked food bin with no marked bin beside it. Push = the mean push (no noise), its two body numbers after tanh;
  toward(k) = push along the direction of bin k. Each bar is paired by brain: the mean over his used looks.
  Z faded: all marks 0 | X moved: all marks 0, i's mark on j and j's food neighbours | E empty: as lived, plus i's mark on as many bins in a row with no food in or beside them
  FADE = toward(i) under Z - as lived (he goes to it more once the mark is gone)      MOVE = [toward(i) - toward(j)] under X - as lived
  E_FADE, E_MOVE: the same two sums under E, the control: a mark where there is no food should not do this.
A brain counts with >= 30 used looks; fewer than 16 such brains = VOID. k = the fewest brains of n with a one-sided sign chance <= .025 (15 of 20).
  HE STEERS BY IT   iff FADE > 0, MOVE > 0, FADE > |E_FADE| and MOVE > |E_MOVE|, each on >= k brains
  HE GOES TO IT     iff FADE < 0 and MOVE < 0, each on >= k brains
  NOT SHOWN         otherwise. It does not say he ignores it.
Gate, first: each of the ten filed brains on its own stored looks, its own scales against the mean of the OTHER nine: median over brains of the mean cosine between the
two pushes >= .9, else VOID. Beside: the same verdict with each of the ten filed brains' scales in place of their mean.
Beside: does he also turn from a mark on bare floor (flees_bare_mark > 0)? Marks never stood there in his life, so either answer is no fault.
SECOND LOOK, committed 2027-01-01 after the first was read VOID (12 brains of 20 had 30 used looks: 1,000 decisions hold too few meals). Seen then: FADE > 0 on 11 of those
12, MOVE > 0 on 12. So this one is a repeat, not blind: new worlds 20800 + unit, N = 3,000, nothing else moved, judged on its own looks alone; VOID again = closed.
What a yes cannot say: that the push is why he starves less; that he knows for how long a food stays empty.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

AZ = np.arange(16) * math.pi / 8
UNIT = np.stack([np.cos(AZ), np.sin(AZ)], 1)                   # bin -> (forward, left)
FILED, ZIPS = "/data/jack-research/sec38_pay/ours/hungry_strong/brains", "/data/tmp/o"
DONORS, UNITS, LEAST, BRAINS = tuple(range(1461, 1471)), tuple(range(1, 21)), 30, 16
SHOWN_MEAN = 251 / 500 * math.log(751 / 251)                   # 251 / (251 + age), age even over 0..500
SHOWN_SQ = 251 ** 2 / 500 * (1 / 251 - 1 / 751)


def donors():
    return [dict(np.load(f"{FILED}/{b}.npz", allow_pickle=False)) for b in DONORS]


def pooled(zs):
    mean = np.mean([z["mean"] for z in zs], 0)
    sd = np.exp(np.mean([.5 * np.log(z["var"] + z["eps"]) for z in zs], 0))
    return mean, sd


def mark_scales(last_norm, last_raw):
    """(mean, sd) of the 16 marks from his last look: where the mark was 0 the normalised value is -mean/sd = -r, and r fixes how often a mark was shown."""
    zero = last_raw == 0
    if not zero.any():
        raise ValueError("no mark was 0 at his last look")
    r = np.where(zero, -last_norm, np.nan)
    r = np.where(zero, r, np.nanmedian(r))
    p = SHOWN_SQ * r ** 2 / (SHOWN_MEAN ** 2 * (1 + r ** 2))
    mean = p * SHOWN_MEAN
    return mean, np.sqrt(p * SHOWN_SQ - mean ** 2)


def brain(unit, folder=ZIPS):
    """His actor and last look, from the zip SBX wrote in our own kernel."""
    import base64
    import zipfile

    import cloudpickle
    from sbx import SAC
    f = next(Path(folder, str(unit)).glob("brain_four_O_*.zip"))
    p = SAC.load(f, device="cpu").policy.actor_state.params["params"]
    d = json.loads(zipfile.ZipFile(f).read("data"))
    last = [np.asarray(cloudpickle.loads(base64.b64decode(d[k][":serialized:"])), float).ravel() for k in ("_last_obs", "_last_original_obs")]
    return {f"{k}_{w}": np.asarray(p[k][w], float) for k in p for w in ("kernel", "bias")}, *last


def dress(net, last_norm, last_raw, old):
    m, s = mark_scales(last_norm[122:], last_raw[122:])
    return dict(net, mean=np.concatenate([old[0], m]), var=np.concatenate([old[1], s]) ** 2, eps=0.0, clip=10.0)


def push(z, O):
    """The mean push of his body, (n, 2): forward, left."""
    x = np.clip((O - z["mean"]) / np.sqrt(z["var"] + z["eps"]), -z["clip"], z["clip"])
    for k in ("Dense_0", "Dense_1"):
        x = np.maximum(x @ z[k + "_kernel"] + z[k + "_bias"], 0)
    return np.tanh(x @ z["Dense_2_kernel"] + z["Dense_2_bias"])[:, 6:8]


def variants(o):
    """One look -> (i, j, e, Z, X, E), or None when it cannot be used. Bins are a ring."""
    near, mark = o[:16], o[122:138]
    lit, marked = near > 0, (near > 0) & (mark > 0)
    beside = lambda a: a | np.roll(a, 1) | np.roll(a, -1)
    free = lit & ~marked & ~beside(marked)
    if not marked.any() or not free.any():
        return None
    i, j = (int(np.argmax(np.where(a, near, -1))) for a in (marked, free))
    to = [k for k in (j - 1, j, j + 1) if free[k % 16]]
    empty = ~beside(lit) & (mark == 0)
    runs = [s for s in range(16) if all(empty[(s + q) % 16] for q in range(len(to)))]
    if not runs:
        return None
    s = runs[(3 * i + 5 * j) % len(runs)]                      # fixed by the look, no draw
    Z, X, E = o.copy(), o.copy(), o.copy()
    Z[122:] = X[122:] = 0
    X[[122 + k % 16 for k in to]] = mark[i]
    E[[122 + (s + q) % 16 for q in range(len(to))]] = mark[i]
    return i, j, (s + len(to) // 2) % 16, Z, X, E


def sums(z, looks) -> dict:
    V = [(o, *v) for o in looks if (v := variants(o))]
    if not V:
        return dict(used=0)
    o, i, j, e, Z, X, E = (np.array(c) for c in zip(*V))
    L, Z, X, E = (push(z, a) for a in (o, Z, X, E))
    at = lambda P, k: (P * UNIT[k]).sum(1)
    gap = lambda P: at(P, i) - at(P, j)
    m = lambda x: round(float(x.mean()), 5)
    return dict(used=len(V), fade=m(at(Z, i) - at(L, i)), move=m(gap(X) - gap(L)), e_fade=m(at(E, i) - at(L, i)), e_move=m(gap(E) - gap(L)),
                flees_bare_mark=m(at(L, e) - at(E, e)),                 lived_toward_marked=m(at(L, i)), lived_toward_unmarked=m(at(L, j)))


def need(n) -> int:
    return next(k for k in range(n + 2) if sum(math.comb(n, q) for q in range(k, n + 1)) / 2 ** n <= .025)


def judge(rows) -> dict:
    R = [r for r in rows if r["used"] >= LEAST]
    n = len(R)
    if n < BRAINS:
        return dict(says="VOID", brains=n)
    k = need(n)
    c = dict(fade=sum(r["fade"] > 0 for r in R), move=sum(r["move"] > 0 for r in R), fade_over_empty=sum(r["fade"] > abs(r["e_fade"]) for r in R),
             move_over_empty=sum(r["move"] > abs(r["e_move"]) for r in R))
    against = sum(r["fade"] < 0 for r in R) >= k and sum(r["move"] < 0 for r in R) >= k
    says = "HE STEERS BY IT" if min(c.values()) >= k else "HE GOES TO IT" if against else "NOT SHOWN"
    mean = {q: round(float(np.mean([r[q] for r in R])), 4) for q in R[0] if q not in ("used", "unit")}
    return dict(says=says, brains=n, need=k, on=c, mean=mean)


def world(seed):
    from experiments.pilot_b2 import PILOT_RULE as R, pilot_world
    return pilot_world("R4-BK1", R["food_floor_only"], R["eye_frame"], R["motor_frame"], R["native_substep"])(seed)


def live(z, seed, n, mark=True):
    """He lives n decisions as he trained (one noise draw held 32). Returns his looks."""
    from experiments.hungry_strong import Actor
    from experiments.own_mark import OwnMark
    env = world(seed)
    env = OwnMark(env, "own", seed) if mark else env
    A, out = Actor(z, np.random.default_rng([seed, 0x100C])), []
    o, _ = env.reset(seed=seed)
    for _ in range(n):
        out.append(np.asarray(o, float))
        o, _, term, trunc, _ = env.step(A.act(out[-1]))
        if term or trunc:
            o, _ = env.reset()
    return np.array(out)


def gate(outdir, n=300) -> dict:
    zs, cos = donors(), []
    for q, z in enumerate(zs):
        O = live(z, 20700 + q, n, mark=False)
        m, s = pooled(zs[:q] + zs[q + 1:])
        a, b = push(z, O), push(dict(z, mean=m, var=s ** 2, eps=0.0), O)
        cos.append(round(float(((a * b).sum(1) / np.maximum(1e-9, np.hypot(*a.T) * np.hypot(*b.T))).mean()), 3))
    r = dict(cosine=cos, median=round(float(np.median(cos)), 3), holds=bool(np.median(cos) >= .9))
    Path(outdir, "scales.json").write_text(json.dumps(r))
    return r


def read(outdir) -> dict:
    g = json.loads(Path(outdir, "scales.json").read_text())
    if not g["holds"]:
        return dict(says="VOID", gate=g)
    if Path(outdir, "read.json").exists():
        raise SystemExit("REFUSED: read once already")
    B = {u: (brain(u), np.load(Path(outdir, f"looks_{u}.npy"))) for u in UNITS}
    zs = donors()
    rows = lambda old: [dict(sums(dress(*b, old), O), unit=u) for u, (b, O) in B.items()]
    own = rows(pooled(zs))
    out = dict(judge(own), gate=g, by_brain=own, on_each_donors_scales=[judge(rows(pooled([z])))["says"] for z in zs])
    Path(outdir, "read.json").write_text(json.dumps(out, indent=1))
    return out


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[:1] == ["live"]:
        u, n = int(a[1]), int(a[2])
        O = live(dress(*brain(u), pooled(donors())), (int(a[4]) if len(a) > 4 else 20600) + u, n)
        np.save(Path(a[3], f"looks_{u}.npy"), O)
        print(u, O.shape)
    elif a[:1] == ["scales"]:
        print(json.dumps(gate(a[1])))
    elif a[:1] == ["read"]:
        print(json.dumps(read(a[1]), indent=1))
    else:
        sys.exit(__doc__)
