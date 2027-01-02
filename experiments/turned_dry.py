"""The seat's brain now (B + K1 + turned memories) in the 24 lives in which older B starved with food in sight: does HE get free? A look; it seats nothing.

    python -m experiments.turned_dry nets              his 20 nets (forge r5, 1481-1500, 500k) out of their zips, on fitted scales
    python -m experiments.turned_dry play OUT_FOLDER   24 lives x 30 drivers, one file a life (a file that stands is not lived again)
    python -m experiments.turned_dry read OUT_FOLDER   once
    python -m experiments.turned_dry odds | test

Why: r5_turned.md says turned memories starve him .37 x as often over whole lives. That may be because he seldom gets stuck, or because he gets loose again. J75 races
a second mover that gets 15 of these 24 loose (the hand rule 18, the B that lived them 3). If the seat's own brain now gets as many loose, that mover has less to add.
The lives are hand_over.py's, lived again to the decision the old B went dry (ways_dry.to_dry); from there each brain has the wheel till he eats or dies. No learning.

  T   20 brains, B + K1 + turned. SB3's zip leaves out the scales of his senses, but keeps
      his last look both raw and scaled. So `fit`: of all scales that turn the one into the other, those nearest to the ten filed B + K1 brains' scales
  S   the FIVE filed B + K1 brains that did not live these lives: 1461, 1462, 1463, 1467, 1470; each on scales
      fitted the same way, from ONE look of his own and the other nine brains
  s   the same five on their own scales: what fitting does
Left out: 1464, 1465, 1466, 1468 (these lives were picked because THEY failed in them) and 1469 (a newborn net).

Is a brain on fitted scales still itself? Tried before the rule, on all ten filed brains, 600 looks each, twelve fits: cosine with his true push .90-.99, median .955; on plain
borrowed scales .68-.97, median .893; fitted closer on 10 of 10. (The fit was chosen on these ten; no life of this page was seen.)

RULE, committed 2027-01-02 before any of these lives was played. Unit = the brain; its number = lives fed of 24. Exact permutation of the 25 labels (53,130), one-sided, .025 each:
  HE GETS LOOSE MORE     iff T's mean is above S's
  LESS                   iff S's mean is above T's
  NOT SHOWN              neither. Never "the same"
  VOID                   iff S and s differ by more than 18 of their 120 lives, or a life is missing or doubled
Beside, deciding nothing: each arm's mean and spread.
No extension, no second look. Limits: S is five brains and older (560k-960k against 500k), and T's seeds are others, so nothing is paired. Fitted scales can only be checked on
B + K1 brains; if they hurt T more, T looks worse than he is: LESS and NOT SHOWN carry that doubt, a yes does not. 24 hard lives of one room, chosen by another brain's failure.
"""
from __future__ import annotations

import itertools
import json
import os
import sys
from pathlib import Path

import numpy as np

from experiments import hand_over as t
from experiments import mark_look as m
from experiments import ways_dry as w

HOME = Path("/data/jack-logs/turned_dry")
T_SEEDS, S_SEEDS = tuple(range(1481, 1501)), (1461, 1462, 1463, 1467, 1470)
P, LIVES, GATE = .025, 24, 18
DRIVERS = [f"T{s}" for s in T_SEEDS] + [f"{a}{s}" for s in S_SEEDS for a in "Ss"]


def fit(zs, norm, raw):
    """(mean, sd): of all pairs with (raw - mean) / sd = norm, the one nearest the donors', counted in their own spread. A clipped sense takes the donors' middle."""
    M, L = np.array([z["mean"] for z in zs]), .5 * np.log(np.array([z["var"] + z["eps"] for z in zs]))
    m0, l0 = M.mean(0), L.mean(0)
    b = np.maximum(L.std(0, ddof=1), .02)
    a = np.maximum(M.std(0, ddof=1), .02 * np.exp(l0))
    g = np.linspace(-6, 6, 481)[:, None] * b + l0
    means = raw - norm * np.exp(g)
    i, j = (((means - m0) / a) ** 2 + ((g - l0) / b) ** 2).argmin(0), np.arange(len(l0))
    cut = np.abs(norm) >= 9.999
    return np.where(cut, m0, means[i, j]), np.exp(np.where(cut, l0, g[i, j]))


def dressed(net, zs, norm, raw):
    mean, sd = fit(zs, norm, raw)
    return dict({k: net[k] for k in net if k.startswith("Dense")}, mean=mean, var=sd ** 2, eps=0.0, clip=10.0)


def nets():
    import base64
    import zipfile

    import cloudpickle
    from sbx import SAC
    filed = dict(zip(m.DONORS, m.donors()))
    (HOME / "nets").mkdir(exist_ok=True)
    for s in T_SEEDS:
        f = HOME / "zips" / f"brain_T_{s}.zip"
        p = SAC.load(f, device="cpu").policy.actor_state.params["params"]
        d = json.loads(zipfile.ZipFile(f).read("data"))
        norm, raw = (np.asarray(cloudpickle.loads(base64.b64decode(d[k][":serialized:"])), float).ravel() for k in ("_last_obs", "_last_original_obs"))
        z = dressed({f"{k}_{x}": np.asarray(p[k][x], float) for k in p for x in ("kernel", "bias")}, list(filed.values()), norm, raw)
        np.savez(HOME / "nets" / f"T{s}.npz", **z)
        if d["num_timesteps"] != 500000 or not np.allclose(np.clip((raw - z["mean"]) / np.sqrt(z["var"]), -10, 10)[np.abs(norm) < 9.999], norm[np.abs(norm) < 9.999], atol=1e-4):
            raise ValueError(f"T{s}: not his last look, or not his end")
        print("T", s, "dressed", flush=True)
    for s in S_SEEDS:
        o, z = m.live(filed[s], 29003, 600, mark=False)[-1][:122], filed[s]
        norm = np.clip((o - z["mean"]) / np.sqrt(z["var"] + z["eps"]), -10, 10)
        np.savez(HOME / "nets" / f"S{s}.npz", **dressed(z, [x for k, x in filed.items() if k != s], norm, o))
        np.savez(HOME / "nets" / f"s{s}.npz", **filed[s])


def play(out, back=None):
    Path(out).mkdir(exist_ok=True)
    Z = {d: w.actor(HOME / "nets" / f"{d}.npz") for d in DRIVERS}
    for k, (_, old) in list(enumerate(sorted(t.filed().items())))[::-1 if back else 1]:       # a second worker starts at the far end
        f = Path(out, f"life_{k:02d}.json")
        if f.exists():
            continue
        start = w.to_dry(old)
        rows = [dict(w.go_on(start, z, old), driver=d) for d, z in Z.items()]
        part = f.with_suffix(f".{os.getpid()}")
        part.write_text(json.dumps(rows))
        part.rename(f)
        print("life", k, "lived", flush=True)


def above(a, b) -> float:
    """Exact one-sided p that a's mean is above b's (b is the small group)."""
    x = np.array([*a, *b], int)
    sums = np.array([x[list(c)].sum() for c in itertools.combinations(range(len(x)), len(b))])
    return float(np.mean(sums <= sum(b)))


def judge(fed: dict) -> dict:
    T, S, own = ([fed[f"{a}{s}"] for s in q] for a, q in (("T", T_SEEDS), ("S", S_SEEDS), ("s", S_SEEDS)))
    up, down = above(T, S), float(above([-x for x in T], [-x for x in S]))
    says = "HE GETS LOOSE MORE" if up <= P else "LESS" if down <= P else "NOT SHOWN"
    if abs(sum(S) - sum(own)) > GATE:
        says = "VOID"
    return dict(says=says, p_more=round(up, 5), p_less=round(down, 5), **{n: dict(mean=round(float(np.mean(v)), 2), sd=round(float(np.std(v, ddof=1)), 2), by_brain=v)
                                                                   for n, v in (("T", T), ("S", S), ("s_own_scales", own))})


def count(rows) -> dict:
    keys = [(r["driver"], r["brain"], r["seed"], r["of"]) for r in rows]
    if len(keys) != len(set(keys)) or set(keys) != {(d, *k) for d in DRIVERS for k in t.filed()}:
        raise ValueError("VOID: a life is missing or doubled")
    return {d: sum(r["end"] == "ate" for r in rows if r["driver"] == d) for d in DRIVERS}


def read(out) -> dict:
    f = HOME / "read.json"
    if f.exists():
        raise SystemExit("REFUSED: read once already")
    r = judge(count([x for p in sorted(Path(out).glob("life_*.json")) for x in json.loads(p.read_text())]))
    f.write_text(json.dumps(r, indent=1))
    return r


def odds(draws=300):
    """Each brain's own share has sd .10 around its arm's (a guess); its lives are drawn one by one."""
    rng = np.random.default_rng(1)
    C = np.array(list(itertools.combinations(range(25), 5)))

    def arm(share, n):
        c = share * (1 - share) / .01 - 1
        return rng.binomial(LIVES, rng.beta(share * c, (1 - share) * c, n))
    for s in (.2, .4):
        for g in (0, .1, .2, .3):
            hit = 0
            for _ in range(draws):
                x = np.r_[arm(s + g, 20), arm(s, 5)]
                hit += np.mean(x[C].sum(1) <= x[20:].sum()) <= P
            print(f"S feeds {s}, T +{g}: seen {hit / draws:.2f}", flush=True)


def test():
    base = dict({f"S{s}": 6 for s in S_SEEDS}, **{f"s{s}": 7 for s in S_SEEDS})
    T = lambda v: {f"T{s}": v + i % 3 for i, s in enumerate(T_SEEDS)}
    assert judge({**base, **T(12)})["says"] == "HE GETS LOOSE MORE"
    assert judge({**base, **T(1)})["says"] == "LESS"
    assert judge({**base, **T(5)})["says"] == "NOT SHOWN"
    assert judge({**base, **T(12), **{f"s{s}": 11 for s in S_SEEDS}})["says"] == "VOID"
    rows = [dict(driver=d, brain=k[0], seed=k[1], of=k[2], end="ate") for d in DRIVERS for k in t.filed()]
    assert set(count(rows).values()) == {24}
    for bad in (rows[1:], rows + rows[:1]):
        try:
            count(bad)
        except ValueError:
            continue
        raise AssertionError("a wrong set of lives was read")
    print("tests pass")


if __name__ == "__main__":
    a = sys.argv[1:]
    r = {"nets": nets, "play": play, "read": read, "odds": odds, "test": test}[a[0]](*a[1:])
    if r:
        print(json.dumps(r))
