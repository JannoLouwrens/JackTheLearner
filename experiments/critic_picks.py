"""E1 (J71): starving with food in sight, does his critic know the way his actor does not take? PUBLISHED_PRIORS §21; a look, no training.

hand_over.py: in 24 dry lives of four saved B+K1 brains he fed himself 3 times, a hand rule on his own 16 food bins 18 times. Either his
critic scores the right push highest and his actor does not follow it (cure: let the critic pick), or the critic is wrong there too
(cure: he must live more of those moments).

    python -m experiments.critic_picks critic MODEL.zip BRAIN     # his two critics out of the kernel's file; refuses if its actor is not the one on file
    python -m experiments.critic_picks known OUT.json             # the known answer, first
    python -m experiments.critic_picks play BRAIN OUT.jsonl       # refuses without a passed known answer
    python -m experiments.critic_picks read OUT.jsonl ...

Each dry life on file is lived again, push for push, to the decision at which it went dry, weak body as it is. From there he still makes his
own push, noise and all, and only its HEADING is replaced (size kept, at most 1; arms and the rest untouched):
  CB  the best of 16 headings (22.5 degrees apart) by the lower of his two critics, what his actor is trained to climb
  RB  TWIN that must fail: the same sixteen scores dealt out to the headings afresh every decision
  WB  he goes on as he is: on file (hand_over's 24, repeated 24 of 24 on this box by lab_turned)

THE KNOWN ANSWER, before any dry life: the 17 births of these brains that he fed himself on, lived again as they were (must repeat the
file). On each look with food in sight: does the critic's best heading lie within 45 degrees of the nearest food at least as often, all looks
pooled, as the push he then made (.41 on file)? A heading 45 degrees off exactly counts half, so luck is .25 for the sixteen as for a free
push. If not: STOP, the harness or the critic is broken and no dry life is lived.

RULE, fixed before any of these lives was lived (12-27). Unit = the birth, hand_over's exact one-sided sign test.
  ACTOR    iff CB fed >= 12 of the 24 AND beats WB at p < .05 AND beats RB at p < .05
  CRITIC   iff CB fed <= 8
  else     BETWEEN
  beside, deciding nothing: how often the pick lay within 45 degrees of the food, decisions to the meal, by brain.
Four brains of one arm in today's room, read once, no extension. Scores are asked only at pushes he would hardly make there, so CRITIC may
mean "never learned", not "learned wrong". Predicted on file (§21): CRITIC, 65 %.
"""
import json
import os
import sys

import numpy as np

from experiments import hand_over as t
from experiments import hungry_strong as h
from experiments.lab_turned import by_birth

HOME = "/data/jack-research/e1_critic"
KNOWN = HOME + "/known.json"
N = 16
WAYS = 2 * np.pi * np.arange(N) / N
LAYERS = ("Dense_0", "LayerNorm_0", "Dense_1", "LayerNorm_1", "Dense_2")


def critic(model, b):
    import base64
    import pickle
    import zipfile
    with zipfile.ZipFile(model) as f:
        pol = pickle.loads(base64.b64decode(json.loads(f.read("data"))["policy"][":serialized:"]))
    z = np.load(f"{t.FILED}/brains/{b}.npz")
    a = pol.actor_state.params["params"]
    if not all(np.array_equal(np.asarray(a[k[:7]][k[8:]], np.float32), z[k]) for k in z.files if k.startswith("Dense")):
        raise ValueError(f"{model} does not hold the actor on file for {b}")
    q = pol.qf_state.params["params"]["VmapContinuousCritic_0"]
    np.savez(f"{HOME}/{b}.npz", **{f"q_{k}_{w}": np.asarray(v, np.float32) for k in LAYERS for w, v in q[k].items()})


def brain(b):
    return dict(np.load(f"{t.FILED}/brains/{b}.npz")), dict(np.load(f"{HOME}/{b}.npz"))


def scores(z, q, o, U):
    """The lower of his two critics for each push in U (n, 8) at the moment o (122,), as sbx computes it."""
    x = np.clip((np.asarray(o, float) - z["mean"]) / np.sqrt(z["var"] + z["eps"]), -z["clip"], z["clip"])
    x = np.broadcast_to(np.concatenate([np.repeat(x[None], len(U), 0), U], 1), (2, len(U), len(x) + U.shape[1]))
    for i in (0, 1):
        x = x @ q[f"q_Dense_{i}_kernel"] + q[f"q_Dense_{i}_bias"][:, None]
        x = (x - x.mean(-1, keepdims=True)) / np.sqrt(x.var(-1, keepdims=True) + 1e-6)
        x = np.maximum(x * q[f"q_LayerNorm_{i}_scale"][:, None] + q[f"q_LayerNorm_{i}_bias"][:, None], 0)
    return (x @ q["q_Dense_2_kernel"] + q["q_Dense_2_bias"][:, None])[..., 0].min(0)


def sixteen(u):
    """His own push u turned to each of the sixteen headings."""
    U = np.repeat(np.asarray(u, float)[None], N, 0)
    r = min(1.0, float(np.hypot(u[6], u[7])))
    U[:, 6], U[:, 7] = r * np.cos(WAYS), r * np.sin(WAYS)
    return U


def toward(o, way):
    """None if no food is in sight; else 1 / .5 / 0: is heading `way` (radians) within, exactly at, or beyond 45 degrees of the nearest?"""
    f = np.asarray(o)[:N]
    if f.max() <= 0:
        return None
    off = abs((way - WAYS[int(np.argmax(f))] + np.pi) % (2 * np.pi) - np.pi)
    return .5 if abs(off - np.pi / 4) < 1e-6 else float(off < np.pi / 4)


def life(z, q, seed, of, how, dry=None, cap=h.CAP, trace=None):
    """hungry_strong.life's own loop. how C / R: from `dry` on the heading is picked. how W: he steers, the critic is only asked."""
    make, saw = h.Actor, []

    class Picks(make):
        def __init__(s, zz, rng):
            super().__init__(zz, rng)
            s.t, s.deal = 0, np.random.default_rng([seed, 21])

        def act(s, o):
            u, on = super().act(o), s.t >= (dry or 0)
            s.t += 1
            if not on:
                return u
            U = sixteen(u)
            v = scores(z, q, o, U)
            if how == "R":
                v = v[s.deal.permutation(N)]
            k = int(np.argmax(v))
            saw.append((toward(o, WAYS[k]), toward(o, np.arctan2(u[7], u[6]))))
            return u if how == "W" else U[k].astype(np.float32)
    h.Actor = Picks
    try:
        r = h.life(z, seed, of, then="WB" if dry is not None else None, cap=cap, trace=trace)
    finally:
        h.Actor = make
    L = [x for x in saw if x[0] is not None]
    return dict(r, arm=how + ("B" if dry is not None else ""), looks=len(L), pick_on=sum(x[0] for x in L), own_on=sum(x[1] for x in L))


def fed_births():
    old = t.filed()
    rows = [json.loads(x) for b in t.BRAINS for x in open(f"{t.FILED}/{b}.jsonl")]
    return [r for r in rows if r["arm"] == "W" and (r["brain"], r["seed"], "W") not in old]


def known_read(rows, old):
    if [(r["brain"], r["seed"]) for r in rows] != [(r["brain"], r["seed"]) for r in old]:
        raise ValueError("lives missing or not asked for")
    n = sum(r["looks"] for r in rows)
    pick, own = (sum(r[k] for r in rows) / n for k in ("pick_on", "own_on"))
    same = all(a[f] == b[f] for a, b in zip(rows, old) for f in ("end", "n"))
    return dict(lives=len(rows), looks=n, pick=round(pick, 4), own=round(own, 4), repeats=same,
                per_life=[(round(r["pick_on"] / r["looks"], 2), round(r["own_on"] / r["looks"], 2)) for r in rows if r["looks"]],
                KNOWN="VOID: the lives on file did not repeat" if not same else "PASS" if pick >= own else "FAIL")


def read(rows, old):
    keys = [(r["brain"], r["seed"], r["of"], r["arm"]) for r in rows]
    if len(keys) != len(set(keys)) or set(keys) != {k + (x,) for k in old for x in ("CB", "RB")}:
        raise ValueError("lives missing, doubled or not asked for")
    if any(r["dry"] != old[(r["brain"], r["seed"], r["of"])]["dry"] for r in rows):
        raise ValueError("a branch is not the life it came from")
    A = rows + list(old.values())
    fed = {x: sum(r["end"] == "ate" for r in A if r["arm"] == x) for x in ("WB", "CB", "RB")}
    out = dict(lives=len(old), fed=fed, **{f"{x}_{y}": by_birth(A, x, y) for x, y in (("CB", "WB"), ("CB", "RB"), ("RB", "WB"))})
    out["READ"] = ("ACTOR" if 2 * fed["CB"] >= len(old) and out["CB_WB"]["p"] < .05 and out["CB_RB"]["p"] < .05 else
                   "CRITIC" if 3 * fed["CB"] <= len(old) else "BETWEEN")
    for x in ("CB", "RB"):
        L = [r for r in rows if r["arm"] == x]
        n = max(1, sum(r["looks"] for r in L))
        out[x] = dict(pick_on_food=round(sum(r["pick_on"] for r in L) / n, 3), his_own_push_there=round(sum(r["own_on"] for r in L) / n, 3), looks=n,
                      by_brain={b: f"{sum(r['end'] == 'ate' for r in L if r['brain'] == b)}/{sum(r['brain'] == b for r in L)}" for b in t.BRAINS},
                      to_the_meal=sorted(r["n"] - r["dry"] for r in L if r["end"] == "ate"))
    return out


if __name__ == "__main__":
    cmd, a = sys.argv[1], sys.argv[2:]
    if cmd == "critic":
        critic(a[0], int(a[1]))
    elif cmd == "known":
        old, rows, nets = fed_births(), [], {b: brain(b) for b in t.BRAINS}
        with open(a[0] + "l", "x") as f:
            for r in old:
                rows.append(dict(life(*nets[r["brain"]], r["seed"], "W", "W"), brain=r["brain"]))
                f.write(json.dumps(rows[-1]) + "\n")
                f.flush()
        k = known_read(rows, old)
        with open(a[0], "x") as f:
            json.dump(k, f)
        print(json.dumps(k))
    elif cmd == "play":
        if not os.path.exists(KNOWN) or json.load(open(KNOWN))["KNOWN"] != "PASS":
            raise SystemExit("REFUSED: the known answer has not passed")
        b = int(a[0])
        with open(a[1], "x") as f:
            for (bb, s, of), r in t.filed().items():
                for x in "CR" if bb == b else "":
                    f.write(json.dumps(dict(life(*brain(b), s, of, x, r["dry"]), brain=b)) + "\n")
                    f.flush()
    elif cmd == "read":
        print(json.dumps(read([json.loads(x) for p in a for x in open(p)], t.filed()), indent=1))
