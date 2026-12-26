"""Does hunger's weakness starve him? Saved B+K1 brains play hungry lives with weakness on and off. PUBLISHED_PRIORS §38; decides nothing.

In his world a starving body is weak: every push is scaled by 0.4 + 0.6 * min(energy, health). Five finished lives (why_starve.py)
showed him starving slow and pinned to walls; whether the weakness CAUSES it, the record of one body cannot say. Here nothing learns.

    python -m experiments.hungry_strong brain CARRY_FOLDER OUT.npz
    python -m experiments.hungry_strong play FOLDER_OF_BRAINS BRAIN OUT.jsonl
    python -m experiments.hungry_strong read OUT.jsonl ...

A life: born by the world's own draw of place and health, energy set to E0, ended by his first meal, his death or CAP decisions.
The four arms share the room, birth and health; the first, third and fourth also share the noise on his pushes:
  W   today's body                       W2  today's body, other noise (nothing is changed: must show nothing)
  N   hunger does not weaken him (0.4 + 0.6 * health); he still feels it
  F   as weak as a starved body from birth (0.4): what the largest harm looks like
A dry life is one of W or W2 whose energy fell under DRY before any meal. It is lived again, push for push, to that decision, then
goes on with fresh noise twice over: WB in today's body, NB with hunger's weakness lifted. So a life that was going to starve is
asked whether strength would have freed it, and WB takes off what a new roll of the dice does alone.

Fixed before any of these lives was flown (12-23, after two development births, 20001-20002, to time it): the ten B+K1 brains of
forge r3 (1461-1470, each as its last saved copy, 560k-960k decisions old), SEVEN births each, no birth shared: 20100 + 20 * k + 0..6
for the k-th brain. No extension. Paired by birth; exact sign test on the pairs where one ate and the other did not.
  BIRTH   "weakness costs him hungry lives"  iff N ate where W did not more often than the reverse, one-sided p < .05
  DRY     "weakness holds him once dry"      iff the same for NB against WB
  void    BIRTH: W2 against W at two-sided p < .05 (the test finds differences where none was made)
          a no is "cannot tell" for BIRTH unless N beats F at p < .05: else the test cannot see strength at all
  beside  causes of death, decisions to the first meal, speed: printed, decide nothing
A pilot in size: ten brains of one arm, in today's room.
"""
import json
import sys
from math import comb

import numpy as np

E0, CAP, DRY = .4, 1500, .25
BRAINS, BIRTHS = range(1461, 1471), 7
ARMS = ("W", "N", "F", "W2")
FLOOR = .4


def brain(carry, out):
    """The actor alone. His functions were pickled by another Python; weights only (as why_starve.hunger)."""
    import base64
    import pickle
    import zipfile
    from experiments.watch_b import LAYERS
    with zipfile.ZipFile(carry + "/model.zip") as f:
        pol = pickle.loads(base64.b64decode(json.loads(f.read("data"))["policy"][":serialized:"]))
    with open(carry + "/carry.pkl", "rb") as f:
        rms = pickle.load(f)["obs_rms"]
    p = pol.actor_state.params["params"]
    np.savez(out, mean=rms.mean, var=rms.var, eps=1e-8, clip=10.0,
             **{f"{k}_{w}": np.asarray(p[k][w], np.float32) for k in LAYERS for w in ("kernel", "bias")})


class Actor:
    """Brain B's own push with the noise he trains with: one draw held for 32 decisions (dashboard/watch/player.py's BrainB)."""

    def __init__(self, z, rng):
        self.z, self.rng, self.n = z, rng, 0

    def act(self, o):
        z = self.z
        x = np.clip((o - z["mean"]) / np.sqrt(z["var"] + z["eps"]), -z["clip"], z["clip"])
        for k in ("Dense_0", "Dense_1"):
            x = np.maximum(x @ z[k + "_kernel"] + z[k + "_bias"], 0)
        m, s = (x @ z[f"Dense_{i}_kernel"] + z[f"Dense_{i}_bias"] for i in (2, 3))
        if self.n % 32 == 0:
            self.e = self.rng.standard_normal(m.shape)
        self.n += 1
        return np.tanh(m + np.exp(np.clip(s, -20, 2)) * self.e).astype(np.float32)


def weaken(w, arm):
    """This one body's strength; the world's files, his drain and what he feels are untouched."""
    d = w.drives
    if arm == "N":
        d.gear_scale = lambda: FLOOR + (1 - FLOOR) * d.state.i
    elif arm == "F":
        d.gear_scale = lambda: FLOOR
    elif arm not in ("W", "W2", "H"):
        raise ValueError(arm)


def life(z, seed, arm, e0=E0, cap=CAP, trace=None, then=None):
    """then: "WB" / "NB", what the life becomes once dry; "HB" / "XB" and arm "H": hand_over.py's rule makes the pushes."""
    from experiments.j24_bins_forager import BinsForager
    from experiments import drives
    from experiments.pilot_b2 import PILOT_RULE as R, pilot_world
    env = pilot_world("R3-BK1", R["food_floor_only"], R["eye_frame"], R["motor_frame"], R["native_substep"])(seed)
    env.reset(seed=seed)
    je = env.unwrapped
    w = je.w
    i = w.drives.state.i
    w.drives.state = drives.DriveState(e=e0, i=i)
    w._prev_drive = drives.DriveState(e=e0, i=i)            # born hungry, not just gone hungry (jack_env._draw_needs)
    o = je._obs(w.observe())
    weaken(w, arm)
    a, end, v, gear = Actor(z, np.random.default_rng([seed, int(arm == "W2")])), "cap", [], []
    if arm == "H":
        a = BinsForager(seed)
    dry = None
    for t in range(cap):
        if dry is None and w.drives.state.e < DRY:
            dry = t
            if then:
                a.rng, a.n = np.random.default_rng([seed, int(arm == "W2"), 2]), 0
                weaken(w, {"WB": "W", "NB": "N", "HB": "W", "XB": "W"}[then])
                if then in ("HB", "XB"):
                    a = BinsForager(seed, shuffle_bins=then == "XB")
        gear.append(w.drives.gear_scale())
        u = a.act(np.asarray(o, float))
        o, r, term, trunc, info = env.step(u)
        v.append(float(np.hypot(o[114], o[115])))
        if trace is not None:
            trace.append((np.array(o), u))
        if info["meals_this_life"] > 0:
            end = "ate"
            break
        if term:
            end = str(info.get("death_cause"))
            break
    return dict(seed=seed, arm=then or arm, of=arm, dry=dry, end=end, n=t + 1, health=round(float(i), 3), speed=round(float(np.mean(v)), 4),
                gear=round(float(np.mean(gear)), 3), e=round(float(w.drives.state.e), 3))


def births(b):
    return range(20100 + 20 * (b - 1461), 20100 + 20 * (b - 1461) + BIRTHS)


def tail(k, n):
    return sum(comb(n, j) for j in range(k, n + 1)) / 2 ** n


def versus(A, B):
    """A, B: {key: ate}. Pairs where only A ate, only B ate, chance of at least that many for A if a pair falls either way."""
    if A.keys() != B.keys():
        raise ValueError("unpaired lives")
    a, b = sum(A[k] and not B[k] for k in A), sum(B[k] and not A[k] for k in A)
    return dict(pairs=len(A), only_first=a, only_second=b, p=round(tail(a, a + b), 4), p_two=round(min(1, 2 * tail(max(a, b), a + b)), 4))


def read(rows, brains=BRAINS):
    want = {(b, s, arm) for b in brains for s in births(b) for arm in ARMS}
    ate = {}
    for r in rows:
        k = (r["brain"], r["seed"], r["of"], r["arm"])
        if k in ate:
            raise ValueError(f"lived twice: {k}")
        ate[k] = r["end"] == "ate"
    if {(b, s, x) for b, s, o, x in ate if o == x} != want:
        raise ValueError("lives missing")
    dry = {(r["brain"], r["seed"], r["arm"]): r["dry"] for r in rows if r["arm"] in ("W", "W2") and r["dry"] is not None}
    for r in rows:
        if r["arm"] in ("WB", "NB") and dry.get((r["brain"], r["seed"], r["of"])) != r["dry"]:
            raise ValueError("a branch is not the life it came from")
    g = {x: {k[:2]: v for k, v in ate.items() if k[3] == x} for x in ARMS}
    d = {x: {k[:3]: v for k, v in ate.items() if k[3] == x} for x in ("WB", "NB")}
    if d["WB"].keys() != dry.keys():
        raise ValueError("a dry life was not branched")
    out = dict(N_W=versus(g["N"], g["W"]), W2_W=versus(g["W2"], g["W"]), N_F=versus(g["N"], g["F"]), NB_WB=versus(d["NB"], d["WB"]))
    out["BIRTH"] = ("VOID" if out["W2_W"]["p_two"] < .05 else "weakness costs him hungry lives" if out["N_W"]["p"] < .05
                    else "not shown" if out["N_F"]["p"] < .05 else "cannot tell")
    out["DRY"] = "weakness holds him once dry" if out["NB_WB"]["p"] < .05 else "not shown"
    for x in ARMS + ("WB", "NB"):
        L = [r for r in rows if r["arm"] == x]
        if L:
            out[x] = dict(lives=len(L), ate=sum(r["end"] == "ate" for r in L), ends={e: sum(r["end"] == e for r in L) for e in {r["end"] for r in L}},
                          median_n=float(np.median([r["n"] for r in L])), median_speed=round(float(np.median([r["speed"] for r in L])), 3))
    out["parents_of_the_dry_that_ate"] = sum(ate[(b, s, o, o)] for b, s, o in dry)
    return out


if __name__ == "__main__":
    cmd, a = sys.argv[1], sys.argv[2:]
    if cmd == "brain":
        brain(*a)
    elif cmd == "play":                                     # play FOLDER_OF_BRAINS BRAIN OUT.jsonl
        b = int(a[1])
        z = dict(np.load(f"{a[0]}/{b}.npz", allow_pickle=False))
        with open(a[2], "x") as f:                          # a second flight never lands on the first
            for s in births(b):
                for arm in ARMS:
                    r = life(z, s, arm)
                    L = [r] + [life(z, s, arm, then=x) for x in ("WB", "NB") if arm in ("W", "W2") and r["dry"] is not None]
                    f.write("".join(json.dumps(dict(x, brain=b)) + "\n" for x in L))
                    f.flush()
    elif cmd == "read":
        rows = [json.loads(x) for p in a for x in open(p)]
        print(json.dumps(read(rows), indent=1))
