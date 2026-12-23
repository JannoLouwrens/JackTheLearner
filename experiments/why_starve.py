"""Why does brain B starve? A look at the record of his own lives (PUBLISHED_PRIORS §38, "First, nearly free"). Decides nothing.

A cut learner's replay holds every decision he lived: what he felt, what he was paid, when he died. The columns used here are
streamed from the finished Kaggle kernels by /data/jack-research/sec38_pay/ours/why_starve/pull.py (the other counts and all
outputs are beside it). No life is flown. The answer: PUBLISHED_PRIORS §38.

    python -m experiments.why_starve read 1461.npz 1463.npz ...
    python -m experiments.why_starve hunger 1463.npz CARRY_FOLDER

Fixed before any count was seen (12-23 16:28Z), late lives only (after decision 500,000, cut lives counted too):
  meal      energy rose in the decision (pay >= 50 is counted beside it as a check on it)
  dry spell the decisions from the last meal (or birth) to the death by hunger
  beside it the same stretch of FED life: the 1,000 decisions before each meal, so what a hunt that worked looks like
  sees food any food bin above 0 · near: nearest food within 1.5 m · slow: under 0.05 m/s averaged over 25 decisions
  a dry spell is  STUCK      slow for more than half of it
                  REFUSES    not stuck, and sees food in more than half of it
                  SEARCHES   not stuck, and sees food in less than half of it
Seen after: "slow" does not mark the starving; 43 % of hunts that end in a meal are STUCK by it too. Read the medians, not the labels.
Predicted by §38: over 80 % of meals above energy 0.69; starved lives stuck or searching, not refusing.
"""
import json
import sys

import numpy as np

SIGHT = 8.0                                     # m, the far end of his level row of rays
LATE = 500_000


def columns(z):
    """energy, energy rate, nearest food (m; inf = none in view), speed, touch force summed."""
    c = {int(k): i for i, k in enumerate(z["cols"])}
    o = z["obs"]
    f = o[:, [c[i] for i in range(16)]].astype(np.float32).max(1)
    return dict(e=o[:, c[116]].astype(np.float32), rate=o[:, c[120]].astype(np.float32),
                food=np.where(f > 0, (1 - f) * SIGHT, np.inf),
                v=np.hypot(o[:, c[114]].astype(np.float32), o[:, c[115]].astype(np.float32)))


def smooth(x, k=25):
    s = np.cumsum(np.concatenate([[0.0], x.astype(np.float64)]))
    i = np.arange(1, len(x) + 1)
    j = np.maximum(i - k, 0)
    return (s[i] - s[j]) / (i - j)


def lives(done, cut, n):
    ends = [i for i in np.flatnonzero(done[:n])]
    a = 0
    for i in ends:
        yield a, i + 1, "capped" if cut[i] else "died"
        a = i + 1


def kind(slow, sees):
    return "STUCK" if slow > .5 else "REFUSES" if sees > .5 else "SEARCHES"


def stretch(d, a, b):
    s, f = d["slow"][a:b].mean(), np.isfinite(d["food"][a:b]).mean()
    near = d["food"][a:b].min()
    return dict(n=int(b - a), slow=round(float(s), 3), sees=round(float(f), 3), near=round(float((d["food"][a:b] < 1.5).mean()), 3),
                closest=None if not np.isfinite(near) else round(float(near), 2), speed=round(float(d["v"][a:b].mean()), 3), kind=kind(s, f))


def read_one(z, n):
    d = columns(z)
    d["slow"] = smooth(d["v"]) < .05
    out = dict(meals_e=[], paid=0, starved=[], hunts=[], decisions=0)
    r = z["rewards"].ravel()
    for a, b, how in lives(z["dones"].ravel(), z["timeouts"].ravel(), n):
        if b <= LATE:
            continue
        out["decisions"] += b - a
        eat = [i for i in range(a + 1, b) if d["rate"][i] > 0]          # row i holds what he felt BEFORE push i: he ate in push i-1
        out["meals_e"] += [float(d["e"][i - 2]) if i - 2 >= a else float(d["e"][a]) for i in eat]
        out["paid"] += int((r[a:b] >= 50).sum())
        for i in eat:
            if i - 1000 >= a:
                out["hunts"].append(stretch(d, i - 1000, i))
        if how == "died" and d["e"][b - 1] < .02:
            out["starved"].append(dict(stretch(d, eat[-1] if eat else a, b), meals=len(eat), life=int(b - a), late=stretch(d, max(a, b - 3000), b)))
    return out


def hunger(z, carry):
    """Does his push listen to his hunger? The same late looks, only the energy he feels changed (his drive with it, nothing else).
    Mean push, as a share of what it changes by when his whole body and eye are another moment's. Food bins dealt from another
    moment = a sense that should matter, for scale."""
    import base64
    import pickle
    import zipfile
    from experiments.drives import DriveState
    with zipfile.ZipFile(carry + "/model.zip") as f:            # weights only: his functions were pickled by another Python and crash here
        pol = pickle.loads(base64.b64decode(json.loads(f.read("data"))["policy"][":serialized:"]))
    with open(carry + "/carry.pkl", "rb") as f:
        rms = pickle.load(f)["obs_rms"]
    p = pol.actor_state.params["params"]
    k = {q: {w: np.asarray(p[q][w]) for w in ("kernel", "bias")} for q in ("Dense_0", "Dense_1", "Dense_2")}

    def push(o):
        x = np.clip((o - rms.mean) / np.sqrt(rms.var + 1e-8), -10, 10)
        for q in ("Dense_0", "Dense_1"):
            x = np.maximum(x @ k[q]["kernel"] + k[q]["bias"], 0)
        return np.tanh(x @ k["Dense_2"]["kernel"] + k["Dense_2"]["bias"])

    # the stand-in must be him: his mean push against the pushes on file (exploration on top) for the last 5,000 decisions
    n = int(z["buf_pos"]) or len(z["obs"])
    rows = np.arange(n - 5000, n)[np.arange(n - 5000, n) % 50 == 0]
    did = z["actions"].reshape(-1, 8)[rows]
    same = float(np.corrcoef(push(z["every50"][rows // 50].astype(np.float64)).ravel(), did.ravel())[0, 1])
    end = (int(z["buf_pos"]) or len(z["obs"])) // 50
    o = z["every50"][LATE // 50:end].astype(np.float64)
    mix = np.random.default_rng(0).permutation(len(o))

    def feel(e):
        q = o.copy()
        q[:, 116], q[:, 120] = e, np.minimum(q[:, 120], 0)
        q[:, 119] = [DriveState(e=a, i=b, w=c).d() for a, b, c in q[:, 116:119]]
        return push(q)

    def rms_of(a, b):
        return float(np.sqrt(((a - b) ** 2).sum(1).mean()))
    bins = o.copy()
    bins[:, :16] = o[mix, :16]
    base, whole = push(o), rms_of(push(o), push(o[mix]))
    return dict(looks=len(o), stand_in_against_his_own_pushes=same,
                energy_full_to_a_tenth=rms_of(feel(1.0), feel(.1)) / whole, energy_full_to_half=rms_of(feel(1.0), feel(.5)) / whole,
                food_of_another_moment=rms_of(base, push(bins)) / whole)


if __name__ == "__main__" and sys.argv[1] == "hunger":
    print(json.dumps(hunger(np.load(sys.argv[2]), sys.argv[3])))
elif __name__ == "__main__":
    res = {}
    for p in sys.argv[2:]:
        z = np.load(p)
        n = len(z["obs"]) if bool(z["buf_full"]) else int(z["buf_pos"])
        res[p.split("/")[-1][:-4]] = read_one(z, n)
    for k, v in res.items():
        e = np.array(v["meals_e"])
        print(f"{k}: {v['decisions']} late decisions, {len(e)} meals ({v['paid']} by pay), above 0.69: {(e > .69).mean():.2f}, above 0.9: {(e > .9).mean():.2f}, "
              f"below 0.3: {(e < .3).mean():.3f}; starved {len(v['starved'])}")
        for s in v["starved"]:
            print("   ", json.dumps(s))
    S = [s for v in res.values() for s in v["starved"]]
    H = [h for v in res.values() for h in v["hunts"]]
    for name, L in (("dry spells", S), ("hunts that ended in a meal", H)):
        print(name, len(L), {q: round(float(np.median([x[q] for x in L])), 3) for q in ("n", "slow", "sees", "near", "speed")},
              {q: sum(x["kind"] == q for x in L) for q in ("STUCK", "REFUSES", "SEARCHES")})
