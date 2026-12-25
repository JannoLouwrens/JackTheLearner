"""LAB: finding the way back by looking (Episodic retrieval / Memory; no seat, no ledger row). Bet and rule: docs/LAB.md 12-23.

    python -m experiments.lab_lookback collect SEED N OUT.npz [LIFE_CAP]
"""
import json
import math
import os
import sys
from pathlib import Path

import numpy as np

from experiments import j67_own as J
from experiments import stage2_venue as V
from experiments import stage2_venue_own as O
from experiments import stage2_venue_v6 as V6
from experiments.j67_walls import GRID, PRIOR, WallForager, WallPlacer, lost_card


def collect(seed: int, n: int, out: str, cap: int = 10 ** 9) -> dict:
    """R lives; what he sees and feels is kept. `pose` is for the ruler only: training never opens it."""
    with V6.world(J.WORLD, J.ROOM):
        env = V.make_env(J.WORLD, seed)
    o, _ = env.reset(seed=seed)
    pol = V.make_forager("R", env, seed)
    pol.new_life()
    see, feel, life, pose, k = [], [], [], [], 0
    for t in range(1, n + 1):
        see.append(np.asarray(o[:80], np.float32))
        feel.append((o[O.FWD], o[O.LEFT], o[O.E_DOT]))
        life.append(k)
        pose.append(O.true_pose(env))
        o, _, term, _, _ = env.step(pol.act(o))
        if term or t % cap == 0:                          # a new room: more kinds of furniture in the same time
            o, _ = env.reset()
            pol.new_life()
            k += 1
    np.savez_compressed(out, see=np.array(see), feel=np.array(feel, np.float32), life=np.array(life), pose=np.array(pose, np.float32))
    return {"seed": seed, "lives": k + 1}


# ---- the lessons he gives himself --------------------------------------------------------------------------------------------
EDGES = np.array([1.0, 2.0, 3.5, 5.5])     # m: how far, in five bands
N_R = len(EDGES) + 1
STRANGERS = 0.4                            # share of lessons whose two looks come from two lives (ViNG's negatives)
SURE_WALK = 1.0                            # a walk he doubts more than this (chances of a misread turn, added up) teaches nothing
GAP = 200                                  # decisions: two looks of one walk at most this far apart make a lesson


def walk(see, feel, life):
    """Where he believes each look was taken, from felt speed and how far the room swung round him. Good for seconds, wrong for minutes."""
    p, w = WallPlacer(0), see.reshape(-1, 5, 16)[:, 1:]
    n, last = len(see), None
    turn, doubt = np.zeros(n), np.zeros(n)
    for i in range(n):
        if i == 0 or life[i] != life[i - 1]:
            last = None
        if see[i].max() == 0:
            doubt[i] = SURE_WALK                       # the dark: no lesson spans it
            continue
        if last is not None:
            p.seen = w[last]
            q = p.turns(w[i])
            k = int(np.argmax(q))
            turn[i], doubt[i] = GRID[k], 1 - q[max(0, k - 3):k + 4].sum()
        last = i
    yaw = np.cumsum(turn)
    c, s = np.cos(yaw), np.sin(yaw)
    vx, vy = c * feel[:, 0] - s * feel[:, 1], s * feel[:, 0] + c * feel[:, 1]
    step = lambda v: np.cumsum(np.r_[0, (v[1:] + v[:-1]) / 2 * V.DECISION_S])
    return np.stack([step(vx), step(vy), yaw], 1).astype(np.float32), np.cumsum(doubt)


def seen_from(pose, i, j):
    """Place j in the frame of a body standing at i."""
    d = pose[j, :2] - pose[i, :2]
    c, s = np.cos(pose[i, 2]), np.sin(pose[i, 2])
    return np.stack([c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1]], 1)


def answer(xy):
    """(bearing bin, distance band) as one number."""
    b = np.round(np.arctan2(xy[:, 1], xy[:, 0]) / (math.pi / 8)).astype(int) % 16
    return b * N_R + np.searchsorted(EDGES, np.hypot(xy[:, 0], xy[:, 1]))


def make_net(hidden: int = 96):
    """Now and then, each at all 16 turns: turning on the spot now turns the answer, turning then changes nothing. That much is anatomy
    (his eye is a ring); which look means which place is learned. How he was turned THEN is never labelled: it is summed out."""
    import torch
    import torch.nn as nn

    class LookBack(nn.Module):
        def __init__(self):
            super().__init__()
            self.now, self.then = nn.Linear(64, hidden), nn.Linear(64, hidden, bias=False)
            self.apart = nn.Linear(64, hidden, bias=False)                     # bin by bin, how unlike the two looks are at this turn
            self.strange = nn.Parameter(torch.zeros(1))                        # "I do not know that place from here"
            self.mid, self.out = nn.Linear(hidden, hidden), nn.Linear(hidden, N_R)
            j = torch.arange(16)
            self.register_buffer("roll", (j[None] + j[:, None]) % 16)          # [turn, bin]

        def turned(self, x):                                                   # (B, 4, 16) -> (B, 16 turns, 64)
            return x[:, :, self.roll].permute(0, 2, 1, 3).flatten(2)

        def pose(self, now, then):
            """Chance of (bearing bin of that place, its bearing from how he was turned THEN, band), and of "strange". The turn is never labelled."""
            z = self.grid(now, then).flatten(1)
            return torch.softmax(torch.cat([z, self.strange.expand(len(z), 1)], 1), 1)[:, :-1].reshape(-1, 16, 16, N_R)

        def forward(self, now, then):
            z = self.grid(now, then)
            return torch.cat([torch.logsumexp(z, 2).flatten(1), self.strange.expand(len(z), 1)], 1)

        def grid(self, now, then):
            a, b = self.turned(now), self.turned(then)
            h = torch.relu(self.now(a)[:, :, None] + self.then(b)[:, None] + self.apart((a[:, :, None] - b[:, None]).abs()))
            return self.out(torch.relu(self.mid(h)))                           # (B, bearing, turn then, band)

    return LookBack()


def lessons(runs, rng, n, by="walk"):
    now, then, y = [], [], []
    for x in runs:
        m = n // len(runs) + 1
        i = rng.integers(0, len(x["life"]), 12 * m)
        j = i + rng.integers(1, GAP + 1, 12 * m) * rng.choice([-1, 1], 12 * m)
        ok = (j >= 0) & (j < len(x["life"]))
        i, j = i[ok], j[ok]
        ok = (x["life"][i] == x["life"][j]) & x["lit"][i] & x["lit"][j]
        i, j = i[ok], j[ok]
        ok = np.abs(x["doubt"][i] - x["doubt"][j]) < SURE_WALK
        i, j = i[ok], j[ok]
        d = seen_from(x[by], i, j)
        keep = np.flatnonzero(np.hypot(d[:, 0], d[:, 1]) > 0.3)[:m]            # standing still teaches nothing
        now.append(x["w"][i[keep]]), then.append(x["w"][j[keep]]), y.append(answer(d[keep]))
    now, then, y = np.concatenate(now), np.concatenate(then), np.concatenate(y)
    k = int(len(y) * STRANGERS)                                                # looks of another life: a place he cannot walk to from here
    who = rng.integers(0, len(runs), (k, 2))
    for q, (a, b) in enumerate(who):
        A, B = runs[a], runs[b]
        i, j = rng.integers(0, len(A["life"])), rng.integers(0, len(B["life"]))
        if (a != b or A["life"][i] != B["life"][j]) and A["lit"][i] and B["lit"][j]:
            now[q], then[q], y[q] = A["w"][i], B["w"][j], 16 * N_R
    return now, then, y


def load(files):
    out = []
    for f in files:
        d = np.load(f)
        x = {"w": d["see"].reshape(-1, 5, 16)[:, 1:], "life": d["life"], "lit": d["see"].reshape(-1, 5, 16)[:, 1:].any((1, 2)), "feel": d["feel"]}     # food left out
        x["walk"], x["doubt"] = walk(d["see"], d["feel"], d["life"])
        x["pose"] = d["pose"]                                                  # the ruler's: `lessons` never reads it
        out.append(x)
    return out


def quiz(net, runs, rng, n=1500):
    """On worlds he never trained in, true places: is the way back right to within 45 degrees, by how far it is and how long ago."""
    import torch
    rows = {}
    for name, lo, hi in (("gap<=120", 1, 120), ("later", 300, 1500)):
        I, J2, tr, dr = [], [], [], []
        for x in runs:
            i = rng.integers(0, len(x["life"]), 40 * n)
            j = i - rng.integers(lo, hi, 40 * n)
            i, j = i[j >= 0], j[j >= 0]
            ok = (x["life"][i] == x["life"][j]) & x["lit"][i] & x["lit"][j]
            i, j = i[ok], j[ok]
            t = seen_from(x["pose"], i, j)
            d = np.hypot(*t.T)
            k = np.flatnonzero((d > 1) & (d < 9))[:n]
            I.append(x["w"][i[k]]), J2.append(x["w"][j[k]]), tr.append(t[k]), dr.append(seen_from(x["walk"], i[k], j[k]))
        I, J2, tr, dr = map(np.concatenate, (I, J2, tr, dr))
        with torch.no_grad():
            p = torch.softmax(net(torch.from_numpy(I), torch.from_numpy(J2)), 1)[:, :-1].reshape(-1, 16, N_R).numpy()
        p /= p.sum((1, 2), keepdims=True) + 1e-12
        z = (p.sum(2) * np.exp(1j * np.arange(16) * math.pi / 8)).sum(1)
        true = np.arctan2(tr[:, 1], tr[:, 0])
        off = np.abs(np.angle(np.exp(1j * (np.angle(z) - true))))
        off_w = np.abs(np.angle(np.exp(1j * (np.arctan2(dr[:, 1], dr[:, 0]) - true))))
        d = np.hypot(*tr.T)
        sure = np.abs(z) > 0.6
        rows[name] = {"n": len(d), "right": round(float((off < math.pi / 4).mean()), 3), "felt_walk_right": round(float((off_w < math.pi / 4).mean()), 3),
                      "by_m": {f"{a}-{b}": round(float((off[(d >= a) & (d < b)] < math.pi / 4).mean()), 3) for a, b in ((1, 2), (2, 4), (4, 6), (6, 9))},
                      "sure": round(float(sure.mean()), 3), "right_when_sure": round(float((off[sure] < math.pi / 4).mean()), 3)}
    return rows


def train(files, held, out, steps=4000, batch=192, lr=2e-3, seed=0, shuffled=False, by="walk"):
    import time

    import torch
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    rng, runs, test = np.random.default_rng(seed), load(files), load(held)
    net = make_net()
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=0.05)
    t0, run = time.time(), 0.0
    for k in range(1, steps + 1):
        a, b, y = lessons(runs, rng, batch, by)
        if shuffled:
            b = b[rng.permutation(len(b))]                                     # the twin: right answers, another place's look
        loss = torch.nn.functional.cross_entropy(net(torch.from_numpy(a), torch.from_numpy(b)), torch.from_numpy(y))
        opt.zero_grad(), loss.backward(), opt.step(), sched.step()
        run += loss.item()
        if k % (steps // 5) == 0:
            print(json.dumps({"step": k, "loss": round(run / (steps // 5), 3), "s": round(time.time() - t0), **quiz(net, test, np.random.default_rng(9))}), flush=True)
            run = 0.0
    torch.save(net.state_dict(), out)


# ---- he finds himself again by places he has stood in ----------------------------------------------------------------------------
GUESSES, REACH, ASKED, SPACED, KEPT = 400, 4.0, 5, 0.8, 500     # poses believed; m a kept look can speak over; how many speak a look; m between kept looks; looks kept
WEIGHT, LEAST, STRAY = 0.3, 0.02, 0.05                          # looks running are not independent; floor under a "no"; share thrown to places that look like here


class LookPlacer:
    """A cloud of poses moved by his felt steps (and the turn the swing of the room allows), kept by how well the learned net's answers
    about looks he kept this life agree. He knows no room shape, no wall, no compass, no true place. The frame's origin is the ruler's
    choice; every act uses differences only."""

    def __init__(self, net, seed=0, born=lambda: (0.0, 0.0, 0.0)):
        self.net, self.born, self.g, self.eye = net, born, np.random.default_rng(seed * 7919 + 5), WallPlacer(0)     # `eye`: only its `turns`

    def birth(self):
        self.pose, self.v, self.eye.seen = tuple(map(float, self.born())), None, None
        self.p = np.tile(self.pose, (GUESSES, 1))
        self.at, self.looks, self.sure, self.t = np.zeros((0, 3)), np.zeros((0, 4, 16), np.float32), 1.0, 0

    def say(self, look, k):
        import torch
        with torch.no_grad():
            return self.net.pose(torch.from_numpy(look[None]).expand(len(k), -1, -1), torch.from_numpy(self.looks[k])).numpy()

    def step(self, look, felt):
        g, p, n, lit = self.g, self.p, GUESSES, bool(look.any())
        self.t += 1
        q = PRIOR / PRIOR.sum()
        if lit:
            q = self.eye.turns(look) if self.eye.seen is not None else q
            self.eye.seen = look                                       # after the dark: matched with the last look before it
        if self.v is not None:
            by = GRID[g.choice(128, n, p=q)]
            yaw = p[:, 2] + by + g.normal(0, 1, n) * np.where(by == 0, 0.01, 0.03)
            c0, s0, c, s, (f0, l0), (f, l) = np.cos(p[:, 2]), np.sin(p[:, 2]), np.cos(yaw), np.sin(yaw), self.v, felt
            sd = 0.02 + 0.15 * V.DECISION_S * math.hypot(f, l)
            p = np.stack([p[:, 0] + (c0 * f0 - s0 * l0 + c * f - s * l) / 2 * V.DECISION_S + g.normal(0, sd, n),
                          p[:, 1] + (s0 * f0 + c0 * l0 + s * f + c * l) / 2 * V.DECISION_S + g.normal(0, sd, n), yaw], 1)
        self.v = felt
        w = np.zeros(n)
        if lit and len(self.at) and self.net is not None:
            me = np.median(p[:, :2], 0) if self.sure < 0.3 else np.array(self.pose[:2])
            d = np.hypot(*(self.at[:, :2] - me).T)
            if self.sure < 0.5 and self.t % 4 == 0:                    # unsure where he is: which of all the places he knows looks like here?
                k = g.permutation(len(d))[:120]
                here = self.say(look, k)[..., 0].sum((1, 2)) + 1e-6
                m = int(STRAY * n)
                i = k[g.choice(len(k), m, p=here / here.sum())]
                p[:m] = self.at[i] + g.normal(0, 1, (m, 3)) * (0.4, 0.4, 0.0)
                turns = {j: GRID[int(swing(self.looks[j], look).argmax())] for j in set(i.tolist())}
                p[:m, 2] += [turns[j] for j in i.tolist()]
            k = np.argsort(d)[:ASKED]
            k = k[d[k] < REACH]
            if len(k):
                for j, a in zip(k, self.say(look, k)):
                    dx, dy = self.at[j, 0] - p[:, 0], self.at[j, 1] - p[:, 1]
                    way = np.arctan2(dy, dx)
                    bin_ = lambda v: np.round(v / (math.pi / 8)).astype(int) % 16
                    fit = a[bin_(way - p[:, 2]), bin_(way - self.at[j, 2]), np.searchsorted(EDGES, np.hypot(dx, dy))]
                    fit = np.where(np.hypot(dx, dy) < 0.3, a[..., 0].sum() / 40, fit)      # on the spot no bearing means anything
                    w += WEIGHT * np.log(fit / AREA[np.searchsorted(EDGES, np.hypot(dx, dy))] + LEAST)
        w = np.exp(w - w.max())
        w /= w.sum()
        b, near = WallPlacer.around(p, w, p[int(np.argmax(w))])
        if self.v is not None:
            b2, near2 = WallPlacer.around(p, w, np.median(p, 0))
            if near2.sum() > near.sum():
                b, near = b2, near2
        m = near.sum()
        self.sure = float(m)
        turn = np.arctan2(np.sin(p[:, 2] - b[2]), np.cos(p[:, 2] - b[2]))
        self.pose = (float(near @ p[:, 0] / m), float(near @ p[:, 1] / m), float(b[2] + near @ turn / m))
        if lit and self.sure > 0.6 and (not len(self.at) or np.hypot(*(self.at[:, :2] - self.pose[:2]).T).min() > SPACED):
            self.at = np.concatenate([self.at, [self.pose]])[-KEPT:]
            self.looks = np.concatenate([self.looks, look[None]])[-KEPT:]
        if 1 / (w ** 2).sum() < 0.6 * n:
            p = p[np.searchsorted(np.cumsum(w), (g.random() + np.arange(n)) / n).clip(0, n - 1)][g.permutation(n)]
        self.p = p
        return self.pose

    def look(self, o):
        return self.step(np.asarray(o[:80], np.float32).reshape(5, 16)[1:], (float(o[O.FWD]), float(o[O.LEFT])))


AREA = np.array([0.25, 0.25, 0.25, 0.15, 0.10]) / 256                   # about how often his lessons land in each (bearing, turn, band)


def swing(was, now):
    """How far the room swung round him between two looks (`GRID`), any turn as likely as another."""
    was = np.concatenate([was, was[:, :1]], 1)
    at = (np.arange(16)[None] + GRID[:, None] / (math.pi / 8)) % 16
    lo = at.astype(int)
    fit = was[:, lo] * (1 - (at - lo)) + was[:, lo + 1] * (at - lo)
    return -np.minimum(((fit - now[:, None]) / 0.10) ** 2 / 2, 1.5).sum((0, 2))


def get(weights):
    import torch
    torch.set_num_threads(1)
    net = make_net()
    net.load_state_dict(torch.load(weights))
    return net


def follow(weights, held) -> dict:
    """No physics, no meals: on walks already on file, does he know the way back to where he stood, by how long ago? `felt`: his steps alone."""
    out, rng = {}, np.random.default_rng(0)
    p = LookPlacer(get(weights))
    for x in load(held):
        both, felt, n, k = np.zeros((len(x["life"]), 3)), np.zeros((len(x["life"]), 3)), len(x["life"]), []
        steps = LookPlacer(None)
        for i in range(n):
            if i == 0 or x["life"][i] != x["life"][i - 1]:
                k.append((p.t, len(p.at)) if i else None)
                p.birth(), steps.birth()
            both[i], felt[i] = p.step(x["w"][i], x["feel"][i][:2]), steps.step(x["w"][i], x["feel"][i][:2])
        for lo, hi in ((1, 100), (100, 300), (300, 700), (700, 1500)):
            i = rng.integers(0, n, 20000)
            j = i - rng.integers(lo, hi, 20000)
            ok = (j >= 0)
            i, j = i[ok], j[ok]
            ok = x["life"][i] == x["life"][j]
            t = seen_from(x["pose"], i[ok], j[ok])
            far = np.hypot(*t.T) > 1
            row = {}
            for name, b in (("both", both), ("felt", felt)):
                u = seen_from(b, i[ok], j[ok])
                off = np.abs(np.angle(np.exp(1j * (np.arctan2(u[:, 1], u[:, 0]) - np.arctan2(t[:, 1], t[:, 0])))))[far]
                row[name] = (round(float((off < math.pi / 4).mean()), 3), round(float(np.median(np.hypot(*(u - t).T))), 2))
            out.setdefault(f"{lo}-{hi}", []).append(row)
        out.setdefault("looks, kept a life", []).append(np.mean([z for z in k if z], 0).round(1).tolist())
    return out


class LookForager(WallForager):
    """M's table and rules on that belief. The true pose is the ruler's (and the twin's false places lie inside the room)."""

    def __init__(self, env, seed, net, scramble=False):
        super().__init__("L-x" if scramble else "L", env, seed)
        self.placer = LookPlacer(net, seed, born=lambda: O.true_pose(env))


ARMS = ("R", "M", "L", "L-x", "L-0")          # L-0: L with no network, so only his steps carry the memory


def cell(arm: str, seed: int, n: int, weights: str) -> dict:
    held, kept = V.make_forager, []

    def make(name, env, s):
        if name not in ("L", "L-x", "L-0"):
            return held(name, env, s)
        kept.append(LookForager(env, s, None if name == "L-0" else get(weights), scramble=name == "L-x"))
        return kept[-1]

    V.make_forager = make
    try:
        with V6.world(J.WORLD, J.ROOM):
            r = V.run_cell(J.WORLD, arm, seed, n)
    finally:
        V.make_forager = held
    if kept:
        p = kept[0].placer
        r["lost"], r["last_life"] = lost_card(kept[0]), {"kept": len(p.at), "sure": round(p.sure, 2)}
    return r


# ---- the judge: one Kaggle CPU kernel, read once --------------------------------------------------------------------------------
PREREG, SEEDS, SUMMARY = "docs/research/prereg/lab_lookback.md", (7521, 7522, 7523, 7524, 7525), "lab_lookback.json"
NETS, OUT = V.ROOT / "experiments/lab_lookback_nets", Path("/data/jack-logs/lab_lookback/judge")


def cells():
    return [(a, s) for s in SEEDS for a in ("L", "L-x", "L-0", "M", "R")]


def in_kernel(outdir, workers):
    os.environ["OMP_NUM_THREADS"] = "1"
    return J.run(outdir, workers, "experiments.lab_lookback", cells, SUMMARY)


def judge(raw: dict) -> dict:
    c = raw["cells"]
    bad = ["%s|%d" % k for k in cells() if not J.whole(c.get("%s|%d" % k), *k)]
    if raw["world"] != J.WORLD or bad:
        raise V.Refused(f"world {raw['world']}, {len(bad)} of {len(cells())} cells not whole: {bad[:6]}")

    def by(key):
        v = {a: [c[f"{a}|{s}"][key] for s in SEEDS] for a in ARMS}
        over = lambda t: sum(x > y for x, y in zip(v["L"], v[t])) >= 4 and sum(v["L"]) >= 1.3 * sum(v[t])
        told, pays = (sum(x > 0 and x >= 1.5 * r for x, r in zip(v[a], v["R"])) for a in ("M", "L"))
        ok = {"pays": pays >= 4, "place": over("L-x"), "learned": over("L-0")}
        says = ("VOID: memory does not pay here even when he is told his place" if told < 4 else "ALIVE" if all(ok.values()) else
                "DEAD: does not reach 1.5 x R" if not ok["pays"] else "DEAD: going somewhere pays, not the place" if not ok["place"] else
                "DEAD: his steps carry it, the network earned nothing")
        return {"says": says, **ok, "told_seeds": told, "pays_seeds": pays, "per_1k": {a: np.round(x, 2).tolist() for a, x in v.items()},
                "sum": {a: round(sum(x), 2) for a, x in v.items()}, "clause_b_twin_seeds": sum(x < 1.2 * r for x, r in zip(v["L-x"], v["R"]))}

    return dict(by("all_per_1k"), beside_two_food_count=by("per_1k"), deaths={a: sum(c[f"{a}|{s}"]["deaths"] for s in SEEDS) for a in ARMS},
                lost={k: r["lost"] for k, r in c.items() if r.get("lost")})


def submit(pin):
    """Returns 0 when the kernel's result is home."""
    from experiments.gpu import build_job, result_json, submit as send
    if (OUT / SUMMARY).exists():
        raise V.Refused("already home")
    sub = send(build_job(V.body(pin, PREREG, "experiments.lab_lookback")), prefer="kaggle-cpu", est_hours=2.0,
               timeout_s=4 * 3600, fetch=[SUMMARY], fetch_only=True)
    if SUMMARY not in sub.artifacts:
        print("KERNEL FAILED:", sub.message, flush=True)
        return 1
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / SUMMARY).write_text(json.dumps(result_json(sub, SUMMARY)))
    print("HOME", sub.job_id, flush=True)
    return 0


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "collect":
        print(json.dumps(collect(int(a[1]), int(a[2]), a[3], *map(int, a[4:]))), flush=True)
    elif a[0] == "train":                                      # train OUT.pt STEPS HELD,HELD FILE...
        train(a[4:], a[3].split(","), a[1], int(a[2]))
    elif a[0] == "train_shuffled":
        train(a[4:], a[3].split(","), a[1], int(a[2]), shuffled=True)
    elif a[0] == "cell":                                       # cell ARM SEED [N WEIGHTS]
        w = a[4] if len(a) > 4 else NETS / "own.pt"
        print(json.dumps(cell(a[1], int(a[2]), int(a[3]) if len(a) > 3 else V.N_DEC, w)), flush=True)
    elif a[0] == "submit":                                     # submit PIN
        sys.exit(submit(a[1]))
    elif a[0] == "read":
        if not V.frozen((V.ROOT / PREREG).read_text()):
            raise V.Refused(f"{PREREG} is not FROZEN")
        print(json.dumps(judge(json.loads((OUT / SUMMARY).read_text())), indent=1))
    elif a[0] == "follow":                                     # follow NET HELD,HELD
        print(json.dumps(follow(a[1], a[2].split(","))), flush=True)
    elif a[0] == "train_true":                                 # the ceiling: true places as answers. A ruler, never an arm
        train(a[4:], a[3].split(","), a[1], int(a[2]), by="pose")
