"""LAB: finding the way back by looking (Episodic retrieval / Memory; no seat, no ledger row). Bet and rule: docs/LAB.md 12-23.

    python -m experiments.lab_lookback collect SEED N OUT.npz [LIFE_CAP]
"""
import json
import math
import sys

import numpy as np

from experiments import eye_forager as EF
from experiments import j67_own as J
from experiments import stage2_venue as V
from experiments import stage2_venue_own as O
from experiments import stage2_venue_v6 as V6
from experiments import world_card as WC
from experiments.j24_bins_forager import N_BINS, STALL_N, BinsForager
from experiments.j67_walls import GRID, WallPlacer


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

        def forward(self, now, then):
            a, b = self.turned(now), self.turned(then)
            h = torch.relu(self.now(a)[:, :, None] + self.then(b)[:, None] + self.apart((a[:, :, None] - b[:, None]).abs()))
            z = self.out(torch.relu(self.mid(h)))                              # (B, bearing, turn then, band)
            return torch.cat([torch.logsumexp(z, 2).flatten(1), self.strange.expand(len(z), 1)], 1)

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
        x = {"w": d["see"].reshape(-1, 5, 16)[:, 1:], "life": d["life"], "lit": d["see"].max(1) > 0}     # food left out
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


# ---- the forager ---------------------------------------------------------------------------------------------------------------
ARRIVED, SAME, KNOWN, HOLD, COMMIT, TRY, DIARY = 0.5, 0.5, 0.5, 0.8, 0.4, 150, 48      # chance he is within 1 m to call it there / the same place; decisions a goal is tried; looks kept; HOLD: how much of the old way he keeps at each look


class LookForager(BinsForager):
    """R with a diary of LOOKS: what the room looked like where he met food, and when. No place, no map, no room shape, no heading.
    With no food in sight he asks the learned net which way each remembered look lies from here, walks to the nearest ripe one, and asks
    again at every look. `scramble` keeps the diary's times and swaps each look for a random look of the same life (the must-fail twin)."""

    def __init__(self, seed: int, net, regrow: int, scramble: bool = False):
        self.net, self.regrow, self.eye = net, regrow, WallPlacer(0)    # `eye`: only its `turns`, how far the room swung round him
        self.other = np.random.default_rng(seed * 6553 + 37) if scramble else None
        self.where, self.notes = (lambda: (0.0, 0.0, 0.0)), None      # the ruler's: he acts on neither
        super().__init__(seed)

    def new_life(self):
        super().new_life()
        self.t = self.recalls = self.felt_meals = self.arrivals = 0
        self.diary, self.past = [], []                 # {"now": look he really had, "use": look acted on, "tried": decision}
        self.goal, self.goal_age, self.heading = None, 0, None
        self.belief, self.nearest, self.stuck = 0j, math.inf, 0
        self.eye.seen = None

    def ask(self, look, looks):
        """(chance within 1 m, chance within 2 m, chance he knows it from here, metres if so, way as a number whose size is how sure he is) of each remembered look, seen from `look`."""
        import torch
        with torch.no_grad():
            z = self.net(torch.from_numpy(look[None]).expand(len(looks), -1, -1), torch.from_numpy(np.stack(looks)))
            p = torch.softmax(z, 1).numpy()
        known, p = 1 - p[:, -1], p[:, :-1].reshape(-1, 16, N_R)
        r = p.sum(1)
        far = p[:, :, 1:].sum(2) + 1e-9          # which way is only a question once he is not there
        way = (far * np.exp(1j * np.arange(16) * math.pi / 8)).sum(1)
        return r[:, 0], r[:, :2].sum(1), known, (r @ MID) / (known + 1e-9), way

    def note(self, look, tried=None):
        """He met food here. The same place keeps one entry, with its newest look."""
        e = None
        if self.diary:
            near = self.ask(look, [d["now"] for d in self.diary])[0]
            if near.max() > SAME:
                e = self.diary[int(near.argmax())]
        if e is None:
            e = {"born": self.where(), "tried": -10 ** 9, "use": self.past[int(self.other.integers(len(self.past)))] if self.other else look}
            self.diary = (self.diary + [e])[-DIARY:]
        elif self.notes is not None:
            self.notes["same"].append(math.dist(self.where()[:2], e["born"][:2]))
        e["now"], e["born"] = look, self.where()
        if self.other is None:
            e["use"] = look
        if tried is not None:
            e["tried"] = tried

    def ripe(self, e):
        return self.t - e["tried"] >= self.regrow

    def act(self, o):
        self.t += 1
        o = np.array(o, dtype=float)
        if not o[:80].any():                                          # the dark: he keeps on as he was going
            return EF.a_set(WC.NEUTRAL.copy(), self.heading) if self.heading is not None else super().act(o)
        look = o[:80].reshape(5, 16)[1:].astype(np.float32)
        swung = GRID[int(np.argmax(self.eye.turns(look)))] if self.eye.seen is not None else 0.0
        self.eye.seen = look
        self.belief *= np.exp(-1j * swung)                            # he turned left, so what he walks to is now further right
        self.past.append(look)
        if self.t > 1 and o[O.E_DOT] > 0:
            self.felt_meals += 1
            self.note(look, tried=self.t)
            self.goal = None
        if o[:N_BINS].max() > 0 and not self.ignore_food:
            eaten = [e for e in self.diary if not self.ripe(e)]
            if eaten and self.ask(look, [e["use"] for e in eaten])[1].max() > SAME:
                o[:N_BINS] = 0.0                                      # his diary says this one is eaten: walk past
        if o[:N_BINS].max() > 0 or self.ignore_food:
            was, self.goal, self.heading = self.ignore_food, None, None
            if not was and self.stall == 0 and o[:N_BINS].max() > self.best:
                self.note(look)
            a = super().act(o)
            if self.ignore_food and not was:
                self.note(look, tried=self.t)                         # he gave up on it: not worth it now
            return a
        ripe = [e for e in self.diary if self.ripe(e)]
        if not ripe:
            self.goal = self.heading = None
            return super().act(o)
        there, _, known, metres, vec = self.ask(look, [e["use"] for e in ripe])
        if known.max() < KNOWN:                                       # nothing he remembers can be told from here
            self.goal = self.heading = None
            return super().act(o)
        k = next((i for i, e in enumerate(ripe) if e is self.goal), None)
        if k is None:
            k = int(np.argmin(metres + 10 * (1 - np.abs(vec))))
            self.goal, self.goal_age, self.belief, self.nearest, self.stuck = ripe[k], 0, 0j, math.inf, 0
            self.recalls += 1
        self.goal_age += 1
        if there[k] > ARRIVED:                                        # there, and no food in sight: not here any more
            self.arrivals += 1
            if self.notes is not None:
                self.notes["arrive"].append(math.dist(self.where()[:2], self.goal["born"][:2]))
            self.diary = [e for e in self.diary if e is not self.goal]
            self.goal = self.heading = None
            return super().act(o)
        self.belief = HOLD * self.belief + (1 - HOLD) * vec[k]        # one look may be wrong; ten in a row seldom are
        if abs(self.belief) < COMMIT and self.goal_age > 5:           # he cannot tell the way from here: walk on as R and keep looking
            self.heading = None
            return super().act(o)
        self.stuck = 0 if metres[k] < self.nearest - 0.05 else self.stuck + 1
        self.nearest = min(self.nearest, float(metres[k]))
        if self.goal_age > TRY or self.stuck > STALL_N:
            self.goal["tried"] = self.t
            self.goal = self.heading = None
            return super().act(o)
        if self.notes is not None:
            me, g = self.where(), self.goal["born"]
            self.notes["way"].append((math.dist(me[:2], g[:2]), abs(O.turned(math.atan2(g[1] - me[1], g[0] - me[0]) - me[2], float(np.angle(vec[k]))))))
        self.wander_left, self.heading = 0, float(np.angle(self.belief))
        return EF.a_set(WC.NEUTRAL.copy(), self.heading)


ARMS = ("R", "M", "M-x", "L", "L-x")
MID = np.array([0.6, 1.5, 2.7, 4.5, 7.5], np.float32)                 # m, a band's middle


def pct(v):
    return [len(v), *np.percentile(v, (25, 50, 75, 90)).round(2).tolist()] if len(v) else [0]


def cell(arm: str, seed: int, n: int, weights: str) -> dict:
    held, kept = V.make_forager, []

    def make(name, env, s):
        if name not in ("L", "L-x"):
            return held(name, env, s)
        import torch
        torch.set_num_threads(1)
        net = make_net()
        net.load_state_dict(torch.load(weights))
        f = LookForager(s, net, int(math.ceil((env.difficulty or 1.0) * V.FULL_REGROW_S / V.DECISION_S)), scramble=name == "L-x")
        f.where, f.notes = (lambda: O.true_pose(env)), {"same": [], "arrive": [], "way": []}
        kept.append(f)
        return f

    V.make_forager = make
    try:
        with V6.world(J.WORLD, J.ROOM):
            r = V.run_cell(J.WORLD, arm, seed, n)
    finally:
        V.make_forager = held
    if kept:
        f = kept[0]
        r["last_life"] = {"felt_meals": f.felt_meals, "recalls": f.recalls, "arrivals": f.arrivals, "diary": len(f.diary)}
        w = np.array(f.notes["way"]) if f.notes["way"] else np.zeros((1, 2))
        far = w[:, 0] > 1
        r["notes"] = {"arrived_true_m": pct(f.notes["arrive"]), "merged_true_m": pct(f.notes["same"]), "looks_walking_back": len(w),
                      "way_right": round(float((w[far, 1] < math.pi / 4).mean()), 3) if far.any() else None, "true_m_while": pct(w[:, 0])}
    return r


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "collect":
        print(json.dumps(collect(int(a[1]), int(a[2]), a[3], *map(int, a[4:]))), flush=True)
    elif a[0] == "train":                                      # train OUT.pt STEPS HELD,HELD FILE...
        train(a[4:], a[3].split(","), a[1], int(a[2]))
    elif a[0] == "train_shuffled":
        train(a[4:], a[3].split(","), a[1], int(a[2]), shuffled=True)
    elif a[0] == "cell":                                       # cell ARM SEED N WEIGHTS
        print(json.dumps(cell(a[1], int(a[2]), int(a[3]), a[4])), flush=True)
    elif a[0] == "train_true":                                 # the ceiling: true places as answers. A ruler, never an arm
        train(a[4:], a[3].split(","), a[1], int(a[2]), by="pose")
