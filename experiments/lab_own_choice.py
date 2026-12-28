"""LAB 12-29: he learns WHAT is worth going to, not only how to get there. (Fast/slow coupling; Attention; ruling 308.)

THE BET. lab_own_way.py's net gets him to places, but "go to the nearest thing of the best-paying kind" was written by us. Here one small net scores each
single thing he sees and the best is his next goal, kept until he is there, stuck, or it is gone from sight. It learns by hindsight, as the push does: every
time he stood AT a thing, chosen or by accident, it fed him or it did not; so for each moment before, when he already saw it, "this thing, seen so, feeds
me, that soon" is a lesson. No look-ahead, no hand, nothing told about kinds or distance.

PRIOR (PUBLISHED_PRIORS 41). Choosing a place beats choosing a heading 4-15 x (2004.09141); one scorer over each thing in view beat free goals
(2206.01812, 100M+ steps); two levels learned at once often lose (2110.10809). The desk's toy: a count learns in ~35 meals, a net on the whole look
is 3 times worse after 125; one scorer per THING was untried. He eats about 20 meals in 8,000 decisions: that is the risk.

    python -m experiments.lab_own_choice live ARM WORLD N OUT.jsonl [KEEP.pt]
    python -m experiments.lab_own_choice dry ARM OUT.jsonl BRAIN,BRAIN NET ...
    python -m experiments.lab_own_choice read OUT.jsonl
Arms, each teaching itself lab_own_way's push from birth, same infancy, same shake-off when stuck:
  C  his own choice      M  the same, and he feels the mark he keeps on food he emptied (lab_ate_here.Mark, made by us): "that one again?" can be learned
  S  TWIN that must fail: C, each meal dealt to another thing he stood at       N  must fail: a thing drawn at random (a kind he sees, then one of it)
  O  lab_own_way's O: our rule, a count for each kind and the nearest of it

Fixed before any judged life. Read once, no extension; a tie counts against C.
LIVES  worlds 20431-20438, 8,000 decisions from birth. Counted: meals after 1,500 decisions of infancy.
  LEARNED  iff C eats more than S on >= 7 of 8 worlds and more than N on >= 7 of 8, AND in sum >= .8 x O
  DEAD     iff C's sum <= 1.1 x S's or N's, or < .5 x O's;    VOID iff O < 1.3 x N (choosing pays nothing here);    else THIN
  beside   "his choice beats our rule" iff LEARNED and C more than O on >= 7 of 8.   "the mark helps" iff M more than C on >= 7 of 8
DRY    the 24 dry lives of hand_over.py, lab_own_way's rule word for word with C in O's place and S in X's: FREED / BETWEEN / NO. O beside.
Seen before the freeze, dev worlds 20351-20355, 6,000 decisions, grown meals: C 17 22 15 21 14, M 20 24 10 12 15, S 6 2 6 6 4, N 7 9 10 11 10, O 13 21 18 16 21.
A first build taught from what he AIMED at: 26 on three worlds where O had 52 (it paid the wall he was heading for when a food lay on the way); mended to
what he stood at. The mark was to be part of C; it did not help on dev, so C is without it. Two dry lives of brain 1469, outside the 24, were flown as a smoke: one fed, one not.
What it cannot say: that brain B eats more with it. Still ours: the five kinds of thing his eye names, the shake-off, the one time in ten he tries at random.
"""
from __future__ import annotations

import json
import math
import sys
import time

import numpy as np

from experiments import lab_own_way as W
from experiments import ripe_look as RL
from experiments.lab_ate_here import Mark
from experiments.j67_walls import GRID
from experiments.stage2_venue_own import E_DOT, FWD, LEFT

ARMS, JUDGED, N_LIFE = ("C", "M", "S", "N", "O"), tuple(range(20431, 20439)), 8_000
HALF = 251.0                     # own_mark.py's reading of a mark's age
LONG, GAMMA, CLOSE = 100, .98, .8          # a trip lasts, and a lesson looks back, at most LONG decisions; nearer than CLOSE m he is AT a thing
EPS, STEPS, BATCH, ROWS, LR, DECAY = .1, 250, 256, 4_000, 1e-3, 1e-2
WIDTH = 14


class Past(W.Past):
    """lab_own_way's memory; the turn is felt before the push is chosen."""

    def see(self, o):
        room = np.asarray(o[16:80], np.float32).reshape(4, 16)
        self.now = 0.0
        if self.eye.seen is not None and room.any():
            self.now = float(GRID[int(np.argmax(self.eye.turns(room)))])
        self.eye.seen = room if room.any() else self.eye.seen
        return self.now

    def add(self, o, push):
        self.look.append(np.asarray(o[:80], np.float32))
        self.v.append((float(o[FWD]), float(o[LEFT])))
        self.turn.append(self.now)
        self.push.append(np.asarray(push, np.float32))
        self.life.append(self.n_life)


def seen_as(look, v, mark, k, j):
    """One row for each (moment, kind, bearing): the thing, what stands on that bearing, how he moves relative to it, his mark on it."""
    n = np.arange(len(k))
    ring = look.reshape(len(k), 5, 16)
    return np.concatenate([np.eye(5)[k], ring[n, k, j][:, None], ring[n, :, j], W.spin2(v, -j * math.pi / 8),
                           (mark[n, j] * (k == 0))[:, None]], 1).astype(np.float32)


class Choice:
    def __init__(self, seed):
        import torch
        torch.manual_seed(seed + 77)
        L = torch.nn
        self.t, self.rng, self.ready = torch, np.random.default_rng([seed, 0xC01]), False
        self.net = L.Sequential(L.Linear(WIDTH, 32), L.ReLU(), L.Linear(32, 32), L.ReLU(), L.Linear(32, 1))
        self.opt = torch.optim.AdamW(self.net.parameters(), LR, weight_decay=DECAY)

    def learn(self, x, y):
        good = np.flatnonzero(y > 0)
        if not len(good):
            return
        for _ in range(STEPS):
            i = np.concatenate([self.rng.choice(good, BATCH // 2), self.rng.integers(0, len(y), BATCH // 2)])      # meals are rare: half of each lesson
            out = self.net(self.t.from_numpy(x[i]))[:, 0]
            loss = self.t.nn.functional.binary_cross_entropy_with_logits(out, self.t.from_numpy(y[i].astype(np.float32)))
            self.opt.zero_grad()
            loss.backward()
            self.opt.step()
        self.ready = True

    def score(self, x):
        with self.t.no_grad():
            return self.net(self.t.from_numpy(x))[:, 0].numpy()


class Jack(W.Jack):
    def __init__(self, arm, seed):
        super().__init__("O", seed)
        self.kind, self.past = arm, Past()
        self.choice, self.mark = Choice(seed), Mark(seed)
        self.dice = np.random.default_rng([seed, 0xD1CE])
        self.marks, self.trip, self.trips, self.fed = [], [], 0, []             # a moment's mark; (trip number, kind, bearing), 0 0 0 for babble: a record, no lesson uses it

    def _fresh(self):
        super()._fresh()
        self.goal, self.age, self.what = None, 0, None

    def new_life(self):
        super().new_life()
        self.mark.new_life()

    def lessons(self):
        """Hindsight: every time he stood AT a thing (< CLOSE m), it either fed him or did not. For moments up to LONG before, where he already saw that very
        thing, the lesson is: this thing, seen so, fed me that much later (GAMMA a decision) or not at all."""
        n, g = len(self.fed), self.choice.rng
        look, v, marks, life = np.array(self.past.look).reshape(n, 5, 16), np.array(self.past.v), np.array(self.marks), np.array(self.past.life)
        way, yaw, _, _ = self.past.lessons()
        near = look.reshape(n, 80).argmax(1)
        close = look.reshape(n, 80).max(1) > 1 - CLOSE / W.RANGE
        fed = np.flatnonzero(self.fed)
        by_meal = np.zeros(n, bool)
        for d in range(-5, 6):
            by_meal[np.clip(fed + d, 0, n - 1)] = True
        plain = np.flatnonzero(close & ~by_meal)
        at = np.array([max(range(max(0, m - 2), m + 1), key=lambda q: look[q].max()) for m in fed], int)
        if not len(plain) or not len(at):
            return np.zeros((0, WIDTH), np.float32), np.zeros(0)
        if self.kind == "S":                                                    # the twin: each meal is dealt to another thing he stood at
            at = g.choice(plain, len(at))
        back = np.arange(2, LONG)
        h1, d1 = np.repeat(at, len(back)), np.tile(back, len(at))
        h0, d0 = g.choice(plain, ROWS), g.integers(2, LONG, ROWS)
        h, d, y = np.concatenate([h1, h0]), np.concatenate([d1, d0]), np.concatenate([GAMMA ** d1, np.zeros(ROWS)])
        ok = (h - d >= 0) & (life[np.maximum(h - d, 0)] == life[h])
        h, t, y = h[ok], (h - d)[ok], y[ok]
        k, j = near[h] // 16, near[h] % 16
        r = W.RANGE * (1 - look[h, k, j])
        p = W.spin2(way[h] - way[t] + W.spin2(np.stack([r * np.cos(W.AZ[j]), r * np.sin(W.AZ[j])], 1), yaw[h]), -yaw[t])      # where it stood, seen from then
        a, far = np.round(np.arctan2(p[:, 1], p[:, 0]) / (math.pi / 8)).astype(int), np.hypot(*p.T)
        best, which = np.full(len(h), np.inf), a % 16
        for q in (0, -1, 1):
            c = look[t, k, (a + q) % 16]
            off = np.where(c > 0, np.abs(W.RANGE * (1 - c) - far), np.inf)
            which, best = np.where(off < best, (a + q) % 16, which), np.minimum(off, best)
        ok = best < CLOSE                                                       # he saw it from there
        t, k, j = t[ok], k[ok], which[ok]
        return seen_as(look[t].reshape(-1, 80), v[t], marks[t], k, j), y[ok]

    def pick(self, ring, v, mark):
        k, j = np.nonzero(ring > 0)
        if not len(k):
            return None
        if self.kind == "N" or not self.choice.ready or self.dice.random() < EPS:
            a = self.dice.choice(np.unique(k))
            i = self.dice.choice(np.flatnonzero(k == a))
        else:
            m = len(k)
            i = int(np.argmax(self.choice.score(seen_as(np.repeat(ring.reshape(1, 80), m, 0).astype(np.float32), np.repeat(v[None], m, 0), np.repeat(mark[None], m, 0), k, j))))
        return int(k[i]), int(j[i])

    def on_the_way(self, ring, turn, v):
        """The thing he is going to, found again after he moved and turned; None if it is gone from sight."""
        g = W.spin2(self.goal - v * W.DT, -turn)
        a = int(round(math.atan2(g[1], g[0]) / (math.pi / 8)))
        c = [b % 16 for b in (a, a - 1, a + 1) if ring[self.what, b % 16] > 0]
        if not c:
            return None
        return min(c, key=lambda b: float(np.hypot(*(self.place(ring, self.what, b) - g))))

    @staticmethod
    def place(ring, k, j):
        return W.RANGE * (1 - ring[k, j]) * np.array([math.cos(W.AZ[j]), math.sin(W.AZ[j])])

    def act(self, o):
        ring, v = np.asarray(o[:80], float).reshape(5, 16), np.array([o[FWD], o[LEFT]], float)
        turn, ate = self.past.see(o), bool(self.t and float(o[E_DOT]) > 0)
        mark = HALF / (HALF + self.mark.look(o))
        if self.kind != "M":
            mark = np.zeros(16)
        self.fed.append(ate)
        row = (0, 0, 0)
        if self.goal is not None:
            j = None if ate or self.age >= LONG else self.on_the_way(ring, turn, v)
            self.goal = None if j is None else self.place(ring, self.what, j)
        if self.left <= 0:
            if self.t >= W.BABBLE and self.goal is None:
                p = self.pick(ring, v, mark)
                if p:
                    self.what, j = p
                    self.goal, self.age, self.trips = self.place(ring, *p), 0, self.trips + 1
            if self.goal is None:
                self.babble()
                self.slow = []
            else:
                self.age += 1
                self.effort[self.what] += 1
                row = (self.trips, self.what, j)
                self.slow.append(math.hypot(*v))
                if len(self.slow) >= W.STALL and np.mean(self.slow[-W.STALL:]) < W.STALL_V:
                    self.babble(W.ESC)
                    self.slow, self.goal, row = [], None, (0, 0, 0)
        if self.left > 0:
            u = self.held
            self.left -= 1
        else:
            u = self.way.push(o, self.goal)
            self.off.append(float(u @ self.goal) / max(1e-6, float(np.hypot(*self.goal))))
        self.trip.append(row)
        self.marks.append(mark.astype(np.float32))
        self.past.add(o, u)
        self.t += 1
        if self.learns and self.t >= W.BABBLE and self.t % W.EVERY == 0:
            self.way.learn(self.past)
            if self.kind != "N":
                self.choice.learn(*self.lessons())
        a = W.NEUTRAL.copy()
        a[6:8] = u
        return a


def make(arm, seed):
    return W.Jack("O", seed) if arm == "O" else Jack(arm, seed)


def live(arm, world, n):
    J, eaten = make(arm, world), []

    def act(o):
        if J.t and float(o[E_DOT]) > 0:
            eaten.append(J.t)
        return J.act(o)
    t0 = time.process_time()
    r = RL.play(act, J.new_life, world, n)
    e = np.array(eaten)
    out = dict(arm=arm, **{k: r[k] for k in ("world", "n", "meals", "starved", "deaths")}, infant=int((e < W.BABBLE).sum()), late=int((e >= n // 2).sum()),
               grown=int((e >= W.BABBLE).sum()), along=round(float(np.mean(J.off)), 3), effort=J.effort.tolist(), trips=getattr(J, "trips", None),
               cpu=round(time.process_time() - t0, 1))
    return out, J


def keep(J, path):
    J.way.t.save(dict(net=J.way.net.state_dict(), paid=J.paid, effort=J.effort, choice=J.choice.net.state_dict() if hasattr(J, "choice") else None), path)


def grown_from(arm, path, seed):
    J = make(arm, seed)
    z = J.way.t.load(path, weights_only=False)
    J.way.net.load_state_dict(z["net"])
    J.paid, J.effort, J.t, J.learns = z["paid"], z["effort"], W.BABBLE, False
    if arm != "O":
        J.choice.net.load_state_dict(z["choice"])
        J.choice.ready = True
    return J


def judge(m):
    n = {a: sum(m[a]) for a in ARMS}
    wins = {a: sum(x > y for x, y in zip(m["C"], m[a])) for a in "MSNO"}
    says = ("VOID" if n["O"] < 1.3 * n["N"] else "DEAD" if n["C"] <= 1.1 * max(n["S"], n["N"]) or n["C"] < .5 * n["O"] else
            "LEARNED" if min(wins["S"], wins["N"]) >= 7 and n["C"] >= .8 * n["O"] else "THIN")
    return dict(says=says, better_than_our_rule=says == "LEARNED" and wins["O"] >= 7, the_mark_helps=sum(x > y for x, y in zip(m["M"], m["C"])) >= 7, wins=wins, sums=n, over_rule=round(n["C"] / n["O"], 3))


def read(rows):
    from experiments.hand_over import BRAINS
    L = [r for r in rows if "world" in r]
    R = {(r["arm"], r["world"]): r for r in L}
    if len(R) != len(L) or set(R) != {(a, w) for a in ARMS for w in JUDGED} or any(r["n"] != N_LIFE for r in L):
        raise ValueError("cells missing, doubled or not asked for")
    out = {a: {k: [R[a, w][k] for w in JUDGED] for k in ("grown", "late", "infant", "starved", "deaths", "along")} for a in ARMS}
    D = [r for r in rows if "dry" in r]
    as_was = {"CB": "OB", "SB": "XB"}
    old = W.dry_lives(BRAINS)
    dry = W.judge_dry([dict(r, arm=as_was[r["arm"]]) for r in D if r["arm"] in as_was], old)
    return dict(LIVES=judge({a: out[a]["grown"] for a in ARMS}), DRY=dry, dry_fed_by_our_rule=sum(r["end"] == "ate" for r in D if r["arm"] == "OB"), **out)


if __name__ == "__main__":
    cmd, a = sys.argv[1], sys.argv[2:]
    if cmd == "live":
        r, J = live(a[0], int(a[1]), int(a[2]))
        with open(a[3], "a") as f:
            f.write(json.dumps(r) + "\n")
        if len(a) > 4:
            keep(J, a[4])
        print(json.dumps(r))
    elif cmd == "dry":
        W.grown_from = grown_from
        W.dry(a[0], a[3:], [int(b) for b in a[2].split(",")], a[1])
    elif cmd == "read":
        print(json.dumps(read([json.loads(x) for p in a for x in open(p)]), indent=1))
