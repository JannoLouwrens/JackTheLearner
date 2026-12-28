"""LAB 12-28: he teaches himself to GET to things, from every place he ever got to by accident. (Fast/slow coupling, control path; Learning core.)

THE BET. Starving with food in sight, brain B feeds 3 of 24 times and a hand rule 18: the hand's whole skill is "push at it". A meal teaches him one
way to one food; but every stretch of his life ends SOMEWHERE, and in hindsight each push was a right push for getting there. So: feel how far and
which way he moved in the last few decisions (felt speed, the swing of the room), and teach a small net "from this look, to get THERE, push so".
No reward, no critic, no hand: thousands of lessons before his first meal. What is worth getting to is his own count of what each kind of thing he
sees has paid (lab_mouthing.py). Each lesson is turned by a random number of eye bins (lab_turned_learn.py, ALIVE).

PRIOR. HER (1707.01495); imitating one's own relabelled past reaches goals with no expert (GCSL, 1912.06088); it learns only from what worked, so it may
hug walls (2509.03206, a search summary). A learned policy proposing pushes beside the learner's own: IBRL (2311.02198), there from demonstrations.
Ours: predict-then-push DEAD three times (11-13), on the compass eye and motor, by predicting a sense and searching; here the push itself is learned.

    python -m experiments.lab_own_way live ARM WORLD N OUT.jsonl
    python -m experiments.lab_own_way read OUT.jsonl
Arms, one life of decisions carried across deaths; same babble, same want, same shake-off (a random push held 15 decisions after 10 at < 2.5 cm/s):
  O  his own net        X  TWIN that must fail: the same lessons, each push dealt to another lesson and turned at random
  H  the hand's push, straight along the bearing of what he wants: the ceiling, never a part of him       R  babble for good: the floor

Fixed before any judged life. Read once, no extension; a tie counts against O.
LIVES  worlds 20421-20428, 8,000 decisions from birth, one world a net. Counted: meals after his 1,500 decisions of infancy.
  ALIVE  iff O eats more than X on >= 7 of 8 worlds and more than R on >= 7 of 8, AND in sum >= .8 x H
  DEAD   iff O's sum <= 1.1 x X's or R's, or < .5 x H's;   VOID iff H < 1.5 x R (getting there pays nothing here);   else THIN
DRY    hand_over.py's 24 dry lives (15 births; as he is 3 fed, the hand rule 18, both on file). At the moment brain B went dry the wheel goes to
  the net grown in world 20421 + (birth's number mod 8), learning no more. Unit = the birth, exact one-sided sign test.
  FREED  iff O's nets feed >= 12 of 24 AND more than as-he-is at p < .05 AND more than X's nets at p < .05
  NO     iff <= 8 of 24, or no more than X's nets;   else BETWEEN
Seen before the freeze: dev worlds 20351-20353 (4,000 / 4,000 / 6,000), grown meals O 8 13 18, X 4 6 7, H 8 10 -, R 3 4 -; the 11 dry lives of the newborn
net 1469, O 11 fed, X 3, as he is 0. Nothing of O was tuned after the first dev run; X's pushes were then turned apart too
(a planted test found a leak), and X run again: 1 2 5 on the three worlds, 6 of the 11 dry lives fed.
What it cannot say: that brain B, taught this way, eats more: the want (a count) and the choice of the nearest thing are ours, only the push is learned.
"""
from __future__ import annotations

import json
import math
import sys
import time

import numpy as np

from experiments import ripe_look as RL
from experiments.j67_walls import GRID, WallPlacer
from experiments.lab_turned import spin
from experiments.stage2_venue_own import E_DOT, FWD, LEFT
from experiments.world_card import NEUTRAL

ARMS = ("O", "X", "H", "R")
JUDGED, N_LIFE = tuple(range(20421, 20429)), 8_000
DT, RANGE, AZ = .2, 8.0, np.arange(16) * math.pi / 8
BABBLE, HOLD = 1_500, (5, 25)              # decisions of infancy; how long a babbled push is held
SPAN, FAR, LEAST = (3, 25), 2.5, .15       # a lesson looks this many decisions ahead; goals beyond FAR m are asked as FAR; shorter ways teach nothing
EVERY, STEPS, BATCH, LR = 250, 250, 256, 1e-3
STALL, STALL_V, ESC = 10, .025, 15         # lab_mouth_taxis's shake-off
M0, E0, NEAR, BACK = .2, 10.0, .25, 3      # lab_mouthing's want


class Past:
    """What he felt and did, one row a decision; a new life starts a new stretch."""

    def __init__(self):
        self.eye, self.look, self.v, self.turn, self.push, self.life = WallPlacer(0), [], [], [], [], []
        self.n_life = 0
        self.eye.seen = None

    def new_life(self):
        self.n_life += 1
        self.eye.seen = None

    def add(self, o, push):
        room = np.asarray(o[16:80], np.float32).reshape(4, 16)
        turn = 0.0
        if self.eye.seen is not None and room.any():
            turn = float(GRID[int(np.argmax(self.eye.turns(room)))])
        self.eye.seen = room if room.any() else self.eye.seen
        self.look.append(np.asarray(o[:80], np.float32))
        self.v.append((float(o[FWD]), float(o[LEFT])))
        self.turn.append(turn)                       # the turn that led to this look
        self.push.append(np.asarray(push, np.float32))
        self.life.append(self.n_life)

    def lessons(self):
        """For each start t: heading and place after it, in t's own frame, SPAN[1] decisions on."""
        v, turn, life = np.array(self.v), np.array(self.turn), np.array(self.life)
        n, H = len(v), SPAN[1]
        yaw = np.cumsum(turn)
        mid = spin2(v, yaw)                                                    # felt speed in one frame of the whole stretch
        way = np.vstack([[0, 0], np.cumsum((mid[1:] + mid[:-1]) / 2 * DT, 0)])
        return way, yaw, life, n - H


def spin2(xy, a):
    c, s = np.cos(a), np.sin(a)
    return np.stack([c * xy[..., 0] - s * xy[..., 1], s * xy[..., 0] + c * xy[..., 1]], -1)


class Way:
    """(what he sees, how he moves, where to) -> push."""

    def __init__(self, seed, wrong):
        import torch
        torch.set_num_threads(1)
        torch.manual_seed(seed)
        self.t, self.wrong, self.rng = torch, wrong, np.random.default_rng([seed, 0x3A7])
        L = torch.nn
        self.net = L.Sequential(L.Linear(85, 128), L.ReLU(), L.Linear(128, 128), L.ReLU(), L.Linear(128, 2))
        self.opt = torch.optim.Adam(self.net.parameters(), LR)
        self.ready, self.loss = False, None

    @staticmethod
    def x(look, v, goal):
        d = np.linalg.norm(goal, axis=-1, keepdims=True)
        return np.concatenate([look, v, goal / np.maximum(d, 1e-6), np.minimum(d, FAR) / FAR], -1).astype(np.float32)

    def learn(self, past):
        way, yaw, life, n = past.lessons()
        look, v, push = np.array(past.look), np.array(past.v), np.array(past.push)
        for _ in range(STEPS):
            t = self.rng.integers(0, n, BATCH)
            k = self.rng.integers(SPAN[0], SPAN[1] + 1, BATCH)
            g = spin2(way[t + k] - way[t], -yaw[t])
            r = np.linalg.norm(g, axis=1)
            w = (life[t] == life[t + k]) * (r > LEAST) * r / (k * DT)          # a quick way there is a better lesson than a slow one
            p = push[t]
            if self.wrong:
                p = p[self.rng.permutation(BATCH)]
            b = self.rng.integers(0, 16, BATCH)                                # the same moment, turned
            at = (np.arange(16)[None] - b[:, None]) % 16
            L = np.take_along_axis(look[t].reshape(BATCH, 5, 16), np.repeat(at[:, None], 5, 1), 2).reshape(BATCH, 80)
            a = b * math.pi / 8
            to = self.rng.uniform(0, 2 * math.pi, BATCH) if self.wrong else a  # dealt alone, a twin's push still leans with its lesson: turned apart
            out = self.net(self.t.from_numpy(self.x(L, spin2(v[t], a), spin2(g, a))))
            loss = (self.t.from_numpy(w.astype(np.float32)) * ((out - self.t.from_numpy(spin2(p, to).astype(np.float32))) ** 2).sum(1)).mean()
            self.opt.zero_grad()
            loss.backward()
            self.opt.step()
        self.ready, self.loss = True, float(loss.detach())

    def push(self, o, goal):
        with self.t.no_grad():
            u = self.net(self.t.from_numpy(self.x(np.asarray(o[:80])[None], np.array([[o[FWD], o[LEFT]]]), goal[None]))).numpy()[0]
        return u / max(np.linalg.norm(u), 1e-6)


class Jack:
    def __init__(self, arm, seed):
        self.arm, self.rng = arm, np.random.default_rng([seed, 11])
        self.way, self.past = Way(seed, arm == "X"), Past()
        self.paid, self.effort = np.zeros(5), np.zeros(5)
        self.t, self.off = 0, []
        self.learns = True
        self._fresh()

    def _fresh(self):
        self.left, self.held, self.slow, self.recent = 0, None, [], []

    def new_life(self):
        self.past.new_life()
        self._fresh()

    def babble(self, hold=None):
        a = self.rng.uniform(0, 2 * math.pi)
        self.held, self.left = np.array([math.cos(a), math.sin(a)]), hold or int(self.rng.integers(*HOLD))

    def want(self, o):
        ring = np.asarray(o[:80], float).reshape(5, 16)
        V = (self.paid + M0) / (self.effort + E0)
        best = np.where(ring > 0, V[:, None] * (ring + NEAR), -1)
        k, j = np.unravel_index(int(np.argmax(best)), best.shape)
        return (int(k), int(j)) if best[k, j] > 0 else None

    def act(self, o):
        ring = np.asarray(o[:80], float).reshape(5, 16)
        near = (float(ring.max()), int(ring.max(1).argmax()))
        self.recent = (self.recent + [near])[-BACK:]
        if self.t and float(o[E_DOT]) > 0:
            self.paid[max(self.recent)[1]] += 1
        grown = self.t >= BABBLE and self.arm != "R"
        if self.left <= 0:
            w = self.want(o) if grown else None
            if w is None:
                self.babble()
                self.slow = []
            else:
                k, j = w
                self.effort[k] += 1
                self.slow.append(math.hypot(o[FWD], o[LEFT]))
                if len(self.slow) >= STALL and np.mean(self.slow[-STALL:]) < STALL_V:
                    self.babble(ESC)
                    self.slow = []
        if self.left > 0:
            u = self.held
            self.left -= 1
        else:
            straight = np.array([math.cos(AZ[j]), math.sin(AZ[j])])
            u = straight if self.arm == "H" else self.way.push(o, straight * RANGE * (1 - ring[k, j]))
            self.off.append(float(u @ straight))
        self.past.add(o, u)
        self.t += 1
        if self.learns and self.arm in "OX" and self.t >= BABBLE and self.t % EVERY == 0:
            self.way.learn(self.past)
        a = NEUTRAL.copy()
        a[6:8] = u
        return a


def live(arm, world, n):
    J, eaten = Jack(arm, world), []

    def act(o):
        if J.t and float(o[E_DOT]) > 0:
            eaten.append(J.t)
        return J.act(o)
    t0 = time.process_time()
    r = RL.play(act, J.new_life, world, n)
    e = np.array(eaten)
    keep = {k: r[k] for k in ("world", "n", "meals", "starved", "deaths")}
    return dict(arm=arm, **keep, infant=int((e < BABBLE).sum()), late=int((e >= n // 2).sum()), grown=int((e >= BABBLE).sum()), along=round(float(np.mean(J.off)), 3) if J.off else None,
                paid=J.paid.tolist(), effort=J.effort.tolist(), loss=J.way.loss, cpu=round(time.process_time() - t0, 1)), J


def keep(J, path):
    J.way.t.save(dict(net=J.way.net.state_dict(), paid=J.paid, effort=J.effort), path)


def grown_from(arm, path, seed):
    """A grown Jack of this file, set down at the wheel in another life: he pushes as he learned to and learns no more."""
    J = Jack(arm, seed)
    z = J.way.t.load(path, weights_only=False)
    J.way.net.load_state_dict(z["net"])
    J.paid, J.effort, J.t, J.learns = z["paid"], z["effort"], BABBLE, False
    return J


def dry_lives(brains):
    from experiments.hand_over import FILED
    rows = [json.loads(x) for b in brains for x in open(f"{FILED}/{b}.jsonl")]
    return {(r["brain"], r["seed"], r["of"]): r for r in rows if r["arm"] == "WB"}


def dry(arm, nets, brains, out):
    """hand_over.py's lives, push for push to the moment they went dry; then the wheel goes to a net of this file, in the hand rule's place."""
    from experiments import hungry_strong as h
    from experiments import j24_bins_forager as j
    from experiments.hand_over import FILED
    lives, hand = dry_lives(brains), j.BinsForager
    births = sorted({k[:2] for k in lives})
    try:
        for (b, s, of), old in sorted(lives.items()):
            net = nets[births.index((b, s)) % len(nets)]
            j.BinsForager = lambda seed, shuffle_bins=False: grown_from(arm, net, seed)
            r = h.life(dict(np.load(f"{FILED}/brains/{b}.npz", allow_pickle=False)), s, of, then="HB")
            if r["dry"] != old["dry"]:
                raise ValueError("not the life on file")
            with open(out, "a") as f:
                f.write(json.dumps(dict(r, arm=arm + "B", brain=b, net=net.rsplit("/", 1)[-1])) + "\n")
    finally:
        j.BinsForager = hand


def judge(m):
    """m: {arm: grown meals by world}."""
    n = {a: sum(m[a]) for a in ARMS}
    wins = {a: sum(x > y for x, y in zip(m["O"], m[a])) for a in "XRH"}
    says = ("VOID" if n["H"] < 1.5 * n["R"] else "DEAD" if n["O"] <= 1.1 * max(n["X"], n["R"]) or n["O"] < .5 * n["H"] else
            "ALIVE" if min(wins["X"], wins["R"]) >= 7 and n["O"] >= .8 * n["H"] else "THIN")
    return dict(says=says, wins=wins, sums=n, over_hand=round(n["O"] / n["H"], 3), over_babble=round(n["O"] / max(1, n["R"]), 3))


def judge_dry(rows, old):
    from experiments.lab_turned import by_birth
    keys = [(r["brain"], r["seed"], r["of"], r["arm"]) for r in rows]
    if len(keys) != len(set(keys)) or set(keys) != {k + (a,) for k in old for a in ("OB", "XB")}:
        raise ValueError("lives missing, doubled or not asked for")
    fed = {a: sum(r["end"] == "ate" for r in rows if r["arm"] == a) for a in ("OB", "XB")}
    fed["WB"] = sum(r["end"] == "ate" for r in old.values())
    A = rows + list(old.values())
    c = {y: by_birth(A, "OB", y) for y in ("WB", "XB")}
    says = "FREED" if max(c["WB"]["p"], c["XB"]["p"]) < .05 and 2 * fed["OB"] >= len(old) else "NO" if 3 * fed["OB"] <= len(old) or fed["OB"] <= fed["XB"] else "BETWEEN"
    return dict(says=says, lives=len(old), fed=fed, by_birth=c, decisions_to_the_meal=sorted(r["n"] - r["dry"] for r in rows if r["arm"] == "OB" and r["end"] == "ate"))


def read(rows):
    L = [r for r in rows if "world" in r]
    R = {(r["arm"], r["world"]): r for r in L}
    if len(R) != len(L) or set(R) != {(a, w) for a in ARMS for w in JUDGED} or any(r["n"] != N_LIFE for r in L):
        raise ValueError("cells missing, doubled or not asked for")
    out = {a: {k: [R[a, w][k] for w in JUDGED] for k in ("grown", "late", "infant", "starved", "deaths", "along")} for a in ARMS}
    from experiments.hand_over import BRAINS
    return dict(LIVES=judge({a: out[a]["grown"] for a in ARMS}), DRY=judge_dry([r for r in rows if "dry" in r], dry_lives(BRAINS)), **out)


if __name__ == "__main__":
    cmd, a = sys.argv[1], sys.argv[2:]
    if cmd == "live":                                      # live ARM WORLD N OUT.jsonl [KEEP.pt]
        r, J = live(a[0], int(a[1]), int(a[2]))
        with open(a[3], "a") as f:
            f.write(json.dumps(r) + "\n")
        if len(a) > 4 and a[0] in "OX":
            keep(J, a[4])
        print(json.dumps(r))
    elif cmd == "dry":                                     # dry ARM OUT.jsonl BRAIN,BRAIN NET ...
        dry(a[0], a[3:], [int(b) for b in a[2].split(",")], a[1])
    elif cmd == "read":
        print(json.dumps(read([json.loads(x) for p in a for x in open(p)]), indent=1))
