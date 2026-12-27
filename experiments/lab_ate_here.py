"""LAB 12-27: "I just ate from that one": a mark he keeps himself on the food he emptied. (Attention, VACANT; Working memory.)

THE BET. An eaten food keeps its look and feeds nobody for ~251 decisions; the nearest food he sees is ready on 21 % of looks (ripe_look.py).
The page prereg/ripe_look.md would change the WORLD so that an eaten food looks eaten. This asks whether HE can know it: at a meal he marks the
place at his mouth, carries that mark in his own body frame (felt speeds, the swing of the room for his turning, and the food itself when he sees
it again) and lets it fade. No map, no true place, no compass, and the world is untouched. Nature: bees refuse the flower they just emptied
until it refills (short-lived scent); in vision, inhibition of return tags what was already searched.

    python -m experiments.lab_ate_here rule ARM WORLD N OUT.jsonl      the hand rule (an adult, never a part of him) with
        T today's eye | S the true sign (ripe_look "true": the ceiling) | M his own mark | F the same mark on a random spot 2-6 m away (it sits on whatever food is there)
        G<k> no mark: after a meal he ignores food and wanders k decisions ("just leave")
    python -m experiments.lab_ate_here brain BRAIN WORLD N OUT.jsonl   a saved brain lives as he is; the mark is kept beside him, steering nothing
    python -m experiments.lab_ate_here read OUT.jsonl ...

Fixed before any judged cell. Worlds 20411-20418, 4,500 decisions each, arms T S M F G50; brains 1463 1464 1467 1470 in worlds 20411 and 20412, 2,000
each; read once, no extension; a tie counts against M; 7 of 8 worlds is p = .035 one-sided.
  ALIVE  iff M eats more than T on >= 7 of 8 worlds and >= 1.3 x in sum, AND more than F on >= 7 of 8, AND more than G50 on >= 7 of 8
  DEAD   iff M's sum <= 1.1 x T's, or <= F's, or <= G50's;   else THIN
  VOID   iff S < 1.3 x T (nothing to win in these worlds)
  beside, for a learner: TRUE IN HIS LIFE iff the nearest food he has not marked is ready >= 1.5 x as often as the nearest food, on >= 3 of 4 brains,
         and he marks <= .15 of ready ones. A hand rule obeys the mark; no learner has been given it, so ALIVE says the knowledge is his to have, no more.
Seen before the freeze, dev worlds 20351-20352 (sums): T 42, S 65, M 59, F 44, G50 48, G125 45, G250 39 (50 was kept as the strongest). F's first build
threw the mark sideways at mouth's length; it slid back onto the eaten food and ate 58: a broken twin, mended before this line was written.
"""
import json
import math
import sys
import time

import numpy as np

from experiments import ripe_look as RL
from experiments.j24_bins_forager import BinsForager
from experiments.j67_walls import GRID, WallPlacer
from experiments.stage2_venue_own import E_DOT, FWD, LEFT

RANGE, DT, AZ = 8.0, .2, np.arange(16) * math.pi / 8
FADE = 250                       # decisions a mark lasts. The world's number, handed here; a learner is given the mark's age and learns it
NEAR, WIDE = .7, .2              # m, and m per m of distance: a food this near a mark is the marked one (a bin is .39 m wide per m)


ARMS, JUDGED = ("T", "S", "M", "F", "G50"), list(range(20411, 20419))


def judge(m):
    n = {a: sum(m[a]) for a in ARMS}
    wins = {a: sum(x > y for x, y in zip(m["M"], m[a])) for a in ("T", "F", "G50")}
    says = ("VOID" if n["S"] < 1.3 * n["T"] else "DEAD" if n["M"] <= max(1.1 * n["T"], n["F"], n["G50"]) else
            "ALIVE" if min(wins.values()) >= 7 and n["M"] >= 1.3 * n["T"] else "THIN")
    return dict(says=says, wins=wins, over_today=round(n["M"] / n["T"], 3), of_the_signs_worth=round((n["M"] - n["T"]) / max(1, n["S"] - n["T"]), 3))


class Mark:
    """Reads his flat senses and nothing else."""

    def __init__(self, seed, false=False):
        self.eye, self.false, self.rng = WallPlacer(0), false, np.random.default_rng([seed, 0xA7E])
        self.new_life()

    def new_life(self):
        self.at, self.age, self.last, self.eye.seen = np.zeros((0, 2)), np.zeros(0), None, None

    def look(self, o):
        """(16,) decisions since he ate from what stands in each food bin; inf where he did not."""
        v = np.asarray(o[:80], float).reshape(5, 16)
        now, room = np.array([o[FWD], o[LEFT]], float), v[1:].astype(np.float32)
        lit = np.flatnonzero(v[0] > 0)
        d = RANGE * (1 - v[0][lit])
        food = np.stack([d * np.cos(AZ[lit]), d * np.sin(AZ[lit])], 1)
        if self.last is not None:
            turn = 0.0
            if self.eye.seen is not None and room.any():
                turn = GRID[int(np.argmax(self.eye.turns(room)))]
            p = self.at - (self.last + now) / 2 * DT
            c, s = math.cos(turn), math.sin(turn)
            self.at = np.stack([c * p[:, 0] + s * p[:, 1], -s * p[:, 0] + c * p[:, 1]], 1)
            self.age = self.age + 1
        for i, p in enumerate(self.at):                          # he sees it again: the mark sits on it
            if len(food):
                gap = np.hypot(*(food - p).T)
                j = int(gap.argmin())
                if gap[j] < NEAR + WIDE * d[j]:
                    self.at[i] = food[j]
        if self.last is not None and float(o[E_DOT]) > 0:        # he feels fed: what is at his mouth is empty now
            p = food[int(d.argmin())] if len(food) else np.zeros(2)
            if self.false:
                a, r = self.rng.uniform(0, 2 * math.pi), self.rng.uniform(2, 6)
                p = np.array([r * math.cos(a), r * math.sin(a)])
            keep = np.hypot(*(self.at - p).T) > NEAR
            self.at, self.age = np.concatenate([self.at[keep], p[None]]), np.append(self.age[keep], 0.0)
        live = self.age < 2 * FADE
        self.at, self.age = self.at[live], self.age[live]
        self.last = now
        if room.any():
            self.eye.seen = room
        out = np.full(16, np.inf)
        for p, a in zip(self.at, self.age):
            for k, q, r in zip(lit, food, d):
                if np.hypot(*(q - p)) < NEAR + WIDE * r:
                    out[k] = min(out[k], a)
        return out


class Rule:
    def __init__(self, arm, seed):
        self.f, self.arm, self.left = BinsForager(seed), arm, 0
        self.mark = Mark(seed, arm == "F") if arm in "MF" else None
        self.hid = self.lit = 0

    def new_life(self):
        self.f.new_life()
        self.left = 0
        if self.mark:
            self.mark.new_life()

    def act(self, o):
        o = np.array(o, float)
        if self.mark:
            old = self.mark.look(o) < FADE
            self.lit += o[:16].max() > 0
            self.hid += bool(old.any())
            o[:16][old] = 0
        elif self.arm[0] == "G":
            self.left = int(self.arm[1:]) if o[E_DOT] > 0 else self.left - 1
            if self.left > 0:
                o[:16] = 0
        return self.f.act(o)


def beside(b, seed, n):
    """How true is his mark in the life he really lives? The nearest food he sees: empty or ready, marked or not."""
    A = RL_actor(b, seed)
    env = RL.room(seed)
    je = env.unwrapped
    o, _ = env.reset(seed=seed)
    w, d, M, c = je.w, je.w.drives, Mark(seed), np.zeros((2, 2), int)
    gid = {int(d._food[f][0]): f for f in je.floor_foods}
    for _ in range(n):
        o = np.asarray(o, float)
        age = M.look(o)
        hit = [(x, gid[int(g)]) for x, g in zip(w._row_dist, w._row_gid) if int(g) in gid and 0 <= x <= 8.0]
        if hit and o[:16].max() > 0:
            f = min(hit)[1]
            c[int(d.t >= d._respawn_at[f]), int(age[int(np.argmax(o[:16]))] < FADE)] += 1
        o, _, term, trunc, _ = env.step(A.act(o))
        if term or trunc:
            o, _ = env.reset()
            M.new_life()
    return dict(who="brain", brain=b, world=seed, empty_plain=int(c[0, 0]), empty_marked=int(c[0, 1]), ready_plain=int(c[1, 0]), ready_marked=int(c[1, 1]))


def RL_actor(b, seed):
    from experiments.hand_over import FILED
    from experiments.hungry_strong import Actor
    return Actor(dict(np.load(f"{FILED}/brains/{b}.npz", allow_pickle=False)), np.random.default_rng([seed, b]))


def read(rows):
    out, R = {}, {(r["arm"], r["world"]): r for r in rows if r["who"] == "rule"}
    worlds = sorted({k[1] for k in R})
    for a in sorted({k[0] for k in R}):
        L = [R[a, x] for x in worlds]
        out[a] = dict(meals=sum(r["meals"] for r in L), by_world=[r["meals"] for r in L], starved=sum(r["starved"] for r in L), deaths=sum(r["deaths"] for r in L))
    B = [r for r in rows if r["who"] == "brain"]
    if worlds == JUDGED and set(R) == {(a, x) for a in ARMS for x in JUDGED} and len(R) == sum(r["who"] == "rule" for r in rows):
        out["READ"] = judge({a: out[a]["by_world"] for a in ARMS})
    for name, L in [("all", B)] + [(b, [r for r in B if r["brain"] == b]) for b in sorted({r["brain"] for r in B})]:
        if L:
            ep, em, rp, rm = (sum(r[k] for r in L) for k in ("empty_plain", "empty_marked", "ready_plain", "ready_marked"))
            out[f"brain_{name}"] = dict(looks=ep + em + rp + rm, ready=round((rp + rm) / (ep + em + rp + rm), 3), empties_he_marks=round(em / max(1, ep + em), 3),
                                        ready_he_marks=round(rm / max(1, rp + rm), 3), ready_when_unmarked=round(rp / max(1, rp + ep), 3))
    return out


if __name__ == "__main__":
    cmd, a = sys.argv[1], sys.argv[2:]
    if cmd == "read":
        print(json.dumps(read([json.loads(x) for p in a for x in open(p)]), indent=1))
        sys.exit()
    t0, s, n = time.process_time(), int(a[1]), int(a[2])
    if cmd == "rule":
        F = Rule(a[0], s)
        r = dict(who="rule", arm=a[0], **RL.play(F.act, F.new_life, s, n, "true" if a[0] == "S" else None), hid=F.hid, lit=int(F.lit))
    else:
        r = beside(int(a[0]), s, n)
    r["cpu"] = round(time.process_time() - t0, 1)
    with open(a[3], "a") as f:
        f.write(json.dumps(r) + "\n")
    print(r)
