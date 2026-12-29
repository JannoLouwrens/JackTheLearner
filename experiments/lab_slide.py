"""LAB 12-29: does he starve because something blocks him, or because he pushes too softly? (Touch, VACANT; control path; ruling 313, ORDERS "Next up".) No learner here.

THE ORDERED BET. RESEARCH's look: four grown brains stand still on 46 % of looks, and on 95 % of those something blocks them sideways. If that is what
starves him, a fixed reflex that turns a blocked push along the thing that blocks it should feed him, every other choice left to him.
THE SECOND BET, found while building the first (dev brain 1469). In his dry lives he mostly stands still with NOTHING beside him. His strength falls with hunger
(0.4 + 0.6 x energy) and the ground's grip does not, so a soft push stops moving him at all: on open floor a push of size .8 gives 2.8 m/s at energy 1,
.21 at .25, .04 at .05; size 1, the hand rule's, gives 3.7, .94, .17. Dry, his own pushes average .8. If that is why, the same pushes at size 1 should feed him.
KILL, for each: it feeds his dry lives no more often than he feeds himself, or than its twin.
PRIOR (PUBLISHED_PRIORS 18, 38). A robot with lidar got out of traps .40 -> .47 when moves its lidar shows blocked were masked (2503.03208); a felt bump pays when
the obstacle is unseen, ties when all is seen (2310.03581). Learners whose pushes are only ever full or nothing do as well as free ones (2111.02552). Ours: his
strength given back once dry fed 13 of 35 against 3 (12-23). Against both bets, ours (12-26): in the starving lives his push lay within 45 deg of the food
he saw on .24 of looks, which is luck. A reflex on his push is a MEASURE, never a part of a racing Jack (ruling 284).

    python -m experiments.lab_slide live WHO SENSE WORLD N OUT.jsonl
    python -m experiments.lab_slide dry WHO SENSE BRAIN OUT.jsonl
    python -m experiments.lab_slide read OUT.jsonl ...
WHO makes the pushes: H the hand rule (j24_bins_forager, reads his 16 food bins), or a saved brain with its own noise (dry: B; live: its number).
SENSE, what is done to them:
  none   nothing        rays   the reflex, told by his own eye and felt speed: while he is slow, the near things his rays show, else the way he pushed
  ring   the reflex, told by a NEW sense: a bump ring, 16 sectors in his own heading, floor left out      deal   TWIN that must fail: that ring, sectors dealt anew each look
  full   no reflex: his own bearing, at size 1        blind  TWIN that must fail: size 1, a random bearing held 32 decisions, as he holds his noise       both  full, then rays
The reflex (all alike): a blocked bearing is remembered KEEP decisions; a push nearer than CLEAR to one is turned, by eye bins, to the first free
way, always to the same side until free (the other side after FLIP). A thing his eye says is food never counts as blocked.

Fixed before any judged life. Read once, no extension; a tie counts against the bet.
DRY    the 24 dry lives of hand_over.py (15 births, brains 1464 1465 1466 1468), the pushes changed from the moment they went dry. Unit = the birth, exact one-sided sign test.
  VOID               iff B+none does not repeat the lives on file, end and length
  STUCK STARVES HIM  iff B+rays or B+ring feeds >= 12 of 24, more than B alone at p < .017 (three tries) and more than B+deal at p < .05;   NOT WHY iff both feed <= 8;   else BETWEEN
  TOO SOFT A PUSH    iff B+full feeds >= 12 of 24, more than B alone at p < .017 and more than B+blind at p < .05;   NOT WHY iff <= 8 or no more than blind;   else BETWEEN
LIVES  the hand rule, worlds 20441-20448, N_LIFE decisions, meals.
  THE REFLEX PAYS (rays; ring)      iff it eats more than none on >= 7 of 8 worlds AND in sum >= 1.15 x none AND more than deal on >= 7 of 8
  THE NEW SENSE IS WORTH ASKING FOR iff ring pays AND ring eats more than rays on >= 7 of 8, or STUCK STARVES HIM by the ring and ring feeds more than rays at p < .05
WHOLE  the four brains, each in two of worlds 20451-20458, N_LIFE decisions of ordinary life, full against none, pairs by world.
  FULL PUSHES PAY A WHOLE LIFE      iff full eats more on >= 7 of 8 AND in sum >= 1.15 x AND starves no more often;   COST HIM iff none eats more on >= 7 of 8
Beside, deciding nothing: H's dry lives (none: 18 of 24, on file), the share of looks at < 5 cm/s (still), of those with no food beside him (held) and with
something at his side (wall), the size of his pushes, how often they were turned.
Seen before the freeze: the 11 dry lives of the newborn net 1469 (outside the 24), fed: none 0, rays 1, ring 1, full 0, blind 1, both 1; held .72 -> rays .52, ring .64, full
.62, both .40: the reflexes free him in part only. World 20351, 2,000 decisions of the hand: 8 8 9 10 meals. My forecast: NOT WHY twice, 2 in 3.
What it cannot say: that no other reflex would do (this is one); what a brain that LEARNED with full pushes, or with the ring, would make of it.
"""
from __future__ import annotations

import json
import math
import sys
import time

import numpy as np

from experiments import ripe_look as RL
from experiments.j24_bins_forager import BinsForager
from experiments.stage2_venue_own import FWD, LEFT

SENSES, ALL = ("none", "rays", "ring", "deal"), ("none", "rays", "ring", "deal", "full", "blind", "both")
JUDGED, WHOLE, N_LIFE = tuple(range(20441, 20449)), tuple(range(20451, 20459)), 4_000
WANT = [f"H-{x}" for x in SENSES] + [f"B-{x}" for x in ALL]
PITCH = math.pi / 8
SLOW, SLOW_N = .05, 3              # m/s; decisions running, before his speed says "stuck"
NEAR = 1 - .9 / 8.0                # closeness: a thing within .9 m may be what holds him
KEEP, CLEAR, FLIP = 5, 3.5, 25     # decisions; eye bins (79 deg); decisions
LOOKS = ("still", "held", "wall", "size", "turned")
RING = [np.zeros(16, bool)]        # what the ring feels now, set by `feel` at every look


def feel():
    """Adds the bump ring to his world's touch; what his eight touch numbers say is unchanged."""
    from experiments import w0
    from experiments.fast_sim import body_yaw
    if getattr(w0.W0._touch, "ring", False):
        return
    old = w0.W0._touch

    def _touch(self):
        out, m, d, f = old(self), self.model, self.data, np.zeros(6)
        ring, P, yaw = np.zeros(16, bool), d.xpos[self.rover_bid], body_yaw(self)
        for k in range(int(d.ncon)):
            c = d.contact[k]
            g = int(c.geom1) in self.touch_gids, int(c.geom2) in self.touch_gids
            if g[0] == g[1] or abs(float(c.frame[2])) >= .5:
                continue
            self.mujoco.mj_contactForce(m, d, k, f)
            if abs(f[0]) > 1e-6:
                a = math.atan2(c.pos[1] - P[1], c.pos[0] - P[0]) - yaw
                ring[int(round(a / PITCH)) % 16] = True
        RING[0] = ring
        return out
    _touch.ring = True
    w0.W0._touch = _touch


def gap(a, b):
    return abs((a - b + 8) % 16 - 8)


class Slide:
    def __init__(self, who, sense, seed):
        if sense not in ALL:
            raise ValueError(sense)
        self.who, self.sense, self.deal = who, sense, np.random.default_rng([seed, 0x511D])
        self.looks = self.still = self.turned = self.held = self.wall = 0
        self.size, self.left = 0.0, 0
        self._fresh()

    def _fresh(self):
        self.mem, self.slow, self.last, self.side, self.busy = np.zeros(16, int), 0, None, 0, 0

    def new_life(self):
        self._fresh()
        if hasattr(self.who, "new_life"):
            self.who.new_life()

    def blocked(self, eye):
        if self.sense == "ring":
            b = RING[0].copy()
        elif self.sense == "deal":
            b = RING[0][self.deal.permutation(16)]
        else:
            b = np.zeros(16, bool)
            if self.slow >= SLOW_N and self.last is not None:
                self.slow = 0                                      # a turned push gets its own SLOW_N decisions to move him
                b = eye[1:].max(0) > NEAR
                if not any(b[j] and gap(j, self.last) <= CLEAR for j in range(16)):
                    b[int(round(self.last)) % 16] = True           # held by something his eye does not show
        food = (eye[0] > NEAR) & (eye[0] >= eye[1:].max(0))
        return b & ~food

    def turn(self, g):
        """The push's bearing (in eye bins), turned along what blocks it."""
        shut = np.flatnonzero(self.mem > 0)
        if not any(gap(j, g) < CLEAR for j in shut):
            self.side = self.busy = 0
            return g
        ways = {}
        for s in (1, -1):
            for k in range(1, 17):
                if all(gap(j, g + s * k / 2) >= CLEAR for j in shut):
                    ways[s] = k / 2
                    break
        if not ways:                                               # shut all round: he pushes as he would have
            return g
        self.busy += 1
        if not self.side:
            self.side = min(ways, key=ways.get)
        elif self.busy % FLIP == 0:
            self.side = -self.side
        return g + self.side * ways.get(self.side, 0)

    def act(self, o):
        o = np.asarray(o, float)
        a = np.array(self.who.act(o), np.float32)
        v = math.hypot(o[FWD], o[LEFT])
        self.slow = self.slow + 1 if v < SLOW else 0
        self.looks += 1
        self.still += v < SLOW
        self.held += v < SLOW and o[:16].max() <= NEAR             # still, and not standing at a food
        self.wall += v < SLOW and bool(RING[0].any())
        self.size += math.hypot(a[6], a[7])
        if self.sense in ("full", "both", "blind"):
            if self.sense == "blind":
                if self.left <= 0:
                    self.way, self.left = self.deal.uniform(0, 2 * math.pi), 32
                self.left -= 1
            w = self.way if self.sense == "blind" else math.atan2(a[7], a[6])
            a[6:8] = math.cos(w), math.sin(w)
        if self.sense in ("none", "full", "blind"):
            return a
        b = self.blocked(o[:80].reshape(5, 16))
        self.mem = np.where(b, KEEP, np.maximum(self.mem - 1, 0))
        g = math.atan2(a[7], a[6]) / PITCH
        u = self.turn(g)
        self.last = u
        if u != g:
            self.turned += 1
            r = math.hypot(a[6], a[7])
            a[6:8] = r * math.cos(u * PITCH), r * math.sin(u * PITCH)
            a[6:8] /= max(1.0, float(np.abs(a[6:8]).max()))        # a push he could make himself
        return a

    def told(self):
        return {k: round(getattr(self, k) / max(1, self.looks), 3) for k in LOOKS}


def live(who, sense, world, n):
    feel()
    if who == "H":
        m = BinsForager(world)
    else:
        from experiments.hand_over import FILED
        from experiments.hungry_strong import Actor
        m = Actor(dict(np.load(f"{FILED}/brains/{who}.npz", allow_pickle=False)), np.random.default_rng([world, int(who)]))
    S, t0 = Slide(m, sense, world), time.process_time()
    r = RL.play(S.act, S.new_life, world, n)
    return dict(who=who, sense=sense, **{k: r[k] for k in ("world", "n", "meals", "starved", "deaths")}, **S.told(), cpu=round(time.process_time() - t0, 1))


def dry(who, sense, b, out):
    from experiments import hungry_strong as h
    from experiments import j24_bins_forager as j
    from experiments.hand_over import FILED
    feel()
    z = dict(np.load(f"{FILED}/brains/{b}.npz", allow_pickle=False))
    rows = [json.loads(x) for x in open(f"{FILED}/{b}.jsonl")]
    try:
        for old in [r for r in rows if r["arm"] == "WB"]:
            box = []

            def take(seed, shuffle_bins=False):
                m = h.Actor(z, np.random.default_rng([seed, int(old["of"] == "W2"), 2])) if who == "B" else BinsForager(seed)
                box.append(Slide(m, sense, seed))
                return box[0]
            j.BinsForager = take
            r = h.life(z, old["seed"], old["of"], then="HB")
            if r["dry"] != old["dry"]:
                raise ValueError("not the life on file")
            with open(out, "a") as f:
                f.write(json.dumps(dict(r, arm=f"{who}-{sense}", brain=b, **box[0].told())) + "\n")
    finally:
        j.BinsForager = BinsForager


def judge_dry(rows, old):
    from experiments.lab_turned import by_birth
    keys = [(r["brain"], r["seed"], r["of"], r["arm"]) for r in rows]
    if len(keys) != len(set(keys)) or set(keys) != {k + (a,) for k in old for a in WANT}:
        raise ValueError("lives missing, doubled or not asked for")
    got, n = dict(zip(keys, rows)), len(old)
    fed = {a: sum(r["end"] == "ate" for r in rows if r["arm"] == a) for a in WANT}
    c = {f"{x} over {y}": by_birth(rows, x, y) for x, y in [(f"{w}-{x}", f"{w}-{y}") for w in "BH" for x, y in
         (("rays", "none"), ("rays", "deal"), ("ring", "none"), ("ring", "deal"), ("ring", "rays"), ("deal", "none"))] +
         [("B-full", "B-none"), ("B-full", "B-blind"), ("B-blind", "B-none"), ("B-both", "B-full"), ("B-full", "B-rays")]}

    def yes(x, twin):
        return 2 * fed[f"B-{x}"] >= n and c[f"B-{x} over B-none"]["p"] < .017 and c[f"B-{x} over B-{twin}"]["p"] < .05
    by = [x for x in ("rays", "ring") if yes(x, "deal")]
    void = any(got[k + ("B-none",)][f] != old[k][f] for k in old for f in ("end", "n"))
    stuck = "VOID" if void else "STUCK STARVES HIM" if by else "NOT WHY" if 3 * max(fed["B-rays"], fed["B-ring"]) <= n else "BETWEEN"
    soft = "VOID" if void else "TOO SOFT A PUSH" if yes("full", "blind") else "NOT WHY" if 3 * fed["B-full"] <= n or fed["B-full"] <= fed["B-blind"] else "BETWEEN"
    side = {a: {q: round(float(np.mean([r[q] for r in rows if r["arm"] == a])), 3) for q in LOOKS} for a in fed}
    return dict(stuck=stuck, by=by, soft=soft, fed=fed, by_birth=c, looks=side)


def wins(x, y):
    return sum(p > q for p, q in zip(x, y))


def judge_lives(m):
    n = {s: sum(m[s]) for s in SENSES}
    pays = {x: wins(m[x], m["none"]) >= 7 and n[x] >= 1.15 * n["none"] and wins(m[x], m["deal"]) >= 7 for x in ("rays", "ring")}
    return dict(pays=pays, ring_over_rays=wins(m["ring"], m["rays"]), sums=n,
                wins={f"{x} over {y}": wins(m[x], m[y]) for x in ("rays", "ring", "deal") for y in ("none", "deal") if x != y})


def judge_whole(meals, starved):
    n, s = {k: sum(v) for k, v in meals.items()}, {k: sum(v) for k, v in starved.items()}
    up, down = wins(meals["full"], meals["none"]), wins(meals["none"], meals["full"])
    says = ("FULL PUSHES PAY A WHOLE LIFE" if up >= 7 and n["full"] >= 1.15 * n["none"] and s["full"] <= s["none"] else "COST HIM" if down >= 7 else "not shown")
    return dict(says=says, up=up, down=down, meals=n, starved=s)


def whole():
    from experiments.hand_over import BRAINS
    return [(str(BRAINS[i % 4]), w) for i, w in enumerate(WHOLE)]


def read(rows, old=None):
    from experiments.hand_over import BRAINS
    from experiments.lab_own_way import dry_lives
    L = [r for r in rows if "world" in r]
    R = {(r["who"], r["sense"], r["world"]): r for r in L}
    if len(R) != len(L) or set(R) != {("H", s, w) for s in SENSES for w in JUDGED} | {(b, s, w) for b, w in whole() for s in ("none", "full")} or any(r["n"] != N_LIFE for r in L):
        raise ValueError("cells missing, doubled or not asked for")
    K = ("meals", "starved", "deaths") + LOOKS
    H = {s: {k: [R["H", s, w][k] for w in JUDGED] for k in K} for s in SENSES}
    W = {s: {k: [R[b, s, w][k] for b, w in whole()] for k in K} for s in ("none", "full")}
    D, V = judge_dry([r for r in rows if "dry" in r], old or dry_lives(BRAINS)), judge_lives({s: H[s]["meals"] for s in SENSES})
    ask = (V["pays"]["ring"] and V["ring_over_rays"] >= 7) or ("ring" in D["by"] and D["stuck"] != "VOID" and D["by_birth"]["B-ring over B-rays"]["p"] < .05)
    return dict(DRY=D, LIVES=V, WHOLE=judge_whole({s: W[s]["meals"] for s in W}, {s: W[s]["starved"] for s in W}), new_sense_worth_asking_for=bool(ask), H=H, B=W)


if __name__ == "__main__":
    cmd, a = sys.argv[1], sys.argv[2:]
    if cmd == "live":
        r = live(a[0], a[1], int(a[2]), int(a[3]))
        with open(a[4], "a") as f:
            f.write(json.dumps(r) + "\n")
        print(json.dumps(r))
    elif cmd == "dry":
        dry(a[0], a[1], int(a[2]), a[3])
    elif cmd == "read":
        print(json.dumps(read([json.loads(x) for p in a for x in open(p)]), indent=1))
