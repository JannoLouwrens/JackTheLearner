"""ORDERS J67, line 3's branch: M placed by the walls he SEES (`Ml`) and its scrambled twin. Reading: prereg/stage2_venue_walls.md.

Monte Carlo localisation (Dellaert, Fox, Burgard, Thrun 1999). `WallPlacer` reads his flat senses and nothing else: a cloud of poses
in a bare square of the room's size, moved by his felt speeds, turned as far as two looks running say he turned (he feels no turn), kept
by how the 16 wall bins fit and how the look fits looks he remembers from this life. A blank look is the dark and says nothing.
The square looks the same after a quarter turn, so the belief is right up to one quarter turn a life. An adult's ruler, never a part of him.

    python -m experiments.j67_walls drift 4498 3000      metres lost while told M steers; counts no meals
    python -m experiments.j67_walls run OUTDIR WORKERS   a second call flies only what is missing
    python -m experiments.j67_walls read SUMMARY.json    once (the waiter's reader)
"""
import contextlib
import json
import math
import sys
from pathlib import Path

import numpy as np

from experiments import j67_own as J
from experiments import stage2_venue as V
from experiments import stage2_venue_own as O
from experiments import stage2_venue_repeat as RP
from experiments import stage2_venue_v6 as V6

SEEDS, ARMS, SUMMARY = (4531, 4532, 4533, 4534, 4535), ("R", "M", "M-x", "Ml", "Ml-x"), "j67_walls.json"
PREREG = "docs/research/prereg/stage2_venue_walls.md"
FACE = V6.ROOM - 0.05                      # where a wall's inner face stands
RANGE = 8.0                                # his eye
WALL, OTHERS = 3, (0, 1, 2, 4)             # `fast_sim.KINDS`: food water obstacle wall panel, 16 bins each
N_BIRTH, N = 4000, 700
TURNS = ((0.70, 0.01), (0.15, 0.15), (0.15, 1.0))   # share, spread (rad) of a look's turn: mostly none, now and then a tumble
STRAY = 0.02                               # share thrown wide each look, so a lost belief can come back
SHIFT, SHIFT_WORST = 0.10, 1.5             # two looks running, one turned onto the other: closeness error, a bin's largest cost
UNSURE = 0.6                               # below this share of the cloud beside his belief he is not sure of it
KEEP = 0.15                                # he holds to the place he believed while this share of the cloud is still there
SIGMA, WORST, HIDDEN = 0.03, 6.0, 1.0      # closeness error; a bin's largest cost; the same where something stands in the way
TEMPER = 0.5                               # neighbouring bins do not err independently

NEAR, SURE, SPACED = 1.0, 0.6, 0.6         # m he may stand from a remembered look to use it; how sure he must be to keep one; m apart
LOOK, LOOK_WORST, NO_LOOK = 0.15, 1.5, 14.0 # two looks from about one place: closeness error, a bin's largest cost; cost where he has none


GRID = np.arange(-64, 64) * math.pi / 64
PRIOR = sum(share * np.exp(-(GRID / max(sd, 0.03)) ** 2 / 2) / np.exp(-(GRID / max(sd, 0.03)) ** 2 / 2).sum() for share, sd in TURNS)


class WallPlacer:
    def __init__(self, seed: int):
        self.rng = np.random.default_rng(seed * 7919 + 5)
        a = (np.arange(128) - 4) * 2 * math.pi / 128             # ray 8j-4 leads bin j
        self.ca, self.sa = np.cos(a).astype(np.float32), np.sin(a).astype(np.float32)

    def birth(self):
        g = self.rng
        self.p = np.stack([g.uniform(-FACE, FACE, N_BIRTH), g.uniform(-FACE, FACE, N_BIRTH), g.uniform(0, math.pi / 2, N_BIRTH)], 1)
        self.last = self.seen = self.held = None
        self.kept_at, self.kept = np.zeros((0, 3)), np.zeros((0, 4, 17), np.float32)      # looks of this life, where he believed he was
        self.pose = (0.0, 0.0, 0.0)

    def turns(self, seen) -> np.ndarray:
        """How likely each turn since the last look is (`GRID`): mostly none, and what he saw must have turned with him."""
        was = np.concatenate([self.seen, self.seen[:, :1]], 1)
        at = (np.arange(16)[None] + GRID[:, None] / (math.pi / 8)) % 16                  # what bin j shows now stood here before
        lo = at.astype(int)
        fit = was[:, lo] * (1 - (at - lo)) + was[:, lo + 1] * (at - lo)                  # kinds, turns, bins
        off = np.minimum(((fit - seen[:, None]) / SHIFT) ** 2 / 2, SHIFT_WORST).sum((0, 2))
        w = np.exp(-(off - off.min())) * PRIOR
        return w / w.sum()

    def expected(self, p) -> np.ndarray:
        """The 16 wall bins a bare square would show from each pose."""
        c, s = np.cos(p[:, 2:3]).astype(np.float32), np.sin(p[:, 2:3]).astype(np.float32)
        x, y = p[:, 0:1].astype(np.float32), p[:, 1:2].astype(np.float32)
        dx, dy = c * self.ca - s * self.sa, s * self.ca + c * self.sa
        d = np.minimum((FACE - np.sign(dx) * x) / np.maximum(np.abs(dx), 1e-6), (FACE - np.sign(dy) * y) / np.maximum(np.abs(dy), 1e-6))
        return np.maximum(1 - d / RANGE, 0).reshape(len(p), 16, 8).max(2)

    def cost(self, p, o) -> np.ndarray:
        bins = np.asarray(o[:80], np.float32).reshape(5, 16)
        wall, other = bins[WALL], bins[list(OTHERS)].max(0)
        off = self.expected(p) - wall                            # > 0: a wall should be nearer than he sees
        worst = np.where((off > 0) & (other > 0), HIDDEN, WORST)
        return np.minimum((off / SIGMA) ** 2 / 2, worst).sum(1) * TEMPER

    def remembered(self, p, seen) -> np.ndarray:
        """How badly this look fits the look he kept nearest to each guess, turned to that guess's heading."""
        out = np.full(len(p), NO_LOOK)
        if len(self.kept):
            d = (p[:, :1] - self.kept_at[None, :, 0]) ** 2 + (p[:, 1:2] - self.kept_at[None, :, 1]) ** 2
            j = d.argmin(1)
            has = np.flatnonzero(d[np.arange(len(p)), j] < NEAR ** 2)
            j = j[has]
            at = (np.arange(16)[None] + (p[has, 2] - self.kept_at[j, 2])[:, None] / (math.pi / 8)) % 16
            lo = at.astype(int) % 16
            part = (at - np.floor(at))[:, None]
            k, rows = np.arange(4)[None, :, None], j[:, None, None]
            fit = self.kept[rows, k, lo[:, None]] * (1 - part) + self.kept[rows, k, lo[:, None] + 1] * part
            out[has] = np.minimum(((fit - seen[None]) / LOOK) ** 2 / 2, LOOK_WORST).sum((1, 2))
        return out * TEMPER

    @staticmethod
    def around(p, w, b):
        """The weights of the guesses beside pose b."""
        turn = np.arctan2(np.sin(p[:, 2] - b[2]), np.cos(p[:, 2] - b[2]))
        return b, w * ((np.hypot(p[:, 0] - b[0], p[:, 1] - b[1]) < 1.5) & (np.abs(turn) < 0.6))

    def look(self, o):
        g, p = self.rng, self.p
        f, l = float(o[O.FWD]), float(o[O.LEFT])
        n = len(p)
        seen = np.asarray(o[:80], np.float32).reshape(5, 16)[1:]                         # food may be eaten or shoved: left out
        dark = not np.any(o[:80])                                # the lights are out: that says nothing about where he is
        if self.last is not None:
            lf, ll = self.last
            c0, s0 = np.cos(p[:, 2]), np.sin(p[:, 2])
            self.turned = PRIOR / PRIOR.sum() if dark or self.seen is None else self.turns(seen)
            by = GRID[g.choice(128, n, p=self.turned)]
            yaw = p[:, 2] + by + g.normal(0, 1, n) * np.where(by == 0, 0.01, 0.03)
            c1, s1 = np.cos(yaw), np.sin(yaw)
            step = 0.02 + 0.15 * V.DECISION_S * math.hypot(f, l)
            x = p[:, 0] + (c0 * lf - s0 * ll + c1 * f - s1 * l) / 2 * V.DECISION_S + g.normal(0, step, n)
            y = p[:, 1] + (s0 * lf + c0 * ll + s1 * f + c1 * l) / 2 * V.DECISION_S + g.normal(0, step, n)
            if self.held is not None:
                hx, hy, hw = self.held
                h1 = hw + GRID[int(np.argmax(self.turned))]
                self.held = np.array([hx + (math.cos(hw) * lf - math.sin(hw) * ll + math.cos(h1) * f - math.sin(h1) * l) / 2 * V.DECISION_S,
                                      hy + (math.sin(hw) * lf + math.cos(hw) * ll + math.sin(h1) * f + math.cos(h1) * l) / 2 * V.DECISION_S, h1])
            k = int(STRAY * n)
            x[:k] += g.normal(0, 1.0, k)
            y[:k] += g.normal(0, 1.0, k)
            yaw[:k] = g.uniform(-math.pi, math.pi, k)
            p = np.stack([x, y, yaw], 1)
        self.last, self.seen = (f, l), None if dark else seen
        w = np.zeros(n) if dark else -self.cost(p, o) - self.remembered(p, seen)
        w[(np.abs(p[:, 0]) > FACE) | (np.abs(p[:, 1]) > FACE)] = -1e9
        w = np.exp(w - w.max())
        w /= w.sum()
        b, near = self.around(p, w, p[int(np.argmax(w))])
        if self.held is not None:                                # the guess he held, moved as the cloud moved
            b2, near2 = self.around(p, w, self.held)
            if near2.sum() >= KEEP:
                b, near = b2, near2
        m = near.sum()
        turn = np.arctan2(np.sin(p[:, 2] - b[2]), np.cos(p[:, 2] - b[2]))
        self.pose = (float(near @ p[:, 0] / m), float(near @ p[:, 1] / m), float(b[2] + near @ turn / m))
        self.held = np.array(self.pose)
        if m > SURE and not dark and (not len(self.kept) or np.hypot(*(self.kept_at[:, :2] - self.held[:2]).T).min() > SPACED):
            self.kept_at = np.concatenate([self.kept_at, self.held[None]])
            self.kept = np.concatenate([self.kept, np.concatenate([seen, seen[:, :1]], 1)[None]])
        out = N_BIRTH if dark or m < UNSURE else N                # many guesses while he cannot look, or is not sure
        pick = np.searchsorted(np.cumsum(w), (g.random() + np.arange(out)) / out).clip(0, n - 1)
        self.p = p[pick][g.permutation(out)]                       # shuffled: the strays are the first rows
        return self.pose


def quarter(pose, k: int):
    """A room pose turned by k quarter turns about the room's centre."""
    c, s = (1, 0, -1, 0)[k], (0, 1, 0, -1)[k]
    return c * pose[0] - s * pose[1], s * pose[0] + c * pose[1], pose[2] + k * math.pi / 2


class WallForager(O.OwnForager):
    """M's table on the walls' belief. The true pose is read for the ruler's notes and the twin's legal places only."""
    def __init__(self, name: str, env, seed: int):
        self.env, self.placer = env, WallPlacer(seed)
        self.felt = O.Felt(env.difficulty, env.w.legal_spawns)
        self.pol = V.MemoryForager(self.felt, seed, scramble=name.endswith("-x"))
        self.lives = []

    def new_life(self):
        self.placer.birth()
        self.felt.birth()
        self.pol.new_life()
        self.lives.append([])

    def feel(self, o):
        self.felt.feel(o, 0.0)                                   # its meal count (energy rises); its summed place is thrown away
        self.felt.x, self.felt.y, self.felt.yaw = self.placer.look(o)
        self.felt._show()
        t = O.true_pose(self.env)
        self.lives[-1].append([(math.dist(q[:2], self.placer.pose[:2]), abs(O.turned(q[2], self.placer.pose[2])))
                               for q in (quarter(t, k) for k in range(4))])


def lost_card(f) -> dict:
    """Metres and degrees between belief and truth, each life under the one quarter turn that fits it best."""
    m, h = [], []
    for x in f.lives:
        if x:
            a = np.asarray(x)                                    # looks, 4 quarters, (m, rad)
            k = int(np.argmin(np.median(a[:, :, 0], 0)))
            m.append(a[:, k, 0])
            h.append(a[:, k, 1])
    m, h = np.concatenate(m), np.concatenate(h)
    return {"median_m": round(float(np.median(m)), 2), "p90_m": round(float(np.percentile(m, 90)), 2),
            "within_1m": round(float((m < 1).mean()), 3), "heading_off_deg_median": round(math.degrees(float(np.median(h))), 1)}


@contextlib.contextmanager
def wall_arms(kept: list):
    held = V.make_forager

    def make(name, env, seed):
        if name not in ("Ml", "Ml-x"):
            return held(name, env, seed)
        kept.append(WallForager(name, env, seed))
        return kept[-1]

    V.make_forager = make
    try:
        yield
    finally:
        V.make_forager = held


def one(f: str, s: int, n: int = V.N_DEC) -> dict:
    kept = []
    with wall_arms(kept), V6.world(J.WORLD, J.ROOM):
        r = V.run_cell(J.WORLD, f, s, n)
    if kept:
        r["lost"], r["felt_meals"] = lost_card(kept[0]), kept[0].felt.meals
    return r


def drift(seed: int, n: int) -> dict:
    """Told M steers; the walls' belief is kept beside him and steers nothing. No meal is counted or printed."""
    import time
    with V6.world(J.WORLD, J.ROOM):
        env = V.make_env(J.WORLD, seed)
    o, _ = env.reset(seed=seed)
    pol, b, spent = V.make_forager("M", env, seed), WallForager("Ml", env, seed), 0.0
    pol.new_life(), b.new_life()
    for _ in range(n):
        t0 = time.process_time()
        b.feel(o)
        spent += time.process_time() - t0
        o, _, term, _, _ = env.step(pol.act(o))
        if term:
            o, _ = env.reset()
            pol.new_life(), b.new_life()
    return {"seed": seed, "looks": n, "lives": len(b.lives), **lost_card(b), "ms_a_look": round(1000 * spent / n, 2)}


def cells() -> list:
    return [(f, s) for s in SEEDS for f in ARMS]


def judge(raw: dict) -> dict:
    """Clause (b), unmoved, on all meals; the two-food count is judged beside and decides nothing."""
    if raw["world"] != J.WORLD:
        raise V.Refused(f"flown in {raw['world']}, not {J.WORLD}")
    bad = ["%s|%d" % c for c in cells() if not J.whole(raw["cells"].get("%s|%d" % c), *c)]
    if bad:
        raise V.Refused(f"{len(bad)} of {len(cells())} cells not whole: {bad[:6]}")

    def by(key):
        v = lambda f, s: raw["cells"][f"{f}|{s}"][key]
        told, walls = RP.remembers(v, "M", SEEDS), RP.remembers(v, "Ml", SEEDS)
        n = walls["seeds"]["pays"]
        says = ("NOT ANSWERED: memory does not pay here even when he is told his place" if not told["holds"] else
                "WHAT HE NEEDS TO KNOW HIS PLACE IS ALREADY IN HIS SENSES: no new sense before a memory race" if walls["holds"] else
                "NOT SHOWN that his eye can place him well enough to use a memory" +
                ("; did not reach the bar, close to it" if n in (2, 3) else ""))
        return {"says": says, "told_M": told, "Ml": walls, "mean": {f: round(sum(v(f, s) for s in SEEDS) / len(SEEDS), 3) for f in ARMS},
                "ratio_to_R": {f: [round(v(f, s) / v("R", s), 3) if v("R", s) else None for s in SEEDS] for f in ARMS[1:]}}

    return dict(by("all_per_1k"), beside_two_food_count=by("per_1k"),
                lost={k: r["lost"] for k, r in raw["cells"].items() if r.get("lost")})


def stamped():
    if not V.frozen((V.ROOT / PREREG).read_text()):
        raise V.Refused(f"{PREREG} is not FROZEN")


if __name__ == "__main__":
    a = sys.argv[1:]
    try:
        if a[0] == "drift":
            print(json.dumps(drift(int(a[1]), int(a[2]))), flush=True)
        elif a[0] == "cell":
            print(json.dumps(one(a[1], int(a[2]), *map(int, a[3:]))), flush=True)
        elif a[0] == "run":
            stamped()
            sys.exit(J.run(a[1], int(a[2]), "experiments.j67_walls", cells, SUMMARY))
        elif a[0] == "read":
            stamped()
            print(json.dumps(judge(json.loads(Path(a[1]).read_text())), indent=1))
    except V.Refused as e:
        print("REFUSED:", e, flush=True)
        sys.exit(2)
