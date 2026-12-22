"""J63, ruling 255 (5): the hand memory on his OWN senses. No learner runs; an adult's ruler, never a
part of him. Reading: prereg/stage2_venue_own.md.

`stage2_venue.MemoryForager` (M) is TOLD his place and heading. No learner is: his body sense holds
two root speeds (forward, left) and no turn rate. Here the same table, unedited, is handed a body whose
place is only what he can add up himself since birth:

  Mo    what he HAS: place summed from felt speed; he feels no turn, so he believes he faces as at birth
  Mg    Mo + the published balance sense (PRIORS "balance": gravity 3 + gyro 3), read once a look:
        tilt from gravity, the turn about the vertical added up. HE DOES NOT HAVE IT; the row prices it.
  Mt    Mo + how far he turned since the last look, without error: the ceiling of any inner ear.
  Mo-x, Mg-x, Mt-x   the same with every remembered place replaced by a random one, as M-x
  Meals are felt too (energy rises), never read from the world's counter.

`Felt` is the whole wall: the forager holds no handle on the world, so it cannot peek. The scrambled
twins alone are given the room's legal places (in his own birth frame) to draw from, as M-x is.

    python -m experiments.stage2_venue_own cell Mg 4498 10000 [SIGHT]
    python -m experiments.stage2_venue_own drift 4498 3000      how far belief strays while M walks
"""
import contextlib
import json
import math
import sys

import numpy as np

from experiments import stage2_venue as V
from experiments import stage2_venue_v6 as V6

FWD, LEFT, E_DOT = -8, -7, -2        # from the end of his flat senses: proprio's last two, needs' e rate
ARMS = ("Mo", "Mg", "Mt", "Mo-x", "Mg-x", "Mt-x")


def turned(w, by: float):
    return math.atan2(math.sin(w - by), math.cos(w - by))


def twist(v) -> np.ndarray:
    """The rotation of a turn vector v (rad), Rodrigues."""
    a = float(np.linalg.norm(v))
    if a < 1e-12:
        return np.eye(3)
    x, y, z = np.asarray(v, float) / a
    k = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + math.sin(a) * k + (1 - math.cos(a)) * k @ k


class NoEar:
    """Today's body: nothing tells him he turned."""
    def birth(self, env):
        pass

    def heading(self, env) -> float:
        return 0.0


class Balance(NoEar):
    """Gravity 3 + gyro 3 in his own frame, one reading a look. Born upright (every life here is)."""
    def birth(self, env):
        self.q, self.spin = np.eye(3), None

    def heading(self, env) -> float:
        w = env.w
        spin = np.array(w.data.qvel[w.ix["root_dofadr"] + 3:w.ix["root_dofadr"] + 6])
        up = np.array(w.data.xmat[w.rover_bid][6:9])           # the way up, in his own frame
        if self.spin is not None:
            self.q = self.q @ twist((spin + self.spin) / 2 * V.DECISION_S)
            u = self.q @ up                                    # felt up, where he believes it points
            ax = np.array([u[1], -u[0], 0.0])
            n = float(np.linalg.norm(ax))
            if n > 1e-9:                                       # tilt is felt, so it never drifts
                self.q = twist(ax / n * math.atan2(n, float(u[2]))) @ self.q
        self.spin = spin
        return math.atan2(self.q[1, 0], self.q[0, 0])


class PerfectTurn(NoEar):
    def birth(self, env):
        self.at, self.sum = true_pose(env)[2], 0.0

    def heading(self, env) -> float:
        yaw = true_pose(env)[2]
        self.sum, self.at = self.sum + turned(yaw, self.at), yaw
        return self.sum


EARS = {"Mo": NoEar, "Mg": Balance, "Mt": PerfectTurn}


class Felt:
    """What `MemoryForager` reads as `env`, holding a BELIEVED pose. Origin and heading 0 at birth."""
    rover_bid = 0

    def __init__(self, difficulty, legal=None):
        self.difficulty, self._legal = difficulty, legal
        self.w = self.data = self
        self.meals = 0
        self.birth()

    def birth(self):
        self.x = self.y = self.yaw = 0.0
        self.last = None                      # his last felt speed, along the axes he was born to
        self._show()

    def _show(self):
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        self.xpos = ((self.x, self.y, 0.0),)
        self.xmat = ((c, -s, 0.0, s, c, 0.0, 0.0, 0.0, 1.0),)

    def feel(self, o, heading: float):
        """One look later: he moved at the mean of the two speeds he felt, each on its own heading."""
        self.yaw = heading
        c, s = math.cos(heading), math.sin(heading)
        f, l = float(o[FWD]), float(o[LEFT])
        now = (c * f - s * l, s * f + c * l)
        if self.last is not None:             # the first look of a life: nothing has been walked yet
            self.x += (now[0] + self.last[0]) / 2 * V.DECISION_S
            self.y += (now[1] + self.last[1]) / 2 * V.DECISION_S
            self.meals += float(o[E_DOT]) > 0.0
        self.last = now
        self._show()

    def _meals(self) -> int:
        return self.meals

    def legal_spawns(self):
        return self._legal()


def true_pose(env):
    from experiments.fast_sim import body_yaw
    x, y = env.w.data.xpos[env.w.rover_bid][:2]
    return float(x), float(y), body_yaw(env.w)


def to_birth(xy, born):
    """World places -> his birth frame. For the scrambled twin and the drift ruler only."""
    d = np.asarray(xy, float) - born[:2]
    c, s = math.cos(born[2]), math.sin(born[2])
    return np.stack([c * d[..., 0] + s * d[..., 1], -s * d[..., 0] + c * d[..., 1]], -1)


class OwnForager:
    """Between `run_cell` and M: passes him his senses, keeps the ruler's notes on how lost he is."""

    def __init__(self, name: str, env, seed: int):
        self.env, self.ear = env, EARS[name.removesuffix("-x")]()
        self.born = (0.0, 0.0, 0.0)
        self.felt = Felt(env.difficulty, lambda: to_birth(env.w.legal_spawns(), self.born))
        self.pol = V.MemoryForager(self.felt, seed, scramble=name.endswith("-x"))
        self.lost, self.off = [], []          # m and rad between belief and truth, each look, all lives

    def new_life(self):
        self.born = true_pose(self.env)
        self.ear.birth(self.env)
        self.felt.birth()
        self.pol.new_life()

    @property
    def recalls(self):
        return self.pol.recalls

    def feel(self, o):
        self.felt.feel(o, self.ear.heading(self.env))
        x, y, yaw = true_pose(self.env)
        self.lost.append(math.dist(to_birth((x, y), self.born), (self.felt.x, self.felt.y)))
        self.off.append(abs(turned(self.felt.yaw, yaw - self.born[2])))

    def act(self, o):
        self.feel(o)
        return self.pol.act(o)


@contextlib.contextmanager
def own_arms(kept: list):
    """`V.run_cell` asks `V.make_forager` by name; the gate's own maker is put back after."""
    held = V.make_forager

    def make(name, env, seed):
        if name not in ARMS:
            return held(name, env, seed)
        kept.append(OwnForager(name, env, seed))
        return kept[-1]

    V.make_forager = make
    try:
        yield
    finally:
        V.make_forager = held


def lost_card(f) -> dict:
    a = np.asarray(f.lost)
    return {"median_m": round(float(np.median(a)), 2), "p90_m": round(float(np.percentile(a, 90)), 2),
            "within_merge": round(float((a < V.MERGE).mean()), 3),
            "heading_off_deg_median": round(math.degrees(float(np.median(f.off))), 1)}


def cell(forager: str, seed: int, n: int = V.N_DEC, sight: float = 2.5) -> dict:
    kept = []
    with own_arms(kept), V6.world("V6", dict(V6.V6, sight_range=sight)):
        r = V.run_cell("V6", forager, seed, n)
    r["sight"] = sight
    r["floor_meals"] = sum(x["floor_meals"] for x in r["lives"])
    if kept:
        r["lost"], r["felt_meals"] = lost_card(kept[0]), kept[0].felt.meals
    return r


def drift(seed: int, n: int) -> dict:
    """The told M walks one line of lives; every belief is kept beside him and steers nothing."""
    with V6.world("V6", V6.V6):
        env = V.make_env("V6", seed)
    o, info = env.reset(seed=seed)
    pol = V.make_forager("M", env, seed)
    own = {k: OwnForager(k, env, seed) for k in EARS}
    ages, age, wrong, eaten = [], 0, 0, info["meals"]
    for p in (pol, *own.values()):
        p.new_life()
    for _ in range(n):
        m0 = own["Mo"].felt.meals
        for b in own.values():
            b.feel(o)
        wrong += age > 0 and (own["Mo"].felt.meals > m0) != (info["meals"] > eaten)
        eaten = info["meals"]
        ages.append(age)
        o, _, term, _, info = env.step(pol.act(o))
        age += 1
        if term:
            o, info = env.reset()
            age, eaten = 0, info["meals"]
            for p in (pol, *own.values()):
                p.new_life()
    ages = np.array(ages)
    mid = lambda v, lo, hi: round(float(np.median(np.asarray(v)[(ages >= lo) & (ages < hi)])), 2)
    bands = [(lo, hi) for lo, hi in ((0, 50), (50, 250), (250, 500), (500, 1500), (1500, 10 ** 9)) if (ages >= lo).any()]
    return {"seed": seed, "meals": info["meals"], "looks_where_felt_meal_is_wrong": int(wrong),
            **{k: {**lost_card(b), "lost_m_by_age_s": {f"{lo // 5}+": mid(b.lost, lo, hi) for lo, hi in bands}}
               for k, b in own.items()}}


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "cell":
        print(json.dumps(cell(a[1], int(a[2]), int(a[3]), *map(float, a[4:]))), flush=True)
    elif a[0] == "drift":
        print(json.dumps(drift(int(a[1]), int(a[2]))), flush=True)
