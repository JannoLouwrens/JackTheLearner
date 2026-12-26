"""In which world does what he is paid decide whether he lives? (docs/research/prereg/hungry_world.md) An exact sum: no learner, no physics.

pay_eater.py put food a fixed way off, so nobody starved by bad luck and a full stomach harmed nobody. Here food comes by luck, dry spells happen,
walking may burn, and over-eating may kill (Yoshida's two-resource rule). Best plan by value iteration, then the steady flow of lives and deaths.

    python -m experiments.hungry_world [known|main|again]"""
import sys

import numpy as np
import scipy.sparse as sp

U, G = 30, 100                               # decisions a step of the sum; steps in one full store (30/3000 = 0.01)
PAYS = ("flat", "absorbed", "need")


class World:
    """needs 1|2; room: how far above full kills (None: clipped at full, harmless); burn: walking / resting.
    find: decisions of walking a meal; stuck: chance a decision of walking starts a dry spell; spell: its mean length."""

    def __init__(self, needs=1, room=None, burn=1, find=200., stuck=0., spell=2000., gamma=0.995, meal=31, u=U, g=G, touch=0.25, born=0.17):
        self.needs, self.room, self.burn, self.gamma, self.meal, self.g, self.u = needs, room, int(burn), gamma ** u, meal, g, u
        self.top = g if room is None else g + int(round(room * g))          # the fullest he can be and live
        self.n = self.top + 1
        ax = np.arange(self.n)
        self.S = [a.ravel() for a in np.meshgrid(*[ax] * needs, indexing="ij")]
        self.K = self.n ** needs                                            # states free; the same K again, stuck
        self.p_stuck, self.p_out = 1 - np.exp(-stuck * u), 1 - np.exp(-u / spell)
        hit = lambda rate: 1 - np.exp(-rate * u / find)
        self.acts = [("rest", 1, {})] + [("seek%d" % k, self.burn, {j: hit(1.0 if j == k else touch) for j in range(needs)}) for k in range(needs)]
        low = g - int(round(born * g))
        ok = np.all([(s >= low) & (s <= g) for s in self.S], axis=0)
        self.birth = np.r_[ok / ok.sum(), np.zeros(self.K)]

    def drive(self, *s):
        return np.sqrt(sum((1 - x / self.g) ** 4 for x in s))

    def moves(self, act, spell):
        """-> list of (probability, next needs, dead by hunger, dead over-full, which need was fed or None, needs before the bite)."""
        _, burn, hits = act
        left = [s - burn for s in self.S]
        starved = np.any([x <= 0 for x in left], axis=0)
        left = [np.maximum(x, 0) for x in left]
        none, out = 1.0, []
        if not spell:                                                       # at most one meal a step, the two foods share the chance
            tot = sum(hits.values())
            share = min(1.0, 1 / tot) if tot else 0
            for j, h in hits.items():
                h = h * share
                none -= h
                nxt = [x + self.meal if k == j else x for k, x in enumerate(left)]
                over = np.zeros(self.K, bool) if self.room is None else (nxt[j] > self.top) & ~starved
                out.append((h, [np.minimum(x, self.top) for x in nxt], starved, over, j, left))
        out.append((none, left, starved, np.zeros(self.K, bool), None, left))
        return out

    def index(self, s):
        i = s[0]
        for x in s[1:]:
            i = i * self.n + x
        return i

    def pay(self, kind, nxt, fed, left):
        r = 100 * (self.drive(*self.S) - self.drive(*nxt))
        if fed is not None and kind == "flat":
            r = r + 100
        if fed is not None and kind == "absorbed":
            r = r + 100 * np.clip(self.g - left[fed], 0, self.meal) / self.meal
        return r

    def build(self, kind=None):
        """-> per action: (P live, pay, P(hunger), P(over-full), P(meal)) over 2K states."""
        out, K = [], self.K
        for act in self.acts:
            rows, cols, vals = [], [], []
            r, h, o, m = (np.zeros(2 * K) for _ in range(4))
            for spell in (0, 1):
                into = self.p_stuck if act[2] and not spell else 0.0
                stay = (1 - self.p_out) if spell else into
                for p, nxt, starved, over, fed, left in self.moves(act, spell):
                    at, live = np.arange(K) + spell * K, ~(starved | over)
                    if kind is not None:
                        r[at] += p * np.where(starved, 0.0, self.pay(kind, nxt, fed, left))
                    h[at] += p * starved
                    o[at] += p * over
                    m[at] += p * (fed is not None) * ~starved
                    for q, off in ((1 - stay, 0), (stay, K)):
                        if q * p > 0:
                            rows.append(at[live]); cols.append(self.index(nxt)[live] + off); vals.append(np.full(live.sum(), p * q))
            P = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(2 * K, 2 * K))
            out.append((P, r, h, o, m))
        return out

    def plan(self, kind, tol=1e-7):
        """-> best action per state (rest when it is as good), its value."""
        A = self.build(kind)
        V = np.zeros(2 * self.K)
        while True:
            Q = np.array([r + self.gamma * (P @ V) for P, r, *_ in A])
            new = Q.max(0)
            if np.abs(new - V).max() < tol:
                return np.argmax(Q >= new - 1e-6, axis=0), new
            V = new

    def lives(self, go, tol=1e-5, most=60_000):
        """The steady flow under plan `go`, each death followed by a birth: per 100k decisions lived."""
        A = self.build()
        pick = lambda k: np.choose(go, [a[k] for a in A])
        P = sum(sp.diags((go == a).astype(float)) @ A[a][0] for a in range(len(A))).T.tocsr()
        hunger, over, meal = pick(2), pick(3), pick(4)
        dead = hunger + over
        x, last = self.birth.copy(), None
        for k in range(most):                                   # half stays, half steps: the same steady flow, without all lives marching in step
            new = P @ x + self.birth * (dead @ x)
            off = np.abs(new - x).sum()
            x = 0.5 * (x + new)
            if k % 500 == 499:
                now = dead @ x
                if off < 1e-7 and abs(now - (last or 0.0)) <= tol * max(now, 1e-7):
                    break
                last = now
        assert abs(x.sum() - 1) < 1e-6, x.sum()
        per = 1e5 / self.u
        full = np.minimum.reduce(self.S)
        return dict(hunger=float(hunger @ x * per), over=float(over @ x * per), dead=float(dead @ x * per), meals_1k=float(meal @ x * per / 100),
                    walks=float((go > 0) @ x), fullness=float(np.r_[full, full] @ x / self.g), settled=k < most - 1)


def fit_stuck(spell, target=2.27, gamma=0.995):
    """How often he gets stuck, so that today's eater starves as B+K1 does."""
    lo, hi = 0.0, 1e-2
    for _ in range(30):
        mid = (lo + hi) / 2
        w = World(stuck=mid, spell=spell, gamma=gamma)
        if w.lives(np.repeat([1, 1], w.K))["dead"] < target:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def matters(flat, need):
    """The page's rule. -> (yes?, why)"""
    good, bad = sorted((flat, need), key=lambda r: r["dead"])
    if bad["dead"] < 0.5 or good["dead"] > 0.67 * bad["dead"]:
        return False, "the pays do not part"
    if good["dead"] > 4.5:
        return False, "cannot be lived in"
    if good["walks"] < 0.10:
        return False, "a statue"
    return True, ("need alone" if good is need else "flat") + " lives longer"


def show(w, label):
    got = {p: w.lives(w.plan(p)[0]) for p in PAYS}
    for p, r in got.items():
        print(f"  {label} | {p:8s} | dead {r['dead']:8.3f} (hunger {r['hunger']:.3f}, over-full {r['over']:.3f}) | meals {r['meals_1k']:.2f} | walks {r['walks']:.2f}"
              f" | mean of the emptier need {r['fullness']:.2f}" + ("" if r["settled"] else " | NOT SETTLED"), flush=True)
    print(f"  {label} => {matters(got['flat'], got['need'])}", flush=True)
    return got


def yoshida(find):
    """His nutrients: 0.1 a meal, 0.00015 a step, dead at 1 either side, discount 0.99, reborn at the set point."""
    return World(room=1.0, find=find, gamma=0.99, meal=20, u=33.333, g=200, born=0.0)


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "main"
    if what == "known":
        for find in (50, 100):
            show(yoshida(find), f"Yoshida, food each {find} steps")
    else:
        ways = [(2000., .995)] if what == "main" else [(1000., .995), (2000., .999)]
        for spell, gamma in ways:
            stuck = fit_stuck(spell)
            print(f"spells of {spell:.0f}, one begins each {1 / stuck:.0f} decisions of walking; discount {gamma}", flush=True)
            for needs in (1, 2):
                for room in (None, 1.0, 0.5):
                    for burn in (1, 2, 3):
                        show(World(needs, room, burn, stuck=stuck, spell=spell, gamma=gamma), f"needs {needs}, over-full kills at {room}, burn {burn}")
