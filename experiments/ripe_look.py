"""An eaten food looks eaten while it regrows (page: docs/research/prereg/ripe_look.md, DRAFT; ruling 296; J71). The look, and two looks at today's room.

Today a floor food that was just eaten keeps the look of food and feeds nobody until it is back (drives.py substep, fast_sim.py KINDS).
  "true"   while a floor food regrows, the rays that hit it report "obstacle" instead of "food"; back to "food" when it feeds again
  "false"  the twin: at each floor meal ONE food drawn evenly from ALL floor foods (the eaten one too) is marked for as long as the eaten one
           takes to regrow. A food marked again while marked stays marked for both spells, so as much food-time is marked as in "true"
On unlabelled rays (paint="namebits", the eye he learns himself; 01-02) there is no "obstacle" to report: an eaten food NAME gets eight bits of its own, a hash of
"NAME eaten" made as every other look is. Nothing says that the two looks belong together, or that one of them feeds him.
Only that look changes: distances, rewards, needs, places, timers and every world draw are today's; the twin draws from a stream of its own.

    python -m experiments.ripe_look brain BRAIN WORLD_SEED DECISIONS OUT.jsonl     a saved brain plays today's room: is the food he sees ready?
    python -m experiments.ripe_look rule today|true|false WORLD_SEED DECISIONS OUT.jsonl     the hand rule (an adult, never a part of him)
    python -m experiments.ripe_look read OUT.jsonl ...

Said before the two looks were played (12-27; a repeat of the OUTSIDER's 19 % and 1.74 x, no verdict): brains 1463, 1464, 1467, 1470, each 4,000
decisions in worlds 20301 and 20302; the hand rule 4,500 decisions in each of worlds 20301-20304, in all three looks. No extension.
"""
from __future__ import annotations

import json
import sys
import time
import types

import numpy as np

MODES = ("true", "false")


class Look:
    """Which floor foods are marked as eaten now. `floor_foods`: the names; `regrow`: name -> seconds a meal takes to come back."""

    def __init__(self, w, floor_foods, regrow, mode, seed):
        if mode not in MODES:
            raise ValueError(f"ripe_look must be one of {MODES}, got {mode!r}")
        if not w.__dict__.get("_paint_kind") and w.__dict__.get("_namebits") is None:
            raise ValueError("ripe_look is built for paint='kind' and paint='namebits' only")
        if w.__dict__.get("_food_sight") is not None:
            raise ValueError("ripe_look is not built beside food_sight_range")
        d = w.drives
        self.w, self.mode, self.regrow = w, mode, dict(regrow)
        self.foods = [n for n in floor_foods if n in d._food]
        self.seen = {n: d.ate_total[n] for n in self.foods}
        self.until = {n: -np.inf for n in self.foods}
        self.rng = np.random.RandomState([seed, 0x21BE])

    def marked(self) -> dict:
        d = self.w.drives
        if self.mode == "true":
            return {n: bool(d.t < d._respawn_at[n]) for n in self.foods}
        for n in self.foods:                         # meals since the last look
            for _ in range(d.ate_total[n] - self.seen[n]):
                m = self.foods[self.rng.randint(len(self.foods))]
                self.until[m] = max(d.t, self.until[m]) + self.regrow[n]
            self.seen[n] = d.ate_total[n]
        return {n: bool(d.t < self.until[n]) for n in self.foods}


def eaten_bits(w, foods) -> dict:
    """name -> (its look full, its look eaten), for the unlabelled rays. Refused if an eaten food would look like anything else in this world."""
    import hashlib
    out = {}
    for n in foods:
        h = hashlib.sha256(f"{n} eaten".encode()).digest()[0]
        out[n] = (w._namebits[int(w.drives._food[n][0])].copy(), np.array([(h >> b) & 1 for b in range(w._namebits.shape[1])], np.float32))
    for i, n in enumerate(foods):
        if (w._namebits == out[n][1]).all(1).any() or any((out[n][1] == out[m][1]).all() for m in foods[:i]):
            raise ValueError(f"{n}, eaten, would look like something else in this world")
    return out


def apply_ripe_look(w, floor_foods, regrow, mode, seed) -> None:
    """Patch one W0 instance. Call after the kind table (or the name bits) is set and every other eye patch."""
    from experiments.fast_sim import KINDS
    look = Look(w, floor_foods, regrow, mode, seed)
    inner = w.observe
    bits = None if w.__dict__.get("_namebits") is None else eaten_bits(w, look.foods)

    def observe(self):
        for n, m in look.marked().items():
            g = int(self.drives._food[n][0])
            if bits is None:
                self._kind_of[g] = KINDS.index("obstacle" if m else "food")
            else:
                self._namebits[g] = bits[n][int(m)]
        return inner()

    w._ripe_look = look
    w.observe = types.MethodType(observe, w)


def regrow_of(je) -> dict:
    from experiments.drives import RESPAWN_S
    k = 1.0 if je.difficulty is None else je.difficulty
    return {n: k * RESPAWN_S[n] for n in je.floor_foods}


def room(seed):
    from experiments.pilot_b2 import PILOT_RULE as R, pilot_world
    return pilot_world("R3-BK1", R["food_floor_only"], R["eye_frame"], R["motor_frame"], R["native_substep"])(seed)


def play(act, new_life, seed, n, mode=None) -> dict:
    env = room(seed)
    je = env.unwrapped
    o, _ = env.reset(seed=seed)
    w, d = je.w, je.w.drives
    if mode:
        apply_ripe_look(w, je.floor_foods, regrow_of(je), mode, seed)
    gid = {int(d._food[f][0]): f for f in je.floor_foods}
    start = sum(d.ate_total[f] for f in je.floor_foods)
    seen = ripe = both = starved = deaths = 0
    ready_marked = ready_plain = 0.0
    ready_foods = 0
    c0 = time.process_time()
    for _ in range(n):
        ready = {f: d.t >= d._respawn_at[f] for f in gid.values()}
        ready_foods += sum(ready.values())
        hit = [(x, gid[int(g)]) for x, g in zip(w._row_dist, w._row_gid) if int(g) in gid and 0 <= x <= 8.0]
        if hit:
            seen += 1
            ripe += ready[min(hit)[1]]
        if mode == "false":
            m = w._ripe_look.marked()
            a, b = [ready[f] for f in m if m[f]], [ready[f] for f in m if not m[f]]
            if a and b:
                both += 1
                ready_marked += np.mean(a)
                ready_plain += np.mean(b)
        o, _, term, trunc, info = env.step(act(np.asarray(o, float)))
        if term or trunc:
            deaths += 1
            starved += info.get("death_cause") == "energy"
            o, _ = env.reset()
            new_life()
    cpu = time.process_time() - c0
    return dict(world=seed, n=n, meals=sum(d.ate_total[f] for f in je.floor_foods) - start, starved=int(starved), deaths=deaths, looks_with_food=seen,
                nearest_ready=int(ripe), foods=len(gid), ready_share=round(ready_foods / n / len(gid), 4), looks_marked_and_not=both,
                ready_if_marked=round(ready_marked / max(both, 1), 4), ready_if_not=round(ready_plain / max(both, 1), 4), per_cpu_s=round(n / cpu, 1))


def read(rows) -> dict:
    out = {}
    B = [r for r in rows if r["who"] == "brain"]
    if B:
        by = {}
        for r in B:
            s, k = by.get(r["brain"], (0, 0))
            by[r["brain"]] = (s + r["looks_with_food"], k + r["nearest_ready"])
        s, k = map(sum, zip(*by.values()))
        out["brains"] = dict(looks_with_food=s, of=sum(r["n"] for r in B), nearest_ready=round(k / s, 3),
                             by_brain={b: round(k / s, 3) for b, (s, k) in sorted(by.items())}, any_food_ready=round(float(np.mean([r["ready_share"] for r in B])), 3))
    R = {(r["mode"], r["world"]): r for r in rows if r["who"] == "rule"}
    worlds = sorted({k[1] for k in R})
    if R:
        for m in ("today", "true", "false"):
            L = [R[m, x] for x in worlds]
            out[m] = dict(meals=sum(r["meals"] for r in L), by_world=[r["meals"] for r in L], starved=sum(r["starved"] for r in L),
                          nearest_ready=round(sum(r["nearest_ready"] for r in L) / sum(r["looks_with_food"] for r in L), 3),
                          per_cpu_s=round(float(np.mean([r["per_cpu_s"] for r in L])), 1))
        out["true_over_today"] = round(out["true"]["meals"] / out["today"]["meals"], 3)
        out["false_over_today"] = round(out["false"]["meals"] / out["today"]["meals"], 3)
        L = [R["false", x] for x in worlds]
        k = sum(r["looks_marked_and_not"] for r in L)
        out["twin_ready"] = {q: round(sum(r[q] * r["looks_marked_and_not"] for r in L) / max(k, 1), 3) for q in ("ready_if_marked", "ready_if_not")}
    return out


if __name__ == "__main__":
    cmd, a = (sys.argv[1:2] or [""])[0], sys.argv[2:]
    if cmd == "brain":
        from experiments.hand_over import FILED
        from experiments.hungry_strong import Actor
        b, s, n = map(int, a[:3])
        A = Actor(dict(np.load(f"{FILED}/brains/{b}.npz", allow_pickle=False)), np.random.default_rng([s, b]))
        r = dict(who="brain", brain=b, **play(A.act, lambda: None, s, n))
    elif cmd == "rule":
        from experiments.j24_bins_forager import BinsForager
        s, n = map(int, a[1:3])
        if a[0] not in ("today",) + MODES:
            sys.exit(__doc__)
        F = BinsForager(s)
        r = dict(who="rule", mode=a[0], **play(F.act, F.new_life, s, n, None if a[0] == "today" else a[0]))
    elif cmd == "read":
        print(json.dumps(read([json.loads(x) for p in a for x in open(p)]), indent=1))
        sys.exit()
    else:
        sys.exit(__doc__)
    with open(a[3], "a") as f:
        f.write(json.dumps(r) + "\n")
    print(r)
