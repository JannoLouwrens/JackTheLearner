"""J73 (1): does holding a push cost the hand rule its food? (PUBLISHED_PRIORS section 19, E1; ruling 302). No learner; the hand rule is an adult, never a part of him.

The hand rule (j24_bins_forager.BinsForager) looks and thinks every decision, so its own clocks (25 decisions of wandering, 50 without progress) stay in decisions
lived, but the push it gives is taken only at every H-th decision and kept in between. A new life starts a new hold. H = 1 is the rule as it always was.
Today's room (ripe_look.room), nothing marked.

    python -m experiments.hold_look play H WORLD OUT.jsonl
    python -m experiments.hold_look read OUT.jsonl ...

RULE, fixed 2026-12-28 before any of these lives was lived: H = 1, 2, 4, 8, 16; worlds 20401-20408 (used by nothing before); 4,500 decisions each; no extension.
  K       = the longest of 2 and 4 that keeps >= .80 of H 1's meals (all worlds summed) AND whose starvations, summed, are not above H 1's
  none    -> closed: holding costs him his aim. INBOX, no learner
  TWIN    the page's must-fail arm X is held 16: it stands only if H 16 keeps < .80 here. If it keeps more, X is no control and the page is not frozen by a worker
  beside, deciding nothing: H 8, meals by world, deaths

READ ONCE 12-28 07:27Z: keeps 1.07 / 1.03 / 1.02 / .89 at H 2 / 4 / 8 / 16 of 153 meals, starved 1 in each. K = 4. The TWIN DOES NOT STAND: held 16 he keeps .89.

SECOND LOOK, rule fixed after that read and before any of its lives (12-28): is there a hold that must fail? H = 1, 32, 64; worlds 20411-20418; 4,500 decisions; no extension.
  32 can stand as X iff it keeps < .80 of H 1's meals here (32 = one choice between two trainings, the longest hold the learner can be given as built)
  64 is beside. If 32 keeps more, no hold he can be given is a must-fail arm. Either way the control is the Director's to change, not a worker's (ruling 114)

    python -m experiments.hold_look read2 OUT.jsonl ...
"""
from __future__ import annotations

import json
import sys

HOLDS2, WORLDS2 = (1, 32, 64), tuple(range(20411, 20419))
HOLDS, WORLDS, N, KEEP = (1, 2, 4, 8, 16), tuple(range(20401, 20409)), 4_500, .80


class Held:
    def __init__(self, rule, h):
        self.rule, self.h = rule, int(h)
        self.t, self.push = 0, None

    def act(self, o):
        u = self.rule.act(o)
        if self.t % self.h == 0:
            self.push = u.copy()
        self.t += 1
        return self.push.copy()

    def new_life(self):
        self.rule.new_life()
        self.t = 0


def read(rows) -> dict:
    keys = [(r["hold"], r["world"]) for r in rows]
    if len(keys) != len(set(keys)) or set(keys) != {(h, w) for h in HOLDS for w in WORLDS} or any(r["n"] != N for r in rows):
        raise ValueError("cells missing, doubled or not asked for")
    R = {(r["hold"], r["world"]): r for r in rows}
    S = {h: {k: sum(R[h, w][k] for w in WORLDS) for k in ("meals", "starved", "deaths")} for h in HOLDS}
    for h in HOLDS:
        S[h].update(keeps=round(S[h]["meals"] / S[1]["meals"], 3), by_world=[R[h, w]["meals"] for w in WORLDS])
    ok = [h for h in (2, 4) if S[h]["meals"] >= KEEP * S[1]["meals"] and S[h]["starved"] <= S[1]["starved"]]
    return dict(holds=S, K=max(ok) if ok else None, twin_16_loses=bool(S[16]["meals"] < KEEP * S[1]["meals"]))


def read2(rows) -> dict:
    R = {(r["hold"], r["world"]): r for r in rows}
    if len(rows) != len(R) or set(R) != {(h, w) for h in HOLDS2 for w in WORLDS2} or any(r["n"] != N for r in rows):
        raise ValueError("cells missing, doubled or not asked for")
    S = {h: dict({k: sum(R[h, w][k] for w in WORLDS2) for k in ("meals", "starved")}, by_world=[R[h, w]["meals"] for w in WORLDS2]) for h in HOLDS2}
    return dict(holds=S, keeps={h: round(S[h]["meals"] / S[1]["meals"], 3) for h in HOLDS2[1:]}, X_32_stands=bool(S[32]["meals"] < KEEP * S[1]["meals"]))


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[:1] == ["play"] and len(a) == 4:
        from experiments.j24_bins_forager import BinsForager
        from experiments.ripe_look import play
        h, w = int(a[1]), int(a[2])
        if (h, w) not in {(i, j) for H, W in ((HOLDS, WORLDS), (HOLDS2, WORLDS2)) for i in H for j in W}:
            sys.exit("not asked for")
        F = Held(BinsForager(w), h)
        r = dict(hold=h, **play(F.act, F.new_life, w, N))
        with open(a[3], "a") as f:
            f.write(json.dumps(r) + "\n")
        print(h, w, "done", r["per_cpu_s"], flush=True)
    elif a[:1] in (["read"], ["read2"]):
        print(json.dumps((read if a[0] == "read" else read2)([json.loads(x) for p in a[1:] for x in open(p)]), indent=1))
    else:
        sys.exit(__doc__)
