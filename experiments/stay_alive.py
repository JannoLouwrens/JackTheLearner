"""Judge the races by staying alive, beside meals (prereg/stay_alive.md). No life is flown; no other page's verdict is touched.

Number: starvations per 100k decisions lived in the late half (a life that ends for lack of energy, booked at the decision it ended).
  A keeps him alive better than B  <=>  the paired differences B - A, summed over seeds, beat 95 % of all sign flips
                                        AND A's sum <= 0.67 x B's.
    python -m experiments.stay_alive look          the races already read (made after their reads: a look, no verdict)
    python -m experiments.stay_alive odds          what the frozen rule can show, from the looked-at spreads
    python -m experiments.stay_alive read l7r|r4r  once, only after that race's own read is on file, only on a FROZEN page
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PREREG = ROOT / "docs/research/prereg/stay_alive.md"
LOGS = Path("/data/jack-logs")
OUT = LOGS / "stay_alive"
P_MAX, RATIO = 0.05, 0.67
# the prospective reads: chains, the race's own read-once file, arms, late half, T, judged seeds, seeds only shown beside, (better, worse) pairs
READS = {
    "l7r": dict(chains=LOGS / "j68/l7r/chains", own=LOGS / "j68/l7r/read.json", arms=("L7-B", "L7-R", "L7-Rx"), late=150_000, T=300_000,
                seeds=tuple(range(5223, 5231)), beside=(5221, 5222), pairs=(("L7-R", "L7-Rx"), ("L7-R", "L7-B"))),
    "r4r": dict(chains=LOGS / "forge/r4/rerun/chains", own=LOGS / "forge/r4/read_rerun.json", arms=("R4-BK1", "R4-P6"), late=250_000, T=500_000,
                seeds=tuple(range(1481, 1501)), beside=(), pairs=(("R4-P6", "R4-BK1"),)),
}
LOOKS = {   # already read; pairs chosen as the claims those reads made or refused
    "L7": (LOGS / "j68/l7", 150_000, (("L7-BT", "L7-BTx"), ("L7-BT", "L7-B"), ("L7-B", "L7-Z"))),
    "E4 screen": (LOGS / "e4/b/chains", 150_000, (("E4-D", "E4-D-N"), ("E4-G", "E4-G-N"), ("E4-A", "E4-A-N"))),
    "H at 1M": (LOGS / "h1m/chains", 500_000, (("H1M-H", "H1M-Z"),)),
    "forge r3": (LOGS / "forge/r3/chains", 500_000, (("R3-P6", "R3-BK1"), ("R3-C5", "R3-BK1"), ("R3-P2", "R3-BK1"), ("R3-BK1", "R3-BK1-lr0"))),
    "forge r4": (LOGS / "forge/r4/chains", 250_000, (("R4-P6", "R4-BK1"), ("R4-C5", "R4-BK1"), ("R4-K1R", "R4-BK1"), ("R4-BK1", "R4-BK1-lr0"))),
}


class Refused(RuntimeError):
    pass


def starved(lives: list, lo: int, hi: int) -> float:
    """Starvations per 100k decisions in (lo, hi]."""
    t = n = 0
    for x in lives:
        t += int(x["decisions"])
        n += lo < t <= hi and x["cause"] == "energy"
    return 1e5 * n / (hi - lo)


def meals(lives: list, lo: int, hi: int) -> float:
    """All meals per 1k decisions in [lo, hi), each life's spread over its own decisions (as experiments/l7.rate)."""
    t, got = 0, 0.0
    for x in lives:
        n = int(x["decisions"])
        got += (x["floor_meals"] + x["apples"]) * max(0, min(t + n, hi) - max(t, lo)) / max(n, 1)
        t += n
    return 1000 * got / (hi - lo)


def flip_p(d) -> float:
    """Exact share of sign flips of the paired differences whose sum is at least the one seen."""
    d = np.asarray(d, float)
    s = np.zeros(1)
    for x in d:
        s = np.concatenate([s + x, s - x])
    return float((s >= d.sum() - 1e-9).mean())


def pair(better: list, worse: list) -> dict:
    p, sb, sw = flip_p([w - b for b, w in zip(better, worse)]), sum(better), sum(worse)
    return {"p": round(p, 4), "ratio": round(sb / sw, 3) if sw else None, "seeds_lower": sum(b < w for b, w in zip(better, worse)),
            "seeds_higher": sum(b > w for b, w in zip(better, worse)), "keeps_him_alive": bool(sw > 0 and p <= P_MAX and sb <= RATIO * sw)}


def cells(folder: Path, T: int | None = None) -> dict:
    """{(arm, seed): record}; a cell seen twice, broken, cut or short refuses the lot."""
    out, pins = {}, set()
    for f in sorted(Path(folder).glob("*.json")):
        raw = json.loads(f.read_text())
        if "cells" not in raw:
            continue
        pins.add(raw.get("pin"))
        for k, r in raw["cells"].items():
            arm, seed = r.get("pilot_arm") or k.replace("|", "_s").rsplit("_s", 1)[0], r.get("seed")
            if (arm, seed) in out:
                raise Refused(f"{arm} {seed} twice")
            if r.get("error") or r.get("rc", 0) != 0 or r.get("cut") or sum(int(x["decisions"]) for x in r.get("lives") or []) != (T or r.get("T")):
                raise Refused(f"{arm} {seed} not whole")
            out[(arm, seed)] = r
    if T and len(pins) != 1:
        raise Refused(f"{len(pins)} pins")
    return out


def look() -> dict:
    res = {}
    for name, (folder, late, pairs) in LOOKS.items():
        c = cells(folder)
        print(f"\n{name}: starvations per 100k decisions | meals per 1k, late half")
        for a in dict.fromkeys(x for p in pairs for x in p):
            seeds = sorted(s for b, s in c if b == a)
            sv = [starved(c[(a, s)]["lives"], late, c[(a, s)]["T"]) for s in seeds]
            ml = [meals(c[(a, s)]["lives"], late, c[(a, s)]["T"]) for s in seeds]
            res[a] = (sv, ml)
            print(f"  {a:11s} {np.mean(sv):6.1f} | {np.mean(ml):5.2f}   by seed " + " ".join(f"{x:.0f}" for x in sv))
        for a, b in pairs:
            r = pair(res[a][0], res[b][0])
            food = flip_p([x - y for x, y in zip(res[a][1], res[b][1])])
            print(f"  {a} against {b}: starves {r['ratio']} x, p {r['p']}, lower on {r['seeds_lower']}, higher on {r['seeds_higher']}"
                  f"{'  KEEPS HIM ALIVE' if r['keeps_him_alive'] else ''} | meals {sum(res[a][1]) / sum(res[b][1]):.2f} x, p {food:.4f}")
    return res


def odds(n_draws: int = 4000) -> None:
    """Whole seeds drawn with replacement from the looked-at arms, arms independent; a scaled arm is Poisson-thinned, so counts stay counts."""
    rng = np.random.default_rng(1)
    def counts(folder, arm, late, T):
        return np.array([starved(r["lives"], late, T) * (T - late) / 1e5 for (a, _), r in cells(folder).items() if a == arm])
    bt, bx, b = (counts(LOGS / "j68/l7", a, 150_000, 300_000) for a in ("L7-BT", "L7-BTx", "L7-B"))
    p6, k1 = (counts(LOGS / "forge/r4/chains", a, 250_000, 500_000) for a in ("R4-P6", "R4-BK1"))
    def go(x, y, n, k=1.0):
        hit = 0
        for _ in range(n_draws):
            u, v = rng.choice(x, n), rng.choice(y, n)
            hit += pair(list(rng.binomial(u.round().astype(int), k)) if k < 1 else list(u), list(v))["keeps_him_alive"]
        return hit / n_draws
    print(f"l7r, 8 seeds | R like BT against Rx like BTx {go(bt, bx, 8):.3f} | against B {go(bt, b, 8):.3f} | true 0.67 x B {go(b, b, 8, .67):.3f} | no effect {go(b, b, 8):.3f}")
    print(f"r4r, 20 seeds | as round 4 {go(p6, k1, 20):.3f} | true 0.5 x {go(k1, k1, 20, .5):.3f} | true 0.67 x {go(k1, k1, 20, .67):.3f} | no effect {go(k1, k1, 20):.3f}")


def frozen(prereg: Path) -> bool:
    line = next((x for x in Path(prereg).read_text().splitlines() if x.startswith("**STATUS:")), "")
    return line.startswith("**STATUS: FROZEN")


def judge(c: dict, spec: dict) -> dict:
    want = {(a, s) for a in spec["arms"] for s in spec["seeds"] + spec["beside"]}
    if set(c) != want:
        raise Refused(f"missing {sorted(want - set(c))[:4]}, unknown {sorted(set(c) - want)[:4]}")
    v = {a: {s: starved(c[(a, s)]["lives"], spec["late"], spec["T"]) for s in spec["seeds"] + spec["beside"]} for a in spec["arms"]}
    m = {a: {s: round(meals(c[(a, s)]["lives"], spec["late"], spec["T"]), 3) for s in v[a]} for a in spec["arms"]}
    on = lambda seeds: {f"{a} against {b}": pair([v[a][s] for s in seeds], [v[b][s] for s in seeds]) for a, b in spec["pairs"]}
    return {"judged": on(spec["seeds"]), "beside_all_seeds": on(spec["seeds"] + spec["beside"]),
            "starved_per_100k": {a: {s: round(x, 2) for s, x in v[a].items()} for a in v}, "meals_per_1k": m}


def read(name: str, prereg: Path = PREREG, spec: dict | None = None, out: Path = OUT) -> dict:
    spec = spec or READS[name]
    if not frozen(prereg):
        raise Refused("the page is not FROZEN")
    if not Path(spec["own"]).exists():
        raise Refused(f"{name}'s own read is not on file yet ({spec['own']}): it reads first")
    once = Path(out) / f"{name}.json"
    if once.exists():
        raise Refused(f"already read once: {once}")
    res = dict(judge(cells(spec["chains"], spec["T"]), spec), read_at=time.strftime("%FT%TZ", time.gmtime()))
    once.parent.mkdir(parents=True, exist_ok=True)
    with os.fdopen(os.open(once, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644), "w") as h:
        h.write(json.dumps(res, indent=1) + "\n")
    return res


if __name__ == "__main__":
    try:
        cmd = sys.argv[1]
        {"look": look, "odds": odds}[cmd]() if cmd != "read" else print(json.dumps(read(sys.argv[2]), indent=1))
    except Refused as e:
        print("REFUSED:", e)
        sys.exit(2)
