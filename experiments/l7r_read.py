"""L7's cleaner pair (prereg/l7_places.md): does brain B use a remembered place it is told, beyond any arrow at all?

Ten seeds x three arms: B plain, R (arrow to the true remembered place, lit only when no food worth walking to is in sight),
Rx (the same arrow, lit alike, at a false place). Number: L7's own, all meals per 1k decisions lived in 150k-300k, prorated.

  places pay  R - Rx summed over seeds beats 95 % of all sign flips (exact, 1024), AND R's sum >= 1.3 x Rx's
  helps him   R - B the same test, AND R's sum >= 1.3 x B's (ruling 270; else R may win only because a false arrow hurts)
  TOLD PAYS <=> both.
Reads once; only a FROZEN page; every cell whole, on one pin.    /data/venvs/jack-std/bin/python -m experiments.l7r_read
"""
import itertools
import json
import os
import sys
import time
from pathlib import Path

from experiments.l7 import FALSE_ARROW, LATE_FROM, TRUE_ARROW, Refused, T, frozen, rate
from experiments.pilot_b2 import L7R_SEEDS as SEEDS, arm_cfg

PREREG = Path(__file__).resolve().parents[1] / "docs/research/prereg/l7_places.md"
BASE = Path("/data/jack-logs/j68/l7r")
ARMS = ("L7-B", "L7-R", "L7-Rx")
P_MAX, RATIO = 0.05, 1.3


def flip_p(d: list) -> float:
    """Share of all sign flips of the paired differences whose sum is at least the one seen."""
    seen = sum(d) - 1e-9
    return sum(sum(s * x for s, x in zip(sg, d)) >= seen for sg in itertools.product((1, -1), repeat=len(d))) / 2 ** len(d)


def fault(r: dict) -> str | None:
    c = arm_cfg(r["pilot_arm"])
    if r.get("error") or r.get("rc", 0) != 0 or r.get("cut") or r.get("T") != T or sum(int(x["decisions"]) for x in r.get("lives") or []) != T:
        return "not whole: " + str(r.get("error"))[-120:]
    told = r.get("told") or {}
    if r.get("room") != c["room"] or told.get("arrow") != c.get("told"):
        return "not this arm's settings"
    if c.get("told") and told["recall"]:
        share = told["recall_true"] / told["recall"]
        if told["sight"] or (share < TRUE_ARROW if c["told"] == "R" else share > FALSE_ARROW):
            return f"the arrow is not its arm's: {share:.2f} true, {told['sight']} at food in sight"
    return None


def load(chains: Path) -> dict:
    want, out, bad, pins = {(a, s) for a in ARMS for s in SEEDS}, {}, [], set()
    for f in sorted(Path(chains).glob("l7r_s*.json")):
        raw = json.loads(f.read_text())
        pins.add(raw.get("pin"))
        for r in raw["cells"].values():
            k = (r.get("pilot_arm"), r.get("seed"))
            why = "unknown or twice" if k not in want or k in out else fault(r)
            if why:
                bad.append(f"{k}: {why}")
            else:
                out[k] = r
    bad += [f"{k} not home" for k in sorted(want - set(out))]
    if bad or len(pins) != 1:
        raise Refused(f"{len(pins)} pins; " + "; ".join(bad[:6]))
    return out


def judge(cells: dict) -> dict:
    v = {a: [rate(cells[(a, s)]["lives"], LATE_FROM, T) for s in SEEDS] for a in ARMS}
    b, r, x = (v[a] for a in ARMS)
    p = {"R over Rx": flip_p([i - j for i, j in zip(r, x)]), "R over B": flip_p([i - j for i, j in zip(r, b)])}
    big = lambda other: sum(r) > 0 and sum(r) >= RATIO * sum(other)
    places, helps = p["R over Rx"] <= P_MAX and big(x), p["R over B"] <= P_MAX and big(b)
    says = ("TOLD PAYS: B uses a remembered place it is told" if places and helps else
            "NOT SHOWN: the true place beats a false one, but not (or not by 1.3 x) no arrow at all" if places else
            "NOT SHOWN: an arrow helps, a true one no more than a false one" if helps else "NOT SHOWN: no gain both sure and of 1.3 x")
    return {"says": says, "told_pays": places and helps, "p": p,
            "seeds_of_10": {"R over Rx": sum(i > j for i, j in zip(r, x)), "R over B": sum(i > j for i, j in zip(r, b))}, "R_over_Rx_summed": round(sum(r) / sum(x), 3) if sum(x) else None,
            "R_over_B_summed": round(sum(r) / sum(b), 3) if sum(b) else None,
            "Rx_over_B_summed": round(sum(x) / sum(b), 3) if sum(b) else None, "late_meals_per_1k": {a: [round(i, 3) for i in v[a]] for a in ARMS},
            "arrow": {f"{a}|{s}": cells[(a, s)]["told"] for a, s in cells if a != "L7-B"}}


def read(base: Path = BASE, prereg: Path = PREREG) -> dict:
    if not frozen(prereg):
        raise Refused(f"{Path(prereg).name} is not FROZEN")
    once = Path(base) / "read.json"
    if once.exists():
        raise Refused(f"already read once: {once}")
    out = dict(judge(load(Path(base) / "chains")), read_at=time.strftime("%FT%TZ", time.gmtime()))
    with os.fdopen(os.open(once, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644), "w") as h:
        h.write(json.dumps(out, indent=1) + "\n")
    return out


if __name__ == "__main__":
    try:
        print(json.dumps(read(), indent=1))
    except Refused as e:
        print("REFUSED:", e)
        sys.exit(2)
