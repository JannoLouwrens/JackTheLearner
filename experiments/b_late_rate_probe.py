"""Read-only probe (J63 (1), 12-22): does S1's late rule drop B's late meals the way it dropped A's?

S1 (`j24_chain.s2_cell`, frozen) counts late meals a life over FINISHED lives STARTING >= late_from
(500k on S2's 1M runs, 150k on e2c's 300k runs). B steps one env, so only the run's LAST life is
unfinished, plus the life straddling late_from is left out. A (4 envs) lost 85 % of 4103's late meals
to the same rule (`brain_a.a_pilot_rate_probe`). This prints, per record, the share of late-window
meals the rule drops (every life prorated over the decisions that fall in [late_from, T)) and the late
meals per 1k decisions beside the frozen late meals a life. It changes no verdict.

    python -m experiments.b_late_rate_probe            # S2-B 3001-3010, S2-F-blind, e2c H + Z
"""
import glob
import json
import sys

from experiments import j24_chain
from experiments.pilot_b_report import _meals

S2 = "/data/jack-logs/stage2/chains/s2_s*.json"
E2C = "/data/jack-logs/e2c/chains/e2c_s*.json"


def probe(cell: dict) -> dict:
    """One raw chain cell (single env, lives in order). Pure."""
    lives, T = cell["lives"], int(cell["T"])
    lo = j24_chain.E2B_LATE_FROM if cell.get("pilot_arm") in (
        j24_chain.E2B_ONLY + j24_chain.E2CM_ONLY + j24_chain.E4_ONLY) else j24_chain.S2_LATE_FROM
    frozen = j24_chain.s2_cell(cell)
    t, in_window, counted, unfinished = 0, 0.0, 0, 0
    for l in lives:
        a, b = t, t + int(l["decisions"])
        ov = max(0, min(b, T) - max(a, lo))
        if ov:
            in_window += _meals(l) * ov / (b - a)
        if l["cause"] != "unfinished" and a >= lo:
            counted += _meals(l)
        if l["cause"] == "unfinished":
            unfinished += _meals(l)
        t = b
    return {"arm": cell.get("pilot_arm"), "seed": cell.get("seed"), "late_from": lo, "T": T,
            "frozen_late_meals_a_life": frozen.get("late_meals_per_life"),
            "late_lives": frozen.get("late_lives"),
            "late_rate_per_1k": 1000 * in_window / (T - lo) if T > lo else None,
            "unfinished_meals": unfinished,
            "share_dropped": (1 - counted / in_window) if in_window else None}


def cells(paths):
    for p in sorted(paths):
        for c in json.load(open(p))["cells"].values():
            if c.get("lives"):
                yield c


def main(argv):
    pats = argv or [S2, E2C]
    rows = [probe(c) for pat in pats for c in cells(glob.glob(pat))]
    print(f"{'arm':12s} {'seed':>5s} {'from':>7s} {'late/life':>9s} {'n':>4s} {'per1k':>7s} {'unfin':>6s} {'dropped':>8s}")
    for r in rows:
        f = r["frozen_late_meals_a_life"]
        print(f"{r['arm']:12s} {r['seed']:5d} {r['late_from']:7d} {f:9.2f} {r['late_lives'] or 0:4d} "
              f"{r['late_rate_per_1k']:7.3f} {r['unfinished_meals']:6d} {100 * (r['share_dropped'] or 0):7.1f}%")
    return rows


if __name__ == "__main__":
    main(sys.argv[1:])
