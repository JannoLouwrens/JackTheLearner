"""Read-only probe (J60 (c), 12-22): is a_pilot_h's frozen read length-biased?

The frozen read (`in_world.read_lives`) counts late meals a life over FINISHED lives that start >= 150k
and end <= 300k total decisions. A learner that survives longer leaves its best lives unfinished at the
cut, so they never count. This prints, beside it, the late meal RATE per 1k decisions over ALL training
lives, each life's meals prorated over the decisions that fall in the window, and the share of late-window
meals that the frozen rule drops. It changes no verdict: a_pilot_h was read ONCE and stands as read.

    python -m experiments.brain_a.a_pilot_rate_probe [record.json ...]
"""
import json, sys

N_ENVS = 4
REC = "/data/jack-logs/brain_a/in_world/a_pilot_h_{}.json"


def rate(lives, lo, hi, n=N_ENVS):
    """Meals per 1,000 decisions he lived, all envs together. Until 12-23 this divided by run-wide steps summed over
    the envs, n x the decisions lived, so every A rate printed before then is 4 x too small beside brain B's."""
    meals = dec = 0.0
    for l in lives:
        a, b = n * l["start"], n * (l["start"] + l["decisions"])
        ov = max(0, min(b, hi) - max(a, lo))
        if ov:
            meals += l["meals"] * ov / (b - a)
            dec += ov / n
    return 1000 * meals / dec if dec else None


def probe(rec):
    tr = [l for l in rec["lives"] if l.get("train", True)]
    if not tr:
        raise ValueError("no training lives")
    lo, hi = 150_000, 300_000
    counted = [l for l in tr if l["cause"] not in ("unfinished", "cut")
               and N_ENVS * l["start"] >= lo and N_ENVS * (l["start"] + l["decisions"]) <= hi]
    in_window = sum(l["meals"] * max(0, min(N_ENVS * (l["start"] + l["decisions"]), hi) - max(N_ENVS * l["start"], lo))
                    / (N_ENVS * l["decisions"]) for l in tr)
    return {"frozen_late_meals_a_life": (sum(l["meals"] for l in counted) / len(counted)) if counted else None,
            "late_rate_per_1k": rate(tr, lo, hi),
            "rate_per_1k_by_50k": [rate(tr, k, k + 50_000) for k in range(0, 300_000, 50_000)],
            "unfinished_meals": [l["meals"] for l in tr if l["cause"] == "unfinished"],
            "share_of_late_meals_dropped": 1 - sum(l["meals"] for l in counted) / in_window if in_window else None}


if __name__ == "__main__":
    paths = sys.argv[1:] or [REC.format(s) for s in ("s4103_lr0", "s4103", "s4104")]
    out = {p: probe(json.load(open(p))) for p in paths}
    print(json.dumps(out, indent=1))
