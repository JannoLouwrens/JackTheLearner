"""J41's read of the T2.01 step-count pilot, exactly as `docs/research/prereg/t201_pilot.md`
(FROZEN 12-04) writes it — one command, once, when all five sessions are home.

    python -m experiments.body.t201_pilot_read            # the read (refuses a second one)
    python -m experiments.body.t201_pilot_read --dry DIR  # same arithmetic on another dir, writes nothing

For each eval point E >= 88,473,600 on HumanoidWalk (seeds 10, 11, 12, x2):
    z(E) = (3-seed mean(E) - random mean) / max(seed std(E) ddof 1, random std)
random mean/std = the pooled RANDOM lines of the Walk sessions that are home (384 episodes if all).

Outcomes (the prereg's branches):
    JUDGEABLE_AT_E     some E has z >= 7.5 -> T2.01's steps = the smallest such E
    NOT_JUDGEABLE      no E reaches 7.5    -> "PPO-HumanoidWalk is NOT JUDGEABLE at free-compute size"
    INCOMPLETE         < 3 Walk seeds home (lost = missing / VOID / rc != 0 / cut short), or no RANDOM
                       line home at all -> no 3-seed std, no launch
A session is "home" only if its file exists, `w1_walker.check_lines` finds no VOID clause, the probe
returned rc 0, and its last EVAL reaches the run's TRUE_STEPS_EXPECTED (else it was cut). Lost
sessions are named and not re-bought. HumanoidStand 10, 11 are printed beside and decide nothing.
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

from experiments.body import w1_walker as W

READ_DIR = Path("/data/jack-logs/body/t201_pilot")
PUBLISHED_STEPS = 88_473_600
Z_BAR = 7.5                 # 1.5 x T2.01's 5 sigma bar (prereg)
WALK = [("HumanoidWalk", s, 2) for s in (10, 11, 12)]
STAND = [("HumanoidStand", s, 1) for s in (10, 11)]
STAND_PUBLISHED = (625.8, 851.1)
STAND_OURS_S0 = 531.3


def _tagged(lines, tag):
    return [json.loads(l[len(tag) + 1:]) for l in lines if l.startswith(tag + " ")]


def load_session(d: Path, env: str, seed: int, mult: int) -> dict:
    """{'name', 'home': bool, 'why': [...], 'curve': {step: reward}, 'random': {...}|None, 'wall_s'}"""
    name = W.local_name(env, seed, None, "kaggle", mult)
    s = {"name": name, "env": env, "seed": seed, "home": False, "why": [], "curve": {}, "random": None, "wall_s": None}
    f = d / name
    if not f.exists():
        s["why"].append("file missing")
        return s
    rec = json.loads(f.read_text())
    lines = rec.get("lines") or []
    s["why"] += ["VOID: " + v for v in W.check_lines(lines, env, None, mult)]
    probe = rec.get("probe") or {}
    if probe.get("rc") != 0:
        s["why"].append("probe rc %r" % probe.get("rc"))
    evals = _tagged(lines, "EVAL")
    s["curve"] = {int(e["step"]): float(e["eval/episode_reward"]) for e in evals if "eval/episode_reward" in e}
    s["wall_s"] = evals[-1].get("wall_s") if evals else None
    exp = [l.split()[1] for l in lines if l.startswith("TRUE_STEPS_EXPECTED ")]
    want = int(exp[-1]) if exp else None
    last = max(s["curve"]) if s["curve"] else None
    if want is None:
        s["why"].append("no TRUE_STEPS_EXPECTED line")
    elif last is None or last < want:
        s["why"].append("cut: last eval %r < expected %d" % (last, want))
    rnd = _tagged(lines, "RANDOM")
    s["random"] = rnd[-1] if rnd else None
    if env == "HumanoidWalk" and s["random"] is None:
        s["random_err"] = [l[:200] for l in lines if l.startswith("RANDOM_ERR")] or ["no RANDOM line"]
    s["home"] = not s["why"]
    return s


def pool_random(rs):
    """Exact pooled mean and ddof-1 std of the union of episodes, from each (n, mean, std ddof 1)."""
    n = sum(r["n"] for r in rs)
    mean = sum(r["n"] * r["mean"] for r in rs) / n
    ss = sum((r["n"] - 1) * r["std"] ** 2 + r["n"] * (r["mean"] - mean) ** 2 for r in rs)
    return {"n": n, "mean": mean, "std": math.sqrt(ss / (n - 1))}


def sd1(xs):
    m = sum(xs) / len(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1))


def read(d: Path) -> dict:
    walk = [load_session(d, *k) for k in WALK]
    stand = [load_session(d, *k) for k in STAND]
    home = [s for s in walk if s["home"]]
    out = {"prereg": "t201_pilot.md", "z_bar": Z_BAR, "from_step": PUBLISHED_STEPS,
           "lost": {s["name"]: s["why"] for s in walk + stand if not s["home"]},
           "walk_curves": {s["seed"]: s["curve"] for s in walk},
           "stand": [{"seed": s["seed"], "home": s["home"], "final": s["curve"][max(s["curve"])] if s["curve"] else None,
                      "curve": s["curve"], "published_band": STAND_PUBLISHED, "ours_s0": STAND_OURS_S0} for s in stand],
           "wall_s": {s["name"]: s["wall_s"] for s in walk + stand}}
    rs = [s["random"] for s in home if s["random"]]
    out["random"] = pool_random(rs) if rs else None
    out["random_from"] = [s["seed"] for s in home if s["random"]]
    if len(home) < 3 or not rs:
        out["outcome"] = "INCOMPLETE"
        out["why"] = ("%d of 3 Walk seeds home" % len(home)) if len(home) < 3 else "no RANDOM line in any Walk session"
        return out
    common = sorted(set.intersection(*(set(s["curve"]) for s in home)))
    rows = []
    for E in (e for e in common if e >= PUBLISHED_STEPS):
        xs = [s["curve"][E] for s in home]
        m, sd = sum(xs) / 3, sd1(xs)
        den = max(sd, out["random"]["std"])
        rows.append({"E": E, "mean": m, "seed_sd": sd, "den": den, "z": (m - out["random"]["mean"]) / den,
                     "per_seed": xs})
    out["z"] = rows
    hit = [r for r in rows if r["z"] >= Z_BAR]
    if not rows:
        out["outcome"], out["why"] = "INCOMPLETE", "no common eval point >= %d" % PUBLISHED_STEPS
    elif hit:
        out["outcome"], out["steps"] = "JUDGEABLE_AT_E", hit[0]["E"]
    else:
        out["outcome"] = "NOT_JUDGEABLE"
        out["why"] = "PPO-HumanoidWalk is NOT JUDGEABLE at free-compute size (max z %.2f)" % max(r["z"] for r in rows)
    return out


def render(r: dict) -> str:
    L = ["T2.01 PILOT READ — %s" % r["outcome"]]
    if r.get("steps"):
        L.append("  T2.01 steps = %d (smallest E with z >= %.1f)" % (r["steps"], r["z_bar"]))
    if r.get("why"):
        L.append("  " + r["why"])
    if r["random"]:
        L.append("  RANDOM pooled n %d mean %.3f std %.3f (seeds %s)" % (r["random"]["n"], r["random"]["mean"],
                                                                      r["random"]["std"], r["random_from"]))
    for z in r.get("z", []):
        L.append("  E %11d  mean %8.2f  seed sd %7.2f  den %7.2f  z %6.2f  %s" % (
            z["E"], z["mean"], z["seed_sd"], z["den"], z["z"], " ".join("%.1f" % x for x in z["per_seed"])))
    for n, why in r["lost"].items():
        L.append("  LOST %s: %s" % (n, "; ".join(why)))
    for s in r["stand"]:
        L.append("  beside: HumanoidStand s%d home=%s final %s (published %s, ours s0 %.1f)" % (
            s["seed"], s["home"], "%.1f" % s["final"] if s["final"] is not None else "-", s["published_band"], s["ours_s0"]))
    return "\n".join(L)


def main(argv) -> int:
    ap = argparse.ArgumentParser(prog="t201_pilot_read")
    ap.add_argument("--dry", type=Path, default=None, help="read DIR's files; write nothing, no once-guard")
    ap.add_argument("--out", type=Path, default=READ_DIR)
    ap.add_argument("--accept-missing", action="store_true",
                    help="record the read although a file is missing (a session declared lost, not still running)")
    ap.add_argument("--stand-pending", action="store_true",
                    help="record the read while ONLY HumanoidStand files are unharvested (Stand decides nothing); "
                         "they are recorded as `pending`, not lost. Refused if any Walk file is missing.")
    ap.add_argument("--src", type=Path, default=W.OUT, help=argparse.SUPPRESS)   # tests only
    a = ap.parse_args(argv[1:])
    if a.dry is not None:
        r = read(a.dry)
        print(render(r))
        return 0
    rec = a.out / "read.json"
    if rec.exists():
        print("REFUSED: the pilot was already read (%s). The read happens once." % rec)
        return 3
    r = read(a.src)
    missing = [n for n, why in r["lost"].items() if why == ["file missing"]]
    walk_missing = [n for n in missing if "HumanoidWalk" in n]
    if missing and a.stand_pending and not a.accept_missing:
        if walk_missing:
            print("REFUSED: --stand-pending, but Walk session(s) %s are not harvested — they decide the read. "
                  "Not recorded." % walk_missing)
            return 2
        r["pending"] = sorted(missing)
        for n in missing:
            r["lost"].pop(n, None)
    elif missing and not a.accept_missing:
        print("REFUSED: %s not harvested — still running? The read is once, so it waits for all five "
              "(--accept-missing once a session is declared lost). Not recorded.\n%s" % (missing, render(r)))
        return 2
    r["read_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    a.out.mkdir(parents=True, exist_ok=True)
    rec.write_text(json.dumps(r, indent=1))
    (a.out / "read.txt").write_text(render(r) + "\n")
    print(render(r))
    print("WROTE", rec)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
