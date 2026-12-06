"""T2.01's ROW read, exactly as `docs/research/prereg/t201_mjx.md` (FROZEN 12-05 17:30, `799ea9c0`)
writes it — one command, once, when seeds 0, 1, 2 and the lr-0 twin are home.

    python -m experiments.body.t201_row_read            # the read (refuses a second one)
    python -m experiments.body.t201_row_read --dry DIR  # same arithmetic on another dir, writes nothing

Built 12-05 ahead of the row (J41) so the harvesting slot reads on one command instead of writing
arithmetic against results it can already see. It decides the row's outcome; it does NOT write the
ledger — only `experiments.run T2.01` does, and that spec's implementation still trains the OLD
torch pipeline (INBOX 12-05 19:40).

The frozen terms (t201_mjx.md "Filled for the freeze" table + "Unchanged from the registered spec"):
  files       w1_walker `--t201-epochs K --venue kaggle`: t201_HumanoidWalk_s{0,1,2}_e{K}.kaggle.json,
              twin t201_HumanoidWalk_s0_lr0_e{K}.kaggle.json; K = 4 (E = 127,795,200)
  home        file exists, `w1_walker.check_lines` (row epochs, twin lr 0) finds no VOID clause,
              probe rc 0, and the last EVAL reaches TRUE_STEPS_EXPECTED (else cut short)
  score       a seed's deterministic eval at E = the last eval point of its run
  random      the three row seeds' RANDOM lines pooled (n 384, ddof 1); a seed whose RANDOM is
              missing / RANDOM_ERR -> pooled over the rest; all three missing -> VOID (no baseline).
              The twin's RANDOM line is printed, never pooled.
  bar         sigma = max(std ddof 1 of the 3 seeds' scores, random std);
              PASS iff mean - random mean >= 5 sigma AND every seed > random mean
  control     the lr-0 twin must NOT clear the same bar, else VOID. One twin seed has no seed std,
              so its sigma is the random std — the old `t2_01._control` arithmetic (max(u_std=0, rnd_std)).
Outcomes: PASS · FAIL (twin fails, bar missed) · VOID (twin clears, no random baseline, or a
config/IMPL VOID clause) · INCOMPLETE (a session not home — named, no verdict; not re-bought here).
"""
import argparse
import json
import sys
import time
from pathlib import Path

from experiments.body import w1_walker as W
from experiments.body.t201_pilot_read import _tagged, pool_random, sd1

READ_DIR = Path("/data/jack-logs/body/t201_row")
SRC_DIR = W.OUT             # where the row kernels land (harvest dir); READ_DIR is where the read record goes
K = 4
E = 127_795_200
SIGMA_BAR = 5.0             # registry T2.01, unchanged
ROW = [(s, None) for s in W.ROW_SEEDS]
TWIN = (0, 0.0)


def load(d: Path, seed: int, lr, k: int = K) -> dict:
    name = W.local_name("HumanoidWalk", seed, lr, "kaggle", 1, k)
    s = {"name": name, "seed": seed, "lr": lr, "home": False, "void": [], "why": [],
         "score": None, "last_step": None, "random": None}
    f = d / name
    if not f.exists():
        s["why"].append("file missing")
        return s
    rec = json.loads(f.read_text())
    lines = rec.get("lines") or []
    s["void"] = W.check_lines(lines, "HumanoidWalk", lr, 1, k)
    if (rec.get("probe") or {}).get("rc") != 0:
        s["why"].append("probe rc %r" % (rec.get("probe") or {}).get("rc"))
    curve = {int(e["step"]): float(e["eval/episode_reward"]) for e in _tagged(lines, "EVAL")
             if "eval/episode_reward" in e}
    exp = [l.split()[1] for l in lines if l.startswith("TRUE_STEPS_EXPECTED ")]
    want = int(exp[-1]) if exp else None
    if curve:
        s["last_step"] = max(curve)
        s["score"] = curve[s["last_step"]]
    if want is None:
        s["why"].append("no TRUE_STEPS_EXPECTED line")
    elif s["last_step"] is None or s["last_step"] < want:
        s["why"].append("cut: last eval %r < expected %d" % (s["last_step"], want))
    rnd = _tagged(lines, "RANDOM")
    s["random"] = rnd[-1] if rnd else None
    s["home"] = not s["why"]
    return s


def read(d: Path, k: int = K) -> dict:
    seeds = [load(d, s, lr, k) for s, lr in ROW]
    twin = load(d, *TWIN, k)
    out = {"prereg": "t201_mjx.md", "K": k, "sigma_bar": SIGMA_BAR,
           "seeds": seeds, "twin": twin,
           "lost": {s["name"]: s["why"] for s in seeds + [twin] if not s["home"]}}
    if out["lost"]:
        out["outcome"] = "INCOMPLETE"
        out["why"] = "not home: %s" % sorted(out["lost"])
        return out
    voids = {s["name"]: s["void"] for s in seeds + [twin] if s["void"]}
    rs = [s["random"] for s in seeds if s["random"]]
    out["random"] = pool_random(rs) if rs else None
    out["random_from"] = [s["seed"] for s in seeds if s["random"]]
    if voids:
        out["outcome"], out["why"] = "VOID", "apparatus: %s" % voids
        return out
    if not rs:
        out["outcome"], out["why"] = "VOID", "no RANDOM line in any row seed (no baseline)"
        return out
    rm, rsd = out["random"]["mean"], out["random"]["std"]
    xs = [s["score"] for s in seeds]
    mean, seed_sd = sum(xs) / len(xs), sd1(xs)
    sigma = max(seed_sd, rsd)
    out.update(scores=xs, mean=mean, seed_sd=seed_sd, sigma=sigma, z=(mean - rm) / sigma,
               all_seeds_beat_random=all(x > rm for x in xs))
    out["twin_z"] = (twin["score"] - rm) / rsd
    out["twin_clears"] = out["twin_z"] >= SIGMA_BAR and twin["score"] > rm
    passes = out["z"] >= SIGMA_BAR and out["all_seeds_beat_random"]
    if out["twin_clears"]:
        out["outcome"], out["why"] = "VOID", "the lr-0 twin clears the bar (z %.2f)" % out["twin_z"]
    elif passes:
        out["outcome"] = "PASS"
    else:
        out["outcome"] = "FAIL"
        out["why"] = "z %.2f (bar %.1f), every seed > random: %s" % (out["z"], SIGMA_BAR, out["all_seeds_beat_random"])
    return out


def render(r: dict) -> str:
    L = ["T2.01 ROW READ (K %d) — %s" % (r["K"], r["outcome"])]
    if r.get("why"):
        L.append("  " + r["why"])
    if r.get("random"):
        L.append("  RANDOM pooled n %d mean %.3f std %.3f (seeds %s)" % (
            r["random"]["n"], r["random"]["mean"], r["random"]["std"], r["random_from"]))
    if "z" in r:
        L.append("  seeds %s  mean %.2f  seed sd %.2f  sigma %.2f  z %.2f (bar %.1f)  all > random %s" % (
            " ".join("%.1f" % x for x in r["scores"]), r["mean"], r["seed_sd"], r["sigma"], r["z"],
            r["sigma_bar"], r["all_seeds_beat_random"]))
        t = r["twin"]
        L.append("  twin s0 lr 0: %.2f  z %.2f  clears %s  (its own RANDOM, not pooled: %s)" % (
            t["score"], r["twin_z"], r["twin_clears"], t["random"]))
    for n, why in r["lost"].items():
        L.append("  NOT HOME %s: %s" % (n, "; ".join(why)))
    return "\n".join(L)


def main(argv) -> int:
    ap = argparse.ArgumentParser(prog="t201_row_read")
    ap.add_argument("--dry", type=Path, default=None, help="read DIR's files; write nothing, no once-guard")
    ap.add_argument("--out", type=Path, default=READ_DIR)
    ap.add_argument("--src", type=Path, default=W.OUT, help=argparse.SUPPRESS)   # tests only
    a = ap.parse_args(argv[1:])
    if a.dry is not None:
        print(render(read(a.dry)))
        return 0
    rec = a.out / "read.json"
    if rec.exists():
        print("REFUSED: the row was already read (%s). The read happens once." % rec)
        return 3
    r = read(a.src)
    if r["outcome"] == "INCOMPLETE" and any(w == ["file missing"] for w in r["lost"].values()):
        print("REFUSED: a session is not harvested — still running? Not recorded.\n" + render(r))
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
