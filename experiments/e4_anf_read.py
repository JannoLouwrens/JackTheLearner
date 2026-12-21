"""J61 step 5: the ONE reader for E4 part (a), the known-answer row (ANF-SAC vs dense SAC,
HalfCheetah-v4, 0.98 noise inputs, 1M). Written BEFORE any seed came home.

The rule is the prereg's STATUS-A line (`docs/research/prereg/e4_learned_eye.md`, FROZEN at
pin 88fc1a39, ruling 239), copied here in code, never moved:

  Seeds 3101-3105. Score of an arm on a seed = mean return over the last 10 % of its
  evaluations (5 eps every 5k -> 200 evals at 1M -> the last 20).
  REPRODUCED iff  ANF > dense on >= 4 of 5 paired seeds
             AND  ANF mean over seeds  in [0.75, 1.25] x 9250.4
             AND  dense mean over seeds in [0.75, 1.25] x 6124.3   (2302.06548 App., 1M, 5 seeds).

Refuses (by name, never reads by hand): a seed not home, a record at another pin, a pair that
is not whole (`e4_anf_chain.whole`), an evals series that is not 200 long or not on the 5k
grid, a kernel `score_last10pct` that disagrees with the score recomputed from the evals, or a
second read. A lost seed is never swapped; the read waits for ruling 197's one relaunch.

    python -m experiments.e4_anf_read            # read ONCE, write read.json
    python -m experiments.e4_anf_read --check    # what is home, refusals only, NO scores printed
"""
import json
import sys
import time
from pathlib import Path

from experiments import e4_anf_chain as ch

PIN = "88fc1a399dce596fc9dc3dc5ca45dcbac01ca343"
SEEDS = ch.SEEDS
PUB = {"anf": 9250.4, "dense": 6124.3}
BAND = (0.75, 1.25)
NEED_WINS = 4
EVAL_EVERY = 5_000
N_EVALS = ch.T // EVAL_EVERY                      # 200
LAST_K = max(1, int(round(0.1 * N_EVALS)))        # 20
TOL = 1e-6


class Refused(ValueError):
    pass


def score(cell: dict, where: str) -> float:
    ev = cell.get("evals")
    if not isinstance(ev, list) or len(ev) != N_EVALS:
        raise Refused(f"{where}: evals series has {len(ev) if isinstance(ev, list) else 'no'} "
                      f"points, the frozen grid has {N_EVALS}")
    ts = [e.get("t") for e in ev]
    if ts != [EVAL_EVERY * (i + 1) for i in range(N_EVALS)]:
        raise Refused(f"{where}: evals are not on the 5k grid ending at {ch.T}")
    s = sum(float(e["ret"]) for e in ev[-LAST_K:]) / LAST_K
    k = cell.get("score_last10pct")
    if k is None or abs(float(k) - s) > TOL * max(1.0, abs(s)):
        raise Refused(f"{where}: kernel score_last10pct {k} != recomputed {s}")
    return s


def load(out: Path, pin: str = PIN) -> dict:
    """{seed: {arm: score}} for all five seeds, or Refused naming the first problem."""
    got = {}
    for seed in SEEDS:
        f = out / ch.summary_name(seed)
        if not f.exists():
            raise Refused(f"seed {seed} is not home ({f}); the read waits, no seed is swapped")
        rec = json.loads(f.read_text())
        if rec.get("pin") != pin:
            raise Refused(f"seed {seed}: pin {rec.get('pin')} is not the frozen pin {pin[:12]}")
        raw = rec.get("raw") or {}
        # a leftover seed's pair ran whole on a Kaggle CPU seat (ruling 239): its
        # summary names the venue, and its cells must then be on the cpu backend
        why = ch.whole(raw, backend="cpu" if rec.get("venue") == ch.CPU_VENUE else "gpu")
        if why:
            raise Refused(f"seed {seed} is not whole: {why}")
        got[seed] = {arm: score(raw["cells"][arm], f"seed {seed} {arm}") for arm in ch.tm.ARMS}
    return got


def verdict(scores: dict) -> dict:
    if sorted(scores) != list(SEEDS):
        raise Refused(f"need seeds {SEEDS}, have {sorted(scores)}")
    wins = sum(1 for s in SEEDS if scores[s]["anf"] > scores[s]["dense"])
    mean = {a: sum(scores[s][a] for s in SEEDS) / len(SEEDS) for a in PUB}
    band = {a: [BAND[0] * PUB[a], BAND[1] * PUB[a]] for a in PUB}
    in_band = {a: band[a][0] <= mean[a] <= band[a][1] for a in PUB}
    clauses = {"anf_beats_dense_ge4": wins >= NEED_WINS,
               "anf_mean_in_band": in_band["anf"], "dense_mean_in_band": in_band["dense"]}
    ok = all(clauses.values())
    return {"branch": "REPRODUCES" if ok else "DOES NOT REPRODUCE",
            "failed": [k for k, v in clauses.items() if not v],
            "wins": wins, "mean": mean, "band": band, "ratio_to_published":
            {a: mean[a] / PUB[a] for a in PUB}, "per_seed": {str(s): scores[s] for s in SEEDS},
            "clauses": clauses}


def main(argv) -> int:
    out = Path(argv[argv.index("--out") + 1]) if "--out" in argv else ch.OUT
    rec = out / "read" / "read.json"
    if "--check" in argv:
        for s in SEEDS:
            print(s, "home" if (out / ch.summary_name(s)).exists() else "not home")
        try:
            load(out)
            print("CHECK: all five home and whole - the read may run (scores not printed)")
        except Refused as e:
            print("CHECK REFUSED:", e)
        return 0
    if rec.exists():
        print(f"REFUSED: part (a) was already read ({rec}). The read happens once.")
        return 3
    try:
        v = verdict(load(out))
    except Refused as e:
        print("REFUSED:", e)
        return 2
    v.update(pin=PIN, read_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    rec.parent.mkdir(parents=True, exist_ok=True)
    rec.write_text(json.dumps(v, indent=1) + "\n")
    print(json.dumps(v, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
