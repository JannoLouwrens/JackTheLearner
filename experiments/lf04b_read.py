"""J66: the one reader of LF.04b (prereg/lf04b_living_teaches_b.md). Does living teach him?

early / late = mean life (seconds) of the first / last third of an arm's finished lives in its 1,000,000 decisions.
fires(X, T) <=> late(X) - late(T) >= M and late(X) - early(X) >= M.
  PASS  on every seed fires(L, A) and fires(L, B), and on no seed fires(B, A), fires(N, A), fires(S, A).
  FAIL  otherwise.   VOID  an arm not whole, or the nets are not what the arms are defined to be (`nets_wrong`).
A life cut at the 9,000-decision cap has no known length. Every such doubt goes AGAINST the pass: the learner's counts as
cut and his twin's double; a control fires if it does under ANY of the four ways to count (its own and A's, once or double).
M = max(20, 2 sd sqrt(2/5)), sd = the larger of the pilot's A and B, single lives. No claim life enters it.

    python -m experiments.lf04b_read margin            M from the pilot, once -> margin.json
    python -m experiments.lf04b_read once | wait [--poll 900] [--until EPOCH]
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

from experiments import h1m_read as H
from experiments import j24_chain as jc
from experiments.lf04b_sizing import margin

ROOT = Path(__file__).resolve().parents[1]
PREREG = ROOT / "docs/research/prereg/lf04b_living_teaches_b.md"
BASE = Path("/data/jack-logs/lf04b")
SEEDS, PILOT_SEED, T = (4601, 4602, 4603), 4600, 1_000_000
ARMS = ("L", "A", "B", "N", "S")
RESETS = 19                          # 50k .. 950k
Refused = H.Refused


def whole(rec, arm: str, seed: int) -> bool:
    return bool(rec) and rec.get("pilot_arm") == f"LF4-{arm}" and int(rec.get("seed", -1)) == seed \
        and int(rec.get("T") or 0) == T and jc.s2_cell(rec)["complete"]


def home(files: dict, want: list) -> tuple:
    """-> ({(arm, seed): record}, [files not home], [cells home but not whole])"""
    got, away, bad, pins = {}, [], [], set()
    for f in files:
        if not Path(f).exists():
            away.append(Path(f).name)
            continue
        raw = json.loads(Path(f).read_text())
        pins.add(raw.get("pin"))
        got.update(raw["cells"])
    out = {(a, s): got.get(f"LF4-{a}_s{s}") for a, s in want}
    bad = [f"{a} s{s}" for (a, s), r in out.items() if not whole(r, a, s)]
    return out, away, bad + ([f"{len(pins)} pins"] if len(pins) > 1 else [])


def seconds(rec, cap_weight: float = 1.0) -> np.ndarray:
    return np.array([l["seconds"] * (cap_weight if l["cause"] == "capped" else 1.0)
                     for l in rec["lives"] if l["cause"] != "unfinished"])


def thirds(rec, w: float = 1.0) -> tuple:
    s = seconds(rec, w)
    n = len(s) // 3
    if n < 1:
        raise Refused(f"{rec['pilot_arm']} s{rec['seed']}: fewer than three finished lives")
    return float(s[:n].mean()), float(s[-n:].mean())


def fires(X, twin, M: float, wx: float, wt: float) -> bool:
    early, late = thirds(X, wx)
    return bool(late - thirds(twin, wt)[1] >= M and late - early >= M)


def control_fires(X, twin, M: float) -> bool:
    return any(fires(X, twin, M, wx, wt) for wx in (1.0, 2.0) for wt in (1.0, 2.0))


def nets_wrong(c: dict, s: int) -> list:
    """The arms are what the page says: all five born one net; B and S handed the learner's at every reset; A and N never
    move; B moves only at a reset; the learner moves."""
    from experiments.lf04b import same_net
    m, end, bad = {a: c[(a, s)]["net_marks"] for a in ARMS}, {a: c[(a, s)]["net_end"] for a in ARMS}, []
    for a in ARMS:
        n = RESETS if a in "LBS" else 0
        if [x["resets"] for x in m[a]] != list(range(n + 1)):
            bad.append(f"{a} s{s}: {len(m[a])} marks, {n + 1} owed")
        elif not all(same_net(x, y) for x, y in zip(m["L"], m[a])):
            bad.append(f"{a} s{s}: a net that is not the learner's at birth or just after a reset")
        elif same_net(m[a][-1], end[a]) != (a in "ABN"):
            bad.append(f"{a} s{s}: " + ("moved at lr 0" if a in "ABN" else "never learned"))
    return bad


def judge(c: dict, M: float) -> dict:
    void = [x for s in SEEDS for x in nets_wrong(c, s)]
    per = {}
    for s in SEEDS:
        L, A, B, N, S = (c[(a, s)] for a in ARMS)
        per[s] = {"learner_over_A": fires(L, A, M, 1, 2), "learner_over_B": fires(L, B, M, 1, 2),
                  "control_B": control_fires(B, A, M), "control_noise": control_fires(N, A, M),
                  "control_shuffled": control_fires(S, A, M),
                  "early_late": {a: [round(x, 1) for x in thirds(c[(a, s)])] for a in ARMS},
                  "late_twins_capped_double": {a: round(thirds(c[(a, s)], 2.0)[1], 1) for a in "AB"},
                  "lives": {a: len(seconds(c[(a, s)])) for a in ARMS},
                  "capped": {a: sum(l["cause"] == "capped" for l in c[(a, s)]["lives"]) for a in ARMS}}
    claim = all(p["learner_over_A"] and p["learner_over_B"] for p in per.values())
    control = any(p[k] for p in per.values() for k in p if k.startswith("control_"))
    verdict = "VOID" if void else "PASS" if claim and not control else "FAIL"
    return {"verdict": verdict, "claim": claim, "control_fired": control, "M": M, "void": void, "per_seed": per}


def stamped(prereg: Path, stamp: str) -> bool:
    for line in Path(prereg).read_text().splitlines():
        if line.startswith(stamp):
            return line.startswith(stamp + " FROZEN")
    return False


def _once(f: Path, out: dict) -> dict:
    out["read_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    try:
        with open(f, "x") as fh:
            fh.write(json.dumps(out) + "\n")
    except FileExistsError:
        raise Refused(f"already read once: {f}")
    return out


def read_margin(base: Path = BASE, prereg: Path = PREREG) -> dict:
    if not stamped(prereg, "**STATUS:"):
        raise Refused("the page is not FROZEN")
    c, away, bad = home([base / "chains/lf4p_s1.json"], [(a, PILOT_SEED) for a in "ABN"])
    if away or bad:
        raise Refused(f"pilot not home whole: {away + bad}")
    sd = {a: float(seconds(c[(a, PILOT_SEED)]).std(ddof=1)) for a in "AB"}
    return _once(base / "margin.json", {"M": margin(max(sd.values())), "sd": sd})


def read(base: Path = BASE, prereg: Path = PREREG) -> dict:
    if not stamped(prereg, "**STATUS-CLAIM:"):
        raise Refused("the claim is not stamped FROZEN")
    if (base / "reads.jsonl").exists():
        raise Refused(f"already read once: {base / 'reads.jsonl'}")
    M = json.loads((base / "margin.json").read_text())["M"]
    c, away, bad = home([base / f"chains/lf4_s{u}.json" for u in range(1, 6)], [(a, s) for s in SEEDS for a in ARMS])
    if away:
        raise Refused(f"not home: {away}")
    if bad:                                   # ruling 197's one relaunch comes first; a worker decides, no verdict is spent
        raise Refused(f"home but not whole (one relaunch each, else VOID): {bad}")
    return _once(base / "reads.jsonl", judge(c, M))


def main(a) -> int:
    until = float(a[a.index("--until") + 1]) if "--until" in a else time.time() + 10 * 86400
    poll = float(a[a.index("--poll") + 1]) if "--poll" in a else 900.0
    last = None
    while True:
        try:
            print(json.dumps(read_margin() if a[0] == "margin" else read(), indent=1), flush=True)
            return 0
        except (Refused, FileNotFoundError) as e:
            if str(e) != last:
                last = str(e)
                print(time.strftime("%FT%TZ", time.gmtime()), "NOT READ:", e, flush=True)
            if a[0] != "wait" or "already read once" in last:
                return 2
        if time.time() + poll > until:
            print("GIVE UP: nothing read", flush=True)
            return 1
        time.sleep(poll)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
