"""J72 (prereg/l7_machine.md, ruling 289): did the machine or the seeds make plain B eat 1.7 x more? A look, no verdict on him.

L7-B at l7r's own commit, ten cells on Kaggle CPU: the laptop's seeds 5201-5205 and the T4's 5221-5225. Number: L7's late meals per 1k.
    /data/venvs/jack-std/bin/python -m experiments.l7_machine read     once, on a FROZEN page, every cell whole
    /data/venvs/jack-std/bin/python -m experiments.l7_machine odds     what the rule says under five made-up truths; opens no CPU cell
    /data/venvs/jack-std/bin/python -m experiments.l7_machine pairs    after the read, decides nothing: how strong is "MACHINE"? adds the blind arm flown on both venues
"""
import itertools
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

from experiments.l7 import LATE_FROM, Refused, T, fault, frozen, rate

ROOT = Path(__file__).resolve().parents[1]
PREREG = ROOT / "docs/research/prereg/l7_machine.md"
BASE = Path("/data/jack-logs/j72")
LAPTOP, T4 = Path("/data/jack-logs/j68/l7/l7.json"), Path("/data/jack-logs/j68/l7r/chains")
OLD, NEW = (5201, 5202, 5203, 5204, 5205), (5221, 5222, 5223, 5224, 5225)
UNITS = ((5201, 5221, 5202), (5222, 5203, 5223), (5204, 5224), (5205, 5225))
CODE = "12211a68ad905056b86d5c4fabd7dfb8a916d568"
RATIO = 1.3


def home() -> dict:
    """{'laptop': {seed: cell}, 't4': {seed: cell}} — the two rows already read."""
    lap = json.loads(LAPTOP.read_text())["cells"]
    t4 = {r["seed"]: r for f in sorted(T4.glob("l7r_s*.json")) for r in json.loads(f.read_text())["cells"].values() if r["pilot_arm"] == "L7-B"}
    return {"laptop": {s: lap[f"L7-B|{s}"] for s in OLD}, "t4": {s: t4[s] for s in t4}}


def load(chains: Path) -> dict:
    out, bad = {}, []
    for f in sorted(Path(chains).glob("l7m_s*.json")):
        raw = json.loads(f.read_text())
        if raw.get("pin") != CODE:
            bad.append(f"{f.name} ran {str(raw.get('pin'))[:8]}")
        for r in raw["cells"].values():
            s = r.get("seed")
            why = "unknown or twice" if s not in OLD + NEW or s in out else fault(r, "L7-B", s)
            if not why and r.get("jax_backend", "cpu") != "cpu":
                why = "not a CPU cell"
            if why:
                bad.append(f"{s}: {why}")
            else:
                out[s] = r
    bad += [f"{s} not home" for s in OLD + NEW if s not in out]
    if bad:
        raise Refused("; ".join(bad[:6]))
    return out


def differs(x, y) -> bool:
    """All five seeds the same way, and the sums by 1.3 x that way."""
    up = all(a > b for a, b in zip(x, y)) and sum(x) >= RATIO * sum(y)
    down = all(a < b for a, b in zip(x, y)) and sum(y) >= RATIO * sum(x)
    return up or down


def judge(cpu_old, laptop, cpu_new, t4) -> str:
    if differs(cpu_old, laptop) or differs(cpu_new, t4):
        return "MACHINE"
    return "SEEDS" if sum(cpu_new) > 0 and sum(cpu_new) >= RATIO * sum(cpu_old) else "CANNOT TELL"


def pair(x, y) -> dict:
    each = [round(a / b, 2) if b else None for a, b in zip(x, y)]
    return {"cpu": [round(a, 3) for a in x], "other": [round(b, 3) for b in y], "summed": round(sum(x) / sum(y), 3) if sum(y) else None,
            "seed_by_seed": each, "range": [min(e for e in each if e is not None), max(e for e in each if e is not None)],
            "cpu_higher_on": sum(a > b for a, b in zip(x, y)), "trips": differs(x, y)}


def read(base: Path = BASE, prereg: Path = PREREG) -> dict:
    from experiments.stay_alive import starved
    if not frozen(prereg):
        raise Refused(f"{Path(prereg).name} is not FROZEN")
    once = Path(base) / "read.json"
    if once.exists():
        raise Refused(f"already read once: {once}")
    cpu, h = load(Path(base) / "chains"), home()
    m = lambda c, seeds: [rate(c[s]["lives"], LATE_FROM, T) for s in seeds]
    d = lambda c, seeds: [round(starved(c[s]["lives"], LATE_FROM, T), 1) for s in seeds]
    co, la, cn, t4 = m(cpu, OLD), m(h["laptop"], OLD), m(cpu, NEW), m(h["t4"], NEW)
    out = {"says": judge(co, la, cn, t4), "old seeds, cpu over laptop": pair(co, la), "new seeds, cpu over T4": pair(cn, t4),
           "new over old, both cpu": round(sum(cn) / sum(co), 3) if sum(co) else None,
           "starved per 100k, beside": {"old cpu": d(cpu, OLD), "old laptop": d(h["laptop"], OLD), "new cpu": d(cpu, NEW), "new T4": d(h["t4"], NEW)},
           "read_at": time.strftime("%FT%TZ", time.gmtime())}
    with os.fdopen(os.open(once, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644), "w") as f:
        f.write(json.dumps(out, indent=1) + "\n")
    return out


def odds(n: int = 20_000) -> dict:
    """The laptop and T4 rows stand as flown; only the ten CPU cells are drawn (with replacement; own = the seed's flown value x exp(N(0, .25)))."""
    g, h = np.random.default_rng(72), home()
    la = np.array([rate(h["laptop"][s]["lives"], LATE_FROM, T) for s in OLD])
    ten = np.array([rate(h["t4"][s]["lives"], LATE_FROM, T) for s in sorted(h["t4"])])
    t4 = ten[:5]
    own = lambda v: v * np.exp(g.normal(0, .25, 5))
    truths = {"a seed keeps its own number on any machine (noise .25)": lambda: (own(la), own(t4)),
              "the seeds differ as groups, not one by one": lambda: (g.choice(la, 5), g.choice(ten, 5)),
              "luck alone: every cell a draw from all fifteen": lambda: tuple(g.choice(np.r_[la, ten], (2, 5))),
              "the laptop feeds him less (CPU = T4)": lambda: tuple(g.choice(ten, (2, 5))),
              "the T4 feeds him more (CPU = laptop)": lambda: tuple(g.choice(la, (2, 5)))}
    out = {}
    for k, draw in truths.items():
        says = [judge(o, la, w, t4) for o, w in (draw() for _ in range(n))]
        out[k] = {v: round(says.count(v) / n, 3) for v in ("MACHINE", "SEEDS", "CANNOT TELL")}
    return out


def shared(x: list, y: list) -> tuple:
    """(lives, decisions) two runs of one seed lived the same before they parted."""
    n = d = 0
    for a, b in zip(x, y):
        if (a["decisions"], a["reward"]) != (b["decisions"], b["reward"]):
            break
        n, d = n + 1, d + a["decisions"]
    return n, d


def flip(d) -> float:
    """Two-sided: how often random signs on these differences sum as far from 0 as they do."""
    d = np.asarray(d, float)
    sums = [abs(sum(s * x for s, x in zip(z, d))) for z in itertools.product((1, -1), repeat=len(d))]
    return sum(v >= abs(d.sum()) - 1e-9 for v in sums) / len(sums)


def pairs(base: Path = BASE) -> dict:
    """Same arm, same seed, two venues: every pair on file. The blind pair is E2B-Z (T4) and E2CM-Z (CPU), one world and one setting."""
    def arm(folder, name):
        return {c["seed"]: c["lives"] for f in sorted(Path(folder).glob("e2*_s*.json")) for c in json.loads(f.read_text())["cells"].values() if c["pilot_arm"] == name}
    cpu, h = load(Path(base) / "chains"), home()
    zt, zc = arm("/data/jack-logs/e2b/chains", "E2B-Z"), arm("/data/jack-logs/e2c/chains", "E2CM-Z")
    rows = {"cpu over laptop": [(s, cpu[s]["lives"], h["laptop"][s]["lives"]) for s in OLD],
            "T4 over cpu": [(s, h["t4"][s]["lives"], cpu[s]["lives"]) for s in NEW] + [(s, zt[s], zc[s]) for s in sorted(zc)]}
    out = {}
    for k, v in rows.items():
        r = [(rate(a, LATE_FROM, T), rate(b, LATE_FROM, T)) for _, a, b in v]
        logs = [np.log(a / b) for a, b in r]
        out[k] = {"seeds": [s for s, *_ in v], "ratio by seed": [round(a / b, 2) for a, b in r], "higher on": sum(a > b for a, b in r),
                  "middle ratio": round(float(np.exp(np.mean(logs))), 2), "p, meals": round(flip([a - b for a, b in r]), 3), "p, log ratio": round(flip(logs), 3),
                  "lives and decisions before parting": [shared(a, b) for _, a, b in v]}
    return out


if __name__ == "__main__":
    try:
        print(json.dumps({"read": read, "odds": odds, "pairs": pairs}[sys.argv[1]](), indent=1))
    except Refused as e:
        print("REFUSED:", e)
        sys.exit(2)
