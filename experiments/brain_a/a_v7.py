"""ORDERS J69 (prereg/a_pilot_v7.md): brain A in J67's room, each seeing life beside its own blind twin. A pilot: no verdict on brains.

    python -m experiments.brain_a.a_v7 may       may it fly? says why not (page, gate read, L7 read, quota); launches nothing
    python -m experiments.brain_a.a_v7 fly       the eight lives one after another, then the one read; detach it from a clean
                                                 worktree at the frozen pin. A life that is not whole STOPS it: a worker looks.
    python -m experiments.brain_a.a_v7 read [LOST ...]      once; refuses while a life is away, unless it is named as lost
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

from experiments.brain_a import in_world as W
from experiments.brain_a.a_pilot_rate_probe import probe

ROOT = Path(__file__).resolve().parents[2]
PREREG = ROOT / "docs/research/prereg/a_pilot_v7.md"
GATE, L7 = Path("/data/jack-logs/j67/gate/read.json"), Path("/data/jack-logs/j68/l7/read.json")
SRC, OUT = Path(W.OUT), Path("/data/jack-logs/brain_a/a_pilot_v7")
SEEDS, SEES, BLIND = W.V7_SEEDS, "v7", "v7z"
TIMES, NEED, MIN_LATE = 2.0, 3, 100_000
LEFT_H = W.PILOT_EST_H[SEES] + 0.5
KAGGLE = "/data/venvs/kaggle/bin/kaggle"


def lives() -> list:
    """Pair by pair; who goes first alternates, so a week cut short does not lose only blind lives."""
    return [(p, s) for i, s in enumerate(SEEDS) for p in ((SEES, BLIND) if i % 2 == 0 else (BLIND, SEES))]


def late_lived(lives: list) -> float:
    """Decisions he lived in 150k-300k, all four of his worlds together: a whole run says 150,000."""
    n, (lo, hi) = W.NUM_ENVS, W.PILOT_LATE
    return sum(max(0, min(n * (l["start"] + l["decisions"]), hi) - max(n * l["start"], lo)) for l in lives if l.get("train", True)) / n


def fault(r, pilot: str, seed: int) -> str | None:
    """Why this record is not a readable life of the page (None: it is). A life cut by the clock reads if it lived MIN_LATE late decisions."""
    if not r:
        return "missing"
    want = {"seed": seed, "lr0": False, "world": W.PILOTS[pilot]["world"], "preset": "a2off", "total": W.PILOT_N}
    bad = [f"{k} {r.get(k)!r}" for k, v in want.items() if r.get(k) != v]
    if bad:
        return "not this life: " + ", ".join(bad)
    if r.get("rc") != 0 and not r.get("cut"):
        return f"died, rc {r.get('rc')}"
    n = late_lived(r.get("lives") or [])
    return None if n >= MIN_LATE else f"only {n:.0f} late decisions"


def judge(recs: dict) -> dict:
    rows, yes = {}, 0
    for s in SEEDS:
        why = {p: w for p in (SEES, BLIND) if (w := fault(recs.get((p, s)), p, s))}
        if why:
            rows[s] = {"not answered": why}
            continue
        see, blind = (probe(recs[(p, s)])["late_rate_per_1k"] for p in (SEES, BLIND))
        ok = see > 0 and see >= TIMES * blind
        yes += ok
        rows[s] = {"seeing": round(see, 4), "blind": round(blind, 4), "eats by eye": ok,
                   "beside: per 1k by 50k": {p: probe(recs[(p, s)])["rate_per_1k_by_50k"] for p in (SEES, BLIND)}}
    lost = sum("not answered" in r for r in rows.values())
    if yes >= NEED:
        says = "A EATS HERE BY HIS EYE"
    elif yes + lost >= NEED:
        says = "NOT ANSWERED: the lost pairs could have decided it"
    else:
        says = "NOT SHOWN: A does not eat twice his blind twin on 3 of 4"
    return {"says": f"{says} ({yes} of {len(SEEDS)} pairs)", "pairs": rows, "rule": f"seeing >= {TIMES} x blind on >= {NEED} of {len(SEEDS)}"}


def record(pilot: str, seed: int, src: Path = SRC):
    f = src / (W.pilot_name(seed, False, pilot) + ".json")
    return json.loads(f.read_text()) if f.exists() else None


def frozen(prereg: Path = PREREG) -> bool:
    for line in Path(prereg).read_text().splitlines():
        if line.startswith("**STATUS:"):
            return line.startswith("**STATUS: FROZEN")
    return False


def quota_left() -> float | None:
    """GPU hours left in the week by Kaggle's own count; None when it cannot be read (then nothing flies)."""
    p = subprocess.run([KAGGLE, "quota"], capture_output=True, text=True)
    for x in (ln.split() for ln in p.stdout.splitlines()):
        if len(x) > 2 and x[0] == "GPU":
            return float(x[2].rstrip("h"))
    return None


def why_not(prereg: Path = PREREG, gate: Path = GATE, l7: Path = L7) -> str | None:
    """The page's launch condition, read from the two once-only read records, never from a log."""
    if not frozen(prereg):
        return "the page is not FROZEN"
    for f in (gate, l7):
        if not Path(f).exists():
            return f"not read yet: {f}"
    g, l = json.loads(Path(gate).read_text()), json.loads(Path(l7).read_text())
    if g["venues"] != ["V7"] or g["gate_broken"] is not False:
        return "J67's gate does not name V7"
    if not (l["eats"] is True or l["told_pays"] is True):
        return "L7: B neither eats here nor uses a place it is told"
    return None


def fly(left=quota_left, launch=None, sleep=time.sleep, src: Path = SRC, out: Path = OUT, may=why_not, now=time.time, prereg: Path = PREREG) -> int:
    say = lambda *a: print(time.strftime("%FT%TZ", time.gmtime()), *a, flush=True)
    launch = launch or (lambda p, s: subprocess.run([sys.executable, "-m", "experiments.brain_a.in_world", "kernel", "--pilot", str(s), "--" + p],
                                                    cwd=ROOT, env=dict(os.environ, JACK_NO_FAILOVER="1", PYTHONPATH=str(ROOT))).returncode)
    end = now() + 8 * 86400
    while (w := may()):
        if not w.startswith("not read yet") or now() > end:
            say("STOP:", w)
            return 1
        sleep(600)
    out.mkdir(parents=True, exist_ok=True)
    for p, s in lives():
        name = W.pilot_name(s, False, p)
        if (r := record(p, s, src)) is None:
            tried = out / (name + ".tried")
            if tried.exists():
                say(f"STOP: {name} was launched before and is not home; look on Kaggle, never fly it twice")
                return 1
            while (h := left()) is None or h < LEFT_H:
                if now() > end:
                    say("STOP: the week never had the hours")
                    return 1
                sleep(900)
            tried.write_text(time.strftime("%FT%TZ", time.gmtime()))
            say(f"{name}: {h} h left, launching")
            rc = launch(p, s)
            r = record(p, s, src)
            say(f"{name}: launcher rc {rc}")
        if (w := fault(r, p, s)):
            say(f"STOP: {name}: {w}")
            return 1
        say(f"{name} home")
    print(json.dumps(read(src, out, prereg), indent=1), flush=True)
    return 0


def read(src: Path = SRC, out: Path = OUT, prereg: Path = PREREG, lost=()) -> dict:
    if not frozen(prereg):
        raise SystemExit("REFUSED: the page is not FROZEN")
    once = out / "read.json"
    if once.exists():
        raise SystemExit(f"REFUSED: already read once: {once}")
    recs = {(p, s): record(p, s, src) for p, s in lives()}
    away = [n for (p, s), x in recs.items() if x is None and (n := W.pilot_name(s, False, p)) not in lost]
    if away or not any(recs.values()):
        raise SystemExit(f"REFUSED: not home: {away}. Name a life that is LOST after `read`; the read happens once")
    res = dict(judge(recs), read_at=time.strftime("%FT%TZ", time.gmtime()))
    out.mkdir(parents=True, exist_ok=True)
    with open(once, "x") as h:
        h.write(json.dumps(res, indent=1) + "\n")
    return res


def main(a) -> int:
    if a[:1] == ["may"]:
        print(why_not() or "it may fly", "| GPU hours left:", quota_left(), "| a life needs", LEFT_H)
        return 0
    if a[:1] == ["fly"]:
        return fly()
    if a[:1] == ["read"]:
        print(json.dumps(read(lost=a[1:]), indent=1))
        return 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
