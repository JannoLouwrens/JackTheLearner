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
# ruling 278: the room judged in lives, then either read that can say a told place is of use
GATE, L7R, ALIVE = (Path("/data/jack-logs") / p for p in ("j70/read.json", "j68/l7r/read.json", "stay_alive/l7r.json"))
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


def late_starved(lives: list) -> float:
    """Starvations per 100k decisions he lived in 150k-300k, booked at the decision the life ended (as stay_alive.starved, over his four worlds)."""
    n, (lo, hi) = W.NUM_ENVS, W.PILOT_LATE
    dead = sum(lo < n * (l["start"] + l["decisions"]) <= hi and l["cause"] == "energy" for l in lives if l.get("train", True))
    return 1e5 * dead / late_lived(lives)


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
    rows, yes, starve = {}, 0, {SEES: 0.0, BLIND: 0.0}
    for s in SEEDS:
        why = {p: w for p in (SEES, BLIND) if (w := fault(recs.get((p, s)), p, s))}
        if why:
            rows[s] = {"not answered": why}
            continue
        see, blind = (probe(recs[(p, s)])["late_rate_per_1k"] for p in (SEES, BLIND))
        ok = see > 0 and see >= TIMES * blind
        yes += ok
        dead = {p: late_starved(recs[(p, s)]["lives"]) for p in (SEES, BLIND)}
        starve = {p: starve[p] + dead[p] for p in dead}
        rows[s] = {"seeing": round(see, 4), "blind": round(blind, 4), "eats by eye": ok,
                   "starved per 100k": {p: round(x, 2) for p, x in dead.items()},
                   "beside: per 1k by 50k": {p: probe(recs[(p, s)])["rate_per_1k_by_50k"] for p in (SEES, BLIND)}}
    lost = sum("not answered" in r for r in rows.values())
    if yes >= NEED and starve[SEES] > starve[BLIND]:          # ruling 273: it can only take a yes away
        says = "NOT SHOWN: he eats more by his eye and starves more often too"
    elif yes >= NEED:
        says = "A EATS HERE BY HIS EYE"
    elif yes + lost >= NEED:
        says = "NOT ANSWERED: the lost pairs could have decided it"
    else:
        says = "NOT SHOWN: A does not eat twice his blind twin on 3 of 4"
    return {"says": f"{says} ({yes} of {len(SEEDS)} pairs)", "pairs": rows,
            "starved per 100k, pairs summed": {p: round(x, 2) for p, x in starve.items()}, "rule": f"seeing >= {TIMES} x blind on >= {NEED} of {len(SEEDS)}"}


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


def told_is_of_use(own: dict, alive: dict) -> bool:
    """J68's sentence, fixed before either read: TOLD PAYS, or R keeps him alive better than both Rx and B with meals not below either."""
    j, eaten = alive["judged"], {a: sum(m[s] for s in m if s not in ("5221", "5222")) for a, m in alive["meals_per_1k"].items()}
    lives = all(j[f"L7-R against {x}"]["keeps_him_alive"] is True and eaten["L7-R"] >= eaten[x] for x in ("L7-Rx", "L7-B"))
    return own["told_pays"] is True or lives


def why_not(prereg: Path = PREREG, gate: Path = GATE, l7r: Path = L7R, alive: Path = ALIVE) -> str | None:
    """The page's launch condition (ruling 278), read from the once-only read records, never from a log."""
    if not frozen(prereg):
        return "the page is not FROZEN"
    for f in (gate, l7r, alive):
        if not Path(f).exists():
            return f"not read yet: {f}"
    g, own, liv = (json.loads(Path(f).read_text()) for f in (gate, l7r, alive))
    if g["says"] != "PASS":
        return "J70's gate did not pass V7"
    if not told_is_of_use(own, liv):
        return "J68: a told place is not of use to the learner"
    return None


def fly(left=quota_left, launch=None, sleep=time.sleep, src: Path = SRC, out: Path = OUT, may=why_not, now=time.time, prereg: Path = PREREG,
        todo=None, reader=None, days: float = 8) -> int:
    """`todo`, `reader`: a_eye.py flies its own lives through this same door; reader None reads this page, reader False reads nothing yet."""
    say = lambda *a: print(time.strftime("%FT%TZ", time.gmtime()), *a, flush=True)
    launch = launch or (lambda p, s: subprocess.run([sys.executable, "-m", "experiments.brain_a.in_world", "kernel", "--pilot", str(s), "--" + p],
                                                    cwd=ROOT, env=dict(os.environ, JACK_NO_FAILOVER="1", PYTHONPATH=str(ROOT))).returncode)
    end = now() + days * 86400
    while (w := may()):
        if not w.startswith("not read yet") or now() > end:
            say("STOP:", w)
            return 1
        sleep(600)
    out.mkdir(parents=True, exist_ok=True)
    for p, s in todo or lives():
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
    if reader is False:
        say("ALL HOME; not read: other lives of the page are still to fly")
        return 0
    print(json.dumps((reader or read)(src, out, prereg), indent=1), flush=True)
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
