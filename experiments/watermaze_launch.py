"""The water-maze row on Kaggle CPU (prereg/watermaze.md): one kernel a seed, its three arms side by side.

    python -m experiments.watermaze_launch job --seed 5101 --pin SHA      # print the body, submit nothing
    python -m experiments.watermaze_launch chain --pin SHA                # all five seeds, then the ONE read
    ... --row 2                                                           # prereg/watermaze2.md: a timing kernel first

A kernel stops its cells at WALL_S; mem and wiped keep a carry every CUT steps (a carry does not move the
curve: tests/test_watermaze.py), so the next kernel of that seed mounts this one's output and goes on. A cell
that ERRORS gets one relaunch, same seed (the prereg's rule), then the seed is lost and nothing is read.
The chain takes a seat only while fewer than SEATS Kaggle CPU chains are alive, its own kernels included.
A kernel pushed by a chain that then died is never bought again: its marker stops the seed for a person.
"""
import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
PREREG = "docs/research/prereg/watermaze.md"
SEEDS, ARMS, STEPS, CUT = (5101, 5102, 5103, 5104, 5105), ("mem", "wiped", "plain"), 200_000, 10_000
WALL_S, REMOTE_S, EST_H, MAX_SEGS, SEATS = int(8.5 * 3600), int(9.5 * 3600), 8.5, 3, 5
OUT = Path("/data/jack-logs/watermaze")
SUMMARY = "wm_summary.json"
CHAINS = r"experiments\.cpu_budget wrap detached:.* -m experiments\.(j24_launch|forge\.r1_run) chain"   # seat_queue.sh's
SINGLES = r"^[^ ]*python[^ ]* -m experiments\.(lab_lookback submit|stage2_venue_lives submit) "       # and its one-kernel jobs
NO_SEAT = 75
STOP_H = 120                                               # row 2: kernel-h, the order's stop (J68)
ROW = 1


def use(row: int):
    """Row 2 (prereg/watermaze2.md): two arms, five fresh seeds, up to 3 kernels a seed and one more for its relaunch."""
    global ROW, PREREG, SEEDS, ARMS, OUT, MAX_SEGS
    if row == 2:
        from experiments.watermaze_read import ROWS
        ROW, SEEDS, ARMS, MAX_SEGS = 2, ROWS[2]["seeds"], ROWS[2]["arms"], 4
        PREREG, OUT = "docs/research/prereg/watermaze2.md", Path("/data/jack-logs/watermaze2")
    elif row != 1:
        raise Refused(f"REFUSED: row {row}")


class Refused(SystemExit):
    pass


def name(arm, seed):
    return f"wm_{arm}_s{seed}.json"


# ---- inside the kernel ------------------------------------------------------------------------------------
def run_seed(seed: int, out, resume=None, wall=WALL_S, steps=STEPS, cut=CUT) -> dict:
    """The seed's arms at once; what a mounted kernel left (curves + carries) is copied in first."""
    import shutil
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if resume:
        for arm in ARMS:
            hits = [Path(d) / name(arm, seed) for d, _, f in os.walk(resume) if name(arm, seed) in f]
            if len(hits) > 1:
                raise Refused(f"REFUSED: {len(hits)} curves for {arm} s{seed} are mounted")
            if hits:
                shutil.copy(hits[0], out)
                kept = hits[0].parent / f"carry_{arm}_s{seed}"
                if (kept / "carry.json").is_file():
                    shutil.copytree(kept, out / kept.name)
    whole = lambda a: (out / name(a, seed)).exists() and json.loads((out / name(a, seed)).read_text())["complete"]
    procs, t0, res = {}, time.time(), {}
    for arm in ARMS:
        if not whole(arm):
            procs[arm] = subprocess.Popen(
                [sys.executable, "-m", "experiments.watermaze", "cell", arm, str(seed), str(steps), str(out), str(cut)],
                cwd=REPO, stdout=subprocess.DEVNULL, stderr=open(out / f"err_{arm}.txt", "wb"))
    for arm, p in procs.items():
        try:
            rc = p.wait(max(1, wall - (time.time() - t0)))
        except subprocess.TimeoutExpired:
            p.kill(), p.wait()
            rc = "cut"
        res[arm] = {"rc": rc, "stderr": (out / f"err_{arm}.txt").read_text(errors="replace")[-800:] if rc else ""}
    for arm in ARMS:
        res.setdefault(arm, {"rc": 0, "stderr": ""})["whole"] = whole(arm)
    return res


def run_timing() -> dict:
    """Row 2's cost, its two arms side by side as they will fly. No return is looked at."""
    ps = {a: subprocess.Popen([sys.executable, "-m", "experiments.watermaze", "time", a], cwd=REPO, text=True,
                              stdout=subprocess.PIPE) for a in ARMS}
    return {a: json.loads(p.communicate()[0].strip().splitlines()[-1]) for a, p in ps.items()}


def price(t: dict) -> float:
    """Kernel-h for the row: a seed is its slower arm; each of two cuts repeats up to CUT steps; 0.1 h a kernel to set up."""
    return round(len(SEEDS) * (max(x["est_cpu_h_200k"] for x in t.values()) * (1 + 2 * CUT / STEPS) + 0.3), 1)


_JOB = r"""
import subprocess as _s, sys as _y
_PIN = __PIN__
_g = ["git", "-C", "/tmp/jack"]
if _s.run(_g + ["checkout", "-q", _PIN]).returncode != 0:
    _s.run(_g + ["fetch", "-q", "--depth", "1", "origin", _PIN], check=True)
    _s.run(_g + ["checkout", "-q", _PIN], check=True)
_got = _s.run(_g + ["rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
assert _got == _PIN, ("watermaze pin not checked out", _got, _PIN)
_s.run([_y.executable, "-m", "pip", "install", "-q"] + __PINS__, check=True)
import hashlib, json, os
os.chdir("/tmp/jack"); _y.path.insert(0, "/tmp/jack")
assert hashlib.sha256(open(__PREREG__, "rb").read()).hexdigest() == __SHA__, "prereg moved"
from experiments import watermaze_launch as _L
_L.use(__ROW__)
from experiments.brain_b import versions
_O = os.environ["JACK_OUT"]
if not __SEED__:
    _r = {}
    _d = {"pin": _PIN, "prereg_sha256": __SHA__, "timing": _L.run_timing(), "versions": versions()}
else:
    _r = _L.run_seed(__SEED__, _O, resume=__RESUME__)
    _d = {"seed": __SEED__, "segment": __SEGMENT__, "pin": _PIN, "prereg_sha256": __SHA__, "cells": _r,
          "versions": versions()}
json.dump(_d, open(os.path.join(_O, __SUMMARY__), "w"), indent=1)
print("DONE", {k: v["rc"] for k, v in _r.items()}, flush=True)
"""


def job_body(seed, pin: str, segment: int = 0) -> str:
    from experiments.pilot_b import KERNEL_PINS
    if not re.fullmatch(r"[0-9a-f]{40}", pin):
        raise Refused("REFUSED: --pin must be a full 40-hex sha")
    if (seed not in SEEDS and (seed, ROW) != (None, 2)) or not 0 <= segment < MAX_SEGS:
        raise Refused(f"REFUSED: seed {seed} segment {segment}")
    p = subprocess.run(["git", "-C", str(REPO), "show", f"{pin}:{PREREG}"], capture_output=True)
    if p.returncode or not any(x.startswith("**STATUS: FROZEN") for x in p.stdout.decode().splitlines()):
        raise Refused(f"REFUSED: {PREREG} is not FROZEN at {pin[:10]}")
    for k, v in {"PINS": list(KERNEL_PINS), "PREREG": PREREG, "SHA": hashlib.sha256(p.stdout).hexdigest(),
                 "ROW": ROW, "SEED": seed, "SEGMENT": segment, "RESUME": "/kaggle/input" if segment else None,
                 "SUMMARY": SUMMARY, "PIN": pin}.items():
        body = (body if k != "PINS" else _JOB).replace(f"__{k}__", repr(v))
    return body


# ---- on the box -------------------------------------------------------------------------------------------
def seg_file(seed, segment):
    return OUT / "segments" / f"s{seed}_seg{segment}.json"


def marker(seed, segment):
    return OUT / "segments" / f"s{seed}_seg{segment}.flying"


def state(seed: int):
    """('home'|'lost'|'held', why) or ('next', segment), from what is on disk alone."""
    errors = 0
    for n in range(MAX_SEGS):
        if not seg_file(seed, n).exists():
            return ("held", marker(seed, n).name) if marker(seed, n).exists() else ("next", n)
        cells = json.loads(seg_file(seed, n).read_text())["cells"]
        if all(c["whole"] for c in cells.values()):
            return "home", n
        errors += any(c["rc"] not in (0, "cut") for c in cells.values())
        if errors > 1:
            return "lost", "errored twice"
    return "lost", f"not whole after {MAX_SEGS} kernels"


def kernel(seed: int, pin: str, segment: int, submit_fn=None) -> int:
    if submit_fn is None:
        from experiments.gpu import build_job, submit
        submit_fn = lambda b, **k: submit(build_job(b), **k)  # noqa: E731
    if state(seed) != ("next", segment):
        raise Refused(f"REFUSED: s{seed} is {state(seed)}, not at segment {segment}")
    sources = None
    if segment:
        prev = json.loads(seg_file(seed, segment - 1).read_text())
        if prev["pin"] != pin:
            raise Refused("REFUSED: a seed goes on at the pin it started on")
        sources = [prev["job_id"]]
    body = job_body(seed, pin, segment)
    marker(seed, segment).parent.mkdir(parents=True, exist_ok=True)
    marker(seed, segment).write_text(f"{os.getpid()} {pin}\n")
    try:
        sub = submit_fn(body, prefer="kaggle-cpu", est_hours=EST_H, timeout_s=REMOTE_S, fetch_only=True,
                        fetch=[SUMMARY] + [name(a, seed) for a in ARMS], kernel_sources=sources)
    except RuntimeError as e:                              # the launcher's own guard: nothing was pushed
        marker(seed, segment).unlink()
        print("NOT PUSHED:", str(e)[:300], flush=True)
        return NO_SEAT
    if SUMMARY not in sub.artifacts:
        print(f"s{seed} seg{segment}: no summary came home:", str(sub.message)[-600:], flush=True)
        if "Maximum batch" in str(sub.message):            # Kaggle took nothing
            marker(seed, segment).unlink()
            return NO_SEAT
        return 1                                           # the marker stays: a person looks
    r = dict(json.loads(Path(sub.artifacts[SUMMARY]).read_text()), job_id=sub.job_id, duration_s=sub.duration_s)
    for a in ARMS:
        if name(a, seed) in sub.artifacts:
            (OUT / name(a, seed)).write_bytes(Path(sub.artifacts[name(a, seed)]).read_bytes())
    seg_file(seed, segment).write_text(json.dumps(r, indent=1) + "\n")
    marker(seed, segment).unlink()
    print(f"s{seed} seg{segment} home:", {k: (v["rc"], v["whole"]) for k, v in r["cells"].items()}, flush=True)
    return 0


def others() -> int:
    return sum(len(subprocess.run(["pgrep", "-f", x], capture_output=True, text=True).stdout.split())
               for x in (CHAINS, SINGLES))


def timing(pin: str, submit_fn=None) -> int:
    """Row 2's first kernel. Its cost is written once; a kernel that was pushed and lost is not bought again."""
    if submit_fn is None:
        from experiments.gpu import build_job, submit
        submit_fn = lambda b, **k: submit(build_job(b), **k)  # noqa: E731
    f, m = OUT / "timing.json", OUT / "timing.flying"
    if f.exists() or m.exists():
        raise Refused(f"REFUSED: {(f if f.exists() else m).name} is there already")
    body = job_body(None, pin)
    OUT.mkdir(parents=True, exist_ok=True)
    m.write_text(f"{os.getpid()} {pin}\n")
    try:
        sub = submit_fn(body, prefer="kaggle-cpu", est_hours=1.0, timeout_s=2 * 3600, fetch_only=True, fetch=[SUMMARY])
    except RuntimeError as e:
        m.unlink()
        print("NOT PUSHED:", str(e)[:300], flush=True)
        return NO_SEAT
    if SUMMARY not in sub.artifacts:
        print("timing: no summary came home:", str(sub.message)[-600:], flush=True)
        if "Maximum batch" in str(sub.message):
            m.unlink()
            return NO_SEAT
        return 1
    r = json.loads(Path(sub.artifacts[SUMMARY]).read_text())
    f.write_text(json.dumps(dict(r, job_id=sub.job_id, kernel_h=price(r["timing"])), indent=1) + "\n")
    m.unlink()
    return 0


def timed(pin, sleep, others, poll, run=None) -> str:
    """'' when the row may fly, else why not."""
    run = run or (lambda: subprocess.run([sys.executable, "-m", "experiments.watermaze_launch", "kernel", "--timing",
                                          "--row", "2", "--pin", pin], cwd=REPO).returncode)
    while not (OUT / "timing.json").exists():
        if others() < SEATS:
            rc = run()
            if rc not in (0, NO_SEAT):
                return "the timing kernel did not come home"
            if rc == NO_SEAT:
                sleep(6 * poll)
        else:
            sleep(poll)
    h = json.loads((OUT / "timing.json").read_text())["kernel_h"]
    print("PRICED", h, "kernel-h", flush=True)
    return "" if h <= STOP_H else f"priced at {h} kernel-h, over {STOP_H}"


def chain(pin: str, sleep=time.sleep, spawn=None, others=others, read=None, poll=300, time_run=None) -> str:
    spawn = spawn or (lambda s, n: subprocess.Popen([sys.executable, "-m", "experiments.watermaze_launch", "kernel",
                                                     "--seed", str(s), "--segment", str(n), "--pin", pin,
                                                     "--row", str(ROW)], cwd=REPO))
    job_body(SEEDS[0], pin)                                # refuses a draft before any waiting
    why = timed(pin, sleep, others, poll, time_run) if ROW == 2 else ""
    if why:
        says = f"STOP, nothing flown: {why}"
        print(says, "\nCHAIN DONE", flush=True)
        return says
    fly, hold = {}, 0
    while True:
        for s, p in list(fly.items()):
            if p.poll() is not None:
                del fly[s]
                hold = 6 if p.returncode == NO_SEAT else hold      # no seat after all: half an hour
        at = {s: state(s) for s in SEEDS}
        todo = [s for s in SEEDS if s not in fly and at[s][0] == "next"]
        if not fly and not todo:
            break
        if hold:
            hold -= 1
        elif todo and others() + len(fly) < SEATS:
            s = todo[0]
            print(time.strftime("%FT%TZ", time.gmtime()), "seat", s, at[s], flush=True)
            fly[s] = spawn(s, at[s][1])
        sleep(poll)
    if any(v[0] != "home" for v in at.values()):
        says = f"STOP, a person is needed, nothing read: {at}"
    else:
        from experiments import watermaze_read as R
        says = "READ ONCE " + json.dumps((read or (lambda o: R.read(o, row=ROW)))(OUT))
    print(says, "\nCHAIN DONE", flush=True)
    return says


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["job", "kernel", "chain"])
    p.add_argument("--seed", type=int)
    p.add_argument("--segment", type=int, default=0)
    p.add_argument("--pin", required=True)
    p.add_argument("--row", type=int, default=1)
    p.add_argument("--timing", action="store_true")
    a = p.parse_args()
    use(a.row)
    if a.cmd == "job":
        print(job_body(a.seed, a.pin, a.segment))
    elif a.cmd == "kernel" and a.timing:
        sys.exit(timing(a.pin))
    elif a.cmd == "kernel":
        sys.exit(kernel(a.seed, a.pin, a.segment))
    else:
        chain(a.pin)
