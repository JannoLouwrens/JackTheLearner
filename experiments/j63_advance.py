"""J63: carries the venue gate from the laptop to its next frozen step, so no slot has to be awake for it.

  1. the V6 gate's exit code is 0 -> bring its one file home, read it ONCE (stage2_venue_v6's own door)
  2. no candidate, or V0 passes -> say so and stop
  3. a candidate -> its repeat (frozen: stage2_venue_v6.md) flies on the laptop at the commit that froze
     stage2_venue_own.md, with those 30 cells beside it; still a draft at the deadline -> the 25 alone
  4. the repeat's exit code is 0 -> bring it home, read venue ONCE, then own ONCE if it flew
Every other end is printed and left to a person: a non-zero exit code, a refused read or launch.
A silent laptop is only waited for and counted out loud (past 6 h the frozen rule sends all 65 cells to
Kaggle; a person does that).

    python -m experiments.j63_advance --deadline 2026-12-22T23:00
"""
import argparse
import calendar
import subprocess
import sys
import time

from experiments import stage2_venue as V
from experiments import stage2_venue_repeat as P
from experiments import stage2_venue_v6 as V6

JOBS, RUNS = "~/jack/jobs", "~/jack/runs/J63"


def say(*a):
    print(time.strftime("%FT%TZ", time.gmtime()), *a, flush=True)


def sh(args, timeout=180):
    """(rc, stdout + stderr); a hang is rc 124."""
    try:
        p = subprocess.run(args, capture_output=True, text=True, timeout=timeout, cwd=V.ROOT)
        return p.returncode, (p.stdout + p.stderr).strip()
    except subprocess.TimeoutExpired:
        return 124, "timed out"


def job_rc(name: str):
    """'0' or another code; None while it runs; 'gone' = not running and no code left (killed, never
    started); 'silent' = the laptop does not answer. Asked in this order, so an ending job is not 'gone'."""
    rc, out = sh(["ssh", "-o", "ConnectTimeout=20", "asus",
                  "export XDG_RUNTIME_DIR=/run/user/$(id -u); L=GONE; "
                  f"systemctl --user is-active -q jack-{name} && L=RUNS; "
                  f"if [ -e {JOBS}/{name}.rc ]; then L=\"RC $(cat {JOBS}/{name}.rc)\"; fi; echo \"$L\""])
    last = out.splitlines()[-1] if out else ""
    if last.startswith("RC "):
        return last[3:].strip()
    return {"RUNS": None, "GONE": "gone"}.get(last, "silent")


def wait_job(name: str, poll: int) -> str:
    silent = 0
    while True:
        r = job_rc(name)
        if r == "silent":
            silent += 1
            if silent % 6 == 1:
                say(f"SILENT: the laptop has not answered {silent} times in a row (one poll = {poll} s)")
        elif r is not None:
            return r
        else:
            silent = 0
        time.sleep(poll)


def fetch(remote: str, local) -> bool:
    local.parent.mkdir(parents=True, exist_ok=True)
    if local.exists():
        return True
    part = local.with_suffix(".part")
    rc, out = sh(["scp", "-q", f"asus:{RUNS}/{remote}", str(part)])
    if rc:
        say("FETCH FAILED", out[-300:])
        return False
    part.rename(local)
    return True


def frozen_pin():
    """The pushed commit that last touched stage2_venue_own.md, iff it says FROZEN there."""
    if sh(["git", "fetch", "-q", "origin"])[0]:
        return None
    rc, sha = sh(["git", "log", "-1", "--format=%H", "origin/main", "--", P.OWN_PREREG])
    if rc or len(sha) != 40:
        return None
    rc, text = sh(["git", "show", f"{sha}:{P.OWN_PREREG}"])
    return sha if rc == 0 and V.frozen(text) else None


def launch(pin: str, world: str, only: str) -> bool:
    dst = "jack/tmp/laptop_repeat.sh"
    rc, text = sh(["git", "show", f"{pin}:scripts/laptop_w0cpu.sh"])
    if rc:
        say("LAUNCH FAILED: no script at", pin)
        return False
    p = subprocess.run(["ssh", "asus", f"cat > ~/{dst}"], input=text + "\n", text=True, capture_output=True, timeout=180)
    if p.returncode:
        say("LAUNCH FAILED", p.stderr[-300:])
        return False
    rc, out = sh(["ssh", "asus", f"~/bin/laprun j63-repeat -- bash ~/{dst} {pin} repeat 2 {world} {only}".strip()])
    say("LAUNCH" if rc == 0 else "LAUNCH FAILED", pin, world, only or "all 55", "|", out[-300:])
    return rc == 0


def go(deadline: float, poll: int = 600) -> int:
    if not (V6.OUT / "read.json").exists():
        rc = wait_job("j63-v6", poll)
        if rc != "0":
            say("STOP: the gate's job ended with", rc)
            return 1
        if not fetch(f"v6_gate/{V6.SUMMARY}", V6.OUT / V6.SUMMARY):
            return 1
        r = V6.read()
        say("GATE READ ONCE"), V.show(r)
        if r["gate_broken"]:
            say("STOP: V0 passes, the gate is broken")
            return 0
    try:
        world = P.candidate(V6.OUT)
    except V.Refused as e:
        say("STOP:", e)
        return 0
    say("CANDIDATE", world)
    if job_rc("j63-repeat") in (None, "0"):
        say("the repeat has already been launched")
    elif not (P.OUT / P.SUMMARY).exists():
        while not (pin := frozen_pin()) and time.time() < deadline:
            time.sleep(min(poll, 300))
        only = "" if pin else "venue"
        if not launch(pin or sh(["git", "rev-parse", "origin/main"])[1], world, only):
            return 1
        time.sleep(5)
    rc = wait_job("j63-repeat", poll)
    if rc != "0":
        say("STOP: the repeat's job ended with", rc)
        return 1
    if not fetch(f"repeat/{P.SUMMARY}", P.OUT / P.SUMMARY):
        return 1
    say("REPEAT READ ONCE", P.read("venue"))
    say("OWN SENSES READ ONCE", P.read("own"))
    return 0


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--deadline", required=True, help="UTC, YYYY-mm-ddTHH:MM")
    a.add_argument("--poll", type=int, default=600)
    a = a.parse_args()
    try:
        sys.exit(go(calendar.timegm(time.strptime(a.deadline, "%Y-%m-%dT%H:%M")), a.poll))
    except V.Refused as e:
        say("REFUSED:", e)
        sys.exit(2)
