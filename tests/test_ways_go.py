"""J75: the price gate (plate_job may) and the model-free launch (scripts/ways_go.sh), with planted prices and planted J74 waiters behind the real wrapper.

    PYTHONPATH=. nice -n 19 /data/venvs/jack-std/bin/python tests/test_ways_go.py
"""
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(REPO), str(REPO / "tests")]
from experiments.forge import plate_job as J                             # noqa: E402
import test_plate_job as Q                                               # noqa: E402

OLD_PIN = "22b4102436dc2315985aa1558ad61d28b77ec27b"


def timed(hours, broken=None):
    """The timing kernel's file, as in_kernel writes it: B's arms learn on 15,000 of 20,000 decisions, A on all."""
    p, cells = J.plan("ways", "timing"), {}
    for a, s in p["cells"]:
        n = J.due(p["T"])
        r = dict(Q.rec("ways", a, s, T=p["T"]), wall_s=hours * 3600 * p["T"] / J.T * (1 if a == "A" else .75), param_resets_done=None if a == "A" else 0)
        if a in J.WAYS:
            t = [0, n] if a == "A" else [n - 4_480, 4_480]
            r.update(two_ways=J.WAYS[a], turn=128, turns=t)
        cells[f"{a}|{s}"] = dict(r, error="lost") if a == broken else r
    J.home("ways", "timing").parent.mkdir(exist_ok=True)
    J.home("ways", "timing").write_text(json.dumps({"cells": cells}))


def test_price_gate():
    keep, body = J.OUT, J.body
    try:
        with tempfile.TemporaryDirectory(dir=Q.TMP) as d:
            J.OUT, J.body = Path(d), lambda *a: "pass"
            Q.refused(lambda: J.may("ways"), "not priced")
            Q.refused(lambda: J.submit("ways", 1, Q.PIN), "not priced")          # the door itself, not only the script
            timed(7.4)
            assert J.may("ways")["kernel_hours_the_page"] == 148.0
            timed(7.6)                                                            # 152 for the page
            Q.refused(lambda: J.submit("ways", 1, Q.PIN), "too dear")
            timed(5, broken="F")
            Q.refused(lambda: J.may("ways"), "not whole")
            assert J.may("four") == {}
    finally:
        J.OUT, J.body = keep, body


def alive(pid):
    try:
        return open(f"/proc/{pid}/stat").read().rsplit(")", 1)[1].split()[0] != "Z"
    except OSError:
        return False


def go(d, price="0", started=False):
    """ways_go.sh against two planted J74 waiters that wait for a sleeping J73. Returns its run, the launches, and which waiters live."""
    d = Path(d)
    for x in ("ways", "predicts"):
        (d / x).mkdir()
    py, launch = d / "py", d / "launch"
    py.write_text(f'#!/bin/bash\ncase "$*" in *submit*) echo "{{}}" > {d}/ways/plate_timing.json;; *" may ways") echo price; exit {price};; esac\n')
    launch.write_text(f'#!/bin/bash\n[ -e {d}/refused ] || {{ touch {d}/refused; exit 3; }}\nprintf "%s|" "$JACK_WATCHER" "$JACK_DETACHED_EST_S" "${{JACK_CPU_WRAPPED-none}}" "$@" >> {d}/launches; echo >> {d}/launches\n')
    for f in (py, launch):
        f.chmod(0o755)
    front = [subprocess.Popen(["sleep", "300"]) for _ in "12"]
    env = dict(os.environ, JACK_CPU_BUDGET=str(d / "budget.json"), JACK_WATCHER="cpu", JACK_DETACHED_EST_S="0")
    env.pop("JACK_CPU_WRAPPED", None)
    old = []
    for i, w in enumerate(front, 1):
        cmd = f"echo waiting for J73 waiter {w.pid}; tail --pid={w.pid} -f /dev/null; for u in 1; do {d}/none/scripts/plate_wait.sh predicts {OLD_PIN} $u; done"
        old.append(subprocess.Popen([sys.executable, "-m", "experiments.cpu_budget", "wrap", f"detached:wait_{i}.log", "bash", "-c", cmd], cwd=REPO, env=env,
                                    stdout=open(d / "predicts" / f"wait_{i}.log", "w"), start_new_session=True))
    time.sleep(3)
    if started:
        with open(d / "predicts/wait_2.log", "a") as f:
            f.write("11: a seat is free: submitting\n")
    tails = [subprocess.run(["pgrep", "-f", f"^tail --pid={w.pid} "], capture_output=True, text=True).stdout.split() for w in front]
    assert all(tails), "the planted waiters must really wait"
    try:
        head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True).stdout.strip()
        r = subprocess.run(["bash", "scripts/ways_go.sh", head], cwd=REPO, capture_output=True, text=True, timeout=120, env=dict(
            env, JACK_CPU_WRAPPED="mine", PLATE_PY=str(py), PLATE_OUT=str(d), JACK_SEAT_LOCK=f"{d}/lock", JACK_SEATS="99", PLATE_HOLD_S="0", PLATE_POLL_S="0", WAYS_LAUNCH=str(launch),
            WAYS_OLD=" ".join(str(p.pid) for p in old), WAYS_FRONT=" ".join(str(p.pid) for p in front), WAYS_RETRY_S="0", WAYS_TRIES="3"))
        for p in old:
            p.poll()
        living = [alive(p.pid) or any(alive(t) for t in ts) for p, ts in zip(old, tails)]
        assert all(p.poll() is None for p in front), "J73's waiters are never touched"
        f = d / "launches"
        return r, (f.read_text().splitlines() if f.exists() else []), living
    finally:
        for p in front:
            p.kill()
            p.wait()
        for p in old:
            p.terminate()
            p.wait()


def test_it_flies_before_j74():
    with tempfile.TemporaryDirectory(dir=Q.TMP) as d:
        r, sent, living = go(d)
        assert r.returncode == 0 and "FLYING" in r.stdout and living == [False, False] and len(sent) == 2, (r, sent, living)
        for i, x in enumerate(sent, 1):
            assert x.startswith(f"cpu|0|none|{d}/ways/wait_{i}.log|bash|-c|echo waiting for J73 waiter "), x
            assert x.index("plate_wait.sh ways ") < x.index(f"/data/wt/jack-predicts/scripts/plate_wait.sh predicts {OLD_PIN} $u"), x
        assert sent[0].count("for u in 1 2 3 4 5 6 7 8 9 10;") == 2 and sent[1].count("for u in 11 12 13 14 15 16 17 18 19 20;") == 2


def test_too_dear_or_too_late_touches_nothing():
    for how, word in ((dict(price="1"), "price gate refused"), (dict(started=True), "no longer waits")):
        with tempfile.TemporaryDirectory(dir=Q.TMP) as d:
            r, sent, living = go(d, **how)
            assert r.returncode == 1 and word in r.stdout and living == [True, True] and not sent, (r, sent, living)


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f()
            print("ok", k, flush=True)
