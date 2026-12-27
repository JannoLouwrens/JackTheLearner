"""scripts/turned_rescue.sh through the frozen waiter's real code, with a planted Kaggle. Run: python tests/test_turned_rescue.py (needs /data/wt/r5-turned)."""
import json, os, pathlib, subprocess, tempfile

ROOT = pathlib.Path(__file__).resolve().parents[1]
WT, PIN = "/data/wt/r5-turned", "37b3be81b8c487e1a8a3e902b0ba392d7b531484"
FAKE = r'''#!/bin/bash
# planted python: "submit r5-N" pushes or (JACK_REUSE_KERNEL set) fetches; "read" reads
echo "$* reuse=${JACK_REUSE_KERNEL:-} fix=${PYTHONPATH:-}" >> "$TURNED_OUT/calls"
if [ "$3" = read ]; then echo '{"says": "PLANTED"}'; exit 0; fi
n=${4#r5-}; f=$TURNED_OUT/r5_turned_$n.json
[ -s "$f" ] && { echo "REFUSED already home"; exit 1; }
if [ -z "${JACK_REUSE_KERNEL:-}" ]; then
  echo "kaggle push me/jack-cpu-100$n: rc=0 Kernel version 1 successfully pushed."
  case " $LATE " in *" $n "*) echo "KERNEL FAILED: status=running"; exit 1;; esac
fi
case " $BROKEN " in *" $n "*) cp "$TURNED_OUT/half" "$f";; *) cp "$TURNED_OUT/whole" "$f";; esac
'''


def go(late="", broken="", wait=None, home=(2, 4, 6)):
    os.makedirs("/data/tmp", exist_ok=True)
    with tempfile.TemporaryDirectory(dir="/data/tmp") as d:
        d = pathlib.Path(d)
        cell = dict(rc=0, decisions=500000)
        whole = json.dumps({"cells": {f"T|{i}": cell for i in range(4)}})
        (d / "whole").write_text(whole)
        (d / "half").write_text(json.dumps({"cells": {f"T|{i}": cell for i in range(3)}}))
        for n in home:
            (d / f"r5_turned_{n}.json").write_text(whole)
        fake = d / "fake"
        fake.write_text(FAKE)
        fake.chmod(0o755)
        (d / "j70").write_text("READ ONCE\n")
        env = dict(os.environ, TURNED_OUT=str(d), TURNED_PY=str(fake), TURNED_J70=str(d / "j70"), TURNED_WT=WT, TURNED_POLL_S="1", TURNED_HOLD_S="0",
                   JACK_SEATS="99", JACK_SEAT_LOCK=str(d / "seat"), LATE=late, BROKEN=broken)
        run = lambda *c: subprocess.run(["bash", *c], env=env, cwd=WT, capture_output=True, text=True, timeout=60).stdout
        (d / "wait_r5a.log").write_text(wait or run("scripts/turned_wait.sh", PIN, "r5a"))
        waited = (d / "wait_r5a.log").read_text()
        out = run(str(ROOT / "scripts/turned_rescue.sh"), PIN, "r5a")
        return waited, out, (d / "calls").read_text() if (d / "calls").exists() else "", sorted(p.name for p in d.iterdir())


def test_late_kernel_is_fetched_and_the_rest_fly():
    waited, out, calls, _ = go(late="1")
    assert "STOP: unit 1 did not come home" in waited and "READ ONCE" not in waited      # the fault itself, in the frozen waiter
    assert calls.count("submit r5-1") == 2 and calls.count(f"reuse=jack-cpu-1001 fix={ROOT}/scripts/rescue_path") == 1    # one push, one fetch
    assert calls.count("submit r5-3") == calls.count("submit r5-5") == 1 and calls.count(" read ") == 1 and "READ ONCE" in out


def test_the_fetch_reads_its_own_receipt():
    """The pinned gpu.py takes another job's receipt (unit 4: one 399 s older) and refuses the fetch; MAIN's rule must be the one that runs."""
    code = ("from experiments.gpu import reattach_code_check as f; import os; r = lambda i, ts, s: dict(phase='attempt', backend='kaggle-cpu', attempt_id=i, ts=ts, kernel_sha256=s); "
            "print(f('jack-cpu-1000', 'own', [r('a', 600.0, 'other'), r('b', 1000.3, 'own')])[0], os.environ.get('PYTHONPATH'))")
    run = lambda **e: subprocess.run(["/data/venvs/jack-std/bin/python", "-c", code], cwd=WT, env={**os.environ, **e}, capture_output=True, text=True).stdout.split()
    assert run() == ["mismatch", "None"] and run(PYTHONPATH=str(ROOT / "scripts/rescue_path")) == ["match", "None"]


def test_every_unit_late():
    _, out, calls, _ = go(late="1 3 5")
    assert all(calls.count(f"reuse=jack-cpu-100{n}") == 1 for n in (1, 3, 5)) and calls.count("submit") == 6 and "READ ONCE" in out


def test_a_broken_unit_is_named_and_nothing_is_read():
    _, out, calls, files = go(late="1", broken="1")
    assert "STOP: units 1 need" in out and " read " not in calls and "r5_turned_1.json.partial" in files and "submit r5-5" in calls


def test_a_healthy_waiter_is_left_alone():
    waited, out, calls, _ = go()
    assert "READ ONCE" in waited and "nothing to rescue" in out and calls.count(" read ") == 1


def test_the_other_half_still_out():
    _, out, calls, _ = go(late="1", home=(2,))
    assert "HOME, the other reads" in out and " read " not in calls


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f()
            print("ok", k)
