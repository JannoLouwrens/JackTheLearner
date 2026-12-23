"""LAPTOP_KIT: the runner keeps whole runs, re-runs cut ones, never scores a cut one, and its verdict is
a2_off's. Replays the four A2-off records already on file; no GPU.   PYTHONPATH=. python tests/test_laptop_kit.py"""
import json
import os
import signal
import subprocess
import sys
import tempfile
import time

from experiments.brain_a import a2_off, laptop

SRC = "/data/jack-logs/brain_a/a2off"
REC = {(s, t): json.load(open(f"{SRC}/{a2_off.local_name(s, t)}"))["runs"][0] for s, t in laptop.PLAN}
SIZE = lambda s, t: {"ok": True}  # noqa: E731


def runner(calls, bad=()):
    def run_one(seed, twin, out, device, deadline):
        calls.append((seed, twin))
        return dict(REC[(seed, twin)], cut=(seed, twin) in bad)
    return run_one


# A real freeze: the runner and its child are stopped together for 6 s, as the laptop does for tradelab. The child
# ends its first episodes at once, so awake time projects far under the stop line and frozen time does not.
FROZEN = '''
import sys
from experiments.brain_a import a2_off, laptop
a2_off.RATE_STOP_S = 150                       # 4,000 steps: 3 s awake -> 150 s
out, use = sys.argv[1], sys.argv[2] == "awake"
child = ("import time\\nfor i in range(4): print(f'policy_step=4000, reward_env_{i}=1.0', flush=True)\\ntime.sleep(8)")
c = laptop.AwakeClock(gap=2.0, tick=0.2)
r = a2_off.run_one(30, False, out, "cpu", cmd_prefix=(sys.executable, "-c", child), rate_check_s=2.0,
                   clock=c if use else None)
print("CUT" if r["cut"] else "RAN", round(c.frozen, 1), r["rate"])
'''


def leaping_clock_test():
    """The laptop's wall clock as measured 12-23: every 5.5 s it stands 5.2 s ahead for 0.15 s. Nothing is frozen."""
    t = [0.0]
    def leaping():
        return t[0] + (5.2 if t[0] % 5.5 > 5.35 else 0.0)
    good, bad = (laptop.AwakeClock(tick=1e9, now=n) for n in (lambda: t[0], leaping))
    for _ in range(500):
        t[0] += 1.01
        good._step(), bad._step()
    assert good.frozen == 0 and abs(good.awake - 505) < 1, (good.awake, good.frozen)
    assert bad.frozen > 30, "the planted leap no longer shows the fault this test is for"
    t[0] += 60                                             # a real freeze is still seen
    good._step()
    assert 59 < good.frozen < 62, good.frozen


def frozen_run(d, which):
    p = subprocess.Popen([sys.executable, "-c", FROZEN, d, which], stdout=subprocess.PIPE, text=True,
                         start_new_session=True)
    while not os.path.exists(f"{d}/A2off_s30.log") or not os.path.getsize(f"{d}/A2off_s30.log"):
        time.sleep(0.05)
    os.killpg(p.pid, signal.SIGSTOP)
    time.sleep(6)
    os.killpg(p.pid, signal.SIGCONT)
    return p.communicate(timeout=60)[0].splitlines()[-1]


if __name__ == "__main__":
    lean = subprocess.run([sys.executable, "-c", "import sys\nfrom experiments.brain_a import laptop\n"
                           "assert 'torch' in laptop.apart(laptop.check)\nassert 'torch' not in sys.modules"])
    assert lean.returncode == 0, "the runner holds torch while the learner runs"
    leaping_clock_test()
    for which, want in (("awake", "RAN"), ("wall", "CUT")):                   # the wall clock is the mutant
        with tempfile.TemporaryDirectory(dir="/data/tmp") as d:
            got = frozen_run(d, which)
            print(which, got)
            assert got.startswith(want) and 5 < float(got.split()[1]) < 8, (which, got)
    with tempfile.TemporaryDirectory(dir="/data/tmp") as d:
        calls = []
        v = laptop.a2off(d, runner(calls, bad={(31, False)}), SIZE)            # the lid closes during seed 31
        assert v["verdict"] == "NOT JUDGED" and calls == [(30, True), (30, False), (31, False)], (v, calls)
        calls = []
        v = laptop.a2off(d, runner(calls), SIZE)                              # started again
        assert calls == [(31, False), (32, False)], f"whole runs were re-run or the cut one kept: {calls}"
        assert v["verdict"] == "REPRODUCES" and round(v["mean"], 1) == 851.8, v    # the T4 row's own number
        for s in a2_off.SEEDS:                                                # a learner that never learned
            json.dump(REC[(30, True)], open(os.path.join(d, a2_off.fetch_name(s, False)), "w"))
        assert laptop.a2off(d, runner([]), SIZE)["verdict"] == "MISS BELOW"
        try:
            laptop.a2off(d + "/x", runner([]), lambda s, t: {"ok": False, "measured": {}})
            raise AssertionError("a wrong-size model was run")
        except SystemExit:
            pass
    with tempfile.TemporaryDirectory(dir="/data/tmp") as d:                   # a run that dies leaves no old verdict
        f = os.path.join(d, "RESULT_a2off.json")
        open(f, "w").write('{"verdict": "REPRODUCES"}')
        laptop.apart, laptop.a2off = (lambda fn, *a: {"ok": True}), (lambda out: 1 / 0)
        try:
            laptop.main(["a2off", "--out", d])
            raise AssertionError("the planted crash did not happen")
        except ZeroDivisionError:
            pass
        assert not os.path.exists(f) and os.path.exists(f + ".prev"), "a dead run left the old verdict standing"
    ok = {"rc": 0, "cut": False, "wall_s": 1000.0, "last_step": 20000, "reached_decisions_per_s": 20.0,
          "verdict": {"done": True, "clauses": {}, "decisions_per_s": 20.0}}
    dead = {"rc": 1, "cut": False, "wall_s": 10.3, "last_step": 0,                  # the laptop's first try, 12-23
            "verdict": {"done": False, "clauses": {}, "decisions_per_s": 1941.7}}
    for r, frozen, valid, rate in ((ok, 0.0, True, 20.0), (ok, 40.0, False, 20.0), (dead, 0.0, False, None)):
        v = laptop.timing_answer(r, frozen, [])
        assert (v["timing_valid"], v["decisions_per_s"]) == (valid, rate) and "1941" not in json.dumps(v), v
    from experiments.brain_a import in_world as iw                             # a life here = Kaggle's life
    kw = dict(total=300_000, seed=4105, preset="a2off", world="e2h", life_log="/x")
    a, b = iw.overrides(**kw), iw.overrides(**kw, watch_every=25_000)
    assert [(x, y) for x, y in zip(a, b) if x != y] == [("checkpoint.every=1000000000", "checkpoint.every=25000")]
    assert len(a) == len(b) and "buffer.checkpoint=False" in b, "the watch copy must hold no replay"
    seen = []

    def fake(out, **k):
        seen.append(k)
        os.makedirs(k["life_log"])
        open(k["life_log"] + "/lives_1.jsonl", "w").write('{"start": 0, "decisions": 9, "meals": 1, "cause": "energy"}\n')
        json.dump({"rc": 0, "world": k["world"]}, open(os.path.join(out, k["name"] + ".json"), "w"))
        return {"rc": 0, "cut": False, "last_step": k["total"], "wall_s": 100.0}
    iw.run = fake
    with tempfile.TemporaryDirectory(dir="/data/tmp") as d:
        v = laptop.life(d, 4105, "e2hz")
        rec = json.load(open(d + "/life_e2hz_s4105.json"))
        assert "meals" not in json.dumps(v) and rec["lives"][0]["meals"] == 1 and rec["seed"] == 4105, (v, rec)
        assert (seen[0]["total"], seen[0]["world"], seen[0]["preset"]) == (300_000, "e2hz", "a2off"), seen
        try:
            laptop.life(d, 4105, "e2hz")
            raise AssertionError("the same life was flown twice")
        except SystemExit:
            assert len(seen) == 1
    print("test_laptop_kit: ALL PASS")
