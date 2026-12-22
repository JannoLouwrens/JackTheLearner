"""LAPTOP_KIT: the runner keeps whole runs, re-runs cut ones, never scores a cut one, and its verdict is
a2_off's. Replays the four A2-off records already on file; no GPU.   PYTHONPATH=. python tests/test_laptop_kit.py"""
import json
import os
import tempfile

from experiments.brain_a import a2_off, laptop

SRC = "/data/jack-logs/brain_a/a2off"
REC = {(s, t): json.load(open(f"{SRC}/{a2_off.local_name(s, t)}"))["runs"][0] for s, t in laptop.PLAN}
SIZE = lambda s, t: {"ok": True}  # noqa: E731


def runner(calls, bad=()):
    def run_one(seed, twin, out, device, deadline):
        calls.append((seed, twin))
        return dict(REC[(seed, twin)], cut=(seed, twin) in bad)
    return run_one


if __name__ == "__main__":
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
    print("test_laptop_kit: ALL PASS")
