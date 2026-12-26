"""experiments/stay_alive.py on planted lives: the count, the rule's two clauses, and every refusal. python tests/test_stay_alive.py"""
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments import stay_alive as sa

T, LATE = 300_000, 150_000


def life(n, cause="energy", meals=0):
    return dict(decisions=n, cause=cause, floor_meals=meals, apples=0)


def run(late_deaths, meals=0):
    """150k lived capped, then `late_deaths` starvations of 2,000 decisions, the rest one capped life."""
    return [life(LATE, "capped")] + [life(2000, meals=meals)] * late_deaths + [life(T - LATE - 2000 * late_deaths, "capped")]


def refused(f, word):
    try:
        f()
    except sa.Refused as e:
        assert word in str(e), (word, str(e))
        return
    raise AssertionError(f"not refused: {word}")


# the count: a death ON the line is early, other causes and unfinished lives are not starvation, a death at T counts
assert sa.starved([life(LATE), life(10), life(100, "integrity"), life(100, "capped"), life(T - LATE - 210)], LATE, T) == 1e5 * 2 / 150_000
assert abs(sa.meals([life(100_000, meals=10), life(200_000, meals=40)], LATE, T) - 1000 * 30 / 150_000) < 1e-9
# exact sign flips, against the race reader's own
from experiments.l7r_read import flip_p as theirs
for d in ([1, 2, 3], [1, -2, 3, 0, 4], [-1, -1], [0.5] * 8):
    assert abs(sa.flip_p(d) - theirs(d)) < 1e-12, d
# each clause can fail the rule alone
assert sa.pair([5] * 8, [10] * 8)["keeps_him_alive"]
assert not sa.pair([8] * 8, [10] * 8)["keeps_him_alive"]                 # sure, too small
lucky = sa.pair([10] * 7 + [0], [10] * 7 + [80])                         # large, all from one seed
assert lucky["ratio"] < .67 and lucky["p"] > .05 and not lucky["keeps_him_alive"]
assert not sa.pair([10] * 8, [5] * 8)["keeps_him_alive"] and not sa.pair([0] * 8, [0] * 8)["keeps_him_alive"]

with tempfile.TemporaryDirectory() as d:
    d = Path(d)
    chains, own, out = d / "chains", d / "own.json", d / "out"
    chains.mkdir()
    page, draft = d / "p.md", d / "q.md"
    page.write_text("**STATUS: FROZEN x**\n")
    draft.write_text("**STATUS: DRAFT**\nbecomes **STATUS: FROZEN\n")
    spec = dict(sa.READS["l7r"], chains=chains, own=own)
    n = {"L7-B": 30, "L7-R": 10, "L7-Rx": 25}

    def plant(**over):
        for s in spec["seeds"] + spec["beside"]:
            c = {f"{a}_s{s}": dict(pilot_arm=a, seed=s, T=T, rc=0, lives=run(k if s in spec["seeds"] else 40, meals=1)) for a, k in n.items()}
            for a, x in over.items():
                if s == 5223:
                    c[f"{a.replace('_', '-')}_s{s}"].update(x)
            (chains / f"l7r_s{s}.json").write_text(json.dumps({"pin": "a", "cells": c}))
    go = lambda p=page: sa.read("l7r", p, spec, out)
    plant()
    refused(lambda: go(draft), "FROZEN")
    refused(go, "reads first")                                            # never before the race's own read
    own.write_text("{}")
    plant(L7_R=dict(cut=True)); refused(go, "not whole")
    plant(L7_R=dict(lives=run(10)[:-1])); refused(go, "not whole")
    plant()
    f = chains / "l7r_s5224.json"; keep = f.read_text(); f.unlink(); refused(go, "missing")
    f.write_text(keep.replace('"pin": "a"', '"pin": "b"')); refused(go, "2 pins")
    f.write_text(keep); assert not out.exists()                           # no refusal spent the one read
    r = go()
    assert all(x["keeps_him_alive"] and x["seeds_lower"] == 8 for x in r["judged"].values())
    assert r["judged"]["L7-R against L7-B"]["ratio"] == round(10 / 30, 3)
    # the two seeds whose life counts were seen before the freeze never enter the judged sum
    assert r["beside_all_seeds"]["L7-R against L7-B"]["ratio"] == round((80 + 80) / (240 + 80), 3)
    refused(go, "already read once")
assert not set(sa.READS["l7r"]["seeds"]) & set(sa.READS["l7r"]["beside"])
print("test_stay_alive: ok")
