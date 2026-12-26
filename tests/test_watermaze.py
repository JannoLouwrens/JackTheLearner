"""The water maze and its one read (prereg/watermaze.md).

    PYTHONPATH=. nice -n 19 /data/venvs/jack-std/bin/python tests/test_watermaze.py
"""
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
torch.set_num_threads(1)
from experiments import s2_mem as sm              # noqa: E402
from experiments import watermaze as W            # noqa: E402
from experiments import watermaze_read as R       # noqa: E402
from experiments.brain_b_mem import BrainBMem     # noqa: E402

TINY = dict(chunk=(16, 4), batch=2)


def test_maze_rules():
    e = W.Maze()
    o, _ = e.reset(options={"theta": 0.0})
    assert list(o) == [0, 0, 0] and np.allclose(e.plat, [.7, 0])
    xs, rs = [], []
    for _ in range(12):
        o, r, _, _, _ = e.step([1, 0])
        xs.append(round(float(o[0]), 2)), rs.append(r)
    assert xs[:6] == [.03, .09, .18, .28, .38, .48]                 # push 0.03, speed capped at 0.1
    assert rs[:10] == [0] * 5 + [1] * 5, rs                          # five steps on it ...
    assert xs[9] == 0 and o[2] == 0                                  # ... and he is back in the middle
    assert xs[10:] == [.03, .09]                                     # from rest
    e.reset(options={"theta": np.pi})
    for _ in range(40):
        e.step([1, 0])
    assert e.p[0] < 1.0                                              # the wall undoes the step
    n, done = 40, False
    while not done:
        _, _, te, done, _ = e.step([0, 0]); n += 1
        assert not te
    assert n == W.EP


def test_hand_walkers_are_the_published_ceiling():
    told, recall, ring = (W.hand(k, 0, 60) for k in ("told", "recall", "ring"))
    assert abs(told - R.PUBLISHED["told"]) < 3, told
    assert recall > 1.8 * ring and recall > R.BAR > ring, (recall, ring)


def test_senses_do_not_name_the_platform():
    a, b = W.Maze(), W.Maze()
    a.reset(options={"theta": 0.}), b.reset(options={"theta": 3.})
    for _ in range(5):
        assert np.array_equal(a.step([.1, .1])[0], b.step([.1, .1])[0])


def test_wiped_has_no_memory_and_mem_has():
    b = BrainBMem(0, sm.mem_cfg(gamma=.99, **TINY), od=3, ad=2)
    T = 6
    pa, r, o = torch.rand(T, 1, 2), torch.rand(T, 1, 1), torch.rand(T, 1, 3)
    o2 = o.clone(); o2[0] += 1                                       # another past, the same present
    last = lambda x: b.actor(pa, r, x, deterministic=True)[0][-1]
    assert not torch.equal(last(o), last(o2))
    whole = last(o)
    with W.wiped():
        assert torch.allclose(last(o), last(o2), atol=1e-7)
        h = tuple(torch.rand(1, 1, 128) for _ in range(1))
        one = lambda s: b.actor(pa[-1:], r[-1:], o[-1:], h=s, deterministic=True)[0]
        assert torch.equal(one(h), one(None))                         # a stored state cannot sneak in
    assert torch.equal(last(o), whole)                                # and the patch is gone afterwards


def _weights(cfg, **k):
    got = {}

    def look(b, n):
        if n % 100 == 0:
            k["see"](b, n)
        got["w"] = [p.detach().clone() for p in b.actor.parameters()]
    sm.run_mem_cell(3, 700, warmup=250, c=cfg, make_env=lambda s: W.Maze(), on_decision=look)
    return got["w"]


def test_looking_does_not_move_training():
    c = sm.mem_cfg(gamma=.99, **TINY)
    a = _weights(c, see=lambda b, n: None)
    b = _weights(c, see=lambda b, n: W.eval_mem(b, n, 2))
    assert all(torch.equal(x, y) for x, y in zip(a, b))
    bad = _weights(c, see=lambda b, n: b.rng.random())                # mutant: a look that draws from him
    assert not all(torch.equal(x, y) for x, y in zip(a, bad))


def test_cell_writes_its_curve_and_its_shape():
    keep = sm.mem_cfg
    try:
        sm.mem_cfg = lambda **o: keep(**{**TINY, **o})
        with tempfile.TemporaryDirectory() as d:
            r = W.cell("mem", 5, 2000, d, carry=False, warmup=300)
            assert r["complete"] and [n for n, _ in r["evals"]] == [1000, 2000]
            kill = sm.run_mem_cell

            def dies(*a, stop_at=None, **k):                          # killed 1,300 steps in, past its carry
                if stop_at is None and not dies.done:
                    dies.done = True
                    kill(*a, stop_at=1300, **dict(k, carry=k["carry"] + "_lost", resume_from=k["carry"]))
                    raise KeyboardInterrupt
                return kill(*a, stop_at=stop_at, **k)
            dies.done, sm.run_mem_cell = False, dies
            go = lambda: W.cell("mem", 5, 2000, d + "/cut", warmup=300, cut=600)
            try:
                go(); raise AssertionError("was not killed")
            except KeyboardInterrupt:
                pass
            finally:
                sm.run_mem_cell = kill
            c = go()
            assert c["evals"] == r["evals"] and c["final_updates"] == r["final_updates"] and c["complete"]
            assert r["cfg"]["gamma"] == .99 and abs(r["final_updates"] - 1700 / 4) <= 1
    finally:
        sm.mem_cfg = keep
    assert {k: W.cfg("mem")[k] for k in ("core", "ratio", "gamma")} == {"core": "gru", "ratio": .25, "gamma": .99}
    assert list(W.cfg("mem")["chunk"]) == R.CFG["chunk"] and W.cfg("mem-g90")["gamma"] == .9


def test_row_2_shape_and_kept_brains():
    """The authors' replay on the race's nets: whole episodes, batch 10, one update a step; each kept brain is the one
    that made the curve; keeping them does not move it; and the wiped arm stays blind to the past."""
    from experiments import watermaze_look as wl
    for a in ("mem-ep", "wiped-ep"):
        c = W.cfg(a)
        assert (c["core"], c["ratio"], c["chunk"], c["batch"], c["gamma"], c["rnn"]) == ("gru", 1.0, None, 10, .99, 128)
    keep_cfg, keep_n = W.cfg, W.KEEP
    try:
        W.cfg = lambda arm: dict(keep_cfg(arm), batch=2, rnn=16)
        with tempfile.TemporaryDirectory() as d:
            W.KEEP = 1000
            r = W.cell("mem-ep", 5, 2000, d + "/a", warmup=1600, cut=1000)
            W.KEEP = 10 ** 9
            r2 = W.cell("mem-ep", 5, 2000, d + "/b", carry=False, warmup=1600)
            assert r["evals"] == r2["evals"] and r["final_updates"] == r2["final_updates"] == 401      # one a step
            assert sorted(p.name for p in Path(d, "a").glob("brain_*")) == ["brain_mem-ep_s5_1000.pt", "brain_mem-ep_s5_2000.pt"]
            new, _, at = wl.brain(Path(d, "a", "brain_mem-ep_s5_2000.pt"), 5)
            envs, o = wl.fresh(W.EVAL_EPS, (5 * 100_000 + 2) * 1000)
            act, a, rr, tot = new(), np.zeros((10, 2), np.float32), np.zeros((10, 1), np.float32), 0.0
            for _ in range(W.EP):
                a, rr, o = wl.step(envs, act(a, rr, o, envs))
                tot += float(rr.sum())
            assert at == 2000 and round(tot / 10, 2) == r["evals"][-1][1]
            seen = []
            enc = W.wiped
            W.wiped = lambda: seen.append(1) or enc()
            try:
                W.cell("wiped-ep", 5, 1000, d + "/c", carry=False, warmup=800)
            finally:
                W.wiped = enc
            assert seen == [1]
    finally:
        W.cfg, W.KEEP = keep_cfg, keep_n


def test_read_row_2():
    """The same rule on two arms; row 1's cells and shape are refused."""
    w = R.ROWS[2]
    assert not set(w["seeds"]) & set(R.SEEDS)
    with tempfile.TemporaryDirectory() as d:
        d = Path(d); ok = d / "ok.md"; ok.write_text("**STATUS: FROZEN x**")

        def put(a, s, x, **k):
            (d / f"wm_{a}_s{s}.json").write_text(json.dumps(dict(rec(a, s, x, cfg=dict(w["cfg"])), **k)))
        for s in w["seeds"]:
            put("mem-ep", s, 60.), put("wiped-ep", s, 25.)
        for bad in (dict(cfg=dict(R.CFG)), dict(cfg=dict(w["cfg"], batch=32)), dict(arm="mem")):
            put("mem-ep", 5108, 60., **bad)
            try:
                R.read(d, ok, row=2); raise AssertionError(bad)
            except R.Refused:
                pass
        put("mem-ep", 5108, 60.)
        r = R.read(d, ok, row=2)
        assert r["says"].startswith("REPRODUCES") and r["wins"] == 5 and r["row"] == 2


def rec(arm, seed, ret, **k):
    return dict(dict(arm=arm, seed=seed, steps=R.STEPS, complete=True, cfg=dict(R.CFG),
                     evals=[[n, ret if n > R.LO else 999.0] for n in range(1000, 200_001, 1000)]), **k)


def test_look_tells_memory_from_habit():
    """The after-read look: a walker who remembers is back in time, one who always leaves the same way is not, and the
    first one with his memory erased is not."""
    from experiments import watermaze_look as wl
    from experiments.watermaze import steer
    n, kept = 200, {}

    def recall(a, r, o, envs):
        for i in range(len(envs)):
            if r[i, 0] and np.any(envs[i].p):            # on it, not just put back in the middle
                kept.setdefault(i, envs[i].plat.copy())      # what his touch told him, kept
        return np.stack([steer(e, kept.get(i, np.zeros(2))) for i, e in enumerate(envs)])

    habit = lambda a, r, o, envs: np.stack([steer(e, np.array([0.7, 0.0])) for e in envs])
    assert wl.led(recall, n=n) == 1.0
    kept.clear()
    assert wl.led(recall, empty=lambda i: kept.pop(i), n=n) == 0.0
    assert wl.led(habit, n=n) < 0.3                          # serves about a seventh of the places
    got = wl.search(habit)
    assert got["found"] < 0.3 and got["steps_to_find"] == 200 and wl.search(wl.told)["found"] == 1.0


def test_read():
    j = lambda m, w=28.0, p=29.0: R.judge({"mem": dict(zip(R.SEEDS, m)), "wiped": dict.fromkeys(R.SEEDS, w),
                                          "plain": dict.fromkeys(R.SEEDS, p)})["says"].split(":")[0]
    assert j([78] * 5) == "REPRODUCES"
    assert j([90, 90, 90, 90, 20]) == "REPRODUCES" and j([99, 99, 99, 20, 20]) == "MISS"
    assert j([50] * 5) == "REMEMBERS, BELOW THE BAND"
    assert j([41] * 5, w=20.) == "MISS"                               # no better than walking the ring
    assert j([60] * 5, w=45.) == "MISS" and j([80] * 5, w=60.) == "VOID" and j([110] * 5) == "VOID"
    with tempfile.TemporaryDirectory() as d:
        d = Path(d); ok, draft = d / "ok.md", d / "draft.md"
        ok.write_text("**STATUS: FROZEN x**"), draft.write_text("**STATUS: DRAFT** FROZEN")

        def put(a, s, **k):
            (d / f"wm_{a}_s{s}.json").write_text(json.dumps(rec(a, s, {"mem": 78., "wiped": 25., "plain": 29.}[a], **k)))
        [put(a, s) for a in ("mem", "wiped", "plain") for s in R.SEEDS]

        def no(word, p=ok):
            try:
                R.read(d, p)
            except R.Refused as e:
                assert word in str(e), e
            else:
                raise AssertionError(word)
        no("not FROZEN", draft)
        put("mem", 5103, complete=False), no("not whole")
        put("mem", 5103, cfg=dict(R.CFG, gamma=.9)), no("frozen shape")
        put("mem", 5103, evals=[[n, 1.] for n in range(1000, 199_001, 1000)]), no("19 of 20")
        put("mem", 5103)
        r = R.read(d, ok)
        assert r["says"].startswith("REPRODUCES") and r["mean"] == {"mem": 78., "wiped": 25., "plain": 29.}
        no("already read")


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f()
            print("ok", k, flush=True)
