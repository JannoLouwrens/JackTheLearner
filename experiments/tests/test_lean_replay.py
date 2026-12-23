"""LeanReplay is SB3's memory bit for bit: same samples (ring wrapped, deaths, cuts, late-waking numbers), same
after a pickle, and a learning life of brain B with it is the same life. A version that forgets the deaths is caught.

    python -m experiments.tests.test_lean_replay          # seconds
    python -m experiments.tests.test_lean_replay life DIR # + B, blind twin and eye H, cut and carried (20 min, laptop)
"""
import json
import os
import pickle
import subprocess
import sys
import tempfile

import numpy as np
from gymnasium import spaces
from stable_baselines3.common.buffers import ReplayBuffer

from experiments.lean_replay import LeanReplay

W = 107


def feed(bufs, steps, rng, state, wake=10**9):
    for _ in range(steps):
        t = state["t"] = state.get("t", 0) + 1
        nxt = rng.normal(size=W).astype(np.float32)
        nxt[40:100] = 0.0
        if t > wake:
            nxt[70] = rng.normal()          # a number that was always zero wakes up late
        o = state.get("o", np.zeros(W, np.float32))
        done, cut = rng.random() < 0.1, rng.random() < 0.5
        a, r = rng.normal(size=5).astype(np.float32), rng.normal()
        for b in bufs:
            b.add(o[None], nxt[None], a[None], np.array([r]), np.array([done]), [{"TimeLimit.truncated": bool(done and cut)}])
        state["o"] = rng.normal(size=W).astype(np.float32) * (np.arange(W) < 40) if done else nxt


def same(a, b, n=4000):
    out = []
    for x in (a, b):
        np.random.seed(7)
        out.append([t.numpy() for t in x.sample(n) if t is not None] + [np.random.random()])
    return all(np.asarray(p).tobytes() == np.asarray(q).tobytes() for p, q in zip(*out))


def pair(size, cls=LeanReplay):
    sp = spaces.Box(-np.inf, np.inf, (W,), np.float32), spaces.Box(-1, 1, (5,), np.float32)
    return ReplayBuffer(size, *sp, device="cpu"), cls(size, *sp, device="cpu")


def test_same_samples_through_a_wrapped_ring_and_a_pickle():
    for size in (1, 2, 50, 300):
        a, b = pair(size)
        rng, st = np.random.default_rng(size), {}
        for n in (1, 7, 60, 200, 333):
            feed((a, b), n, rng, st, wake=250)
            assert same(a, b), (size, n)
            b = pickle.loads(pickle.dumps(b))
            assert same(a, b), (size, n, "pickled")
        assert (b.size(), b.pos, b.full) == (a.size(), a.pos, a.full)


def test_forgetting_the_deaths_or_the_newest_look_is_caught():
    class NoDeaths(LeanReplay):
        def next_looks(self, rows):
            self.odd_next.clear()
            return super().next_looks(rows)

    class NoNewest(LeanReplay):
        def next_looks(self, rows):
            return self.looks((rows + 1) % self.buffer_size)
    for bad in (NoDeaths, NoNewest):
        a, b = pair(300, bad)
        feed((a, b), 200, np.random.default_rng(1), {})
        assert not same(a, b), bad.__name__


def test_the_blind_eye_costs_nothing():
    sp = spaces.Box(-np.inf, np.inf, (1194,), np.float32), spaces.Box(-1, 1, (17,), np.float32)
    b = LeanReplay(1000, *sp, device="cpu")
    o = np.zeros(1194, np.float32)
    o[-42:] = 1
    b.add(o[None], o[None], np.zeros((1, 17)), np.zeros(1), np.zeros(1), [{}])
    assert sum(x is not None for x in b.blocks) == 2


def one_life(arm, out):
    """B's own cell through the carried runner, 20,000 + 20,000 decisions with a save and a load between."""
    from experiments import j24_chain as jc
    with tempfile.TemporaryDirectory() as d:
        cut = jc.run_cell_carried(arm, 973, 40_000, carry_dir=d + "/c", max_chunks=1)
        assert cut["cut"] and cut["decisions"] == 20_000
        saved = os.path.getsize(d + "/c/replay.pkl")
        with open(d + "/c/replay.pkl", "rb") as f:
            kind = type(pickle.load(f)).__name__
        rec = jc.run_cell_carried(arm, 973, 40_000, carry_dir=d + "/c", resume_from=d + "/c")
    clocks = ("wall_s", "cpu_s", "decisions_per_s", "decisions_per_cpu_s", "segments")
    with open(out, "w") as f:
        json.dump({"kind": kind, "saved_bytes": saved, "clocks": {k: rec.get(k) for k in clocks[:3]},
                   "life": {k: v for k, v in rec.items() if k not in clocks}}, f, sort_keys=True, default=str)


def life(out_dir, workers=2):
    """Eye H and its blind twin, each with SB3's memory and with the lean one: the whole records must be equal
    (every life, meal count and the losses traced every 5,000 decisions). Meals are compared, never printed."""
    os.makedirs(out_dir, exist_ok=True)
    jobs = [(a, k) for a in ("E2CM-Z", "E2CM-H") for k in ("0", "1")]
    files = {j: os.path.join(out_dir, f"{j[0]}_lean{j[1]}.json") for j in jobs}
    todo, live = list(jobs), []
    while todo or live:
        while todo and len(live) < workers:
            j = todo.pop(0)
            live.append((j, subprocess.Popen([sys.executable, "-m", "experiments.tests.test_lean_replay", "one", j[0], files[j]],
                                             env=dict(os.environ, JACK_LEAN_REPLAY=j[1]))))
        j, p = live.pop(0)
        assert p.wait() == 0, j
    summary = {}
    for arm in ("E2CM-Z", "E2CM-H"):
        a, b = (json.load(open(files[(arm, k)])) for k in ("0", "1"))
        assert (a["kind"], b["kind"]) == ("ReplayBuffer", "LeanReplay"), (a["kind"], b["kind"])
        assert a["life"]["decisions"] == 40_000 and len(a["life"]["lives"]) > 1 and len(a["life"]["trace"]) == 8
        print("LIFE", arm, "SAME" if a["life"] == b["life"] else "DIFFERENT", "lives", len(a["life"]["lives"]), "saved bytes",
              a["saved_bytes"], "->", b["saved_bytes"], "clocks", a["clocks"], b["clocks"], flush=True)
        summary[arm] = {"same": a["life"] == b["life"], "lives": len(a["life"]["lives"]), "saved_bytes": [a["saved_bytes"], b["saved_bytes"]],
                        "clocks": [a["clocks"], b["clocks"]]}
    with open(os.path.join(out_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=1)
    assert all(v["same"] for v in summary.values()), summary


if __name__ == "__main__":
    if sys.argv[1:2] == ["one"]:
        one_life(sys.argv[2], sys.argv[3])
        sys.exit(0)
    for k, v in list(globals().items()):
        if k.startswith("test_"):
            v()
            print("ok", k, flush=True)
    if sys.argv[1:2] == ["life"]:
        life(sys.argv[2])
