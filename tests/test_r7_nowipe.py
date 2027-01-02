"""prereg/r7_nowipe.md (DRAFT): no read on a draft, every cell once, each way of the rule seen, a run with the wrong learner refused,
the early stop never says yes; and, in his real world, N is the base's own life until the first redraw would come.

    PYTHONPATH=. nice -n 19 /data/venvs/jack-std/bin/python tests/test_r7_nowipe.py [fast]
"""
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
from experiments import stage2_venue as Q            # noqa: E402
from experiments.forge import r7_nowipe as R         # noqa: E402

F = lambda m, h: {s: (m * (1 + .01 * (s % 3)), h * (1 + .01 * (s % 3))) for s in R.SEEDS}  # noqa: E731
T, V, D = F(3.9, 2.6), F(3.5, 4), {s: (.3, 25) for s in R.FIRST}


def refused(f, words):
    try:
        f()
    except R.Refused as e:
        assert words in str(e), e
    else:
        raise AssertionError(f"not refused: {words}")


def test_cells():
    flat = [c for u in R.UNITS for c in R.cells(u)]
    assert len(flat) == len(set(flat)) == 44 and all(len(R.cells(u)) == 4 for u in R.UNITS)
    for a, (lo, hi) in R.ARMS.items():
        assert sorted(s for b, s in flat if b == a) == list(range(lo, hi)), a
    assert {s for u in R.FIRST_UNITS for _, s in R.cells(u)} == set(R.FIRST)
    refused(lambda: R.cells(12), "no unit")


def test_settings():
    from experiments import pilot_b2 as b2
    b, c5 = b2.PILOT_R4_ARMS["R4-BK1"], b2.PILOT_R4_ARMS["R4-C5"]
    for a in "ND":
        assert R.config(a) == {k: v for k, v in b.items() if k != "param_resets"}
    assert R.config("V") == c5 and len(c5["param_resets"]) == 9
    R.config("N")["lr"] = 0
    assert b == b2.PILOT_R4_ARMS["R4-BK1"] and "param_resets" in b


def test_a_draft_is_not_read():
    real = Q.frozen
    try:
        Q.frozen = lambda t: False
        refused(R.read, "not FROZEN")
        refused(R.first, "not FROZEN")
    finally:
        Q.frozen = real


def test_rule():
    J = lambda n, d=D, v=V: R.judge(n, T, v, d)  # noqa: E731
    says = lambda *a: J(*a)["says"]  # noqa: E731
    assert says(F(4.5, 1.3)) == "EATS MORE AND LIVES LONGER"
    assert says(F(4.5, 2.5)) == "EATS MORE" and says(F(3.9, 1.3)) == "LIVES LONGER"
    some = {s: (T[s][0] * (.99 if i % 2 else 1.005), T[s][1] * (.95 if i % 2 else 1.02)) for i, s in enumerate(R.SEEDS)}
    assert says(some) == "AS GOOD, UNTOUCHED"
    assert says(F(3.8, 2.7)) == "WORSE"                       # he starves more on every seed: never "as good"
    assert says(F(3.3, 2.5)) == "WORSE" and says(F(4.5, 4)) == "WORSE"
    mixed = {s: (T[s][0] * (1.3 if i % 2 else .75), T[s][1]) for i, s in enumerate(R.SEEDS)}
    assert says(mixed) == "NOT SHOWN"
    assert J(some)["the_turning_holds_him"] and not J(some, F(3.8, 2.5))["the_turning_holds_him"]
    assert J(some)["beats_plain_variation"] and not J(some, D, F(4, 2))["beats_plain_variation"]


def test_early_stop():
    assert R.go_on(F(1.9, 9), T)["says"].startswith("COLLAPSED") and R.go_on(F(2.0, 9), T)["says"] == "FLY THE REST"


def cell(a, s, m):
    return dict(r7=a, seed=s, decisions=R.T_DEC, rc=0, turned=R.TURNED[a], redraws=R.REDRAWS[a],
                lives=[dict(decisions=5000, floor_meals=m, apples=0, cause="capped")] * 100)


def test_read():
    keep = (R.OUT, R.base, Q.frozen)
    with tempfile.TemporaryDirectory(dir="/data/tmp") as d:
        def plant(n=20, **spoil):
            for u in R.UNITS:
                c = {f"{a}|{s}": cell(a, s, {"N": n, "V": 15, "D": 1}[a]) for a, s in R.cells(u)}
                if "N|1490" in c:
                    c["N|1490"].update(spoil)
                Path(d, f"plate_{u}.json").write_text(json.dumps({"cells": c}))
        try:
            R.OUT, R.base, Q.frozen = Path(d), lambda: F(3.9, 2.6), lambda t: True
            plant()
            r = R.read()
            assert r["says"] == "EATS MORE AND LIVES LONGER" and r["meals"]["N"] == 4.0, r["says"]
            for spoil in (dict(redraws=9), dict(turned=False), dict(decisions=499_999), dict(error="x"), dict(rc=1)):
                plant(**spoil)
                refused(R.read, "N|1490")
            plant(n=5)
            refused(R.read, "closed this round")
            Path(d, "plate_7.json").unlink()
            refused(R.read, "unit 7 is not home")
        finally:
            R.OUT, R.base, Q.frozen = keep


def test_base_is_round_5s_own():
    row = json.loads((REPO / "experiments/forge/rounds/r5/reads.jsonl").read_text().splitlines()[0])
    d, b = json.loads(row["text"]), R.base()
    assert {int(k): tuple(v) for k, v in d["T"].items()} == b


def test_in_his_world():
    """6,000 decisions, learning from 5,000: N lives the base's own life (no redraw due yet), D another one; each says what its learner was."""
    from experiments.forge.r5_turned import cell as r5_cell
    with tempfile.TemporaryDirectory(dir="/data/tmp") as d:
        n, t, x = R.cell("N", 1899, 6000, d), r5_cell("T", 1899, 6000), R.cell("D", 1899, 6000)
        assert n["lives"] == t["lives"] and n["lives"] != x["lives"]
        assert (n["turned"], n["redraws"], x["turned"], x["redraws"]) == (True, 0, False, 0)
        assert "param_resets" not in n and len(t["param_resets"]) == 9
        assert {p.name for p in Path(d).iterdir()} == {"brain_N_1899.zip", "actor_N_1899.npz"}


def timed(**spoil):
    c = {f"{a}|{s}": dict(r7=a, seed=s, decisions=R.T_TIMING, rc=0, turned=True, redraws=R.TIMED_REDRAWS[a], kept=True, wall_s=3600) for a, s in R.TIMING}
    c["V|1898"].update(spoil)
    return json.dumps({"cells": c})


def test_the_price():
    keep = R.OUT
    with tempfile.TemporaryDirectory(dir="/data/tmp") as d:
        try:
            R.OUT = Path(d)
            refused(R.may, "not priced")
            R.home("timing").write_text(timed())
            t = R.may()
            assert t["hours_a_kernel"] == 9.09 and t["kernel_hours_the_page"] == 100.0, t
            for spoil, words in ((dict(redraws=0), "not whole"), (dict(rc=1), "not whole"), (dict(error="x"), "not whole"), (dict(kept="no disk"), "not kept"), (dict(wall_s=4600), "too dear")):
                R.home("timing").write_text(timed(**spoil))
                refused(R.may, words)
        finally:
            R.OUT = keep


def test_the_door():
    """A draft opens only its timing kernel; a later unit never flies after a collapse; the program names this page's own module."""
    from experiments import gpu
    from experiments.forge import plate_job as J
    keep = (R.OUT, R.base, R.body, Q.frozen, gpu.submit, gpu.build_job)
    page = (REPO / R.PREREG).read_text()
    assert J.allowed(page, "timing") and not (J.allowed(page, 1) and "**STATUS: DRAFT" in page)
    refused(lambda: R.body(1, "0" * 40), "not FROZEN")
    refused(lambda: R.body("timing", "0" * 40), "grants no timing")
    refused(lambda: R.body(1, "abc"), "40-hex")
    with tempfile.TemporaryDirectory(dir="/data/tmp") as d:
        try:
            sent = []
            R.OUT, R.base, R.body, Q.frozen = Path(d), lambda: F(3.9, 2.6), lambda u, pin: "pass", lambda t: True

            def send(job, **k):
                sent.append(k["timeout_s"])
                raise InterruptedError
            gpu.submit, gpu.build_job = send, lambda b: b

            def goes(u):
                try:
                    R.submit(u, "0" * 40)
                except InterruptedError:
                    return True
            refused(lambda: R.submit("1", ""), "not priced")
            assert goes("timing")
            R.home("timing").write_text(timed())
            assert goes("1") and sent[-1] == 41_400
            refused(lambda: R.submit("4", ""), "unit 1 is not home")
            for n, flies in ((20, True), (5, False)):
                for u in R.FIRST_UNITS:
                    R.home(u).write_text(json.dumps({"cells": {f"{a}|{s}": cell(a, s, {"N": n, "D": 1, "V": 15}[a]) for a, s in R.cells(u)}}))
                assert goes("4") if flies else refused(lambda: R.submit("4", ""), "closed this round") is None
            refused(lambda: R.submit("2", ""), "already home")
        finally:
            R.OUT, R.base, R.body, Q.frozen, gpu.submit, gpu.build_job = keep


def test_the_waiter():
    """Units 4 and later ask for no seat before 1-3 are home; a dead cell stops all; the seat counters count our submit."""
    pin = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True).stdout.strip()
    with tempfile.TemporaryDirectory(dir="/data/tmp") as d:
        o = Path(d, "nowipe")
        env = dict(os.environ, PLATE_OUT=d, JACK_SEAT_LOCK=f"{d}/lock", JACK_SEATS="99", PLATE_DRY="1")
        go = lambda u: subprocess.run(["bash", "scripts/plate_wait.sh", "nowipe", pin, u], cwd=REPO, env=env, capture_output=True, text=True, timeout=60).stdout  # noqa: E731
        assert "would submit" in go("timing") and "would submit" in go("1") and "would wait for units 1-3" in go("4")
        for u in (1, 2, 3):
            assert "would wait for units 1-3" in go("11")
            (o / f"plate_{u}.json").write_text('{"cells": {"N|1": {"rc": 0}}}')
        assert "would submit" in go("4")
        (o / "plate_2.json").write_text('{"cells": {"N|1": {"rc": 1, "error": "x"}}}')
        assert "not whole" in go("4") and "not whole" in go("11")
    assert "LAST=%d" % len(R.UNITS) in [x for x in (REPO / "scripts/plate_wait.sh").read_text().splitlines() if x.startswith("LAST=")][0].split("nowipe)")[1]


def test_on_a_full_memory():
    """Ruling 316: real lives, turned and not, whose memory is exactly full at the end as at 500,000 decisions; and V past a redraw with a memory that has forgotten."""
    import numpy as np
    from experiments import pilot_b as B
    own, cfg, T, seen = B.make_b, R.config, 5_600, []

    def sized(n):
        def make(*a, **k):
            seen.append(own(*a, **{**k, "buffer_size": n}))
            return seen[-1]
        return make
    try:
        for a, n, marks in (("N", T, None), ("D", T, None), ("V", T, None), ("V", 3_712, [5_300])):
            B.make_b = sized(n)
            R.config = (lambda x: dict(cfg(x), param_resets=marks)) if marks else cfg
            with tempfile.TemporaryDirectory(dir="/data/tmp") as d:
                r = json.loads(json.dumps(dict(R.cell(a, 1899, T, d), rc=0)))
                k = np.load(Path(d, f"actor_{a}_1899.npz"))
                assert all(np.isfinite(k[x]).all() for x in k.files) and Path(d, f"brain_{a}_1899.zip").exists()
            m = seen[-1][0] if isinstance(seen[-1], tuple) else seen[-1]
            q = m.replay_buffer
            assert q.full and q.size() == n and m._n_updates > 0, (q.full, q.pos, n)
            assert r["kept"] is True and R.why_not_whole(r, a, 1899, r["decisions"], {a: int(bool(marks))}) is None, R.why_not_whole(r, a, 1899, T)
            assert r["decisions"] == T and r["wall_s"] > 0
            R.R5.number(r["lives"])
            print("   ", a, r["decisions"], "decisions in a memory of", n, "|", m._n_updates, "updates | redraws", r["redraws"], flush=True)
    finally:
        B.make_b, R.config = own, cfg


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_") and not (k in ("test_in_his_world", "test_on_a_full_memory") and "fast" in sys.argv):
            f()
            print("ok", k, flush=True)
