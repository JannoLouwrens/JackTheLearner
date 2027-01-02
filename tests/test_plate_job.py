"""experiments/forge/plate_job.py: each arm is the arm it says, no learner is trained here, nothing flies on a draft, the read refuses what is not whole and reads once.

    PYTHONPATH=. nice -n 19 /data/venvs/jack-std/bin/python tests/test_plate_job.py
"""
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
from experiments import pilot_b as B, pilot_b2 as B2, stage2_venue as Q     # noqa: E402
from experiments.forge import plate_job as J                                # noqa: E402

head = lambda: subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True).stdout.strip()   # asked at each waiter call: a cron commit may land in mid-test
PIN = head()
TMP = os.environ.get("TMPDIR", "/data/tmp")


def refused(f, words):
    try:
        f()
    except J.Refused as e:
        assert words in str(e), e
    else:
        raise AssertionError(f"not refused: {words}")


class Net:
    """A learner that can only be kept: its senses' scales, or none."""
    def __init__(self, scaled=True):
        rms = SimpleNamespace(mean=np.zeros(3), var=np.ones(3))
        self.venv = SimpleNamespace(obs_rms=rms, epsilon=1e-8, clip_obs=10.) if scaled else None

    def save(self, p):
        Path(p).write_text("net")

    def get_vec_normalize_env(self):
        return self.venv


def lived(page, arm, seed=1720, n=700, blind=False):
    """cell() with the learner taken out: the hand rule lives in exactly the world run_b would be given."""
    from experiments.j24_bins_forager import BinsForager
    from experiments import watch_b
    seen, was, snap = [], (B.run_b, B.make_b, B2.make_world), watch_b.snapshot

    def no_learner(s, T, world=None, partial_path=None, **kw):
        assert kw["ent_coef"] == "auto" and kw["param_resets"][0] == 50_000
        B.make_b()
        w, f = B.PilotLives(world(s), cap=300), BinsForager(5)         # a short cap: the censored respawn is walked through too
        o, _ = w.reset(seed=s)
        g = np.random.default_rng(s)
        for _ in range(T):
            seen.append(np.array(o))
            if blind and len(seen) % 20 == 1:                            # pushes that look at nothing, held 20 decisions: he starves, and a new life begins
                push = np.r_[np.zeros(6), g.uniform(-1, 1, 2)]
            o, _, term, trunc, info = w.step(push if blind else f.act(np.asarray(o, float)))
            if term or trunc:
                o, _ = w.reset()
                f.new_life()
        w.lives.append(w._life_row({"ate_total": dict(w.env.w.drives.ate_total)}, "unfinished"))
        return dict(seed=s, decisions=T, lives=w.lives)
    B.run_b, fake = no_learner, (lambda *a, **k: Net())
    B.make_b, watch_b.snapshot = fake, lambda m, v: {}              # no learner, so no nets to keep
    try:
        with tempfile.TemporaryDirectory(dir=TMP) as d:
            r = J.cell(page, arm, seed, n, keep=d)
            assert sorted(os.listdir(d)) == [f"actor_{page}_{arm}_{seed}.npz", f"brain_{page}_{arm}_{seed}.zip"] and r["kept"] is True
        assert B.make_b is fake and B2.make_world is was[2], "the patches must be taken off again"
    finally:
        B.run_b, B.make_b, watch_b.snapshot = *was[:2], snap
    return r, np.array(seen)


def test_arms():
    R = {(p, a): lived(p, a) for p in ("three", "four") for a in J.PAGES[p]["arms"]}
    D, S = R["three", "D"][1], R["three", "S"][1]
    assert D.shape[1] == 122 and R["four", "Z"][1].shape[1] == 138
    for (p, a), (r, o) in R.items():
        assert r["page"] == p and r["plate"] == a and r["born_free"] and r["senses"] == o.shape[1]
        assert len(r["lives"]) >= 3 and sum(r["looks_with_food"]) > 50 and r["looks_with_food"][1] > 0
        assert all(k <= m for k, m in zip(r["nearest_feeds"], r["looks_with_food"]))
    # Z is today's world with 16 zeros beside it; S of the two pages is one world
    assert (R["four", "Z"][1][:, :122] == D).all() and not R["four", "Z"][1][:, 122:].any()
    assert (R["four", "S"][1][:, :122] == S).all() and not R["four", "S"][1][:, 122:].any()
    # the marks change nothing but themselves, and the two marks differ
    O, F = R["four", "O"][1], R["four", "F"][1]
    assert (O[:, :122] == D).all() and (F[:, :122] == D).all() and O[:, 122:].any()
    # a random spot seldom has a food on it (own_mark.md's weak spot): F needs a longer life to show one, and shows fewer than O
    (rf, f4), (ro, o4) = lived("four", "F", n=4000), lived("four", "O", n=4000)
    assert (f4[:, :122] == o4[:, :122]).all() and 0 < sum(rf["looks_with_a_mark"]) < sum(ro["looks_with_a_mark"]), (rf["looks_with_a_mark"], ro["looks_with_a_mark"])
    print("   looks with a mark, of 4000: own", ro["looks_with_a_mark"], "false", rf["looks_with_a_mark"])
    assert not any(sum(R["four", a][0]["looks_with_a_mark"]) for a in "ZS")
    # the signs do change what he sees, each its own way
    X = R["three", "X"][1]
    assert not (S == D).all() and not (X == D).all() and not (X == S).all()
    # with the true sign, what looks like food feeds him (one decision's grace at a meal); without it, often not
    s, d = R["three", "S"][0], R["three", "D"][0]
    f = lambda r: sum(r["nearest_feeds"]) / sum(r["looks_with_food"])
    assert f(s) > .98 > f(d), (f(s), f(d))


def test_births_are_free():
    w = J.dress(B2.make_world, "three", "D", 100, {})(3, food_floor_only=True, eye_frame="body", motor_frame="body", native_substep=True, paint="kind", eye="bins16")
    assert w.unwrapped.born_free and w.unwrapped.ripe_look is None
    refused(lambda: J.dress(B2.make_world, "three", "O", 100, {}), "no arm")


def test_the_last_redraw_is_not_at_the_end():
    """What reaches the learner for a whole run: five redraws, none at 300,000; and the arm is handed back untouched."""
    got, was, cfg = [], B.run_b, B2.arm_cfg

    def look(s, T, **kw):
        got.append((T, kw["param_resets"]))
        raise KeyError("seen")
    B.run_b = look
    try:
        J.cell("four", "O", 1721)
    except KeyError:
        pass
    finally:
        B.run_b = was
    assert got == [(300_000, [50_000, 100_000, 150_000, 200_000, 250_000])], got
    assert B2.arm_cfg is cfg and 300_000 in cfg(J.BRAIN)["param_resets"]
    assert J.redraws([50_000, 100_000], 30_000) == [50_000]


def test_plans():
    for p in J.PAGES:
        flat = [c for u in J.units(p) for c in J.plan(p, u)["cells"]]
        assert len(flat) == len(set(flat)) == {"again": 17, "few": 17, "sign": 12, "eyes": 12, "predicts2": 17, "ways2": 17}.get(p, 20) * len(J.PAGES[p]["arms"]) and {s for _, s in flat} == set(dict(hold=range(1741, 1761), predicts=range(1781, 1801), ways=range(1761, 1781), again=range(1821, 1838), few=range(1841, 1858), sign=range(1881, 1893), eyes=range(1941, 1953), ways2=range(1961, 1978), predicts2=range(1901, 1918)).get(p, range(1721, 1741)))
        assert all(len({s for _, s in J.plan(p, u)["cells"]}) == 1 for u in J.units(p))
        t = J.plan(p, "timing")
        assert t["T"] == (20_000 if p in ("predicts", "predicts2", "ways", "again", "few", "sign", "eyes", "ways2") else 30_000) and not {s for _, s in t["cells"]} & set(range(1721, 1740)) and not {s for _, s in t["cells"]} & set(J.seeds(p))
    refused(lambda: J.plan("four", 21), "no unit")
    refused(lambda: J.plan("again", 18), "no unit")                                       # ruling 317: seeds 1838-1840 are never flown
    refused(lambda: J.plan("five", 1), "no page")


def test_a_draft_does_not_fly():
    draft, grant, frozen = "**STATUS: DRAFT**", "**STATUS: DRAFT**\n**TIMING GRANTED by ruling 0**", "**STATUS: FROZEN x**"
    assert [J.allowed(t, u) for t in (draft, grant, frozen) for u in ("timing", 1)] == [False, False, True, False, True, True]
    real = J.allowed
    try:
        J.allowed = lambda t, u: False
        refused(lambda: J.body("four", 1, PIN), "not FROZEN")
        refused(lambda: J.body("four", "timing", PIN), "grants no timing cell")
        J.allowed = lambda t, u: True
        refused(lambda: J.body("four", 1, PIN[:10]), "40-hex")
        for p in J.PAGES:
            for u in (*J.units(p), "timing"):
                b = J.body(p, u, PIN)
                compile(b, str(u), "exec")
                assert f"in_kernel('{p}', '{u}', " in b and "__P" not in b and J.PAGES[p]["prereg"] not in b
    finally:
        J.allowed = real


def rec(page, a, s, T=J.T, meals=10, die=0):
    lives = [dict(decisions=5000, floor_meals=meals, apples=0, cause="energy" if i % 10 < die else "capped") for i in range(T // 5000)]
    lives[-1]["decisions"] += J.due(T) - T
    more = dict(hold=J.HOLD.get(a, 1), updates=T, param_resets_done=5 if T == J.T else 0, gap=dict(looks=900, share=.03, agree=.4)) if page == "hold" else {}
    return dict(more, page=page, plate=a, seed=s, born_free=True, kept=True, rc=0, decisions=J.due(T), senses=138 if page == "four" else 122, lives=lives, wall_s=1000.0,
                looks_with_food=[10, 10], nearest_feeds=[2, 5], looks_with_a_mark=[0, 1])


def plant(d, page, better, **spoil):
    J.OUT = Path(d)
    for u in J.units(page):
        f = J.home(page, u)
        f.parent.mkdir(exist_ok=True)
        f.write_text(json.dumps({"cells": {f"{a}|{s}": dict(rec(page, a, s, meals=better.get(a, (10, 5))[0] + s % 3, die=better.get(a, (10, 5))[1]),
                                                           **(spoil if (a, s) == (J.PAGES[page]["arms"][0], J.seeds(page)[4]) else {})) for a, s in J.plan(page, u)["cells"]}}))


def test_read():
    keep = J.OUT, Q.frozen
    try:
        with tempfile.TemporaryDirectory(dir=TMP) as d:
            Q.frozen = lambda t: False
            J.OUT = Path(d)
            refused(lambda: J.read("four"), "not FROZEN")
            Q.frozen = lambda t: True
            refused(lambda: J.read("four"), "unit 1 is not home")
            says = lambda p, b: (plant(d, p, b), J.judge(p, J.load(p)))[1]
            assert says("four", {"O": (20, 2)})["says"] == "EATS MORE AND LIVES LONGER"
            assert says("four", {"O": (20, 2), "F": (20, 2)})["says"].startswith("HELPS, BUT NOT")
            r = says("four", {"S": (20, 2)})
            assert r["says"] == "NOT SHOWN" and r["beside"]["sign_over_today"]["eats"] and not r["beside"]["own_mark_over_sign"]["eats"]
            assert says("four", {"O": (4, 8)})["says"] == "THE SIGN COSTS HIM" and says("four", {})["says"] == "NOT SHOWN"
            assert says("three", {"S": (10, 2)})["says"] == "LIVES LONGER"
            for bad, words in ((dict(decisions=299_968), "299968 decisions"), (dict(rc=1), "broken"), (dict(plate="O"), "another cell"),
                               (dict(born_free=False), "another cell"), (dict(senses=122), "122 senses"), (dict(cut=True), "broken")):
                plant(d, "four", {}, **bad)
                refused(lambda: J.read("four"), words)
            plant(d, "four", {"O": (20, 2)})
            assert J.read("four")["judged"] == "O"
            refused(lambda: J.read("four"), "already read once")
            J.home("four", "timing").write_text(json.dumps({"cells": {f"{a}|{s}": rec("four", a, s, J.T_TIMING) for a, s in J.plan("four", "timing")["cells"]}}))
            t = J.timing("four")
            whole = J.home("four", "timing").read_text()
            J.home("four", "timing").write_text(whole.replace('"kept": true', '"kept": "no scales"', 1))
            refused(lambda: J.timing("four"), "not kept with the scales")      # S53
            J.home("four", "timing").write_text(whole)
            assert t["hours_a_kernel"] == 2.78 and set(t) == {"hours_a_cell", "hours_a_kernel", "kernel_hours_the_page"}
    finally:
        J.OUT, Q.frozen = keep


def test_again_page():
    """Page four's rule on the new learner: a cell whose memories, or whose marks, were not turned is no cell of it; priced before it flies."""
    import functools
    keep, own = (J.OUT, Q.frozen), rec
    good = dict(senses=138, turned=True, marks_turned=True, param_resets_done=5)
    try:
        with tempfile.TemporaryDirectory(dir=TMP) as d:
            globals()["rec"] = functools.wraps(own)(lambda *a, **k: dict(own(*a, **k), **good))
            Q.frozen = lambda t: True
            plant(d, "again", {"O": (20, 2)})
            assert J.judge("again", J.load("again"))["says"] == "EATS MORE AND LIVES LONGER"
            plant(d, "again", {"O": (20, 2), "F": (20, 2)})
            assert J.judge("again", J.load("again"))["says"].startswith("HELPS, BUT NOT")
            for bad in (dict(turned=False), dict(marks_turned=False), dict(param_resets_done=6), dict(turned=None)):
                plant(d, "again", {}, **bad)
                refused(lambda: J.load("again"), "redraws")
            refused(lambda: J.may("again"), "not priced yet")
            plant(d, "again", {"O": (20, 2)})
            assert len(J.judge("again", J.load("again"))["by_seed"]["O"]) == 17
            J.home("again", 17).unlink()
            refused(lambda: J.load("again"), "unit 17 is not home")
            for hours, ok in ((7.0, True), (7.1, False)):                                  # 17 kernels: 119 and 120.7 kernel-hours against the cap of 120
                wall = hours * 3600 * (J.plan("again", "timing")["T"] - 5_000) / J.T
                J.home("again", "timing").write_text(json.dumps({"cells": {f"{a}|{s}": dict(own("again", a, s, 20_000), **dict(good, param_resets_done=0), wall_s=wall) for a, s in J.plan("again", "timing")["cells"]}}))
                assert J.may("again")["kernel_hours_the_page"] == 119.0 if ok else not refused(lambda: J.may("again"), "too dear")
    finally:
        J.OUT, Q.frozen = keep
        globals()["rec"] = own


def test_few_gives_what_it_says():
    """Pushes that look at nothing: the four arms live the SAME lives, and only what is handed over may differ."""
    R = {a: lived("few", a, n=2000, blind=True) for a in J.PAGES["few"]["arms"]}
    G, N, W, M = (R[a][1] for a in "GNWM")
    assert (G == lived("three", "D", n=2000, blind=True)[1]).all(), "G is today's world, number for number"
    for x in (N, W, M):
        assert x.shape == G.shape and (x[:, :80] == G[:, :80]).all() and (x[:, 116:] == G[:, 116:]).all(), "the eye and the needs are true in every arm"
    assert G[:, 80:96].any() and G[:, 96:104].any() and G[:, 104:116].any(1).all()
    assert not N[:, 80:116].any() and not M[:, 80:104].any() and (M[:, 104:116] == G[:, 104:116]).all()
    lives = [x["decisions"] for x in R["W"][0]["lives"]]
    first, starts = lives[0], np.cumsum([0] + lives[:-1])
    assert len(lives) > 4 and not W[:first, 80:116].any() and R["W"][0]["given"]["first"] == first + 1, "the look a life ends on is counted too"
    rows = {}
    for i, x in enumerate(G[:, 80:116]):
        rows.setdefault(x.tobytes(), i)                                          # the first time he had it: the very first look of a life repeats from birth to birth
    at = [(i, rows.get(W[i, 80:116].tobytes())) for i in range(first, len(W))]       # None: the look one of his lives ended on, which he never acted on
    assert sum(a is None for _, a in at) <= 2 * len(lives)
    assert all(a < starts[np.searchsorted(starts, i, "right") - 1] for i, a in at if a is not None), "only looks he truly had, in an EARLIER life"
    went = [b[1] - a[1] for a, b in zip(at, at[1:]) if a[1] is not None and b[1] is not None]
    assert np.mean(np.array(went) == 1) > .95, "played on in order"
    for a in "GNWM":
        from experiments.few_senses import MODES, fault
        g = R[a][0]["given"]
        assert [m for m in MODES if fault(g, m) is None] == [J.GIVEN[a]], (a, g)


def test_few_page():
    """Planted reads: a yes needs G over N and over W; a cell that was given something else, or learned another way, is no cell."""
    import functools
    keep, own = (J.OUT, Q.frozen), rec
    n = J.T
    true, none, part = dict(ear=n, touch=n, motion=n), dict(ear=9, touch=9, motion=0), dict(ear=9, touch=9, motion=n)
    full = dict(ear=n, touch=n, motion=n)
    given = dict(G=dict(true=true, blank=none), N=dict(true=none, blank=full), M=dict(true=part, blank=dict(full, motion=0)), W=dict(true=none, blank=dict(full, motion=700)))
    try:
        with tempfile.TemporaryDirectory(dir=TMP) as d:
            globals()["rec"] = functools.wraps(own)(lambda page, a, *b, **k: dict(own(page, a, *b, **k), turned=True, marks_turned=False, param_resets_done=5,
                                                                               given=dict(given[a], mode=J.GIVEN[a], looks=n, first=700)))
            Q.frozen = lambda t: True
            says = lambda b: (plant(d, "few", b), J.judge("few", J.load("few")))[1]
            assert says({"G": (20, 2)})["says"] == "EATS MORE AND LIVES LONGER"
            assert says({"G": (20, 2), "W": (20, 2)})["says"] == "ABOVE NONE, BUT NOT SHOWN ABOVE FALSE ONES"
            assert says({"G": (4, 8)})["says"] == "THE THREE SENSES COST HIM" and says({})["says"] == "NOT SHOWN"
            v = says({"M": (20, 2)})
            assert v["says"] == "NOT SHOWN" and v["beside"]["M_over_G"]["eats"] and not v["beside"]["N_over_G"]["eats"]
            for bad, words in ((dict(turned=False), "redraws"), (dict(marks_turned=True), "redraws"), (dict(param_resets_done=6), "redraws"), (dict(given=None), "given"),
                               (dict(given=dict(given["N"], mode="all", looks=n, first=700)), "given"), (dict(given=dict(given["G"], mode="none", looks=n, first=700)), "given")):
                plant(d, "few", {}, **bad)
                refused(lambda: J.load("few"), words)
            refused(lambda: J.may("few"), "not priced yet")
    finally:
        J.OUT, Q.frozen = keep
        globals()["rec"] = own


def test_again_on_a_full_memory(page="again"):
    """Ruling 315: a real life of every arm with learning on, its memory exactly full at the end (as at 300,000 decisions), and one of O that has forgotten a third
    and redrawn its nets: the record is whole, can be written down, and his nets and the scales of his senses are kept. J73 lost 20 kernels where this was not tried."""
    seed = J.PAGES[page]["timing_seed"]
    own, cfg, T, seen = B.make_b, B2.arm_cfg, 5_600, []

    def sized(n):
        def make(*a, **k):
            assert k.get("buffer_size") is None, "the page's memory holds the whole life"
            seen.append(own(*a, **{**k, "buffer_size": n}))
            return seen[-1]
        return make
    try:
        for a, n, marks in (*((a, T, None) for a in J.PAGES[page]["arms"]), ({"again": "O", "few": "W", "sign": "X"}[page], 3_712, [5_300])):
            B.make_b = sized(n)
            if marks:
                B2.arm_cfg = lambda x: dict(cfg(x), param_resets=marks)
            with tempfile.TemporaryDirectory(dir=TMP) as d:
                r = json.loads(json.dumps(dict(J.cell(page, a, seed, T, keep=d), rc=0)))
                assert sorted(os.listdir(d)) == [f"actor_{page}_{a}_{seed}.npz", f"brain_{page}_{a}_{seed}.zip"]
                k = np.load(Path(d, f"actor_{page}_{a}_{seed}.npz"))
                assert k["mean"].shape == k["var"].shape == (138 if page == "again" else 122,) and all(np.isfinite(k[x]).all() for x in k.files)
            m = seen[-1][0] if isinstance(seen[-1], tuple) else seen[-1]
            q = m.replay_buffer
            assert q.full and q.size() == n and q.pos == r["decisions"] % n and m._n_updates > 0, (q.full, q.pos, n)
            assert r["param_resets_done"] == bool(marks) and r["kept"] is True and r["turned"] and r["marks_turned"] == (page == "again")
            assert J.fault(dict(r, param_resets_done=0), page, a, seed, T) is None, J.fault(r, page, a, seed, T)
            J.number(r["lives"])
            print("   ", a, r["decisions"], "decisions in a memory of", n, "|", m._n_updates, "updates | redraws", r["param_resets_done"], "|", r.get("given") or r.get("sign") or r["looks_with_a_mark"], flush=True)
    finally:
        B.make_b, B2.arm_cfg = own, cfg


def test_few_on_a_full_memory():
    """The same for page few (ruling 315's lesson): every arm, learning on, and W with a memory that forgot and nets redrawn once."""
    test_again_on_a_full_memory("few")


def test_sign_on_a_full_memory():
    test_again_on_a_full_memory("sign")


def test_only_the_sign_pages_read_the_letters():
    """Page hold's X is a push held 64, not the false sign (it flew with it: hold.md)."""
    make = lambda p, a: J.dress(B2.make_world, p, a, 100, {})(3, food_floor_only=True, eye_frame="body", motor_frame="body", native_substep=True, paint="kind", eye="bins16").unwrapped.ripe_look
    assert [make("hold", "X"), make("sign", "X"), make("sign", "S"), make("sign", "D"), make("three", "X"), make("again", "S")] == [None, "false", "true", None, "false", "true"]


def test_signs_in_the_room():
    """D, S and X as the learner gets them. The true sign is the truth at every food and decision; the false one marks as much food-time and says nothing of the truth."""
    from experiments.lab_turned_learn import turn
    from experiments.lab_turned import N
    R = {a: lived("sign", a, n=12_000) for a in "DSX"}
    assert (R["D"][1] == lived("three", "D", n=12_000)[1]).all(), "D is today's world, number for number"
    for a in "DSX":
        r = dict(R[a][0], rc=0, turned=True, marks_turned=False, param_resets_done=0)
        assert [b for b in "DSX" if J.sign_fault(r, b, 12_000) is None] == [a]
    s, x = (J.signs([dict(sign=dict(food_decisions=[[[0, 0], [0, 0]], np.sum(R[a][0]["sign"]["food_decisions"], 0).tolist()]))]) for a in "SX")
    print("   true", s, "| false", x)
    assert s["marked"] == s["regrowing"] and s["regrowing_if_marked"] == 1 and s["regrowing_if_not"] == 0
    # the hand rule obeys the marks, so what it leaves alone is ready: the false marks may point the wrong way, never the right one
    assert abs(x["marked"] / x["regrowing"] - 1) < .1 and x["regrowing_if_marked"] <= x["regrowing_if_not"] + .03, x
    # a turned memory turns the sign with the eye: whatever stood at a bin stands k bins on, food and "obstacle" alike
    o = R["S"][1][::40].astype(np.float32)
    k = np.random.default_rng(0).integers(0, N, len(o))
    t = turn(o, k)
    for q in range(5):
        for i in range(0, len(o), 7):
            assert np.array_equal(t[i, q * N:(q + 1) * N], np.roll(o[i, q * N:(q + 1) * N], k[i]))
    assert np.array_equal(t[:, 80:104], o[:, 80:104])


def test_sign_page():
    """Planted reads: a yes needs S over D and over X; a cell with another sign, or learned another way, is no cell; priced before it flies."""
    import functools
    keep, own = (J.OUT, Q.frozen), rec
    shown = dict(D=[[600, 400], [0, 0]], S=[[600, 0], [0, 400]], X=[[360, 240], [240, 160]])
    good = lambda a: dict(turned=True, marks_turned=False, param_resets_done=5, sign=dict(look=J.SIGN.get(a), food_decisions=[shown[a]] * 2))
    try:
        with tempfile.TemporaryDirectory(dir=TMP) as d:
            globals()["rec"] = functools.wraps(own)(lambda page, a, *b, **k: dict(own(page, a, *b, **k), **good(a)))
            Q.frozen = lambda t: True
            says = lambda b: (plant(d, "sign", b), J.judge("sign", J.load("sign")))[1]
            v = says({"S": (20, 2)})
            assert v["says"] == "EATS MORE AND LIVES LONGER" and len(v["by_seed"]["S"]) == 12 and v["signs"]["X"]["marked"] == .4 and v["signs"]["S"]["regrowing_if_marked"] == 1
            assert says({"S": (20, 2), "X": (20, 2)})["says"].startswith("HELPS, BUT NOT") and says({})["says"] == "NOT SHOWN" and says({"S": (4, 8)})["says"] == "THE SIGN COSTS HIM"
            for bad, words in ((dict(turned=False), "redraws"), (dict(param_resets_done=6), "redraws"), (dict(sign=None), "look"), (dict(good("S")), "look true"),
                               (dict(sign=dict(look=None, food_decisions=[shown["X"]] * 2)), "not arm D's")):
                plant(d, "sign", {}, **bad)
                refused(lambda: J.load("sign"), words)
            refused(lambda: J.may("sign"), "not priced yet")
            for hours, ok in ((7.5, True), (7.6, False)):                                  # 12 kernels: 90 and 91.2 kernel-hours against the cap of 90
                wall = hours * 3600 * 15_000 / J.T
                J.home("sign", "timing").write_text(json.dumps({"cells": {f"{a}|{s}": dict(own("sign", a, s, 20_000), **dict(good(a), param_resets_done=0), wall_s=wall) for a, s in J.plan("sign", "timing")["cells"]}}))
                assert J.may("sign")["kernel_hours_the_page"] == 90.0 if ok else not refused(lambda: J.may("sign"), "too dear")
    finally:
        J.OUT, Q.frozen = keep
        globals()["rec"] = own


def test_hold_page():
    """J73: a short true life of H and of B through cell(), then the reader on planted ones."""
    was = B.make_b, B.PilotLives
    assert J.HOLD == {"H": 4, "X": 64}
    for a in "HBX":
        n = 12_800 if a == "X" else 5_600              # 64 decisions a choice: 5,600 would be 88 choices, too few looks at food for `gap`
        x = J.cell("hold", a, 1740, n)
        assert J.fault(dict(x, rc=0), "hold", a, 1740, n) is None, (a, J.fault(dict(x, rc=0), "hold", a, 1740, n))
        print("   ", a, x["decisions"], "decisions", x["updates"], "updates", x["gap"], flush=True)
        assert x["hold"] == J.HOLD.get(a, 1) and x["gap"]["share"] > 0 and x["senses"] == 122
        assert J.fault(dict(x, rc=0, hold=2), "hold", a, 1740, n) and J.fault(dict(x, rc=0, param_resets_done=1), "hold", a, 1740, n)
    # a hold cut by death moves the clock off the 32s: 30,005 of 30,000 is whole for a held arm (the timing asks 30,000), never for B
    off = lambda a, n: (lambda r: dict(r, decisions=n, lives=[*r["lives"][:-1], dict(r["lives"][-1], decisions=r["lives"][-1]["decisions"] + n - r["decisions"])]))(rec("hold", a, 1740, 30_000))
    says = lambda a, n: J.fault(off(a, n), "hold", a, 1740, 30_000)
    assert says("H", 30_005) is says("H", 30_031) is says("X", 30_063) is says("B", 30_016) is None
    assert says("H", 29_999) and says("H", 30_032) and says("X", 30_064) and says("B", 30_005)
    assert (B.make_b, B.PilotLives) == was
    keep = J.OUT
    try:
        with tempfile.TemporaryDirectory(dir=TMP) as d:
            plant(d, "hold", {"H": (20, 2)})
            v = J.judge("hold", J.load("hold"))
            assert v["says"] == "EATS MORE AND LIVES LONGER" and v["judged"] == "H" and not v["gap"]["rose"]
            plant(d, "hold", {"H": (20, 2), "X": (20, 2)})
            assert J.judge("hold", J.load("hold"))["says"]== "THE CONTROL DID NOT FAIL: NO YES"
            says = lambda b: (plant(d, "hold", b), J.judge("hold", J.load("hold")))[1]
            assert says({"H": (30, 1), "X": (20, 5)})["says"] == "THE CONTROL DID NOT FAIL: NO YES", "even with H above X"
            v = says({"H": (20, 2), "X": (4, 8)})
            assert v["says"] == "EATS MORE AND LIVES LONGER" and v["control_costs"] and not says({})["control_costs"]
            assert says({"X": (4, 8)})["says"] == "NOT SHOWN" and says({"H": (4, 8)})["says"] == "HOLDING COSTS HIM"
            g = lambda x: [dict(looks=900, share=x * (1 + i / 50), agree=.4) for i in range(20)]
            assert J.critics(dict(H=g(.06), B=g(.03), X=g(.03)))["rose"] and not J.critics(dict(H=g(.03), B=g(.06), X=g(.03)))["rose"]
            plant(d, "hold", {}, param_resets_done=6)
            refused(lambda: J.load("hold"), "redraws")
            c = {f"{a}|{s}": rec("hold", a, s, J.T_TIMING) for a, s in J.plan("hold", "timing")["cells"]}
            toy = lambda three: {f"toy|{k}|{s}": dict(toy=k, seed=s, decisions=100_000, score=three if k == 3 else 0., rc=0) for _, k, s in J.toys("hold", "timing")}
            for x, says in ((94., "HOLDS"), (0., "FAILS")):
                J.home("hold", "timing").write_text(json.dumps({"cells": {**c, **toy(x)}}))
                t = J.timing("hold")
                assert t["KNOWN"] == says and t["hours_a_kernel"] == 2.78
                x16 = {k: dict(v, hold=16) if k[0] == "X" else v for k, v in c.items()}      # as it was flown (306): priced, but never judged
                J.home("hold", "timing").write_text(json.dumps({"cells": {**x16, **toy(x)}}))
                assert J.timing("hold") == t
            plant(d, "hold", {})
            f = J.home("hold", 5)
            was5 = json.loads(f.read_text())
            was5["cells"][f"X|{J.seeds('hold')[4]}"]["hold"] = 16
            f.write_text(json.dumps(was5))
            refused(lambda: J.load("hold"), "hold 16")
            J.home("hold", "timing").write_text(json.dumps({"cells": c}))
            try:
                J.timing("hold")
            except ValueError:
                pass
            else:
                raise AssertionError("a timing without the known answer was read")
            assert J.toys("hold", 1) == J.toys("four", "timing") == []
    finally:
        J.OUT = keep


def test_timed_cells_fly_alone():
    """The toys start only when every timed cell is home, and all nine land in the file."""
    import tempfile, threading, time, types
    seen, lock, own = [], threading.Lock(), J.subprocess.run

    def run(cmd, **k):
        toy = "experiments.hold" in cmd
        with lock:
            seen.append(("start", toy))
        time.sleep(.05)
        with lock:
            seen.append(("end", toy))
        return types.SimpleNamespace(stdout='{"x": 1}', returncode=0)
    J.subprocess.run = run
    try:
        with tempfile.TemporaryDirectory(dir="/data/tmp") as d:
            J.in_kernel("hold", "timing", d)
            assert len(json.loads(open(d + "/plate.json").read())["cells"]) == 9
    finally:
        J.subprocess.run = own
    assert max(i for i, x in enumerate(seen) if x == ("end", False)) < min(i for i, x in enumerate(seen) if x == ("start", True))


def test_the_real_drafts_are_refused():
    """Until the sitting stamps one: read at HEAD, where nothing is granted yet. A stamped page passes this line by being FROZEN."""
    for p, v in J.PAGES.items():
        if not (REPO / v["prereg"]).exists():
            continue
        text = (REPO / v["prereg"]).read_text()
        assert J.allowed(text, 1) == Q.frozen(text)


def test_waiter_knows_the_last_unit():
    """Page again reads at its 17th unit, not before; the number in the waiter is plate_job's."""
    for p in J.PAGES:
        n = len(J.units(p))
        with tempfile.TemporaryDirectory(dir=TMP) as d:
            fake = Path(d, "py")
            fake.write_text(f'#!/bin/bash\ncase "$*" in *submit*) echo \'{{"cells": {{"O|1": {{"rc": 0}}}}}}\' > {d}/{p}/plate_${{4##*-}}.json;; *) echo READ;; esac\n')
            fake.chmod(0o755)
            env = dict(os.environ, PLATE_PY=str(fake), PLATE_OUT=d, JACK_SEAT_LOCK=d + "/lock", JACK_SEATS="99", PLATE_HOLD_S="0", PLATE_POLL_S="0")
            go = lambda *u: subprocess.run(["bash", "scripts/plate_wait.sh", p, head(), *map(str, u)], cwd=REPO, env=env, capture_output=True, text=True, timeout=60).stdout
            assert "READ ONCE" not in go(*range(1, n)) and "READ ONCE" in go(n), p


def test_waiter():
    with tempfile.TemporaryDirectory(dir=TMP) as d:
        fake = Path(d, "py")
        fake.write_text(f'''#!/bin/bash
echo "$*" >> {d}/calls
case "$*" in *submit*) u=${{4##*-}}; [ "$u" = 7 ] && [ ! -e {d}/no ] && {{ touch {d}/no; echo busy; exit 1; }}
  [ "$u" = 9 ] && [ -e {d}/lost ] && {{ echo "successfully pushed"; exit 1; }}; echo '{{"cells": {{"O|1": {{"rc": 0}}}}}}' > {d}/four/plate_$u.json; echo HOME;;
 *) echo READ;; esac
''')
        fake.chmod(0o755)
        env = dict(os.environ, PLATE_PY=str(fake), PLATE_OUT=d, JACK_SEAT_LOCK=d + "/lock", JACK_SEATS="99", PLATE_HOLD_S="0", PLATE_POLL_S="0")
        go = lambda *u: subprocess.run(["bash", "scripts/plate_wait.sh", "four", head(), *map(str, u)], cwd=REPO, env=env, capture_output=True, text=True, timeout=60)
        assert "HOME: timing" in go("timing").stdout
        a = go(*range(1, 9))
        assert a.returncode == 0 and a.stdout.strip().endswith("HOME: 1 2 3 4 5 6 7 8") and "no kernel was taken" in a.stdout, a
        Path(d, "lost").touch()
        b = go(9, 10)
        assert b.returncode == 1 and "STOP: 9 was pushed" in b.stdout and not Path(d, "four/plate_10.json").exists(), b
        Path(d, "lost").unlink()
        c = go(*range(9, 21))
        assert c.returncode == 0 and "READ ONCE" in c.stdout, c
        assert go(20).stdout.strip().endswith("read already")
        calls = Path(d, "calls").read_text().splitlines()
        assert sum(x.endswith("read four") for x in calls) == 1 and all("lab_turned_learn submit pl-four-" in x for x in calls if "submit" in x), calls


def test_no_nets_without_their_scales():
    """S53. Planted: a learner whose senses have no scales keeps nothing and says why, and the life lived is not lost; an actor of another shape keeps its scales."""
    with tempfile.TemporaryDirectory(dir=TMP) as d:
        assert "no scales" in J.keep_brain(d, "x", Net(scaled=False)) and os.listdir(d) == []
        shaped = Net()
        shaped.policy = SimpleNamespace(actor_state=SimpleNamespace(params={"params": {"encoder": {}, "head": {}}}))
        assert J.keep_brain(d, "y", shaped) is True and sorted(os.listdir(d)) == ["actor_y.npz", "brain_y.zip"]
        assert sorted(np.load(Path(d, "actor_y.npz")).files) == ["clip", "eps", "mean", "var"]


def test_a_side_number_never_costs_a_life():
    def broken(m):
        raise ValueError("a memory that forgot")
    g = J.beside(broken, None)
    assert g["share"] is None and "forgot" in g["not_taken"] and J.beside(lambda m: {"share": 1}, None) == {"share": 1}
    ok = dict(looks=900, share=.03, agree=.4)
    c = J.critics(dict(H=[g, ok], B=[ok, ok], X=[ok, g]))
    assert c["seeds"] == 1 and c["median"]["H"]["share"] == .03


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f()
            print("ok", k, flush=True)
