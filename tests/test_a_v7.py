"""J69: brain A lives in J68's own worlds, only the eye differs, the job is a known pilot's job, every line can be read, and nothing flies early.

    PYTHONPATH=. nice -n 19 /data/venvs/jack-std/bin/python tests/test_a_v7.py
"""
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments import pilot_b2 as P                                # noqa: E402
from experiments.brain_a import a_v7 as A, in_world as W             # noqa: E402

RULE = [P.PILOT_RULE[k] for k in ("food_floor_only", "eye_frame", "motor_frame", "native_substep")]


def test_same_room_only_the_eye_gone(n=2500, seed=4498):
    b = P.pilot_world("L7-B", *RULE)(seed)
    logs = {p: tempfile.mkdtemp() for p in ("v7", "v7z")}
    e = {"B": b, **{p: W.make(seed, world=p, life_log=d) for p, d in logs.items()}}
    look = {k: x.reset(seed=seed)[0] for k, x in e.items()}
    v = int(np.asarray(b.w.observe_pure()["vision"]).size)
    rng, saw, deaths = np.random.RandomState(0), 0, 0
    for t in range(n):
        assert look["v7"].tobytes() == look["B"].tobytes() and look["v7z"][v:].tobytes() == look["B"][v:].tobytes(), t
        assert not look["v7z"][:v].any() and look["v7z"].shape == look["v7"].shape
        saw += bool(look["v7"][:v].any())
        a = rng.uniform(-1, 1, b.action_space.shape).astype(np.float32)
        if t == 1200:
            for x in e.values():
                x.unwrapped.w.drives.state.e = 1e-4            # starve all three at the same moment
        out = {k: x.step(a) for k, x in e.items()}
        assert len({o[1:3] for o in out.values()}) == 1
        look = {k: o[0] for k, o in out.items()}
        if out["B"][2]:
            deaths += 1
            look = {k: x.reset()[0] for k, x in e.items()}
    assert saw > 0.8 * n and deaths, (saw, deaths)
    for p in logs:
        e[p].close()
    a, z = ([json.loads(x) for f in Path(logs[p]).iterdir() for x in open(f)] for p in ("v7", "v7z"))
    assert a == z and len(a) == deaths + 1 and sum(x["decisions"] for x in a) == n


def test_the_job_is_h2s():
    h2 = W.pilot_kernel_body(4105, False, "h2")
    for p in ("v7", "v7z"):
        want = (h2.replace("'a_pilot_h2_s4105', 4105", f"'a_pilot_{p}_s5201', 5201").replace("False, 'e2h'\n", f"False, '{p}'\n")
                .replace("deadline_s=PILOT_DEADLINE_S,", "deadline_s=14040,"))
        got = W.pilot_kernel_body(5201, False, p)
        assert got == want and got != h2 and got.count(f"'{p}'") == 1
        over = W.overrides(300_000, 5201, preset="a2off", world=p, life_log="/x")
        old = W.overrides(300_000, 5201, preset="a2off", world="e2h", life_log="/x")
        assert [x for x in over if x not in old] == [f"+env.wrapper.world={p}"] and len(over) == len(old)
    for bad in ((4105, False), (5201, True)):
        try:
            W.pilot_name(*bad, "v7")
        except ValueError:
            continue
        raise AssertionError(bad)


def test_no_two_lives_share_a_room():
    """A run of A lives in the rooms s, s+1, s+2, s+3 at once (ruling 268), so seeds nearer than its four worlds share rooms."""
    apart = lambda seeds: min(b - a for a, b in zip(sorted(seeds), sorted(seeds)[1:])) >= W.NUM_ENVS
    over = W.overrides(300_000, 5201, preset="a2off", world="v7", life_log="/x")
    assert [x for x in over if x.startswith("env.num_envs=")] == [f"env.num_envs={W.NUM_ENVS}"]
    assert A.SEEDS == W.V7_SEEDS and len(A.SEEDS) == 4 and apart(A.SEEDS) and not apart((5201, 5202, 5203, 5204))


def rec(p, s, rate, per_env=75_000, **over):
    """Four lives, one an env, cut by the end of the run; `rate` meals per 1k from 150,000 on and a feast before it, which must not count."""
    half = W.PILOT_LATE[0] // 4
    ls = [x for i in range(4) for x in (
        {"start": 0, "decisions": half, "meals": 900, "cause": "starved", "seed": s + i, "train": True},
        {"start": half, "decisions": per_env - half, "meals": rate * (per_env - half) / 1000, "cause": "unfinished", "seed": s + i, "train": True})]
    return {"seed": s, "lr0": False, "world": p, "preset": "a2off", "total": W.PILOT_N, "rc": 0, "cut": False, "lives": ls, **over}


def planted(see=(1.0,) * 4, blind=(0.4,) * 4):
    return {(p, s): rec(p, s, dict(v7=see, v7z=blind)[p][i]) for i, s in enumerate(A.SEEDS) for p in ("v7", "v7z")}


def test_a_rate_is_per_decision_lived():
    """Known answer: 150,000 late decisions and 1.0 meal per 1,000 of them is 150 meals. The h2 / hz reader said 0.25 of this."""
    r = rec("v7", 5201, 1.0)
    assert A.late_lived(r["lives"]) == 150_000 and sum(l["meals"] for l in r["lives"] if l["start"]) == 150
    assert abs(A.judge(planted())["pairs"][5201]["seeing"] - 1.0) < 1e-9


def says(r):
    return A.judge(r)["says"].split(" (")[0].split(":")[0]


def die(r, n):
    """Cut his last late life into n+1: n of them end starving, none of them eats less."""
    l = r["lives"].pop()
    k = l["decisions"] // (n + 1)
    r["lives"] += [dict(l, start=l["start"] + i * k, decisions=k if i < n else l["decisions"] - n * k, meals=l["meals"] / (n + 1),
                        cause="energy" if i < n else "unfinished") for i in range(n + 1)]


def test_starvations_beside_and_the_veto():
    """Ruling 273: starvations are counted per decision lived, late ones only, and can only take a yes away."""
    r, s = planted(), A.SEEDS
    for i in range(4):
        die(r[("v7z", s[i])], 3)
    r[("v7", s[0])]["lives"][0]["cause"] = "energy"                    # ends at 150,000 exactly: early
    j = A.judge(r)
    assert j["pairs"][s[0]]["starved per 100k"] == {"v7": 0, "v7z": 2.0} and j["starved per 100k, pairs summed"] == {"v7": 0, "v7z": 8.0} and says(r) == YES
    die(r[("v7", s[0])], 12)
    assert says(r) == YES                                              # 8.0 each: not above
    die(r[("v7", s[1])], 1)
    assert says(r) == NO and "starves more" in A.judge(r)["says"]
    r[("v7z", s[0])], r[("v7z", s[1])] = rec("v7z", s[0], 5.0), rec("v7z", s[1], 5.0)
    assert says(r) == NO and "starves more" not in A.judge(r)["says"]
    for f in ("s4103", "s4104"):                                       # two real lives already read: 24 and 15 starvations in 150,000
        p = Path(f"/data/jack-logs/brain_a/in_world/a_pilot_h_{f}.json")
        if p.exists():
            assert round(A.late_starved(json.loads(p.read_text())["lives"]), 6) == {"s4103": 16.0, "s4104": 10.0}[f]


YES, NO, OPEN = "A EATS HERE BY HIS EYE", "NOT SHOWN", "NOT ANSWERED"


def test_every_line():
    assert says(planted()) == YES and says(planted(blind=(0.5,) * 4)) == YES and says(planted(blind=(0.51,) * 4)) == NO
    assert says(planted(blind=(0.4, 0.4, 0.4, 2))) == YES and says(planted(blind=(0.4, 0.4, 2, 2))) == NO
    assert says(planted((0,) * 4, (0,) * 4)) == NO, "nobody eats: nothing is shown"
    s = A.SEEDS
    for spoil, word in ((lambda r: r.pop(("v7", s[0])), "missing"), (lambda r: r[("v7z", s[0])].update(world="v7"), "world"),
                        (lambda r: r[("v7", s[0])].update(seed=s[1]), "seed"), (lambda r: r[("v7", s[0])].update(rc=1), "died"),
                        (lambda r: r.update({("v7", s[0]): rec("v7", s[0], 1.0, 60_000)}), "90000 late")):
        r = planted()
        spoil(r)
        assert word in str(A.judge(r)["pairs"][s[0]]["not answered"]), word
        assert says(r) == YES                                     # the other three pairs carry it
        r[("v7z", s[1])] = rec("v7z", s[1], 5.0)
        assert says(r) == OPEN                                    # two yes, one no, one lost: the lost one could have decided it
        r[("v7z", s[2])] = rec("v7z", s[2], 5.0)
        assert says(r) == NO
    r = planted()
    r[("v7", s[0])] = rec("v7", s[0], 1.0, 65_000, cut=True, rc=-9)
    assert "seeing" in A.judge(r)["pairs"][s[0]]                  # cut by the clock at 110,000 late decisions: read


def page(d, word):
    f = d / "page.md"
    f.write_text(f"# x\n**STATUS: {word} 2026**\n")
    return f


def told(pays=False, rx=True, b=True, meals=(3, 2, 1)):
    """(l7r's own read, stay_alive's read of it), as the two readers write them"""
    eaten = {a: {"5221": 0 if a == "L7-R" else 99, "5222": 0, "5223": m, "5224": m} for a, m in zip(("L7-R", "L7-Rx", "L7-B"), meals)}
    return {"told_pays": pays}, {"judged": {"L7-R against L7-Rx": {"keeps_him_alive": rx}, "L7-R against L7-B": {"keeps_him_alive": b}}, "meals_per_1k": eaten}


def test_told_is_of_use():
    """J68's sentence, both halves; the two seeds shown beside never count."""
    use = lambda **k: A.told_is_of_use(*told(**k))
    assert use() and use(pays=True, rx=False, b=False) and use(meals=(2, 2, 1))
    assert not use(rx=False) and not use(b=False) and not use(meals=(1, 2, 1)) and not use(meals=(1, 1, 2))


def test_nothing_flies_early():
    d = Path(tempfile.mkdtemp())
    g, l, v = d / "g.json", d / "l.json", d / "v.json"
    why = lambda word="FROZEN": A.why_not(page(d, word), g, l, v)
    put = lambda *two: [f.write_text(json.dumps(x)) for f, x in zip((l, v), two)]
    assert "not FROZEN" in why("DRAFT") and "not read yet" in why()
    g.write_text(json.dumps({"says": "PASS"}))
    assert "not read yet" in why()
    l.write_text(json.dumps({"told_pays": True}))
    assert "not read yet" in why(), "both reads are awaited, even when one already says yes"
    put(*told())
    assert why() is None
    for bad in ("MISS: 3_memory_over_staying", "BROKEN: line 1 holds in today's room", "NOT PASS"):
        g.write_text(json.dumps({"says": bad}))
        assert "did not pass" in why()
    g.write_text(json.dumps({"says": "PASS"}))
    put(*told(rx=False))
    assert "not of use" in why()
    A.frozen(A.PREREG)                                            # the live page has a STATUS line the door can read


def test_the_readers_write_what_the_door_reads():
    """The three records it waits for, made by their own judges."""
    from experiments import l7r_read as L, stay_alive as SA, stage2_venue_lives as G
    spec = SA.READS["l7r"]
    life = lambda n: [{"decisions": 300_000 // (n + 1), "cause": "energy", "floor_meals": 1, "apples": 0}] * n + [
        {"decisions": 300_000 - n * (300_000 // (n + 1)), "cause": "unfinished", "floor_meals": 1, "apples": 0}]
    c = {(a, s): {"lives": life(k)} for a, k in (("L7-R", 2), ("L7-Rx", 20), ("L7-B", 20)) for s in spec["seeds"] + spec["beside"]}
    alive = json.loads(json.dumps(SA.judge(c, spec)))
    assert A.told_is_of_use({"told_pays": False}, alive) is False      # he starves far less but this plant makes him eat less too
    for s in alive["meals_per_1k"]["L7-R"]:
        alive["meals_per_1k"]["L7-R"][s] = 9
    assert A.told_is_of_use({"told_pays": False}, alive) is True
    assert A.L7R == spec["own"] and A.ALIVE == SA.OUT / "l7r.json" and A.GATE == G.OUT / "read.json"
    assert '"told_pays"' in Path(L.__file__).read_text() and 'else "PASS"' in Path(G.__file__).read_text()


def test_the_flight():
    def go(hours=99.0, spoil=None, may=lambda: None, before=None):
        d = Path(tempfile.mkdtemp())
        src, out, flown, clock = d / "src", d / "out", [], [0.0]
        src.mkdir()
        if before:
            before(src, out)

        def launch(p, s):
            flown.append((p, s))
            if (p, s) != spoil:
                (src / (W.pilot_name(s, False, p) + ".json")).write_text(json.dumps(planted()[(p, s)]))
            return 0
        rc = A.fly(lambda: hours, launch, lambda n: clock.__setitem__(0, clock[0] + n), src, out, may, lambda: clock[0], page(d, "FROZEN"))
        return rc, flown, (out / "read.json").exists(), (src, out, d)
    rc, flown, was_read, (src, out, d) = go()
    assert (rc, was_read) == (0, True) and flown == A.lives() and len(set(flown)) == 8
    assert [sorted(flown[i:i + 2]) for i in (0, 2, 4, 6)] == [[("v7", s), ("v7z", s)] for s in A.SEEDS]
    try:
        A.read(src, out, page(d, "FROZEN"))
    except SystemExit as e:
        assert "already read" in str(e)
    else:
        raise AssertionError("read twice")
    assert go(spoil=A.lives()[2])[:3] == (1, A.lives()[:3], False)      # a lost life stops the rest
    assert go(hours=4.4)[:3] == (1, [], False) and go(hours=None)[:3] == (1, [], False)     # too little, or a meter it cannot read
    assert go(may=lambda: "the page is not FROZEN")[:3] == (1, [], False)

    def begun(src, out):
        out.mkdir()
        (out / "a_pilot_v7_s5201.tried").write_text("x")
    assert go(before=begun)[:3] == (1, [], False)                       # launched before, not home: never flown twice


def test_read_waits_for_all():
    d = Path(tempfile.mkdtemp())
    for (p, s), r in list(planted().items())[1:]:
        (d / (W.pilot_name(s, False, p) + ".json")).write_text(json.dumps(r))
    try:
        A.read(d, d / "o", page(d, "FROZEN"))
    except SystemExit as e:
        assert "a_pilot_v7_s5201" in str(e)
    else:
        raise AssertionError("read with a life away")
    assert A.read(d, d / "o", page(d, "FROZEN"), lost=["a_pilot_v7_s5201"])["says"].startswith(YES)


if __name__ == "__main__":
    for k, t in list(globals().items()):
        if k.startswith("test_"):
            t()
            print("ok", k, flush=True)
