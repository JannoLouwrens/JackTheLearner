"""J69 (prereg/a_eye_paired.md): eight pairs that share no room, known jobs, a rule whose every line can be reached, one read, no early flight.

    PYTHONPATH=. nice -n 19 /data/venvs/jack-std/bin/python tests/test_a_eye.py
"""
import json
import sys
import tempfile
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
from experiments.brain_a import a_eye as E, a_v7 as A, in_world as W     # noqa: E402
from test_a_v7 import die, page, rec                                    # noqa: E402

YES, NO, OPEN = "SEEING HELPS A ON H", "NOT SHOWN", "NOT ANSWERED"


def planted(see=1.0, blind=0.5, dead=(1, 3)):
    out = {}
    for p, s in E.lives():
        i = E.SEEDS.index(s)
        r = rec(p, s, (see if p == "eh" else blind) * (1 + i / 100), world=W.PILOTS[p]["world"])
        die(r, dead[p == "ehz"])
        out[(p, s)] = r
    return out


says = lambda r: E.judge(r)["says"]


def test_seeds_and_jobs():
    s = E.SEEDS
    assert len(s) == 8 and min(b - a for a, b in zip(s, s[1:])) >= W.NUM_ENVS
    rooms = lambda seeds: {x + i for x in seeds for i in range(W.NUM_ENVS)}
    assert not rooms(s) & rooms([x for k, v in W.PILOTS.items() if k not in ("eh", "ehz") for x in v["seeds"]]), "no room any A life has lived"
    for new, old, seed in (("eh", "h2", 4105), ("ehz", "hz", 4105)):
        got, was = W.pilot_kernel_body(4111, False, new), W.pilot_kernel_body(seed, False, old)
        for a in ("deadline_s=PILOT_DEADLINE_S,", "deadline_s=14400,"):
            was = was.replace(a, "deadline_s=14040,")
        assert got == was.replace(f"'a_pilot_{old}_s{seed}', {seed}", f"'a_pilot_{new}_s4111', 4111") and got != W.pilot_kernel_body(4115, False, new)
    assert W.PILOTS["eh"]["world"] == "e2h" and W.PILOTS["ehz"]["world"] == "e2hz" and E.lives(4) == E.lives()[:8]


def test_the_command_names_the_right_life():
    """`--ehz` must not be taken for `--hz` or `--eh`: read the pilot the launcher would submit."""
    import experiments.gpu as G
    seen, keep = [], (G.build_job, G.submit)
    G.build_job, G.submit = lambda body: body, lambda body, **k: seen.append((body, k)) or type("S", (), dict(backend="", ok=False, job_id="", message=""))
    try:
        for p in ("eh", "ehz", "v7", "v7z"):
            seed = W.PILOTS[p]["seeds"][0]
            assert W.main(["in_world", "kernel", "--pilot", str(seed), "--" + p]) == 1
            assert seen[-1][0] == W.pilot_kernel_body(seed, False, p) and seen[-1][1]["est_hours"] == 4.0
    finally:
        G.build_job, G.submit = keep


def test_every_line():
    assert says(planted()) == YES + ": he eats more and starves less"
    assert says(planted(dead=(3, 3))) == YES + ": he eats more"
    assert says(planted(blind=1.0)) == YES + ": he starves less"
    assert says(planted(blind=1.0, dead=(3, 3))) == NO and says(planted(see=0.5, blind=1.0, dead=(3, 1))) == NO
    assert says(planted(blind=0.85, dead=(3, 3))) == NO, "sure but under 1.25 x"
    assert says(planted(blind=1.0, dead=(7, 9))) == NO, "sure but over 0.67 x"
    assert says(planted(dead=(3, 2))).startswith(NO + ": food and staying alive"), "eats twice as much, starves more"
    assert says(planted(blind=1.1)).startswith(NO + ": food and staying alive"), "starves less, eats a little less"
    assert says(planted(0, 0, (0, 0))) == NO
    r = planted()
    for s in E.SEEDS[:3]:
        r[("ehz", s)] = rec("ehz", s, 5.0, world="e2hz")
    assert says(r) == NO, "three pairs of eight against him"


def test_lost_pairs():
    r = planted()
    r.pop(("eh", 4111))
    r[("ehz", 4115)].update(world="e2h")                               # a seeing life filed as a blind one
    j = E.judge(r)
    assert j["says"].startswith(YES) and set(j["lost"]) == {4111, 4115} and len(j["pairs"]) == 6
    r[("eh", 4119)].update(rc=1)
    assert says(r).startswith(OPEN)


def test_the_flight():
    d = Path(tempfile.mkdtemp())
    src, out, flown = d / "src", d / "out", []
    src.mkdir()

    def launch(p, s):
        flown.append((p, s))
        (src / (W.pilot_name(s, False, p) + ".json")).write_text(json.dumps(planted()[(p, s)]))
        return 0
    k = dict(src=src, out=out, prereg=page(d, "FROZEN"), left=lambda: 99.0, launch=launch, sleep=lambda n: None, may=lambda: None)
    assert E.fly(4, **k) == 0 and flown == E.lives(4) and not (out / "read.json").exists(), "the first week is not opened"
    try:
        E.read(src, out, k["prereg"])
    except SystemExit as e:
        assert "not home" in str(e) and "4127" in str(e)
    else:
        raise AssertionError("read at half time")
    assert E.fly(8, **k) == 0 and flown == E.lives() and json.loads((out / "read.json").read_text())["says"].startswith(YES)
    try:
        E.read(src, out, k["prereg"])
    except SystemExit as e:
        assert "already read" in str(e)
    else:
        raise AssertionError("read twice")


def test_the_door():
    d, e = Path(tempfile.mkdtemp()), Path(tempfile.mkdtemp())
    other = lambda word: page(e, word)
    assert "not FROZEN" in E.why_not(page(d, "DRAFT"), other("DRAFT"), d / "r.json")
    assert E.why_not(page(d, "FROZEN"), other("DRAFT"), d / "r.json") is None
    assert "hours are its" in E.why_not(page(d, "FROZEN"), other("FROZEN"), d / "r.json")
    (d / "r.json").write_text("{}")
    assert E.why_not(page(d, "FROZEN"), other("FROZEN"), d / "r.json") is None


def test_the_rule_fails_when_the_eye_is_worth_nothing():
    import contextlib
    import io
    with contextlib.redirect_stdout(io.StringIO()):
        rows = E.odds(600)
    cells = lambda r: [v["yes"] for k, v in r.items() if "pairs" in k]
    assert max(cells(rows[0])) <= 0.07 and min(cells(rows[3])) >= 0.93, (rows[0], rows[3])


if __name__ == "__main__":
    for k, t in list(globals().items()):
        if k.startswith("test_"):
            t()
            print("ok", k, flush=True)
