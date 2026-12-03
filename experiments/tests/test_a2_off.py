"""J37: A2-off's scorer — planted cases each way. Each pass carries a case that must fail."""
from experiments.brain_a import a2_off as A


def _life(level200, level120=600.0, twin=False):
    """Episodes every 1,000 env steps (DMC: 1,000 frames, repeat 1); flat inside each bin."""
    eps = []
    for s in range(1_000, 200_001, 1_000):
        if s > 160_000:
            r = level200
        elif 80_000 < s <= 120_000:
            r = level120
        else:
            r = 100.0
        eps.append((s, 50.0 if twin else r))
    return eps


def test_band_is_ruling_154():
    assert A.BAND == (752.6, 870.2)


def test_window_is_the_40k_bin_half_open_on_the_left():
    eps = [(160_000, 0.0), (160_001, 800.0), (200_000, 820.0), (200_001, 0.0)]
    assert A.score(eps, 200_000) == 810.0
    assert A.score([(160_000, 1.0)], 200_000) is None


def test_reproduces_and_its_misses_each_way():
    twin = _life(0, twin=True)
    ok = A.judge({30: _life(800), 31: _life(820), 32: _life(780)}, twin)
    assert ok["verdict"] == "REPRODUCES" and abs(ok["mean"] - 800.0) < 1e-9
    assert A.judge({30: _life(900), 31: _life(880), 32: _life(890)}, twin)["verdict"] == "MISS ABOVE"
    assert A.judge({30: _life(700), 31: _life(740), 32: _life(720)}, twin)["verdict"] == "MISS BELOW"
    # one seed far off still judged on the MEAN (ruling 154: the 3-seed mean, not every seed)
    assert A.judge({30: _life(700), 31: _life(850), 32: _life(850)}, twin)["verdict"] == "REPRODUCES"


def test_120k_is_printed_and_decides_nothing():
    twin = _life(0, twin=True)
    r = A.judge({s: _life(800, level120=100.0) for s in A.SEEDS}, twin)
    assert r["verdict"] == "REPRODUCES" and r["beside_120K"]["deciding"] is False
    assert r["beside_120K"]["scores"][30] == 100.0


def test_twin_inside_band_voids_and_missing_runs_are_not_judged():
    seeds = {s: _life(800) for s in A.SEEDS}
    assert A.judge(seeds, _life(760))["verdict"] == "VOID"
    assert A.judge(seeds, None)["verdict"] == "NOT JUDGED"
    assert A.judge({30: _life(800), 31: _life(800)}, _life(0, twin=True))["verdict"] == "NOT JUDGED"


def test_no_extension_seed_is_accepted():
    seeds = {s: _life(800) for s in A.SEEDS}
    seeds[33] = _life(800)
    try:
        A.judge(seeds, _life(0, twin=True))
    except ValueError:
        return
    raise AssertionError("seed 33 was accepted")



def test_lost_runs_are_not_judged_ruling_163():
    """A cut, crashed, unit-failed or episode-less run is LOST: never scored from a partial window."""
    whole = {"episodes": [[190_000, 800.0, 0]], "cut": False, "rc": 0, "unit": {"ok": True}}
    assert A.run_lost(whole) is None
    for bad, why in [({"cut": True}, "cut"), ({"rc": 1}, "rc 1"), ({"rc": None}, "rc None"),
                     ({"unit": {"ok": False}}, "unit check not ok"), ({"episodes": None}, "no episode list")]:
        assert A.run_lost(dict(whole, **bad)) == why, bad
    seeds = {s: _life(800) for s in A.SEEDS}      # a crash at 190K still has episodes in the window
    r = A.judge(seeds, _life(0, twin=True), {32: "rc 1"})
    assert r["verdict"] == "NOT JUDGED" and "32" in r["why"]
    assert A.judge(seeds, _life(0, twin=True), {})["verdict"] == "REPRODUCES"

if __name__ == "__main__":
    for _n, _f in list(globals().items()):
        if _n.startswith("test_"):
            _f()
            print("PASS", _n)
