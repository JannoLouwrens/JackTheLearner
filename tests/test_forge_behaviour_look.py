"""Planted tests for the behaviour look (`experiments/forge/behaviour_look.py`).
Every expected number is worked by hand from the module's docstring.

Planted run: T = 1,000,000; the first life is 5,000 decisions and every later
life 10,000, so lives end at 5k, 15k, 25k, ... 995k, then one at 1,005k
(past T: unfinished, never counted). Late lives end in (500k, 1M]: 505k ...
995k = 50 lives. Resets every 50,000 (50k ... 950k). A late life straddles a
reset when start < r <= end: (495k,505k], (545k,555k], ... (945k,955k] = 10.
Run: /data/venvs/jackthelearner/bin/python -m tests.test_forge_behaviour_look
"""
from experiments.forge import behaviour_look as B

T = 1_000_000
GRID = list(range(50_000, 1_000_000, 50_000))


def life(n, fed=True, capped=True, intake=3.0):
    return {"decisions": n, "floor_meals": 7 if fed else 0,
            "cause": "capped" if (fed and capped) else "energy",
            "intake": intake if fed else 0.0, "basal_drain": 1.5}


def ends():
    e = [5_000]
    while e[-1] < 1_005_000:
        e.append(e[-1] + 10_000)
    return e


def cell(fail_if, resets=GRID, arm="K1", seed=1):
    lives, prev = [], 0
    for e in ends():
        lives.append(life(e - prev, fed=not fail_if(prev, e)))
        prev = e
    forge = {"settings": {"param_resets": {"L": resets}}} if resets else {"settings": {}}
    trace = [{"t": 400_000, "sat": 0.9}, {"t": 600_000, "sat": 0.2}, {"t": 900_000, "sat": 0.4}]
    return {"arm": arm, "seed": seed, "T": T, "lives": lives, "forge": forge, "trace": trace}


def straddles(s, e):
    return any(s < r <= e for r in GRID)


def test_late_scope_is_fifty_lives_and_drops_the_unfinished():
    lk = B.run_look(cell(lambda s, e: False))
    assert lk["n"] == 50 and lk["rate"] == 1.0, lk
    assert lk["meals"] == 7.0 and lk["life"] == 10_000, lk


def test_sat_reads_only_the_late_half():
    lk = B.run_look(cell(lambda s, e: False))
    assert abs(lk["sat"] - 0.3) < 1e-12, lk          # (0.2 + 0.4) / 2; 0.9 is early


def test_planted_reset_cost_shows_at_the_true_grid_only():
    rt = B.reset_test([cell(straddles)])
    assert rt["period"] == 50_000
    assert rt["true"] == {"straddle": (10, 10), "inside": (40, 0)}, rt["true"]
    for f, sp in rt["placebo"].items():
        assert sp["straddle"][1] == 0, (f, sp)        # no failing life crosses a fake reset
        assert sp["inside"][1] == 10, (f, sp)


def test_failures_away_from_resets_do_not_show_at_the_true_grid():
    # fail the lives that cross the +1/2 placebo (25k, 75k, ...): a cost with no reset behind it
    half = [r + 25_000 for r in [0] + GRID]
    rt = B.reset_test([cell(lambda s, e: any(s < r <= e for r in half))])
    assert rt["true"]["straddle"][1] == 0, rt["true"]
    assert rt["placebo"][0.5]["straddle"] == (10, 10), rt["placebo"][0.5]


def test_rate_uses_the_harness_mark_not_life_length():
    c = cell(lambda s, e: False)
    for l in c["lives"]:
        l["intake"] = 1.0                              # capped but intake < drain 1.5
    lk = B.run_look(c)
    assert lk["rate"] == 0.0 and lk["deaths"] == {"capped": 50}, lk


def test_no_reset_test_without_resets_or_with_mixed_grids():
    assert B.reset_test([cell(lambda s, e: False, resets=None)]) is None
    mixed = [cell(lambda s, e: False), cell(lambda s, e: False, resets=GRID[::2], seed=2)]
    assert B.reset_test(mixed) is None


def test_report_names_decides_nothing_and_counts_runs():
    text = B.report([cell(straddles, seed=1), cell(straddles, seed=2)], ["K1", "X"])
    assert "decides nothing" in text and "K1: 2 runs" in text and "X: no runs" in text
    assert "STRADDLE a reset fail 20/20 = 100.0%; inside one cycle 0/80 = 0.0%" in text, text


if __name__ == "__main__":
    import sys
    fails = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print("PASS", name)
            except Exception as exc:
                fails += 1
                print("FAIL", name, repr(exc))
    sys.exit(1 if fails else 0)
