"""b_late_rate_probe: the drop share sees the straddling life and the unfinished last life; frozen = s2_cell."""
from experiments.b_late_rate_probe import probe


def _l(dec, floor, cause="energy"):
    return {"decisions": dec, "floor_meals": floor, "apples": 0, "cause": cause}


def test_drop_share_counts_straddle_and_unfinished():
    # T 300k, late from 150k (E2CM arm). Lives: [0,140k) 0 meals; [140k,160k) 10 meals (half in window);
    # [160k,200k) 20 meals counted; [200k,300k) 30 meals unfinished.
    cell = {"pilot_arm": "E2CM-H", "seed": 1, "T": 300_000, "decisions": 300_000, "rc": 0,
            "lives": [_l(140_000, 0), _l(20_000, 10), _l(40_000, 20), _l(100_000, 30, "unfinished")]}
    p = probe(cell)
    assert p["frozen_late_meals_a_life"] == 20.0 and p["late_lives"] == 1
    assert abs(p["share_dropped"] - (1 - 20 / 55)) < 1e-9          # in window 5 + 20 + 30
    assert abs(p["late_rate_per_1k"] - 1000 * 55 / 150_000) < 1e-9
    assert p["unfinished_meals"] == 30


def test_mutant_ignoring_unfinished_would_read_zero_drop():
    cell = {"pilot_arm": "S2-B", "seed": 1, "T": 1_000_000, "decisions": 1_000_000, "rc": 0,
            "lives": [_l(500_000, 0), _l(400_000, 40), _l(100_000, 60, "unfinished")]}
    p = probe(cell)
    assert abs(p["share_dropped"] - 0.6) < 1e-9 and p["frozen_late_meals_a_life"] == 40.0
