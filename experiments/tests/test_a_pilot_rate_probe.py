"""a_pilot_rate_probe: the late rate sees an unfinished eating life the frozen per-life read drops."""
from experiments.brain_a.a_pilot_rate_probe import probe, rate


def _life(start, dec, meals, cause="energy"):
    return {"start": start, "decisions": dec, "meals": meals, "cause": cause, "train": True}


def test_unfinished_eating_life_is_seen_by_rate_not_by_frozen_read():
    # per-env decisions; x4 envs -> total. Late window 150k-300k total = 37.5k-75k per env.
    lives = [_life(0, 37_500, 0), _life(37_500, 2_500, 0), _life(40_000, 35_000, 70, "unfinished"),
             {"start": 0, "decisions": 100, "meals": 99, "cause": "energy", "train": False}]
    p = probe({"lives": lives})
    assert p["frozen_late_meals_a_life"] == 0.0          # only the starved finished life counts
    assert abs(p["late_rate_per_1k"] - 1000 * 70 / (4 * 37_500)) < 1e-9
    assert abs(p["share_of_late_meals_dropped"] - 1.0) < 1e-9
    assert p["unfinished_meals"] == [70]                  # test episode (train False) never counted


def test_prorates_a_straddling_life():
    # one life of 20k per-env decisions straddling 37.5k: half its decisions (and meals) fall in the window
    assert abs(rate([_life(27_500, 20_000, 40)], 150_000, 300_000) - 1000 * 20 / 40_000) < 1e-9

