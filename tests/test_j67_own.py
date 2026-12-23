"""J67 (1): the reader finds every line it can say, refuses a short record, and the cells live in the food-only room."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments import j67_own as J, stage2_venue as V, stage2_venue_repeat as RP, stage2_venue_v6 as V6  # noqa: E402


def raw(level, two=None, **kw):
    return {"world": J.WORLD, "cells": {f"{f}|{s}": dict(world=J.WORLD, forager=f, seed=s, decisions=V.N_DEC,
            all_per_1k=level.get(f, 1.0), per_1k=(two or level).get(f, 1.0), **kw) for f, s in J.cells()}}


def main():
    assert len(J.cells()) == 45
    for level, want in (({"M": 1.4}, "NOT ANSWERED"), ({"M": 3, "M-x": 1.3, "Mo": 2}, "NOT ANSWERED"), ({"M": 3, "Mo": 1.6}, "TODAY'S"), ({"M": 3, "Mg": 1.6}, "HE NEEDS"),
                        ({"M": 3, "Mt": 1.6}, "A SENSE READ FIVE"), ({"M": 3}, "ADDING UP"),
                        ({"M": 3, "Mt": 1.6, "Mt-x": 1.3}, "ADDING UP")):
        got = J.judge(raw(level))
        assert got["says"].startswith(want), (level, got["says"])
    got = J.judge(raw({"M": 3, "Mo": 1.6}, two={"M": 3}))                  # the two rulers disagree: all meals decide
    assert got["says"].startswith("TODAY'S") and got["beside_two_food_count"]["says"].startswith("ADDING UP")
    for spoil in (lambda c: c.pop("Mg|4513"), lambda c: c["R|4511"].update(decisions=39_999),
                  lambda c: c["M|4512"].update(error="x"), lambda c: c["Mt|4515"].update(world="V6s")):
        r = raw({"M": 3})
        spoil(r["cells"])
        try:
            J.judge(r)
        except V.Refused:
            continue
        raise AssertionError("a short record was read")
    with V6.world(J.WORLD, J.ROOM):
        env = V.make_env(J.WORLD, 4498)
    assert env.food_sight_range == 1.5 and getattr(env, "sight_range", None) in (None, 8.0), env.__dict__.get("sight_range")
    a = J.one("Mt", 4498, 1500)
    assert a["decisions"] == 1500 and a["lost"] and "all_per_1k" in a
    print("test_j67_own: ALL PASS")


if __name__ == "__main__":
    main()
