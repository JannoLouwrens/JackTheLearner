"""J61 step 2: the e4 timing kernel body compiles on both venues, refuses a bad pin,
and its read never turns a capped or off-venue cell into a price."""
import ast

from experiments import e4_anf_timing as t

PIN = "a" * 40


def _raises(fn, *a):
    try:
        fn(*a)
    except t.Refused:
        return
    raise AssertionError(f"{fn.__name__}{a} did not refuse")


def test_body_compiles_and_is_filled():
    for venue in t.VENUES:
        _body_ok(venue)


def _body_ok(venue):
    b = t.body(PIN, venue)
    ast.parse(b)
    import re
    left = set(re.findall(r"__[A-Z]+__", b))
    assert not left, left
    assert repr(PIN) in b and "experiments.e4_anf_run" in b
    assert ('jax[cuda12]' in b) == (venue == "kaggle-gpu")
    assert ('JAX_PLATFORMS"] = "cuda"' in b) == (venue == "kaggle-gpu")


def test_refuses_short_pin_and_unknown_venue():
    _raises(t.body, "abc", "kaggle-cpu")
    _raises(t.body, PIN, "colab")


def test_seed_is_not_a_reproduce_seed():
    assert t.SEED not in t.REPRODUCE_SEEDS


def _cell(backend, rate=None, cap=None):
    c = {"jax_backend": backend}
    if rate:
        c["steps_per_wall_s"] = rate
    if cap:
        c["capped_at_s"] = cap
    return c


def test_read_prices_only_whole_on_venue_cells():
    r = t.read({"cells": {"anf": _cell("gpu", 50.0), "dense": _cell("gpu", 100.0)}}, "kaggle-gpu")
    assert r["slowest_rate"] == 50.0
    assert abs(r["hours_a_run_trained"] - 975_000 / 50 / 3600) < 1e-9
    # MUTANT guard: a cell that ran on the CPU inside the GPU kernel is no GPU price
    r = t.read({"cells": {"anf": _cell("cpu", 50.0), "dense": _cell("gpu", 100.0)}}, "kaggle-gpu")
    assert r["not_this_venue"] == ["anf"] and "slowest_rate" not in r
    # a capped cell is a bound, never a rate
    r = t.read({"cells": {"anf": _cell("gpu", cap=1200.0), "dense": _cell("gpu", 100.0)}}, "kaggle-gpu")
    assert r["rate_below"] == {"anf": 5000 / 1200.0} and "anf" not in r["rate"]
    assert "slowest_rate" not in r     # the faster arm alone never prices the 10 runs
    r = t.read({"cells": {"anf": {"rc": 1, "error": "boom"}, "dense": _cell("cpu", 30.0)}},
               "kaggle-cpu")
    assert "slowest_rate" not in r and "anf" in r["errors"]


if __name__ == "__main__":  # no pytest in the project venv
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("PASS", name)
