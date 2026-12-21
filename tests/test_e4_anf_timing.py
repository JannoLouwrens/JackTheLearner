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


def test_whole_price_bills_evals_and_warmup():
    """MUTANT guard: the trained-only price omitted 200 evals a life; on the T4 probe
    those cost ~2/3 as much again as the training. The whole price must carry them."""
    from experiments import e4_anf_run
    assert t.EVAL_EVERY == e4_anf_run.EVAL_EVERY
    n_ev = t.T // t.EVAL_EVERY                       # 6 evals in a timing cell

    def cell(rate, ev_s, warm_s):
        tw = (t.T - t.LEARNING_STARTS) / rate
        return {"jax_backend": "gpu", "steps_per_wall_s": rate, "trained_wall_s": tw,
                "eval_wall_s": ev_s * n_ev, "wall_s": warm_s + tw + ev_s * n_ev}
    r = t.read({"cells": {"anf": cell(100.0, 6.0, 30.0), "dense": cell(125.0, 6.0, 30.0)}},
               "kaggle-gpu")
    want_anf = (30.0 + 975_000 / 100.0 + 200 * 6.0) / 3600
    assert abs(r["hours_a_run_whole"]["anf"] - want_anf) < 1e-9
    assert abs(r["session_h_for_10_runs_whole"] - want_anf * 5) < 1e-9
    assert r["session_h_for_10_runs_whole"] > r["session_h_for_10_runs"] + 1.5
    # a cell without its eval clock gets no whole price, never a trained-only one under that name
    r = t.read({"cells": {"anf": _cell("gpu", 50.0), "dense": _cell("gpu", 100.0)}}, "kaggle-gpu")
    assert "session_h_for_10_runs_whole" not in r and "slowest_rate" in r


def test_read_says_whether_a_life_fits_one_session():
    """MUTANT guard: part (a)'s chain has no resume, so a life past the 12 h Kaggle cap
    is cut and scores nothing; a cheap kernel-h total must not hide that. The fit
    counts the slower arm AND the session's setup."""
    n_ev = t.T // t.EVAL_EVERY

    def cell(rate, ev_s=4.0, warm_s=60.0):
        tw = (t.T - t.LEARNING_STARTS) / rate
        return {"jax_backend": "cpu", "steps_per_wall_s": rate, "trained_wall_s": tw,
                "eval_wall_s": ev_s * n_ev, "wall_s": warm_s + tw + ev_s * n_ev}
    # box-like rate: 26.6 steps/s -> ~10.5 h a life: fits under 10.8 h
    r = t.read({"cells": {"anf": cell(26.6), "dense": cell(27.3)}, "setup_s": 60.0}, "kaggle-cpu")
    assert 10.0 < r["session_h_one_kernel"] < 10.8 and r["life_fits_session"] is True
    # 15 % slower anf: ~12.2 h: does NOT fit, though dense alone would (slower arm decides)
    r = t.read({"cells": {"anf": cell(22.6), "dense": cell(27.3)}, "setup_s": 60.0}, "kaggle-cpu")
    assert r["life_fits_session"] is False
    # setup counts: a life at 10.75 h fits alone, not with a 10-min setup
    rate = 975_000 / ((10.75 * 3600) - 60.0 - 200 * 4.0)
    r = t.read({"cells": {"anf": cell(rate), "dense": cell(rate)}}, "kaggle-cpu")
    assert r["life_fits_session"] is True
    r = t.read({"cells": {"anf": cell(rate), "dense": cell(rate)}, "setup_s": 600.0}, "kaggle-cpu")
    assert r["life_fits_session"] is False


if __name__ == "__main__":  # no pytest in the project venv
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("PASS", name)
