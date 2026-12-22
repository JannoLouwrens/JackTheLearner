"""J63: the sitter holds no place, is R when food is in sight, and its read can say every one of its lines.

    PYTHONPATH=. nice -n 19 /data/venvs/jack-std/bin/python tests/test_venue_sitter.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from experiments import stage2_venue as V              # noqa: E402
from experiments import stage2_venue_sitter as S       # noqa: E402
from experiments.j24_bins_forager import N_BINS, BinsForager   # noqa: E402


def test_is_R_until_he_eats():
    """Before any meal: R, action for action. He is built from a meal counter alone, so no place can reach him."""
    rng, r, s = np.random.RandomState(3), BinsForager(7), S.Sitter(lambda: 0, 0.75, 7)
    for i in range(600):
        o = np.zeros(N_BINS + 4)
        if rng.rand() < 0.5:
            o[rng.randint(N_BINS)] = rng.rand()
        assert np.array_equal(r.act(o), s.act(o)), i


def test_sits_after_a_meal_then_gives_up():
    meals = [0]
    s = S.Sitter(lambda: meals[0], 0.75, 7)
    dark, food = np.zeros(N_BINS), np.eye(N_BINS)[3] * 0.9
    s.act(dark)
    meals[0] = 1
    still = [bool(np.array_equal(s.act(dark)[6:8], [0, 0])) for _ in range(600)]
    assert s.regrow == 251 and still.index(False) == int(np.ceil(1.5 * 251)) and not any(still[still.index(False):])
    meals[0] = 2
    assert s.act(food)[6:8].any() and not s.act(dark)[6:8].any()      # food in sight: he goes; out of sight again: he sits
    s.new_life()
    assert s.act(dark)[6:8].any(), "a new life must not sit for the last life's meal"


def cells(s, r, m, n=V.N_DEC):
    sit = {f"{w}|S|{x}": {"per_1k": s, "all_per_1k": 9.0, "decisions": n} for w, x in S.todo()}
    gate = {f"{w}|{f}|{x}": {"per_1k": v, "all_per_1k": 4.0} for w, x in S.todo() for f, v in (("R", r), ("M", m))}
    return sit, gate


def test_every_line_can_be_read():
    line = lambda *a: S.judge(*cells(*a))["V6"]["line"]
    assert line(3.5, 1.9, 4.2) == "NO PLACE NEEDED"
    assert line(1.9, 1.9, 4.2) == "PLACES NEEDED"
    assert line(3.0, 1.9, 4.6) == "both"
    assert line(2.8, 1.9, 4.0) == "NOT SETTLED"
    r = S.judge(*cells(0.5, 1.9, 4.2))                        # settled on the uncounted food: the two rulers part
    assert (r["V6"]["line"], r["V6 all meals"]["line"]) == ("PLACES NEEDED", "NO PLACE NEEDED") and len(r) == 4
    sit, gate = cells(3.5, 1.9, 4.2)
    for x in (4501, 4502):                                    # 3 of 5 is not enough
        sit[f"V6|S|{x}"]["per_1k"] = 2.0
    assert S.judge(sit, gate)["V6"]["staying_pays_seeds"] == 3 and S.judge(sit, gate)["V6"]["line"] == "NOT SETTLED"
    for bad in (cells(3.5, 1.9, 4.2, n=2000)[0], dict(list(sit.items())[:9])):
        try:
            S.judge(bad, gate)
        except V.Refused:
            continue
        raise AssertionError("a short or missing cell was read")


def test_real_world_and_table_put_back():
    f, w = V.make_forager, dict(V.WORLDS)
    r = S.cell("V6", 4497, 300)
    assert r["decisions"] == 300 and r["forager"] == "S" and V.make_forager is f and V.WORLDS == w


if __name__ == "__main__":
    for k, t in list(globals().items()):
        if k.startswith("test_"):
            t()
            print("ok", k)
