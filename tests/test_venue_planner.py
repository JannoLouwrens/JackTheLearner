"""J63: L is P but for the choice of food, can really plan where planning pays, and its read can say every line.

    PYTHONPATH=. nice -n 19 /data/venvs/jack-std/bin/python tests/test_venue_planner.py
"""
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from experiments import stage2_venue as V              # noqa: E402
from experiments import stage2_venue_planner as L      # noqa: E402
from experiments import stage2_venue_v6 as V6          # noqa: E402


def test_with_Ps_choice_he_is_P():
    for w in L.WORLDS:
        with V6.world(w, V6.GATE[w]):
            p = V.run_cell(w, "P", 4497, 1500)
        q = L.cell(w, 4497, 1500, L.nearest_up)
        assert p["lives"] == q["lives"], w
    assert sum(x["all_meals"] for x in p["lives"]) > 3


def eats(choose, foods, regrow=250, v=0.07, n=20000):
    """A point that walks: the known answer, with no body to blame."""
    me, up, meals = np.zeros(2), [0.0] * len(foods), 0
    for t in range(n):
        ready = [max(0.0, u - t) for u in up]
        i = choose(me, foods, ready)
        if i is None:
            continue
        d = math.dist(me, foods[i])
        me = foods[i].copy() if d <= v else me + (foods[i] - me) * v / d
        if d <= v and ready[i] <= 0:
            meals, up[i] = meals + 1, t + regrow
    return meals


def test_known_answer_a_planner_wins_where_planning_pays():
    """Two foods side by side, one far off: the nearest-first walker is drawn away and pays the long walk both ways."""
    plan = lambda m, f, r: L.best_first(m, f, r, 250, 0.07)
    trap = np.array([[0.0, 0.0], [1.0, 0.0], [30.0, 0.0]])
    assert eats(plan, trap) >= 1.5 * eats(L.nearest_up, trap)
    for s in range(3):                                          # and he never loses much on a plain room
        f = np.random.RandomState(s).uniform(-8, 8, (3, 2))
        assert eats(plan, f, n=6000) >= 0.97 * eats(L.nearest_up, f, n=6000), s


def cells(l, p, n=V.N_DEC):
    return ({f"{w}|L|{s}": {"all_per_1k": l, "decisions": n} for w, s in L.todo()},
            {f"{w}|P|{s}": {"all_per_1k": p} for w, s in L.todo()})


def test_every_line_can_be_read():
    line = lambda a, b: L.judge(a, b)["V6"]["line"]
    assert line(*cells(10.0, 8.0)) == "PLANNING PAYS" and line(*cells(9.0, 8.0)) == "LITTLE"
    a, b = cells(9.5, 8.0)
    a["V6|L|4501"]["all_per_1k"] = a["V6|L|4502"]["all_per_1k"] = 20.0
    assert line(a, b) == "NOT SETTLED"                          # 2 of 5 seeds, though the sum is over the bar
    for bad in (cells(9.0, 8.0, n=2000)[0], dict(list(a.items())[:9])):
        try:
            L.judge(bad, b)
        except V.Refused:
            continue
        raise AssertionError("a short or missing cell was read")


def test_one_meal_ahead_is_the_food_he_can_eat_soonest():
    r = np.random.RandomState(1)
    for _ in range(50):
        me, f, up = r.uniform(-8, 8, 2), r.uniform(-8, 8, (3, 2)), list(r.uniform(-200, 250, 3).clip(0))
        soon = [max(math.dist(me, x) / L.SPEED, u) for x, u in zip(f, up)]
        assert L.Ahead(1)(me, f, up) == int(np.argmin(soon))
        assert L.Ahead(L.DEPTH)(me, f, up) == L.best_first(me, f, up, L.REGROW, L.SPEED)


def test_the_split_can_say_every_line():
    (a, p), line = cells(9.0, 8.0), lambda one: L.split(one, a, p)["V6"]["line"]
    assert line(cells(9.0, 8.0)[0]) == "TIMING" and line(cells(8.2, 8.0)[0]) == "LOOKING FURTHER ADDS"
    assert L.split(cells(8.1, 8.0)[0], cells(8.2, 8.0)[0], p)["V6"]["line"] == "NEITHER"


if __name__ == "__main__":
    for k, t in list(globals().items()):
        if k.startswith("test_"):
            t()
            print("ok", k, flush=True)
