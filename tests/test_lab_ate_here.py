"""The mark reads his senses only; the rule can say each of its four words."""
import numpy as np

from experiments import lab_ate_here as L


def look(food_bin, dist, fed=False, fwd=0.0, n=120):
    o = np.zeros(n)
    o[food_bin] = 1 - dist / L.RANGE
    o[16 * 3:16 * 4] = np.linspace(.2, .6, 16)                       # walls, so the room does not turn
    o[L.FWD], o[L.E_DOT] = fwd, 1.0 if fed else -1.0
    return o


def test_marks_the_eaten_food_and_not_another():
    m = L.Mark(0)
    m.look(look(0, .4))
    assert m.look(look(0, .4, fed=True))[0] == 0
    a = m.look(look(8, 4.0))
    assert np.isinf(a).all()                                         # another food, far off: not marked
    assert m.look(look(0, .4))[0] == 2                               # the eaten one again: its age


def test_walks_away_and_still_knows_it():
    m = L.Mark(0)
    m.look(look(0, .4, fwd=-1.0))
    m.look(look(0, .4, fed=True, fwd=-1.0))
    for k in range(1, 11):                                           # backing off 2 m with the food out of sight
        o = look(0, .4, fwd=-1.0)
        o[0] = 0
        m.look(o)
    assert np.isfinite(m.look(look(0, 2.6, fwd=-1.0))[0])


def test_judge_can_say_all_four():
    f = lambda **k: L.judge({a: [k[a]] * 8 for a in L.ARMS})["says"]
    assert f(T=10, S=17, M=15, F=10, G50=11) == "ALIVE"
    assert f(T=10, S=17, M=12, F=10, G50=11) == "THIN"
    assert f(T=10, S=17, M=15, F=16, G50=11) == "DEAD"
    assert f(T=10, S=12, M=15, F=10, G50=11) == "VOID"
