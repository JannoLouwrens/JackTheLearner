"""The marks ride beside his senses and change nothing else; his own mark says the eaten food, the zero twin says nothing."""
import numpy as np

from experiments import ripe_look as RL
from experiments.j24_bins_forager import BinsForager
from experiments.own_mark import OwnMark


def live(mode, n=400):
    e = RL.room(20353)
    if mode:
        e = OwnMark(e, mode, 3)
    f, O, meals = BinsForager(5), [], 0
    o, _ = e.reset(seed=20353)
    for _ in range(n):
        O.append(np.array(o))
        o, _, term, trunc, info = e.step(f.act(o))
        if term or trunc:
            o, _ = e.reset()
            f.new_life()
    return np.array(O)


def test_beside_and_alone():
    plain, own, zero = live(None), live("own"), live("zero")
    assert own.shape[1] == plain.shape[1] + 16
    assert (own[:, :-16] == plain).all() and (zero[:, :-16] == plain).all()
    assert not zero[:, -16:].any()
    x = own[:, -16:]
    assert x.max() == 1.0 and (x >= 0).all()                         # he ate, and the food at his mouth was marked at once
    assert not x[own[:, :16] == 0].any()                             # a mark is only ever shown on a food he sees
