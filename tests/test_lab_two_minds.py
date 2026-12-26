"""python -m tests.test_lab_two_minds  (jack-std)"""
from experiments import hand_over as t
from experiments import lab_two_minds as L


def main():
    assert [L.at_wheel("P", k) for k in (0, 49, 50, 99, 100)] == [True, True, False, False, True]
    assert [L.at_wheel("born", k) for k in (0, 50)] == [False, True] and L.at_wheel("O", 70)
    assert L.other(1468) == 1470 and L.other(1470) == 1461 and all(L.other(b) != L.NEWBORN for b in L.BORN)
    # handing the wheel to himself must repeat a filed life (birth 20206 of 1466, fed 5 decisions after it went dry): the switch adds nothing
    z = L.net(1466)
    r, f = L.life(z, z, 20206, "W", "P", 450), t.filed()[(1466, 20206, "W")]
    assert (r["end"], r["n"], r["dry"]) == (f["end"], f["n"], f["dry"]), (r, f)
    # the reader, on planted lives
    old = {(1, s, "W"): dict(brain=1, seed=s, of="W", arm="WB", end="energy", n=9, dry=1) for s in range(8)}
    born = [dict(brain=1, seed=50, of="W", arm="W", end="ate", n=9, dry=None)]

    def R(pb, ob, nb, p="ate"):
        rows = [dict(brain=1, seed=s, of="W", arm=x, end=e, n=9, dry=1, looks=1, on=0) for s in range(8) for x, e in (("PB", pb), ("OB", ob), ("NB", nb))]
        o = L.read(rows + [dict(brain=1, seed=50, of="W", arm="P", end=p, n=9, dry=None, looks=1, on=0)], old, born)
        return o["READ"], o["FAULT"]
    a, e = "ate", "energy"
    assert R(a, a, e) == ("ALIVE", "OWN") and R(a, e, a) == ("DEAD", "SHARED") and R(e, a, e) == ("DEAD", "OWN")
    assert R(a, a, e, p=e)[0] == "THIN", "harm in ordinary births must block a yes"
    print("PASS")


if __name__ == "__main__":
    main()
