"""J63, after the read: can a next world pass the venue gate at all? Sizing only; decides nothing.

The gate asks P >= 3 R (headroom) AND R >= 2 W (alive). Together: P >= 6 W, and R inside [2 W, P / 3].
Neither P (told where food is) nor W (never looks) depends on sight, so no `sight_range` can open that window.

    python -m experiments.stage2_venue_sizing              the window per held world and seed
    python -m experiments.stage2_venue_sizing R 1.5 4498 20000    one forager cell on V2 at another sight
"""
import json
import sys

from experiments import stage2_venue as V

HELD = V.ROOT / "docs/research/prereg/stage2_venue_result/stage2_venue.json"


def window(p: float, w: float) -> tuple:
    """(lowest, highest) R that passes (a) and (c) together; empty when lowest > highest."""
    return V.ALIVE * w, p / V.HEADROOM


def table(cells: dict) -> dict:
    out = {}
    for w in V.WORLDS:
        rows = [window(cells[(w, "P", s)], cells[(w, "W", s)]) for s in V.SEEDS]
        # the one R that passes on most seeds, were R the same on all of them
        best = max(((sum(lo <= r <= hi for lo, hi in rows), r) for r in {x for lohi in rows for x in lohi}))
        out[w] = {"rows": rows, "open": sum(lo <= hi for lo, hi in rows), "best_seeds": best[0], "best_R": best[1]}
    return out


if __name__ == "__main__":
    a = sys.argv[1:]
    if a:
        V.WORLDS["V2"] = dict(V.WORLDS["V2"], sight_range=float(a[1]))
        r = V.run_cell("V2", a[0], int(a[2]), int(a[3]))
        r.pop("lives")
        print(json.dumps(dict(r, sight=float(a[1]))), flush=True)
    else:
        assert window(6.0, 1.0) == (2.0, 2.0) and window(5.9, 1.0)[0] > window(5.9, 1.0)[1]
        for w, t in table(V.load(HELD)).items():
            print(w, "R must lie in", "  ".join(f"[{lo:.2f}, {hi:.2f}]" + ("" if lo <= hi else " EMPTY")
                                                for lo, hi in t["rows"]),
                  f"| open on {t['open']}/5; best single R {t['best_R']:.2f} passes {t['best_seeds']}/5", flush=True)
