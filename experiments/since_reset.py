"""Does he starve more the longer it is since his nets were redrawn? A count over life records on file; no life flown, decides nothing.

    python -m experiments.since_reset

K1 redraws his nets every 50,000 decisions. The phase of a starvation is the decision he died at, modulo 50,000. Every phase holds the
same number of decisions, so counts are rates. Seen first on two arms pooled (12-23), then written down with its controls: the untrained
twin (lr 0: also redrawn, never learns) must show no rise. Primary: starvations in phase 40-50k against 10-20k, seed by seed; the first
10,000 are left out, a redrawn brain is still relearning there."""
import glob
import json
from math import comb

EVERY, SKIP = 50_000, 200_000


def phases(lives, skip=SKIP):
    t, c = 0, [0] * 5
    for l in lives:
        t += l["decisions"]
        if t > skip and l["cause"] == "energy":
            c[min(t % EVERY // 10_000, 4)] += 1
    return c


def main(pats=("/data/jack-logs/forge/r3/chains/*.json", "/data/jack-logs/h1m/chains/*.json")):
    arms, why = {}, {}
    for f in sorted(x for p in pats for x in glob.glob(p)):
        for k, c in json.load(open(f))["cells"].items():
            if "lives" in c and c.get("T") == 1_000_000:
                a, s = k.rsplit("_s", 1)
                arms.setdefault(a, {})[s] = c["lives"]
                why[a] = c.get("param_resets_done")
    for a, cells in sorted(arms.items()):
        for name, skip in (("after 200k", SKIP), ("after 500k", 500_000)):
            P = {s: phases(L, skip) for s, L in cells.items()}
            up, down = sum(p[4] > p[1] for p in P.values()), sum(p[4] < p[1] for p in P.values())
            n = up + down
            p2 = min(1, 2 * sum(comb(n, j) for j in range(max(up, down), n + 1)) / 2 ** n) if n else 1
            print(f"{a:12s} {name}: {len(P)} seeds, redraws {why[a]}, starved by phase {[sum(x) for x in zip(*P.values())]}, "
                  f"last over second: up {up}, down {down} (two-sided p {p2:.3f})")


if __name__ == "__main__":
    # planted: one starvation at 45,000 past a redraw and one at 12,000 past the next, counted where they fell; early ones dropped
    L = [dict(decisions=245_000, cause="energy"), dict(decisions=17_000, cause="energy"), dict(decisions=100, cause="capped")]
    assert phases(L) == [0, 1, 0, 0, 1] and phases([dict(decisions=30_000, cause="energy")]) == [0] * 5
    main()
