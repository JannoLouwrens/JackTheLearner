"""What goes wrong late in a reset cycle? A look at the learning traces on file (since_reset.py found the rise). No life flown, decides nothing.

    python -m experiments.reset_decline

K1 redraws his nets every 50,000 decisions; the trace has his critic's value, action spread and temperature every 5,000.
Written before the numbers below were seen (the phase medians of the trace HAD been seen: temperature and value both climb all cycle):
  1 INFLATED  the critic promises more than he gets: value / real return passes 1 late in the cycle, where it did not early.
              real return = pay a decision / (1 - 0.995); each life's pay is spread evenly over it, so it is right to about one window.
  2 STAYS     a cycle that starved him in 30-40k starves him in 40-50k more often than chance: a brain that broke, not bad luck.
  3 MARKED    the trace at a window's START tells the windows he then starves in from the same seed's same phase in other cycles.
2 and 3 shuffle cycles inside seed x phase (10,000 times), so neither the seed nor the phase can make them true. Six marks are tried in 3:
only p < .008 counts.
Added after the first read: 3 again with each seed x phase's straight-line drift over the cycles removed, because a constant mark still
"told" (ties fall in cycle order, and he starves less with age); and the last line of each arm. The never-trained twin must show nothing in 3 but may in 2 (it cannot learn, yet every redraw is another brain)."""
import glob
import json

import numpy as np

EVERY, LATE, W, N = 50_000, 500_000, 10_000, 10_000
MARKS = {"value": lambda r: -r["actor_loss"], "temperature": lambda r: r["ent_coef"], "critic_loss": lambda r: r["critic_loss"],
         "saturated": lambda r: r["sat"], "spread": lambda r: float(np.mean(r["std"])), "lean": lambda r: float(np.mean(np.abs(r["mean"])))}


def windows(cell):
    """[cycle, phase] over the late half: starved (0/1), pay a decision, and each mark at the window's start and end."""
    pay, starved, t = np.zeros(1_000_000), np.zeros((10, 5)), 0
    for l in cell["lives"]:
        n = l["decisions"]
        pay[t:t + n] = l["reward"] / max(n, 1)
        t += n
        if l["cause"] == "energy" and LATE < t <= 1_000_000:
            starved[(t - 1 - LATE) // EVERY, (t - 1) % EVERY // W] = 1
    row = {r["t"]: r for r in cell["trace"] if "actor_loss" in r}
    at = lambda f, t: f(row[t]) if t in row else np.nan
    grid = lambda f, off: np.array([[at(f, LATE + c * EVERY + p * W + off) for p in range(5)] for c in range(10)])
    return dict(starved=starved, pay=pay[LATE:].reshape(10, 5, W).mean(2), start={k: grid(f, 0) for k, f in MARKS.items()}, end=grid(MARKS["value"], W))


def stays(S, rng):
    """S [seed, cycle, phase]: cycles starved in both of the last two windows, beside chance."""
    a, b = S[:, :, 3], S[:, :, 4]
    real = (a * b).sum()
    fake = np.array([(a * rng.permuted(b, axis=1)).sum() for _ in range(N)])
    return int(real), round(float(fake.mean()), 1), (1 + (fake >= real).sum()) / (N + 1)


def marked(S, X, rng):
    """Phases 10-50k. Mean rank (0-1) of the starved windows among the same seed's same phase; 0.5 = no mark. Two-sided p."""
    S, X = S[:, :, 1:], X[:, :, 1:]
    r = (X.argsort(1).argsort(1) + .5) / X.shape[1]
    real = (r * S).sum() / S.sum()
    fake = np.array([(r * rng.permuted(S, axis=1)).sum() for _ in range(N)]) / S.sum()
    return round(float(real), 3), (1 + (abs(fake - .5) >= abs(real - .5) - 1e-12).sum()) / (N + 1)


def unaged(X):
    """X with its straight-line drift over the ten cycles taken out, inside each seed x phase."""
    c = np.arange(X.shape[1])[None, :, None] - (X.shape[1] - 1) / 2
    return X - (X * c).sum(1, keepdims=True) / (c ** 2).sum() * c


def tied(S, X, rng):
    """Correlation of mark and starving, both with the drift out; cycles shuffled inside seed x phase. Two-sided p."""
    S, X = unaged(S[:, :, 1:]), unaged(X[:, :, 1:].argsort(1).argsort(1).astype(float))
    S, X = S - S.mean(1, keepdims=True), X - X.mean(1, keepdims=True)
    k = np.sqrt((S ** 2).sum() * (X ** 2).sum()) + 1e-12
    fake = np.array([(X * rng.permuted(S, axis=1)).sum() for _ in range(N)]) / k
    real = (X * S).sum() / k
    return round(float(real), 3), (1 + (abs(fake) >= abs(real) - 1e-12).sum()) / (N + 1)


def main(pats=("/data/jack-logs/forge/r3/chains/*.json", "/data/jack-logs/h1m/chains/*.json")):
    arms = {}
    for f in sorted(x for p in pats for x in glob.glob(p)):
        for k, c in json.load(open(f))["cells"].items():
            if c.get("T") == 1_000_000 and "lives" in c and "param_resets" in c:      # fixed-clock redraws only (P2's wait for a death)
                a, s = k.rsplit("_s", 1)
                arms.setdefault(a, {})[s] = windows(c)
    for a, cells in sorted(arms.items()):
        rng, C = np.random.default_rng(0), [cells[s] for s in sorted(cells)]
        S = np.stack([c["starved"] for c in C])
        pay = np.stack([c["pay"] for c in C]).mean((0, 1)) * 200
        val = np.nanmean(np.stack([c["end"] for c in C]), (0, 1))
        print(f"\n{a}: {len(C)} seeds, windows starved in by phase {S.sum((0, 1)).astype(int).tolist()} of {10 * len(C)}")
        print("  1 value", val.round(1).tolist(), "real return", pay.round(1).tolist(), "ratio", (val / pay).round(2).tolist())
        print("  2 both of the last two windows: %d, by chance %.1f, p %.4f" % stays(S, rng))
        for m in MARKS:
            X = np.stack([c["start"][m] for c in C])
            print("  3 %-12s rank %.3f p %.4f; drift with age removed: r %.3f p %.4f" % (m, *marked(S, X, rng), *tied(S, X, rng))
                  if np.ptp(X) else f"  3 {m:12s} never changes")
        P = np.stack([c["pay"] for c in C]).mean(1) * 200
        good = P[:, 1:3].mean(1)
        print(f"  seen after: income 40-50k below 10-30k on {(P[:, 4] < good).sum()} of {len(C)} seeds, {100 * (P[:, 4].mean() / good.mean() - 1):+.0f} %; "
              f"a cycle earns {P.mean():.1f}, all of it at the 10-30k level {good.mean():.1f}")


def planted():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(10, 10, 5))
    luck = (rng.random((10, 10, 5)) < .2).astype(float)
    assert marked((X > 1).astype(float), X, rng)[1] < .001 and marked(luck, X, rng)[1] > .01
    broke = (rng.random((10, 10, 1)) < .3) * np.ones(5)
    assert stays(broke, rng)[2] < .001 and stays(luck, rng)[2] > .01
    seedy = (rng.random((10, 10, 5)) < np.linspace(0, .8, 10)[:, None, None]).astype(float)      # a bad seed is not a cycle that broke
    assert stays(seedy, rng)[2] > .01
    age = np.arange(10)[None, :, None] + .5 * X                 # drifts with age and tells nothing else; starving fades with age too
    fades = (rng.random((10, 10, 5)) < np.linspace(.9, .1, 10)[None, :, None]).astype(float)
    assert marked(fades, age, rng)[1] < .001 and tied(fades, age, rng)[1] > .01 and tied((X > 1).astype(float), X, rng)[1] < .001
    w = windows(dict(lives=[dict(decisions=545_000, reward=0, cause="capped"), dict(decisions=1_000, reward=500, cause="energy")], trace=[]))
    assert w["starved"].sum() == 1 and w["starved"][0, 4] == 1 and abs(w["pay"][0, 4] * W - 500) < 1e-6


if __name__ == "__main__":
    planted()
    main()
