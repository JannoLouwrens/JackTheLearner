"""What size settles "scrambled memory is worth no more than R" (M-x < 1.2 R)? Sizing for the next gate; decides nothing.
Counts drawn as negative binomial, spread from the V6 gate's own cells (all meals). True ratio 1.0 should pass, 1.4 should not."""
import json
import numpy as np
from pathlib import Path
c = json.loads((Path(__file__).parent / "stage2_venue_v6.json").read_text())["cells"]
rng = np.random.default_rng(0)
n = lambda w, f: np.array([c[f"{w}|{f}|{s}"]["all_per_1k"] * 40 for s in range(4501, 4506)])
for w in ("V6", "V6s"):
    print(w, {f: "mean %.0f var/mean %.1f" % (n(w, f).mean(), n(w, f).var(ddof=1) / n(w, f).mean()) for f in ("R", "M-x", "M")})
def nb(m, phi, size):
    return rng.negative_binomial(m / (phi - 1), 1 / phi, size)
def rates(dec_k, seeds, need, phi, r):
    m = 2.2 * dec_k
    R, X = nb(m, phi, (20000, seeds)), nb(m * r, phi, (20000, seeds))
    return ((X < 1.2 * R).sum(1) >= need).mean(), (X.sum(1) < 1.2 * R.sum(1)).mean()
for phi in (1.5, 3.0):
    for dec_k, seeds, need in ((40, 5, 4), (40, 10, 8), (80, 5, 4), (80, 10, 8), (160, 5, 4)):
        print("spread", phi, f"{seeds} seeds x {dec_k}k, need {need}:",
              "  ".join("true %.1f vote %.2f sum %.2f" % (r, *rates(dec_k, seeds, need, phi, r)) for r in (1.0, 1.1, 1.4)))
