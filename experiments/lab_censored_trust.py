"""LAB pilot (2026-12-15) — Person-model seat: trust that reads the SILENCE.

New reason after `lab_partial_trust.py` (12-14, DEAD by (c) by .005): under
partial checking every shipped rule DISCARDS an ignored claim his own search
did not refute. But that silence carries information. If he ignores a claim and
searches one other site and finds it EMPTY, the claim is more likely true:
  P(empty elsewhere | claim true)  = 1
  P(empty elsewhere | claim false) = 1 - q,  q = P(one other site holds food | claim false)
That is the negative-information update from Bayesian search theory (Koopman
1946; Stone 1975: a failed search lowers the searched cell's probability and
raises everyone else's). The time-decay arm re-tried a voice by FORGETTING
(the same drift hits a liar that never reformed, which cost (c)). This arm
re-tries a voice by EVIDENCE: a reformed liar's ignored claims are never
refuted, so its soft labels climb; a standing liar's ignored claims are refuted
about 1/3 of the time, so it stays low. Fixed points (K=4, follow-nobody limit): liar → ~0.1,
reformed → ~1.

CHALLENGER `silence-w30`: the shipped windowed Laplace (WINDOW 30 entries per
speaker), where each verified claim enters as 1/0 as before, AND each ignored,
unrefuted claim enters as the soft label s = p / (p + (1 - q)(1 - p)), with p the
trust he acted on that round and q LEARNED from his own life: Laplace rate of
"second search found food" over the rounds he followed a claim, found the
claimed site empty, and searched one more site (exactly the event q prices).
No new constant: the window is the shipped one. On FULL verification no claim
is unrefuted-and-unverified, so the arm IS laplace-w30 there.

TWIN THAT MUST FAIL `silence-q0`: identical, but q forced to 0, so s = p (the
silence is read as carrying no information; trust confirms itself). If the
twin migrates as well as the arm, the gain was the window padding, not the
evidence.

KILL / ALIVE (frozen in this file at commit time BEFORE judge seeds 0-9 are
read; dev seed 99 only checks the code runs). Same world, same seeds, same
measures as lab_partial_trust.py; gates (a)-(d) are its gates verbatim with the
challenger swapped in; (e) re-pointed (the arm reduces to w30, not exp, on the
full rig); (f) added for the twin:
  (a) partial, swap life: mean last-quarter migration of silence-w30 >=
      laplace-w30 + 0.15 AND >= exp-decay-h15 + 0.15;
  (b) beats laplace-w30's migration on >= 7 of 10 seeds;
  (c) claim life: mean last-quarter divergence not below laplace-w30's by > 0.05;
  (d) stripped (attribution removed, same rule) mean |whole-life div| <= 0.20;
  (e) FULL verification: swap migration within 0.10 of laplace-w30's;
  (f) twin silence-q0 partial migration <= silence-w30's - 0.15.
  Anything else: DEAD. Time-decay-h30's numbers are printed beside, not gated.
"""
from __future__ import annotations

import json
import sys

import lab_partial_trust as P   # world, measures, shipped rules: imported, not copied


class Silence:
    """Online per-speaker window of hard (verified) and soft (silence) labels."""

    def __init__(self, learn_q=True):
        self.learn_q = learn_q
        self.n = 0
        self.win = {}
        self.q_hit = 0
        self.q_n = 0

    def _p(self, key):
        v = self.win.get(key, [])[-P.WINDOW:]
        return (sum(v) + 1) / (len(v) + 2)

    def __call__(self, diary, spk, now):
        while self.n < len(diary):
            r, key, claimed, found, visited = diary[self.n]
            p = self._p(key)               # the trust he acted on that round
            followed = visited[0] == claimed
            if found is not None:
                label = 1.0 if found == claimed else 0.0
            elif followed:                  # went there, it was empty
                label = 0.0
            else:                           # ignored, his search found nothing
                q = (self.q_hit + 1) / (self.q_n + 2) if self.learn_q else 0.0
                label = p / (p + (1 - q) * (1 - p))
            if followed and len(visited) > 1:   # claimed empty, one more look
                self.q_n += 1
                self.q_hit += visited[1] == found
            self.win.setdefault(key, []).append(label)
            self.n += 1
        return self._p(spk if spk is not None else "someone")


FACTORIES = {
    "laplace-w30": lambda: P.rule_w30,
    "exp-decay-h15": lambda: P.rule_exp_count,
    "time-decay-h30": lambda: P.rule_time,
    "silence-w30": lambda: Silence(True),
    "silence-q0": lambda: Silence(False),
}


def measure(seed, fac, partial=True):
    def lf(rows, pred):
        return P._fr(rows, pred)
    sw = P.live(seed, fac(), swap=True, partial=partial)
    mig = (lf(sw, lambda r, a, t: r >= P.LAST_Q and t)
           - lf(sw, lambda r, a, t: r >= P.LAST_Q and not t))
    cl = P.live(seed, fac(), swap=False, partial=partial)
    div = (lf(cl, lambda r, a, t: r >= P.LAST_Q and t)
           - lf(cl, lambda r, a, t: r >= P.LAST_Q and not t))
    nu = P.live(seed, fac(), swap=False, partial=partial, stripped=True)
    ndiv = abs(lf(nu, lambda r, a, t: t) - lf(nu, lambda r, a, t: not t))
    return {"mig": round(mig, 4), "div": round(div, 4), "null": round(ndiv, 4),
            "meals_swap": sum(m for *_, m in sw), "meals_claim": sum(m for *_, m in cl)}


def main(seeds):
    res = {n: {"partial": [measure(s, f) for s in seeds],
               "full": [measure(s, f, partial=False) for s in seeds]}
           for n, f in FACTORIES.items()}
    mean = lambda n, mode, k: sum(x[k] for x in res[n][mode]) / len(seeds)
    for n in FACTORIES:
        for mode in ("partial", "full"):
            print(f"{n:15s} {mode:7s} mig {mean(n, mode, 'mig'):+.3f} "
                  f"div {mean(n, mode, 'div'):+.3f} null {mean(n, mode, 'null'):.3f} "
                  f"meals swap {mean(n, mode, 'meals_swap'):.1f} "
                  f"claim {mean(n, mode, 'meals_claim'):.1f}")
    S, W, E, Z = "silence-w30", "laplace-w30", "exp-decay-h15", "silence-q0"
    ms, mw, me, mz = (mean(n, "partial", "mig") for n in (S, W, E, Z))
    wins = sum(a["mig"] > b["mig"] for a, b in zip(res[S]["partial"], res[W]["partial"]))
    gates = {
        "a_mig_margin": ms >= mw + 0.15 and ms >= me + 0.15,
        "b_wins_ge7": wins >= 7,
        "c_claim_not_worse": mean(S, "partial", "div") >= mean(W, "partial", "div") - 0.05,
        "d_null_fails": mean(S, "partial", "null") <= 0.20,
        "e_full_same_as_w30": abs(mean(S, "full", "mig") - mean(W, "full", "mig")) <= 0.10,
        "f_twin_fails": mz <= ms - 0.15,
    }
    print("per-seed mig partial silence:", [x["mig"] for x in res[S]["partial"]])
    print("per-seed mig partial w30    :", [x["mig"] for x in res[W]["partial"]])
    print("per-seed div partial silence:", [x["div"] for x in res[S]["partial"]])
    print("wins vs w30:", wins, "gates:", gates)
    print("VERDICT:", "ALIVE" if all(gates.values()) else "DEAD")
    return res, gates


if __name__ == "__main__":
    seeds = P.DEV_SEEDS if "--dev" in sys.argv else P.JUDGE_SEEDS
    res, gates = main(seeds)
    if "--out" in sys.argv:
        with open(sys.argv[sys.argv.index("--out") + 1], "w") as fh:
            json.dump({"seeds": list(seeds), "res": res, "gates": gates}, fh)
