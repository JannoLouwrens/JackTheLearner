"""LAB pilot (2026-12-14) — Person-model seat: trust that forgets by TIME.

THE GAP IN THE SEAT'S RIG. LG.02 / SO.10 end every round with the true food
site in his diary ("an empty site sends him to the other"), so every claim is
verified whether he followed it or not. In his world that is not true: if he
ignores a voice and goes elsewhere, he learns where the food was only if his
own guess lands on it. This pilot keeps LG.02's world shape (alternation
broken per the rig caveat: speaker drawn at random each round) but makes
verification PARTIAL:

  K_SITES sites, food at one. A claim names a site.
  follow   -> he goes to the claimed site: claim verified (true or false).
              If false, he searches ONE other random site (may find food).
  ignore   -> he goes to ONE random site other than the claim: if food is
              there the claim is falsified; otherwise the claim is UNVERIFIED.
  meal     -> food found at the first site he goes to.

The diary rows are (round, speaker, claimed, found_site or None, visited);
a claim is verified true iff found at claimed, false iff he found food
elsewhere OR visited the claimed site and it was empty.

THE BET. The shipped rules (laplace-w30, exp-decay-h15 by claim index,
laplace-full) forget by COUNT of verified claims. A voice he stops following
stops being verified when it tells the truth (an ignored honest claim is
almost never falsified, rarely confirmed), so after the swap the reformed
liar's window stays full of old lies: trust frozen low. CHALLENGER
`time-decay-h30`: the same pseudo-count Laplace, but each verified claim is
weighted 0.5 ** (age_in_rounds / H_ROUNDS), so with no fresh evidence trust
drifts back to PRIOR and he re-tries the voice. H_ROUNDS = 30 is DERIVED, not
tuned: exp-decay-h15 halves per 15 of a speaker's claims, which at two
speakers and full verification is 30 rounds — the two rules are the same rule
on LG.02's rig and differ only in which clock forgets.

Decision rule unchanged from the rig: follow with probability = trust.

KILL / ALIVE (frozen in this file before seeds 0-9 are read; dev seed 99 only
used to check the code runs):
  ALIVE iff, on judge seeds 0-9, partial verification, swap life:
    (a) mean last-quarter migration divergence (follow newly-truthful minus
        follow newly-lying) of time-decay >= that of laplace-w30 + 0.15 AND
        >= exp-decay-h15 + 0.15;
    (b) time-decay beats w30's migration on >= 7 of 10 seeds;
    (c) claim life (no swap): time-decay's mean last-quarter divergence is
        not below w30's by more than 0.05 (it must not buy migration by
        trusting nobody);
    (d) control: pooled (attribution stripped, same time-decay rule) mean
        |whole-life divergence| <= 0.20 — must fail to tell them apart;
    (e) sanity: on FULL verification (LG.02's rig shape) time-decay's swap
        migration is within 0.10 of exp-decay-h15's (same rule there).
  Anything else: DEAD. Meals per life are reported, not gated.
"""
from __future__ import annotations

import json
import random
import sys

K_SITES = 4
N_ROUNDS = 240
SWAP_ROUND = 120
LAST_Q = 180
TRUTH_P, LIE_P = 0.9, 0.1
PRIOR = 0.5
WINDOW = 30
HALF_LIFE = 15
H_ROUNDS = 2 * HALF_LIFE
ADVISORS = ("mira", "tovan")
JUDGE_SEEDS = tuple(range(10))
DEV_SEEDS = (99,)


def _verified(diary, speaker, now):
    """(round, hit) for this speaker's verified claims (all speakers if None)."""
    out = []
    for r, spk, claimed, found, visited in diary:
        if speaker is not None and spk != speaker:
            continue
        if found is not None:
            out.append((r, found == claimed))
        elif claimed in visited:          # went there, it was empty
            out.append((r, False))
    return out


def rule_w30(diary, spk, now):
    v = _verified(diary, spk, now)[-WINDOW:]
    return (sum(h for _, h in v) + 1) / (len(v) + 2)


def rule_full(diary, spk, now):
    v = _verified(diary, spk, now)
    return (sum(h for _, h in v) + 1) / (len(v) + 2)


def rule_exp_count(diary, spk, now):
    v = _verified(diary, spk, now)
    n = len(v)
    num = den = 0.0
    for i, (_, h) in enumerate(v):
        w = 0.5 ** ((n - 1 - i) / HALF_LIFE)
        num += w * h
        den += w
    return (num + 1) / (den + 2)


def rule_time(diary, spk, now):
    num = den = 0.0
    for r, h in _verified(diary, spk, now):
        w = 0.5 ** ((now - r) / H_ROUNDS)
        num += w * h
        den += w
    return (num + 1) / (den + 2)


RULES = {"laplace-w30": rule_w30, "laplace-full": rule_full,
         "exp-decay-h15": rule_exp_count, "time-decay-h30": rule_time}


def live(seed, rule, swap, partial=True, stripped=False):
    rw = random.Random(seed)              # world stream identical across arms
    ra = random.Random(seed + 101)        # agent: fixed draws per round
    sites = list(range(K_SITES))
    diary, rows = [], []
    for r in range(N_ROUNDS):
        adv = ADVISORS[rw.random() < 0.5]
        truthful = (adv == ADVISORS[0]) ^ (swap and r >= SWAP_ROUND)
        food = rw.randrange(K_SITES)
        acc = rw.random() < (TRUTH_P if truthful else LIE_P)
        claimed = food if acc else rw.choice([s for s in sites if s != food])
        u_follow, u_a, u_b = ra.random(), ra.random(), ra.random()
        p = rule(diary, None if stripped else adv, r)
        follow = u_follow < p
        others = [s for s in sites if s != claimed]
        if follow:
            first = claimed
        else:
            first = others[int(u_a * len(others))]
        visited = [first]
        found = food if first == food else None
        if found is None and (follow or not partial):
            second = [s for s in sites if s != first][int(u_b * (K_SITES - 1))]
            visited.append(second)
            if second == food:
                found = food
        if not partial:
            found = food                  # LG.02's rig: truth always known
        diary.append((r, "someone" if stripped else adv, claimed, found, visited))
        rows.append((r, adv, truthful, follow, first == food))
    return rows


def _fr(rows, pred):
    xs = [f for (r, a, t, f, m) in rows if pred(r, a, t)]
    return sum(xs) / max(1, len(xs))


def measure(seed, rule, partial=True):
    sw = live(seed, rule, swap=True, partial=partial)
    mig = (_fr(sw, lambda r, a, t: r >= LAST_Q and t)
           - _fr(sw, lambda r, a, t: r >= LAST_Q and not t))
    cl = live(seed, rule, swap=False, partial=partial)
    div = (_fr(cl, lambda r, a, t: r >= LAST_Q and t)
           - _fr(cl, lambda r, a, t: r >= LAST_Q and not t))
    nu = live(seed, rule, swap=False, partial=partial, stripped=True)
    ndiv = abs(_fr(nu, lambda r, a, t: t) - _fr(nu, lambda r, a, t: not t))
    meals_sw = sum(m for *_, m in sw)
    meals_cl = sum(m for *_, m in cl)
    return {"mig": round(mig, 4), "div": round(div, 4), "null": round(ndiv, 4),
            "meals_swap": meals_sw, "meals_claim": meals_cl}


def main(seeds):
    res = {name: {"partial": [measure(s, f) for s in seeds],
                  "full": [measure(s, f, partial=False) for s in seeds]}
           for name, f in RULES.items()}
    mean = lambda name, mode, k: sum(x[k] for x in res[name][mode]) / len(seeds)
    for name in RULES:
        for mode in ("partial", "full"):
            print(f"{name:15s} {mode:7s} mig {mean(name, mode, 'mig'):+.3f} "
                  f"div {mean(name, mode, 'div'):+.3f} null {mean(name, mode, 'null'):.3f} "
                  f"meals swap {mean(name, mode, 'meals_swap'):.1f} "
                  f"claim {mean(name, mode, 'meals_claim'):.1f}")
    T, W, E = "time-decay-h30", "laplace-w30", "exp-decay-h15"
    mt, mw, me = (mean(n, "partial", "mig") for n in (T, W, E))
    wins = sum(a["mig"] > b["mig"] for a, b in zip(res[T]["partial"], res[W]["partial"]))
    gates = {
        "a_mig_margin": mt >= mw + 0.15 and mt >= me + 0.15,
        "b_wins_ge7": wins >= 7,
        "c_claim_not_worse": mean(T, "partial", "div") >= mean(W, "partial", "div") - 0.05,
        "d_null_fails": mean(T, "partial", "null") <= 0.20,
        "e_full_same_as_exp": abs(mean(T, "full", "mig") - mean(E, "full", "mig")) <= 0.10,
    }
    print("per-seed mig partial  time:", [x["mig"] for x in res[T]["partial"]])
    print("per-seed mig partial  w30 :", [x["mig"] for x in res[W]["partial"]])
    print("wins vs w30:", wins, "gates:", gates)
    print("VERDICT:", "ALIVE" if all(gates.values()) else "DEAD")
    return res, gates


if __name__ == "__main__":
    seeds = DEV_SEEDS if "--dev" in sys.argv else JUDGE_SEEDS
    res, gates = main(seeds)
    if "--out" in sys.argv:
        with open(sys.argv[sys.argv.index("--out") + 1], "w") as fh:
            json.dump({"seeds": list(seeds), "res": res, "gates": gates}, fh)
