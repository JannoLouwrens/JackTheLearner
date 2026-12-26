"""What does each pay ask of a PERFECT eater? (prereg/pay_need.md) No learner, no physics, no life flown: seconds on one core.

He has one need, energy, with drives.py's own numbers: a decision burns 1/3000, a floor meal holds 0.31, the store is full at 1, empty is death.
Food is always D decisions away (it regrows, he must walk). Each decision he may rest or set out; setting out brings the meal D decisions later.
Walking may cost him `cost` pay a decision (bumps) or burn `burn` times what
resting does (1 at his rung, d 0.75; up to about 3 at d 1). The best plan is found exactly (value iteration over 3,001 energies), then lived.

    python -m experiments.pay_eater

Known answers it must give (tests/test_pay_eater.py): paid flat he sets out even when full (Keramati & Gutkin 2014: a constant pay a meal lifts the
settling point past the set point); looking far ahead and paid by need he waits until he is hungry; with meals out of reach he dies under any pay."""
import numpy as np

from experiments.drives import drive

N, NU = 3000, 930                                   # energies in decisions of burning; one floor meal = 0.31
DRIVE = np.array([drive(i / N, 1.0, 0.0) for i in range(N + 1)])
PAYS = {"flat": lambda e, up: np.full(len(e), 100.0), "absorbed": lambda e, up: 100.0 * up / NU, "need": lambda e, up: np.zeros(len(e)),
        "small flat": lambda e, up: np.full(len(e), 34.0)}


def plan(pay, D, gamma=0.995, cost=0.0, burn=1, tol=1e-6):
    """-> (set out? for each energy, value). All pays also earn 100 x the change in need, as jack_env does."""
    e = np.arange(N + 1)
    left = np.maximum(e - burn * D, 0)                     # what is in him on arrival
    up = np.minimum(NU, N - left)
    w = gamma ** np.arange(D)
    walk = np.zeros(N + 1)                          # the change in need on the way, booked decision by decision
    for k in range(D):
        a, b = np.maximum(e - burn * k, 0), np.maximum(e - burn * (k + 1), 0)
        walk += w[k] * (100 * (DRIVE[a] - DRIVE[b]) - cost)
    meal = w[-1] * (PAYS[pay](left, up) + 100 * (DRIVE[left] - DRIVE[left + up]))
    alive = e > burn * D                                   # he starves on the way otherwise
    rest = np.r_[0.0, 100 * (DRIVE[1:] - DRIVE[:-1])]
    V = np.zeros(N + 1)
    while True:
        go = walk + np.where(alive, meal + gamma ** D * V[left + up], 0.0)
        new = go.copy()
        new[0] = 0.0
        for i in range(1, N + 1):
            r = -100 * (DRIVE[i - 1] - DRIVE[i]) + gamma * new[i - 1]
            if r > new[i]:
                new[i] = r
        if np.abs(new - V).max() < tol:
            return go >= new - 1e-9, new
        V = new


def live(go, D, burn=1, T=30_000):
    """-> meals per 1k decisions, food eaten / burned, energy when he sets out (median), lowest energy, starved."""
    e, t, meals, starts, low = N, 0, 0, [], N
    while t < T:
        if go[e]:
            starts.append(e)
            if e <= burn * D:
                return dict(meals=meals, starved=True)
            low = min(low, e - burn * D)
            e, t, meals = min(N, e - burn * D + NU), t + D, meals + 1
        else:
            e, t = e - 1, t + 1
            low = min(low, e)
            if e == 0:
                return dict(meals=meals, starved=True)
    return dict(meals_per_1k=round(1000 * meals / t, 2), starts_full=bool(go[N]),
                sets_out_at=round(float(np.median(starts)) / N, 2) if starts else None, lowest=round(low / N, 2), starved=False)


def worth(go, D, pay, gamma, cost, burn=1, e=N, T=20_000):
    """The discounted pay of living by `go` from energy e, counted step by step: the check on plan()'s own arithmetic."""
    got, w, t = 0.0, 1.0, 0
    d = lambda x: DRIVE[max(x, 0)]
    while t < T and e > 0:
        if not go[e]:
            got, w, e, t = got + w * 100 * (d(e) - d(e - 1)), w * gamma, e - 1, t + 1
            continue
        for k in range(D):
            got += w * (100 * (d(e) - d(e - burn)) - cost)
            e, t = max(e - burn, 0), t + 1
            if k == D - 1 and e > 0:
                up = min(NU, N - e)
                got += w * (float(PAYS[pay](np.array([e]), np.array([up]))[0]) + 100 * (d(e) - d(e + up)))
                e += up
            w *= gamma
    return got


if __name__ == "__main__":
    for gamma in (0.995, 0.999):
        for cost, burn in ((0.0, 1), (0.001, 1), (0.01, 1), (0.02, 1), (0.05, 1), (0.0, 3)):
            for D in (100, 300, 600):
                print(f"discount {gamma}, walking costs {cost} and burns {burn} x, food {D} decisions away")
                for pay in PAYS:
                    print(f"    paid {pay:10s} {live(plan(pay, D, gamma, cost, burn)[0], D, burn)}", flush=True)
