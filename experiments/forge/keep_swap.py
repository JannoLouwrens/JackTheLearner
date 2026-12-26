"""J64, prereg/keep_swap.md (DRAFT): five stores made from one B+K1 life's first 450,000 decisions; fresh nets live one 50k reset cycle on each.

Which part of K1-R's loss is it: fewer rows, rows without the row that follows, or half of every batch recent? No arm is a candidate for a seat.
  ALL   every row, drawn evenly                    (what the seat holds at decision 450,000)
  EVEN  300k single rows, an even thinning
  RUNS  300k rows as 300 whole stretches of 1,000  (as even over his life; the row that follows is there)
  K1R   last 100k + an even 200k, half and half    (K1-R's own buffer at decision 450,000)
  HALF  last 100k + all 450k, half and half        (W50's own buffer)
In ALL, EVEN and RUNS a row he lives during the cycle is drawn as often as in ALL, so these three differ only in the old rows they hold.

RULE, written before any cell: meals per 1k decisions lived in the cycle, a replay's fresh nets averaged, ten replays, paired, exact two-sided sign-flip.
  own   ALL not below what the life itself ate in its real 450-500k cycle, or NOT READ: the harness does not give back what is on file.
  gate  K1R below ALL at 5 %, or NOT READ: one cycle on a swapped store does not bring K1-R's loss back, so it cannot explain it.
  then three questions, Holm at 5 % over the three:  ROWS EVEN v ALL · CHAINS RUNS v EVEN · MIX HALF v ALL.

    PYTHONPATH=. nice -n 19 /data/venvs/jack-std/bin/python -m experiments.forge.keep_swap odds
"""
from __future__ import annotations

import glob
import json
import sys

import numpy as np
from stable_baselines3.common.buffers import ReplayBuffer

from experiments.forge.r4_mix_or_loss import FLIPS, rate
from experiments.reservoir_buffer import FifoReservoirBuffer

ARMS = ("ALL", "EVEN", "RUNS", "K1R", "HALF")
LIVED, KEEP, RUN, FIFO, CYCLE = 450_000, 300_000, 1_000, 100_000, 50_000
SEEDS = tuple(range(1461, 1471))                       # round 3's; every one kept a B+K1 replay of 460k-680k (counted 12-26)
R3_FILES = "/data/jack-logs/forge/r3/chains/*.json"
QUESTIONS = {"ROWS": ("EVEN", "ALL"), "CHAINS": ("RUNS", "EVEN"), "MIX": ("HALF", "ALL")}
COLUMNS = ("observations", "next_observations", "actions", "rewards", "dones", "timeouts")


def _copy(dst: ReplayBuffer, src: ReplayBuffer, rows: np.ndarray) -> None:
    n = len(rows)
    for c in COLUMNS:
        getattr(dst, c)[:n] = getattr(src, c)[rows]
    dst.pos, dst.full = n % dst.buffer_size, n >= dst.buffer_size


class OldAndNew(ReplayBuffer):
    """Fixed old rows beside the rows of this cycle (this object's own store). A draw is new with chance new / (lived + new), whatever is kept."""

    def __init__(self, old: ReplayBuffer, lived: int, new_size: int, *spaces):
        super().__init__(new_size, *spaces)
        self.old, self.lived = old, lived

    def sample(self, batch_size: int, env=None):
        new = self.buffer_size if self.full else self.pos
        k = int(np.random.binomial(batch_size, new / (self.lived + new)))
        a = self.old._get_samples(np.random.randint(0, self.old.size(), batch_size - k), env=env)
        if not k:
            return a
        b, order = self._get_samples(np.random.randint(0, new, k), env=env), np.random.permutation(batch_size)
        import torch as th
        return type(a)(*[None if x is None else th.cat([x, y])[order] for x, y in zip(a, b)])


def kept_rows(arm: str, seed: int, lived: int = LIVED, keep: int = KEEP, run: int = RUN) -> np.ndarray:
    rng = np.random.default_rng([seed, ARMS.index(arm)])
    if arm == "ALL":
        return np.arange(lived)
    if arm == "EVEN":
        return np.sort(rng.choice(lived, keep, replace=False))
    if arm == "RUNS":
        starts = np.sort(rng.choice(lived // run, keep // run, replace=False)) * run
        return (starts[:, None] + np.arange(run)).ravel()
    raise KeyError(arm)


def store(arm: str, src: ReplayBuffer, seed: int, lived: int = LIVED, keep: int = KEEP, run: int = RUN, fifo: int = FIFO, cycle: int = CYCLE):
    """The buffer a fresh net starts the cycle with. `src` is the replay of the life on file; only its first `lived` rows are read."""
    if src.n_envs != 1 or not (src.full or src.pos >= lived) or (src.full and src.buffer_size < lived):
        raise SystemExit(f"the replay on file does not hold his first {lived} decisions")
    sp = (src.observation_space, src.action_space, "cpu")
    if arm in ("ALL", "EVEN", "RUNS"):
        rows = kept_rows(arm, seed, lived, keep, run)
        old = ReplayBuffer(len(rows), *sp)
        _copy(old, src, rows)
        return OldAndNew(old, lived, cycle, *sp)
    size = {"K1R": keep - fifo, "HALF": lived + cycle}[arm]
    b = FifoReservoirBuffer(fifo, *sp, reservoir_size=size, seed=seed)
    rng = np.random.default_rng([seed, ARMS.index(arm)])
    _copy(b, src, np.arange(lived - fifo, lived))
    _copy(b.reservoir, src, np.sort(rng.choice(lived, min(size, lived), replace=False)))
    b.n_seen, b.res_filled = lived, min(size, lived)
    return b


def flip_p(gaps) -> float:
    g = np.asarray(gaps, float)
    return float((abs(FLIPS @ g) >= abs(g.sum()) - 1e-9).mean())


def own_rates() -> list:
    """What each life ate per 1k decisions in its real 450-500k cycle (round 3's records on file)."""
    got = {}
    for f in glob.glob(R3_FILES):
        for name, c in json.load(open(f))["cells"].items():
            if name.startswith("R3-BK1_s"):
                got[int(name[-4:])] = rate(c["lives"], LIVED, LIVED + CYCLE)
    return [got[s] for s in SEEDS]


def judge(r: dict, own=None) -> dict:
    """r = {arm: [ten rates, by seed]} -> the two gates and the three answers. `own` is None only in the odds."""
    gap = lambda a, b: np.asarray(r[a], float) - np.asarray(r[b], float)
    g = gap("K1R", "ALL")
    o = np.zeros(10) if own is None else np.asarray(r["ALL"], float) - np.asarray(own, float)
    out = {"own": not (flip_p(o) <= 0.05 and o.mean() < 0), "gate": bool(flip_p(g) <= 0.05 and g.mean() < 0), "gate_gap": float(g.mean())}
    if not (out["own"] and out["gate"]):
        return out
    ps = {q: flip_p(gap(*ab)) for q, ab in QUESTIONS.items()}
    alive = True
    for i, q in enumerate(sorted(ps, key=ps.get)):                     # Holm: the first that misses stops the rest
        alive = alive and ps[q] <= 0.05 / (3 - i)
        m = float(gap(*QUESTIONS[q]).mean())
        out[q] = {"p": ps[q], "gap": m, "says": "not shown" if not alive else "costs him" if m < 0 else "helps him"}
    return out


def odds(sims: int = 1000) -> None:
    """Truths as shares of ALL's 3.5 meals per 1k. Noise of a paired gap: 0.63 (neighbouring cycles of these very lives, and K1-R
    against the seat in round 4's last cycle, give the same number), 0.45 with two fresh nets a replay. A swapped cell has never been flown."""
    rng = np.random.default_rng(0)
    truths = {"nothing costs": (1, 1, 1, 1), "few rows": (.8, .8, .64, 1), "broken chains": (.8, 1, .64, 1), "mix": (1, 1, .64, .8),
              "as the record expects": (.9, .95, .64, 1.05)}
    for sd in (0.63, 0.45):
        for name, t in truths.items():
            hit = {"gate": 0, "ROWS": 0, "CHAINS": 0, "MIX": 0}
            for _ in range(sims):
                noise = rng.normal(0, sd / 2 ** .5, (5, 10))
                j = judge({a: 3.5 * m + noise[i] for i, (a, m) in enumerate(zip(ARMS, (1, *t)))})
                hit["gate"] += j["gate"]
                for q in QUESTIONS:
                    hit[q] += j["gate"] and j[q]["says"] != "not shown"
            print(sd, name, {k: round(v / sims, 2) for k, v in hit.items()})


if __name__ == "__main__":
    odds() if sys.argv[1:] == ["odds"] else sys.exit(__doc__)
