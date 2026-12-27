"""J64, prereg/keep_swap.md: five stores made from one B+K1 life's first 450,000 decisions; fresh nets live one 50k reset cycle on each.

Which part of K1-R's loss is it: fewer rows, rows without the row that follows, or half of every batch recent? No arm is a candidate for a seat.
  ALL   every row, drawn evenly                    (what the seat holds at decision 450,000)
  EVEN  300k single rows, an even thinning
  RUNS  300k rows as 300 whole stretches of 1,000  (as even over his life; the row that follows is there)
  K1R   last 100k + an even 200k, half and half    (K1-R's own buffer at decision 450,000)
  HALF  last 100k + all 450k, half and half        (W50's own buffer)
In ALL, EVEN and RUNS a row he lives during the cycle is drawn as often as in ALL, so these three differ only in the old rows they hold.

FIRST DRAFT'S RULE (12-27, ruling 285: the two gates stand; the questions in force are CURE and ENOUGH in keep_swap_job.judge): meals per 1k decisions lived in the cycle, a replay's fresh nets averaged, ten replays, paired, exact two-sided sign-flip.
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


def past(carry, venv, algo, want: dict):
    """(model with its replay, input scales, meta) of a carried life WITHOUT its saved body. The body is pickled against the line numbers of the
    code that saved it, so round 3's could not be loaded on 12-26 (first timing kernel); this test never uses it: he starts in a new one."""
    import pickle
    from pathlib import Path

    from experiments.forge import r1_run as rr
    d = Path(carry)
    if not rr.carry_whole(d):
        raise rr.Refused(f"{d} is not a whole carry")
    meta = json.loads((d / "carry.json").read_text())
    if any(meta.get(k) != v for k, v in want.items()):
        raise rr.Refused(f"the carry at {d} is another run's: {want}")
    m = algo.load(str(d / "model.zip"), env=venv)
    m.load_replay_buffer(str(d / "replay.pkl"))
    with open(d / "carry.pkl", "rb") as f:
        rms = pickle.load(f)["obs_rms"]
    if rms is None or int(m.num_timesteps) != int(meta["decisions"]):
        raise rr.Refused(f"the carry at {d} has no input scales, or its brain is of another moment")
    return m, rms, meta


def run_cell(arm: str, seed: int, net: int, carry, *, life_arm: str = "R3-BK1", cycle: int = CYCLE, **sizes) -> dict:
    """One cell: fresh nets (number `net`) live `cycle` decisions on `arm`'s store of the life carried at `carry`.
    From that life come its first rows, its input scales and its temperature (K1's reset keeps both); nets, optimisers and body are new."""
    import time

    import jax
    from sbx import SAC
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

    from experiments import pilot_b as pb
    from experiments.forge import r1_run as rr
    from experiments.j24_chain import _learner_kw
    from experiments.pilot_b2 import PILOT_RULE, arm_cfg, pilot_world
    pb._single_thread()
    world = pilot_world(life_arm, *(PILOT_RULE[k] for k in ("food_floor_only", "eye_frame", "motor_frame", "native_substep")))

    def env():
        return VecNormalize(DummyVecEnv([lambda: rr.carried_lives_cls()(world(seed))]), norm_obs=True, norm_reward=False, clip_obs=10.0)
    old, scales, meta = past(carry, env(), SAC, {"j24_arm": life_arm, "seed": int(seed)})
    kw = _learner_kw(arm_cfg(life_arm))
    unknown = set(kw) - {"lr", "ent_coef", "param_resets", "trace"}
    if unknown or kw["ent_coef"] != "auto":
        raise SystemExit(f"not the seat's settings: {kw}")
    venv = env()
    venv.seed(seed)
    model = pb.make_b(venv, int(seed), cycle, kw.get("lr", 3e-4), use_sde=True, gamma=arm_cfg(life_arm)["gamma"],
                      ent_coef="auto", learning_starts=0)
    # SB3 hands the model's seed to the world too, so the net's number may not go in there: same world, nets redrawn as K1's reset does it.
    model.key = model.policy.build(jax.random.fold_in(jax.random.PRNGKey(int(seed)), 1 + int(net)), model.lr_schedule, model.qf_learning_rate)
    model.actor, model.qf = model.policy.actor, model.policy.qf
    np.random.seed([int(seed), int(net)])
    model.replay_buffer = store(arm, old.replay_buffer, seed, cycle=cycle, **sizes)
    model.ent_coef_state = old.ent_coef_state
    venv.obs_rms = scales
    alpha = float(np.exp(old.ent_coef_state.params["log_ent_coef"]))
    from_t = int(meta["decisions"])
    del old
    t0 = time.time()
    model.learn(total_timesteps=int(cycle), progress_bar=False)
    w = venv.envs[0]
    lives = list(w.lives) + ([w._life_row({"ate_total": dict(w.env.w.drives.ate_total)}, "unfinished")] if w.n > 0 else [])
    return {"store": arm, "seed": int(seed), "net": int(net), "decisions": int(model.num_timesteps), "life_cut_at": from_t,
            "alpha_at_start": alpha, "updates": int(model._n_updates), "lives": lives, "world": pb._world_stamp(w.env),
            "rate": rate(lives, 0, int(cycle)), "wall_s": round(time.time() - t0, 1), "_model": model}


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


def judge(r: dict, own=None, hunger: dict | None = None) -> dict:
    """r = {arm: [ten rates, by seed]} -> the two gates and the answers. `own` is None only in the odds.
    A question whose store was not flown (HALF) is left out; Holm's divisors stay those of three questions, so nothing gets easier.
    `hunger` = {arm: [ten starvations per 100k]}: an answer whose starvations point the other way is not shown (ruling 273); it can only take one away."""
    gap = lambda a, b: np.asarray(r[a], float) - np.asarray(r[b], float)
    g = gap("K1R", "ALL")
    o = np.zeros(10) if own is None else np.asarray(r["ALL"], float) - np.asarray(own, float)
    out = {"own": not (flip_p(o) <= 0.05 and o.mean() < 0), "gate": bool(flip_p(g) <= 0.05 and g.mean() < 0), "gate_gap": float(g.mean())}
    if not (out["own"] and out["gate"]):
        return out
    ps = {q: flip_p(gap(*ab)) for q, ab in QUESTIONS.items() if set(ab) <= set(r)}
    alive = True
    for i, q in enumerate(sorted(ps, key=ps.get)):                     # Holm: the first that misses stops the rest
        alive = alive and ps[q] <= 0.05 / (3 - i)
        m = float(gap(*QUESTIONS[q]).mean())
        out[q] = {"p": ps[q], "gap": m, "says": "not shown" if not alive else "costs him" if m < 0 else "helps him"}
        if hunger is not None:
            a, b = QUESTIONS[q]
            h = out[q]["starvations"] = float(np.mean(hunger[a]) - np.mean(hunger[b]))
            if out[q]["says"] != "not shown" and h * m > 0:              # eats more and starves more, or less and less
                out[q]["says"] = "not shown"
                out[q]["why"] = "meals and starvations point different ways"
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
