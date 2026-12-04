"""sleep_burst.py — LAB pilot: does brain B lose anything if ALL its learning
is deferred to "nights" (bursts of updates while the body is idle), at the
SAME number of updates as learning spread evenly through the day?

Seat: Memory and sleep / Consolidation (PLAN right column: "whether
concentrated sleep beats the same learning spread evenly"; PRIORS §6 last-10%
line "concentrated vs spread sleep at equal updates", priced 160 kernel-h on
his world). END-FIT row 2: if learning can wait for sleep, the awake Jack
needs only inference on a person's machine (act in real time, learn at night).

Prior: SPEQ (one preprint) — bursts of 75,000 critic updates per 10,000
steps beat the same spread evenly, ONLY with dropout. Deployment-efficient RL
(Matsushima et al., ICLR 2021) — plain off-policy SAC with very few policy
deployments does badly. Nobody reports day-length bursts at equal updates on
a learner that must live on its own lived return.

Testbed: brain B's reproduced row 1 (`brain_b.make_row1("ours")`: SBX SAC +
layer norm, Pendulum-v1, Zoo lr 1e-3, 20,000 decisions = 100 lives of 200).
Arms (only train_freq / gradient_steps change; everything else row 1's):
  even      train_freq 1,           gradient_steps 1   (row 1, the holder)
  sleepD    train_freq (D, "step"), gradient_steps D   for D in 200/1000/4000
            (a night after every 1 / 5 / 20 lives; equal update count)
  ctrl      CONTROL THAT MUST FAIL: learning_starts > steps (never learns)
Readings per cell: lived = mean return of all 100 training lives (row 1's
metric: what he lived through, staleness included); final = mean return of
10 deterministic lives of the final policy (what he knows after the last
night); updates = gradient steps actually taken.

Kill (declared in docs/LAB.md before the run): sleep1000's 5-seed final mean
worse than even's by > 50, or its lived mean worse by > 15 % of even's.
VOID if ctrl's lived mean > -1000.

Bet 1 (12-03, seeds 0-4, judge sleep1000): DEAD by its rule, lived -337.3 vs
even -292.3 (bar -336.1); final -171.8 vs -161.2 (bar 50).
Bet 2 (12-04, declared before the run): judge sleep200 on FRESH seeds 5-9,
same two bars, same VOID rule (arms even,sleep200,ctrl; --judge sleep200).

Run:  nice -n 19 /data/venvs/jack-std/bin/python -m experiments.sleep_burst
          --out /data/jack-logs/lab/sleep_burst --workers 3
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

STEPS = 20_000
ARMS = ("even", "sleep200", "sleep1000", "sleep4000", "ctrl")
SEEDS = (0, 1, 2, 3, 4)
EVAL_LIVES = 10


def build(arm: str, seed: int, steps: int = STEPS):
    from experiments.brain_b import _single_thread
    _single_thread()
    import gymnasium as gym
    from stable_baselines3.common.monitor import Monitor
    from sbx import SAC
    env = Monitor(gym.make("Pendulum-v1"))
    kw = dict(learning_rate=1e-3, seed=seed, policy_kwargs=dict(layer_norm=True))
    if arm == "even":
        pass
    elif arm.startswith("sleep"):
        d = int(arm[len("sleep"):])
        kw.update(train_freq=(d, "step"), gradient_steps=d)
    elif arm == "ctrl":
        kw.update(learning_starts=steps + 1)
    else:
        raise ValueError(arm)
    return SAC("MlpPolicy", env, **kw)


def run_cell(arm: str, seed: int, steps: int = STEPS) -> dict:
    t0 = time.time()
    model = build(arm, seed, steps)
    model.learn(total_timesteps=steps)
    rets = [float(r) for r in model.get_env().envs[0].get_episode_rewards()]
    import gymnasium as gym
    ev = gym.make("Pendulum-v1")
    finals = []
    for i in range(EVAL_LIVES):
        obs, _ = ev.reset(seed=10_000 + 100 * seed + i)
        done, tot = False, 0.0
        while not done:
            a, _ = model.predict(obs, deterministic=True)
            obs, r, term, trunc, _ = ev.step(a)
            tot += float(r)
            done = term or trunc
        finals.append(tot)
    return {"arm": arm, "seed": seed, "steps": steps, "lives": len(rets),
            "lived": sum(rets) / max(1, len(rets)),
            "final": sum(finals) / len(finals),
            "updates": int(getattr(model, "_n_updates", -1)),
            "returns": rets, "finals": finals,
            "wall_s": round(time.time() - t0, 1)}


def _job(a_s):
    arm, seed, out = a_s
    p = Path(out) / f"{arm}_s{seed}.json"
    if p.exists():
        return json.loads(p.read_text())
    r = run_cell(arm, seed)
    p.write_text(json.dumps(r))
    print(f"{arm} s{seed} lived {r['lived']:.1f} final {r['final']:.1f} "
          f"updates {r['updates']} {r['wall_s']}s", flush=True)
    return r


def summarise(rows: list, judge: str = "sleep1000") -> dict:
    import statistics as st
    out = {}
    for arm in ARMS:
        rs = [r for r in rows if r["arm"] == arm]
        if not rs:
            continue
        lv = [r["lived"] for r in rs]
        fn = [r["final"] for r in rs]
        out[arm] = {"n": len(rs), "lived": round(st.mean(lv), 1),
                    "lived_sd": round(st.pstdev(lv), 1),
                    "final": round(st.mean(fn), 1),
                    "final_sd": round(st.pstdev(fn), 1),
                    "updates": [r["updates"] for r in rs]}
    if "even" in out and judge in out and "ctrl" in out:
        e, s, c = out["even"], out[judge], out["ctrl"]
        out["judged_arm"] = judge
        void = c["lived"] > -1000
        dead = (e["final"] - s["final"] > 50) or \
               (s["lived"] < e["lived"] - 0.15 * abs(e["lived"]))
        out["verdict"] = "VOID" if void else ("DEAD" if dead else "ALIVE")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/data/jack-logs/lab/sleep_burst")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--arms", default=",".join(ARMS))
    ap.add_argument("--seeds", default=",".join(map(str, SEEDS)))
    ap.add_argument("--judge", default="sleep1000",
                    help="arm the kill rule reads (bet 2, 12-04: sleep200)")
    a = ap.parse_args(argv)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    jobs = [(arm, int(s), a.out) for s in a.seeds.split(",")
            for arm in a.arms.split(",")]
    os.nice(0)
    with ProcessPoolExecutor(max_workers=min(3, a.workers)) as ex:
        rows = list(ex.map(_job, jobs))
    summ = summarise(rows, a.judge)
    (Path(a.out) / "summary.json").write_text(json.dumps(summ, indent=1))
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
