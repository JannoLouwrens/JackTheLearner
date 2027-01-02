"""LAB 12-26, stage 2 of lab_turned.py: brain B learns from TURNED memories (page: docs/research/prereg/lab_turned.md).

Every remembered moment drawn from his replay is turned by a random number of eye bins before he learns from it: what he saw, how he was
moving and where he pushed, all by the same angle. The moment REPLACES the one he lived; no extra memory, weight or update.
  T   turned memories          X   TWIN that must fail: what he saw and his motion turned, the push left where it was
  S   the seat (forge r4's B + K1), one cell, to compare this program with the runs on file; the other nine are r4's own
    python -m experiments.lab_turned_learn cell ARM SEED [DECISIONS]
    python -m experiments.lab_turned_learn submit UNIT PIN | read | odds
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
from stable_baselines3.common.buffers import ReplayBuffer
from stable_baselines3.common.type_aliases import ReplayBufferSamples

from experiments.lab_turned import N, P, V, spin

T_DEC, SEEDS, TWIN = 200_000, tuple(range(1471, 1481)), tuple(range(1471, 1476))
PREREG = "docs/research/prereg/lab_turned.md"
OUT = Path("/data/jack-logs/lab_turned/learn")
UNITS = (1, 2)


def turn(o, k, marks=False):
    """(n, 122) looks, each turned by its own k (n,) bins; marks: 16 more numbers, a ring of their own."""
    o = np.array(o, np.float32)
    at = (np.arange(N)[None] - k[:, None]) % N
    ring = o[:, :80].reshape(len(o), 5, N)
    o[:, :80] = np.take_along_axis(ring, np.repeat(at[:, None], 5, 1), 2).reshape(len(o), 80)
    o[:, V] = spin(o[:, V], k)
    if marks:                                                                     # own_mark.OwnMark: one number a food bin, so it turns with the eye
        o[:, 122:] = np.take_along_axis(o[:, 122:], at, 1)
    return o


class TurnedReplay(ReplayBuffer):
    """SB3's buffer; only what a draw hands over is turned. SB3's own random stream is left as it is. Another eye: another SIZE and look() (own_eye.TurnedRays)."""
    SIZE = 122

    def __init__(self, *a, turn_seed=0, push=True, still=False, marks=False, **k):
        super().__init__(*a, **k)
        assert self.n_envs == 1 and not self.optimize_memory_usage and self.obs_shape == (self.SIZE + 16 * marks,), "this body, this eye"
        self.turns, self.push, self.still, self.marks = np.random.default_rng([turn_seed, 1226]), push, still, marks

    def look(self, o, k):
        return turn(o, k, self.marks)

    def _get_samples(self, batch_inds, env=None):
        np.random.randint(0, high=self.n_envs, size=(len(batch_inds),))          # SB3 draws the env here: same stream
        k = self.turns.integers(0, N, len(batch_inds)) * (not self.still)
        act = np.array(self.actions[batch_inds, 0, :])
        if self.push:
            act[:, P] = np.clip(spin(act[:, P], k), -1, 1)                        # a corner push loses its overhang, as his world clips it
        done = self.dones[batch_inds, 0] * (1 - self.timeouts[batch_inds, 0])
        data = (self._normalize_obs(self.look(self.observations[batch_inds, 0], k), env), act,
                self._normalize_obs(self.look(self.next_observations[batch_inds, 0], k), env), done.reshape(-1, 1),
                self._normalize_reward(self.rewards[batch_inds, 0].reshape(-1, 1), env))
        return ReplayBufferSamples(*map(self.to_torch, data))


def cell(arm, seed, T=T_DEC):
    from experiments import pilot_b as b
    from experiments.pilot_b2 import PILOT_RULE as R, run_pilot_cell
    if arm != "S":
        own = b._replay_kw
        b._replay_kw = lambda name, size, s: {"replay_buffer_class": TurnedReplay, "replay_buffer_kwargs": {"turn_seed": int(s), "push": arm == "T"}}
    try:
        r = run_pilot_cell("R4-BK1", seed, R["food_floor_only"], T=T, eye_frame=R["eye_frame"], motor_frame=R["motor_frame"], native_substep=R["native_substep"])
    finally:
        if arm != "S":
            b._replay_kw = own
    r.pop("trace", None)
    return dict(r, turned=arm, rc=0)


def cells(unit):
    """T and X of a seed side by side; eight cells a kernel, two at most waiting for each seat."""
    flat = [(a, s) for s in SEEDS for a in (("T", "X") if s in TWIN else ("T",))] + [("S", SEEDS[0])]
    return flat[unit - 1::2]


def whole(r, arm, seed):
    return bool(r) and not r.get("error") and (r.get("turned"), r.get("seed"), r.get("decisions"), r.get("rc")) == (arm, seed, T_DEC, 0)


def in_kernel(unit, outdir, workers):
    import subprocess
    import time
    from concurrent.futures import ThreadPoolExecutor, as_completed
    f, out, t0 = Path(outdir, f"lab_turned_{unit}.json"), {}, time.time()

    def go(c):
        p = subprocess.run([sys.executable, "-m", "experiments.lab_turned_learn", "cell", *map(str, c)], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        try:
            return json.loads(p.stdout.strip().splitlines()[-1])
        except (ValueError, IndexError):
            return {"error": p.stdout[-800:], "rc": p.returncode}
    with ThreadPoolExecutor(workers) as ex:
        jobs = {ex.submit(go, c): c for c in cells(unit)}
        for j in as_completed(jobs):
            k = "%s|%d" % jobs[j]
            out[k] = j.result()
            print(f"TIMING {k} wall {time.time() - t0:.0f} s", "ERROR " + out[k]["error"][-300:] if out[k].get("error") else "", flush=True)
            f.write_text(json.dumps({"cells": out}))


def submit(unit, pin):
    from experiments import stage2_venue as Q
    from experiments.gpu import build_job, result_json, submit as send
    name = f"lab_turned_{unit}.json"
    if (OUT / name).exists():
        raise Q.Refused("already home")
    body = Q.body(pin, PREREG, "experiments.lab_turned_learn").replace("in_kernel(os.environ", f"in_kernel({unit}, os.environ")
    assert f"in_kernel({unit}, " in body
    sub = send(build_job(body), prefer="kaggle-cpu", est_hours=7.0, timeout_s=int(11 * 3600), fetch=[name], fetch_only=True)
    if name not in sub.artifacts:
        print("KERNEL FAILED:", sub.message, flush=True)
        return 1
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / name).write_text(json.dumps(result_json(sub, name)))
    print("HOME", sub.job_id, flush=True)
    return 0


def judge(t, x, s):
    """t, x, s: {seed: (meals per 1k, starvations per 100k)} over the first 200,000 decisions."""
    from experiments.stay_alive import flip_p
    col = lambda d, i, seeds=SEEDS: np.array([d[k][i] for k in seeds], float)
    p = flip_p(col(t, 0) - col(s, 0))
    ratio = col(t, 0).sum() / col(s, 0).sum()
    hunger = (col(t, 1).sum(), col(s, 1).sum())
    fails = all(t[k][0] > x[k][0] for k in TWIN) and flip_p(col(x, 0, TWIN) - col(s, 0, TWIN)) > .05
    says = ("DEAD" if ratio <= 1.10 else "ALIVE" if p <= .05 and hunger[0] <= hunger[1] and fails else "THIN")
    return dict(says=says, p=round(p, 4), meals_ratio=round(float(ratio), 3), seeds_above=int((col(t, 0) > col(s, 0)).sum()), starvations=[round(float(h), 1) for h in hunger],
                twin_fails=bool(fails), T=col(t, 0).round(2).tolist(), S=col(s, 0).round(2).tolist(), X=col(x, 0, TWIN).round(2).tolist())


def seat():
    from experiments.forge.r4w_read import FILES, cells as home
    return home(FILES, ("R4-BK1",))["R4-BK1"]


def number(lives):
    from experiments.stay_alive import meals, starved
    return meals(lives, 0, T_DEC), starved(lives, 0, T_DEC)


def read():
    from experiments import stage2_venue as Q
    from experiments.forge.r4w_read import same_lives
    if not Q.frozen((Q.ROOT / PREREG).read_text()):
        raise Q.Refused("not FROZEN")
    got = {k: r for u in UNITS for k, r in json.loads((OUT / f"lab_turned_{u}.json").read_text())["cells"].items()}
    bad = ["%s|%d" % c for u in UNITS for c in cells(u) if not whole(got.get("%s|%d" % c), *c)]
    if bad:
        raise Q.Refused(f"not whole: {bad}")
    n = {a: {s: number(got[f"{a}|{s}"]["lives"]) for s in seeds} for a, seeds in (("T", SEEDS), ("X", TWIN), ("S", SEEDS[:1]))}
    s = {k: number(c["lives"]) for k, c in seat().items()}
    again = got[f"S|{SEEDS[0]}"]["lives"]
    return dict(judge(n["T"], n["X"], s), seat_again=dict(here=round(n["S"][SEEDS[0]][0], 2), on_file=round(s[SEEDS[0]][0], 2),
                                                        same_lives=same_lives(again, seat()[SEEDS[0]]["lives"], T_DEC - 1)))


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "cell":
        print(json.dumps(cell(a[1], int(a[2]), int(a[3]) if len(a) > 3 else T_DEC)), flush=True)
    elif a[0] == "submit" and a[1].startswith("r5-"):                 # forge round 5: another page, same learner; this name is what the seat counters count
        from experiments.forge import r5_turned
        sys.exit(r5_turned.submit(int(a[1][3:]), a[2]))
    elif a[0] == "submit" and a[1].startswith("rb-"):                 # the lab's tied nets (lab_ringborn), counted by the same name
        from experiments import lab_ringborn
        sys.exit(lab_ringborn.submit(int(a[1][3:]), a[2]))
    elif a[0] == "submit" and a[1].startswith("pl-"):                 # J71's eaten plate (forge/plate_job), counted by the same name
        from experiments.forge import plate_job, r7_nowipe              # page nowipe (J78) has a module of its own
        page, unit = a[1][3:].split("-")
        try:
            sys.exit(r7_nowipe.submit(unit, a[2]) if page == "nowipe" else plate_job.submit(page, unit, a[2]))
        except (plate_job.Refused, r7_nowipe.Refused) as e:
            sys.exit(f"REFUSED: {e}")
    elif a[0] == "submit":
        sys.exit(submit(int(a[1]), a[2]))
    elif a[0] == "read":
        print(json.dumps(read(), indent=1))
