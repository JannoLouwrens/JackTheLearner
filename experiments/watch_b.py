"""The owner's window for brain B (dashboard/watch): a handful of small copies of his actor, saved while he learns.

JACK_WATCH=<run folder, ~/jack/runs/ORDER/RUN> turns it on for a `j24_launch cell`; unset = nothing here is imported. It reads the
learner and the world and changes neither (tests/test_watch_b.py: the same lives, the same weights). ONE cell at a time saves: the
first to take the folder's lock, then whichever starts next after it ends. The copies are for watching, never evidence.

Layout, as server.py finds it: ARM_sSEED.log (reward of each life), logs_ARM_sSEED/{config.yaml, ckpt_STEP.ckpt, eyes/eye_STEP_SEED.json}.
A copy is an npz: the actor's four layers and the running mean and spread his senses are scaled by. No replay, no critic.
"""
import fcntl
import json
import os
import sys
from pathlib import Path

import numpy as np

LAYERS = ("Dense_0", "Dense_1", "Dense_2", "Dense_3")     # two hidden, then the push and how much it varies


def due(n: int) -> bool:
    """2,000 and 20,000 decisions, then 5,000 before each 50,000 (K1 redraws his nets AT each 50,000)."""
    return n in (2_000, 20_000) or n % 50_000 == 45_000


def scales(venv) -> dict:
    """The running mean and spread his senses are scaled by: without them his nets replay only on borrowed scales."""
    if getattr(venv, "obs_rms", None) is None:
        raise ValueError("no scales of his senses")
    return dict(mean=venv.obs_rms.mean.copy(), var=venv.obs_rms.var.copy(), eps=venv.epsilon, clip=venv.clip_obs)


def snapshot(model, venv) -> dict:
    p = model.policy.actor_state.params["params"]
    if tuple(sorted(p)) != LAYERS or any(set(p[k]) != {"kernel", "bias"} for k in LAYERS):
        raise ValueError(f"watch_b plays the plain actor only, not {sorted(p)}")
    out = {f"{k}_{w}": np.asarray(p[k][w], np.float32) for k in LAYERS for w in ("kernel", "bias")}
    return dict(out, **scales(venv))


def put(path: Path, write) -> None:
    tmp = path.with_name("part_" + path.name)
    with open(tmp, "wb") as f:
        write(f)
    os.replace(tmp, path)


def saver(folder, arm: str, seed: int, T: int, model, venv):
    """The callback; None when another cell of this run is the one being watched, or his actor cannot be played."""
    from stable_baselines3.common.callbacks import BaseCallback
    name = f"{arm}_s{seed}"
    folder, logs = Path(folder), Path(folder) / f"logs_{name}"
    try:
        snapshot(model, venv)
    except ValueError as e:                                # an actor the window cannot play (E4's filters) lives on, unwatched
        print(f"watch: {name} not saved: {e}", file=sys.stderr)
        return None
    folder.mkdir(parents=True, exist_ok=True)
    lock = open(folder / ".watched", "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        return None
    (logs / "eyes").mkdir(parents=True, exist_ok=True)
    put(logs / "config.yaml", lambda f: f.write(
        f"brain: b\narm: {arm}\nseed: {seed}\nenv:\n  id: JackWorld-{arm}\nalgo:\n  total_steps: {T}\n".encode()))
    eye = venv.venv.envs[0]
    while eye is not None and type(eye).__name__ != "MouthEye":
        eye = eye.__dict__.get("env")

    class Watch(BaseCallback):
        held = lock                                        # the lock lives as long as he does

        def _on_step(self):
            try:
                self.look()
            except OSError as e:                           # a full disk costs a picture, never a life
                print(f"watch: {name}: {e}", file=sys.stderr)
            return True

        def look(self):
            n = int(self.num_timesteps)
            if self.locals["dones"][0]:
                with open(folder / f"{name}.log", "a") as f:
                    f.write(f"policy_step={n}, reward_env_0={venv.venv.envs[0].lives[-1]['reward']}\n")
            if due(n):
                if eye is not None:                        # before the brain: the server must never find a brain without its eye
                    t = json.dumps({"meal": eye.meal.tolist(), "base": eye.base.tolist()}).encode()
                    put(logs / "eyes" / f"eye_{n}_{seed}.json", lambda f: f.write(t))
                put(logs / f"ckpt_{n}.ckpt", lambda f: np.savez(f, **snapshot(model, venv)))
    return Watch()
