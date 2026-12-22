"""J60 part (c), ruling 240: the BRAIN half of an unbroken life across a session cut (opt-in, default OFF).

A's runner is `sheeprl==0.8.5`, `algo=dreamer_v3_5` (NOT dreamer_v3 — the 12-22 01:50 code-read cited
dreamer_v3.py; the file A runs, dreamer_v3_5.py md5 c1e780f2…, has the same two defects at other lines):
  l.701-708  a resumed run resets every env, writes `is_first=1` into the next replay row (the world model
             learns a false birth at each cut) and zeroes the player's h / z / previous action;
  l.901-914  the checkpoint dict holds none of: h, z, previous action, the pending step_data / obs, RNG.
`on_checkpoint_coupled` never sees `player` / `step_data`, so a callback cannot fix it: two sites.

How, without touching site-packages: `install()` reads the pinned file, refuses unless its md5 is the pin,
inserts two guarded blocks at anchors that must each occur exactly once, compiles the result into the
module object sheeprl's CLI imports (`importlib.import_module` returns the sys.modules entry) and swaps
the registered `main`. Both blocks run only when `JACK_UNBROKEN=1`; with it unset the patched `main` does
exactly what the pinned one does (the inserted code is two skipped `if`s).

  save site    state["jack_unbroken"] = capture(player, step_data, obs, envs)
  restore site after the reset and init_states: obs = restore(state["jack_unbroken"], player, step_data, envs)

What `restore` puts back: h, z, previous action (player), step_data (so `is_first` is the saved 0, not 1),
obs, torch (cpu + cuda) / numpy / python RNG, and (when the run logs lives) each worker's LifeLog state
(`jack_life_state`: the life in flight's start, meals, seed), so the cut life is logged once, whole. The WORLD half is `env_snapshot_probe.snapshot/restore`;
joined 12-22 through the `_WorldSnap` layer (`envs.get_attr` / `set_attr("jack_world_state", [...])`,
one blob per worker); `restore` still refuses a snapshot without the world unless the caller says
`world_required=False` (tests only). Nothing in a run uses this until a sitting orders an unbroken life.
"""
import copy
import hashlib
import os
import random
import sys
import types

import numpy as np

PIN_FILE = "sheeprl/algos/dreamer_v3_5/dreamer_v3_5.py"
PIN_MD5 = "c1e780f225968bf134ca5143dd0eb991"          # sheeprl 0.8.5 as installed in jack-a-probe
MODULE = "sheeprl.algos.dreamer_v3_5.dreamer_v3_5"
ENV_FLAG = "JACK_UNBROKEN"
KEY = "jack_unbroken"
WORLD_ATTR = "jack_world_state"
LIFE_ATTR = "jack_life_state"          # in_world's LifeLog (only when the run logs lives)

ANCHOR_INIT = ('    step_data["is_first"] = np.ones_like(step_data["terminated"])\n'
               '    player.init_states()\n')
INSERT_INIT = ('    if cfg.checkpoint.resume_from and _jack_unbroken.enabled() and "jack_unbroken" in state:\n'
               '        obs = _jack_unbroken.restore(state["jack_unbroken"], player, step_data, envs, rb=rb)\n'
               '        counters = _jack_unbroken.counters(rb)\n')
ANCHOR_SAVE = ('                "last_checkpoint": last_checkpoint,\n'
               '            }\n'
               '            ckpt_path = log_dir')
INSERT_SAVE = ('            if _jack_unbroken.enabled():\n'
               '                state["jack_unbroken"] = _jack_unbroken.capture(player, step_data, obs, envs, rb=rb)\n')
IMPORT = "from experiments.brain_a import unbroken_resume as _jack_unbroken\n"


def enabled() -> bool:
    return os.environ.get(ENV_FLAG, "") == "1"


def patched_source(src: str) -> str:
    """The pinned file with the two guarded blocks. Refuses on any other file or a moved anchor."""
    md5 = hashlib.md5(src.encode()).hexdigest()
    if md5 != PIN_MD5:
        raise RuntimeError(f"unbroken_resume: {PIN_FILE} md5 {md5} is not the pin {PIN_MD5}")
    for name, a in (("init", ANCHOR_INIT), ("save", ANCHOR_SAVE)):
        n = src.count(a)
        if n != 1:
            raise RuntimeError(f"unbroken_resume: anchor {name} occurs {n} times, need exactly 1")
    out = src.replace(ANCHOR_INIT, ANCHOR_INIT + INSERT_INIT)
    head = ANCHOR_SAVE[: -len("            ckpt_path = log_dir")]          # ends "            }\n"
    out = out.replace(ANCHOR_SAVE, head + INSERT_SAVE + "            ckpt_path = log_dir")
    # `from __future__` must stay first: the import goes after the module docstring/future line
    fut = "from __future__ import annotations\n"
    assert out.count(fut) == 1, "unbroken_resume: expected one __future__ import"
    return out.replace(fut, fut + IMPORT)


def _pinned_path() -> str:
    import sheeprl
    return os.path.join(os.path.dirname(os.path.dirname(sheeprl.__file__)), PIN_FILE)


def install() -> types.ModuleType:
    """Re-execute the patched source in the module sheeprl's CLI imports; returns that module."""
    import importlib
    import sheeprl  # noqa: F401  (imports and registers every algo, ours included)
    from sheeprl.utils import registry
    path = _pinned_path()
    with open(path) as f:
        src = patched_source(f.read())
    mod = importlib.import_module(MODULE)
    before = [dict(e) for e in registry.algorithm_registry.get(MODULE.rsplit(".", 1)[0], [])]
    code = compile(src, path + " [jack_unbroken]", "exec")
    exec(code, mod.__dict__)
    # the decorator ran again: keep exactly one registry entry per algorithm (the entrypoint name is unchanged)
    entries = registry.algorithm_registry.get(MODULE.rsplit(".", 1)[0], [])
    dedup = []
    for e in entries:
        if e not in dedup:
            dedup.append(e)
    entries[:] = dedup
    assert [dict(e) for e in entries] == before, "unbroken_resume: registry changed by install()"
    mod.__jack_unbroken__ = True
    return mod


# ---------------------------------------------------------------- the state itself


def _cpu(t):
    return t.detach().to("cpu").clone()


def _rng() -> dict:
    import torch
    out = {"torch": torch.get_rng_state(), "numpy": np.random.get_state(), "python": random.getstate()}
    if torch.cuda.is_available():
        out["cuda"] = torch.cuda.get_rng_state_all()
    return out


def _set_rng(r: dict) -> None:
    import torch
    torch.set_rng_state(r["torch"])
    np.random.set_state(r["numpy"])
    random.setstate(r["python"])
    if "cuda" in r and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(r["cuda"])


def _attr(envs, name):
    if envs is None or not hasattr(envs, "get_attr"):
        return None
    try:
        return list(envs.get_attr(name))
    except AttributeError:
        return None


def _world(envs):
    """Per-env world blobs via the `_WorldSnap` layer `in_world.make` inserts under JACK_UNBROKEN=1."""
    return _attr(envs, WORLD_ATTR)


def _life(envs):
    """Per-env LifeLog state (start, meals, seed of the life in flight); None when no life_log."""
    return _attr(envs, LIFE_ATTR)


def _last_rows(rb):
    return [(b._pos - 1) % b.buffer_size for b in rb.buffer]


def counters(rb) -> np.ndarray:
    """sheeprl's `step_counters` over FILLED rows only. Its own reads `max` over the whole loaded buffer,
    unfilled rows included (uninitialised after a checkpoint load): the 12-22 03:30Z real probe read
    stepid ~2.8e14 from the first post-cut row, in the flagged AND the plain resume."""
    out = np.zeros(rb.n_envs, dtype=np.int64)
    for i, b in enumerate(rb.buffer):
        n = b.buffer_size if b.full else b._pos
        if n:
            out[i] = int(np.asarray(b["stepid"])[:n, ..., 1].max()) + 1
    return out


def capture(player, step_data: dict, obs, envs=None, rb=None) -> dict:
    """Everything a resumed run needs, beyond the checkpoint, to continue the SAME life."""
    return {
        "version": 1,
        "h": _cpu(player.recurrent_state),
        "z": _cpu(player.stochastic_state),
        "prev_action": _cpu(player.actions),
        "step_data": copy.deepcopy(step_data),
        "obs": copy.deepcopy(obs),
        "rng": _rng(),
        "world": _world(envs),
        "life": _life(envs),
        # sheeprl's checkpoint callback marks each env's last row truncated=1 in the SAVED buffer (a false
        # episode end at the cut, 03:30Z probe row 99); the live value is kept here, before it does
        "last_truncated": (None if rb is None else
                           [np.array(b["truncated"][j]) for b, j in zip(rb.buffer, _last_rows(rb))]),
    }


def restore(snap: dict, player, step_data: dict, envs=None, world_required: bool = True, rb=None):
    """Put the saved life back into a freshly reset run; returns the obs to act on next."""
    if snap.get("version") != 1:
        raise RuntimeError(f"unbroken_resume: snapshot version {snap.get('version')}")
    if snap["world"] is None and world_required:
        raise RuntimeError("unbroken_resume: snapshot has no world half (env-side join not built) — "
                           "resuming would put an old brain in a re-seeded world")
    if snap["world"] is not None:
        if len(snap["world"]) != envs.num_envs:
            raise RuntimeError(f"unbroken_resume: {len(snap['world'])} saved worlds for {envs.num_envs} envs")
        envs.set_attr(WORLD_ATTR, list(snap["world"]))
    if snap.get("life") is not None:          # after the world: the logger sits above it
        if len(snap["life"]) != envs.num_envs:
            raise RuntimeError(f"unbroken_resume: {len(snap['life'])} saved life logs for {envs.num_envs} envs")
        envs.set_attr(LIFE_ATTR, list(snap["life"]))
    dev = player.recurrent_state.device
    for attr, key in (("recurrent_state", "h"), ("stochastic_state", "z"), ("actions", "prev_action")):
        cur = getattr(player, attr)
        if tuple(cur.shape) != tuple(snap[key].shape):
            raise RuntimeError(f"unbroken_resume: {attr} shape {tuple(cur.shape)} != saved {tuple(snap[key].shape)}")
        setattr(player, attr, snap[key].to(dev).clone())
    step_data.clear()
    step_data.update(copy.deepcopy(snap["step_data"]))
    if rb is not None and snap.get("last_truncated") is not None:
        if len(snap["last_truncated"]) != len(rb.buffer):
            raise RuntimeError("unbroken_resume: saved truncation rows do not match the buffer's envs")
        for b, j, v in zip(rb.buffer, _last_rows(rb), snap["last_truncated"]):
            b["truncated"][j] = v
    _set_rng(snap["rng"])
    return copy.deepcopy(snap["obs"])


if __name__ == "__main__":   # python -m experiments.brain_a.unbroken_resume <sheeprl hydra overrides>
    install()
    from sheeprl.cli import run
    sys.argv = [sys.argv[0]] + sys.argv[1:]
    run()
