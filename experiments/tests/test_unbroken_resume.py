"""J60 (c), ruling 240: the brain half of an unbroken life. Run with the venv that holds sheeprl:
    /data/venvs/jack-a-probe/bin/python -m experiments.tests.test_unbroken_resume
Planted: a life cut at step K and resumed (fresh player, re-seeded RNG — what sheeprl's resume does,
then `restore`) must equal the same life run unbroken, action for action and h for h.
Mutants that must FAIL that equality: no restore (sheeprl today); restore without the RNG.
Patch checks: pinned md5 refused when the file differs; both anchors exactly once; the patched module
compiles, installs, keeps one registry entry, and its two blocks sit behind `enabled()`."""
import copy
import os
import random
import sys

import numpy as np
import torch

from experiments.brain_a import unbroken_resume as U

N_ENVS, H, Z, A = 4, 8, 6, 3


class _Player:
    """Same three state attributes as PlayerDV3_5; a recurrent step + sampled action using torch RNG."""
    def __init__(self):
        g = torch.Generator().manual_seed(7)                 # fixed "weights", as a checkpoint restores them
        self.W = torch.randn(H, H + Z + A + 2, generator=g) * 0.5
        self.V = torch.randn(Z + A, H, generator=g) * 0.5
        self.init_states()

    def init_states(self):
        self.recurrent_state = torch.zeros(1, N_ENVS, H)
        self.stochastic_state = torch.zeros(1, N_ENVS, Z)
        self.actions = torch.zeros(1, N_ENVS, A)

    def get_actions(self, obs):
        x = torch.cat([self.recurrent_state, self.stochastic_state, self.actions, obs], -1)
        self.recurrent_state = torch.tanh(x @ self.W.T)
        out = self.recurrent_state @ self.V.T
        self.stochastic_state = torch.tanh(out[..., :Z]) + 0.1 * torch.randn(1, N_ENVS, Z)
        idx = torch.multinomial(torch.softmax(out[0, :, Z:], -1), 1)[:, 0]
        self.actions = torch.nn.functional.one_hot(idx, A).float()[None]
        return idx


def _world_step(obs, act):          # a deterministic toy world, so only the brain half is under test
    return torch.cat([obs[..., 1:], act.float()[None, :, None] / A], -1)


def _seed(s):
    torch.manual_seed(s); np.random.seed(s); random.seed(s)


def _life(n, cut=None, mode="restore"):
    _seed(11)
    p = _Player()
    obs = torch.zeros(1, N_ENVS, 2)
    step_data = {"is_first": np.ones((1, N_ENVS, 1))}
    trace = []
    for t in range(n):
        if t == cut:
            snap = U.capture(p, step_data, obs)
            snap = copy.deepcopy(snap)                # through a "checkpoint"
            _seed(11)                                 # the resumed process's seed_everything
            p = _Player()                             # fresh process, weights from the checkpoint
            obs = torch.zeros(1, N_ENVS, 2)           # sheeprl's envs.reset (world half is not under test)
            step_data = {"is_first": np.ones((1, N_ENVS, 1))}
            if mode == "restore":
                obs = U.restore(snap, p, step_data, world_required=False)
            elif mode == "no_rng":
                rng = snap.pop("rng")
                saved_set, U._set_rng = U._set_rng, (lambda r: None)
                try:
                    snap["rng"] = rng
                    obs = U.restore(snap, p, step_data, world_required=False)
                finally:
                    U._set_rng = saved_set
            # mode == "none": sheeprl today — nothing restored
        act = p.get_actions(obs)
        trace.append((act.clone(), p.recurrent_state.clone(), step_data["is_first"].copy()))
        step_data["is_first"] = np.zeros((1, N_ENVS, 1))
        obs = _world_step(obs, act)
    return trace


def _same(a, b):
    return all(torch.equal(x[0], y[0]) and torch.equal(x[1], y[1]) and np.array_equal(x[2], y[2])
               for x, y in zip(a, b)) and len(a) == len(b)


def test_cut_equals_unbroken():
    assert _same(_life(40), _life(40, cut=17, mode="restore"))


def test_mutant_no_restore_differs():
    assert not _same(_life(40), _life(40, cut=17, mode="none"))


def test_mutant_no_rng_differs():
    assert not _same(_life(40), _life(40, cut=17, mode="no_rng"))


def test_world_required_by_default():
    p = _Player()
    snap = U.capture(p, {"is_first": np.zeros((1, N_ENVS, 1))}, torch.zeros(1, N_ENVS, 2))
    try:
        U.restore(snap, _Player(), {})
    except RuntimeError as e:
        assert "world half" in str(e)
        return
    raise AssertionError("restore without a world must refuse by default")


def test_patch_pin_and_anchors():
    src = open(U._pinned_path()).read()
    out = U.patched_source(src)
    assert out.count(U.INSERT_INIT) == 1 and out.count(U.INSERT_SAVE) == 1 and out.count(U.IMPORT) == 1
    compile(out, "patched", "exec")
    for bad in (src + "\n# moved\n", src.replace(U.ANCHOR_INIT, "")):
        try:
            U.patched_source(bad)
        except RuntimeError:
            continue
        raise AssertionError("a non-pinned source must be refused")
    # the inserted blocks are both behind enabled(); with the flag off the pinned code path is unchanged
    assert U.INSERT_INIT.split("\n")[0].strip().endswith('"jack_unbroken" in state:')
    assert "_jack_unbroken.enabled()" in U.INSERT_INIT and "_jack_unbroken.enabled()" in U.INSERT_SAVE
    assert out.replace(U.INSERT_INIT, "").replace(U.INSERT_SAVE, "").replace(U.IMPORT, "") == src


def test_install():
    os.environ.pop(U.ENV_FLAG, None)
    mod = U.install()
    assert mod.__jack_unbroken__ and mod._jack_unbroken is U and not U.enabled()
    from sheeprl.utils import registry
    names = [e["name"] for e in registry.algorithm_registry[U.MODULE.rsplit(".", 1)[0]]]
    assert names.count("dreamer_v3_5") == 1, names


if __name__ == "__main__":
    fails = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            try:
                fn(); print("PASS", name)
            except Exception as e:  # noqa: BLE001
                fails += 1; print("FAIL", name, type(e).__name__, e)
    sys.exit(1 if fails else 0)
