"""J66 gap 1: a real B life (SAC, resets, his world, short-lived bodies), saved, killed, resumed.

  whole     saved at 192, lives on to 288 (writing deaths), KILLED; a new process resumes the save
            and lives to 384 -> diary rows and actor weights == the life never broken, and the
            rows of the decisions he re-lives are set aside, not lost and not doubled
  moved     the saved folder copied elsewhere, the old diary gone: same end
  mutant    the brain's own resume without this module doubles rows (else the test proves nothing)
  refuses   a flipped byte, a missing file, another life's diary; a save killed between its two
            renames still leaves a whole life
Says nothing about eating or learning.

    PYTHONPATH=. /data/venvs/jack-std/bin/python tests/test_living_brain.py
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
from experiments import living_brain as LB   # noqa: E402

SEED, N, RESETS = 951, 192, [128, 256]


def _venv(diary):
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
    from experiments.forge import r1_run as rr
    from experiments.jack_env import JackEnv
    env = JackEnv(seed=SEED, e0=0.02, diary=diary, eye="bins16", paint="kind", eye_frame="body",
                  motor_frame="body", lazy_contact_audio=True, native_substep=True,
                  terminal_obs="dying")
    return VecNormalize(DummyVecEnv([lambda: rr.carried_lives_cls()(env)]), norm_obs=True,
                        norm_reward=False, clip_obs=10.0)


def _child(role, saved, diary_path, out):
    import numpy as np
    from sbx import SAC
    from EpisodicMemory import EpisodicMemory
    from experiments import pilot_b as pb
    from experiments.forge import r1_run as rr
    import jax
    pb._single_thread()
    learn = lambda m, n: m.learn(total_timesteps=n, reset_num_timesteps=m.num_timesteps == 0)
    if role in ("unbroken", "killed"):
        diary = EpisodicMemory(path=Path(diary_path))
        venv = _venv(diary)
        venv.seed(SEED)
        m = pb.make_b(venv, SEED, 2 * N, ent_coef="auto", param_resets=RESETS, learning_starts=64)
        learn(m, N)
        if role == "killed":
            LB.save(saved, lambda d: rr._carry_save(d, m, venv, [], {"seed": SEED}), diary)
            learn(m, N // 2)
            os._exit(9)
    else:
        venv = _venv(None)
        load = lambda d: rr._carry_load(d, venv, SAC, {"seed": SEED})[0]
        if role == "naive":
            m = load(Path(saved) / LB.BRAIN)
        else:
            m = LB.resume(saved, load, diary_path,
                          lambda b: [e.unwrapped for e in b.env.envs])
            u = m.env.envs[0].unwrapped
            assert u.diary is u.w.diary and str(u.diary.path) == str(diary_path)
    learn(m, N)
    w = np.concatenate([np.ravel(x) for x in jax.tree_util.tree_leaves(m.policy.actor_state.params)])
    Path(out).write_text(json.dumps({"n": m.num_timesteps, "actor": w.tobytes().hex(),
                                     "resets": int(m.reset_idx)}))


def _run(role, saved, diary, out, rc=0):
    p = subprocess.run([sys.executable, __file__, "child", role, str(saved), str(diary), str(out)],
                       cwd=REPO, capture_output=True, text=True, env=dict(os.environ, PYTHONPATH=str(REPO)))
    assert p.returncode == rc, (role, p.returncode, p.stderr[-2500:])
    return json.loads(Path(out).read_text()) if rc == 0 else None


def _rows(path):
    """What he lived; the wall clock of the writing is not part of it."""
    return [{k: v for k, v in json.loads(x).items() if k != "t"}
            for x in Path(path).read_text().splitlines()]


def _refused(fn, word):
    try:
        fn()
    except LB.CorruptLife as e:
        assert word in str(e), str(e)
        return
    raise AssertionError(f"not refused ({word})")


def test_life(t):
    u = _run("unbroken", "-", t / "u.jsonl", t / "u.json")
    want = _rows(t / "u.jsonl")
    _run("killed", t / "life", t / "k.jsonl", t / "k.json", rc=9)
    at_save, at_kill = json.loads((t / "life" / LB.MANIFEST).read_text())["rows"], _rows(t / "k.jsonl")
    assert 0 < at_save < len(at_kill) < len(want), (at_save, len(at_kill), len(want))
    shutil.copy(t / "k.jsonl", t / "naive.jsonl")
    shutil.copytree(t / "life", t / "elsewhere" / "life")

    r = _run("resume", t / "life", t / "k.jsonl", t / "r.json")
    assert (r["n"], r["resets"]) == (u["n"], u["resets"]) == (2 * N, 2)
    assert r["actor"] == u["actor"], "the resumed brain is another brain"
    assert _rows(t / "k.jsonl") == want, "the diary is not the unbroken life's"
    assert _rows(t / "k.jsonl.unlived-0") == at_kill[at_save:]

    m = _run("resume", t / "elsewhere" / "life", t / "new_home" / "diary.jsonl", t / "m.json")
    assert m["actor"] == u["actor"] and _rows(t / "new_home" / "diary.jsonl") == want

    # the mutant: the brain's own resume writes on into the file the pickled diary names
    os.replace(t / "naive.jsonl", t / "k.jsonl")
    n = _run("naive", t / "life", "-", t / "n.json")
    assert n["actor"] == u["actor"]
    doubled = _rows(t / "k.jsonl")
    assert len(doubled) == len(want) + len(at_kill) - at_save, "the plain resume did not double rows"
    print(f"  {len(want)} deaths in all, {at_save} at the save, {len(at_kill)} at the kill; "
          f"plain resume leaves {len(doubled)}")


def test_refusals(t):
    from EpisodicMemory import EpisodicMemory
    d = EpisodicMemory(path=t / "d.jsonl")
    d.record("did", "jack", "one")

    def brain(p):
        p.mkdir()
        (p / "w").write_bytes(b"weights")
    LB.save(t / "s", brain, d)
    d.record("did", "jack", "two")
    LB.save(t / "s", brain, d)
    assert LB.check(t / "s")["rows"] == 2 and not (t / "s.old").exists()
    go = lambda: LB.resume(t / "s", lambda p: p, t / "d.jsonl", lambda b: [])
    assert go() == t / "s" / LB.BRAIN and not (t / "d.jsonl.unlived-0").exists()
    (t / "s").rename(t / "s.old")                        # killed between the two renames
    assert LB.check(t / "s")["rows"] == 2
    (t / "d.jsonl").write_text('{"another": "life"}\n')
    _refused(go, "another life")
    (t / "s" / LB.BRAIN / "w").write_bytes(b"weightz")
    _refused(go, "changed since the save")
    (t / "s" / LB.BRAIN / "w").unlink()
    _refused(go, "changed since the save")
    (t / "s" / LB.MANIFEST).unlink()
    _refused(go, "not a whole saved life")


if __name__ == "__main__":
    if sys.argv[1:2] == ["child"]:
        _child(*sys.argv[2:])
    else:
        for k in ("test_refusals", "test_life"):
            with tempfile.TemporaryDirectory(dir="/data/tmp") as x:
                globals()[k](Path(x))
            print("PASS", k, flush=True)
