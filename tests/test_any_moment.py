"""J66 gap 2: brain B's real life (SAC, resets, his world, short-lived bodies) stopped at any moment.

  whole     one unbroken SB3 `learn` with room and resets sized for the run == the same life lived in rounds
            through deaths and resets, its room doubled as it fills, KILLED (SIGKILL) at random moments, once
            half-way through a save, once stopped politely, woken in a new process each time and moved once:
            same nets, same optimiser, same rows in memory, same diary
  mutants   a wake that keeps the rows after the save; a doubled room that forgets them; a missed reset (each must differ)
  refuses   a flipped byte, a cut or missing memory file, a birth on top of a life
Says nothing about eating or learning.

    PYTHONPATH=. /data/venvs/jack-std/bin/python tests/test_any_moment.py
"""
import hashlib
import json
import os
import random
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
from experiments import living_brain as LB   # noqa: E402

SEED, T, EVERY, STARTS, ROOM = 951, 512, 160, 64, 96


def _venv(diary):
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
    from experiments.forge import r1_run as rr
    from experiments.jack_env import JackEnv
    env = JackEnv(seed=SEED, e0=0.02, diary=diary, eye="bins16", paint="kind", eye_frame="body",
                  motor_frame="body", lazy_contact_audio=True, native_substep=True, food_floor_only=True, random_layout=True, difficulty=0.75,
                  terminal_obs="dying")
    return VecNormalize(DummyVecEnv([lambda: rr.carried_lives_cls()(env)]), norm_obs=True,
                        norm_reward=False, clip_obs=10.0)


def _print_of(model) -> dict:
    import jax
    import numpy as np
    b, p = model.replay_buffer, model.policy
    sha = lambda tree: hashlib.sha256(b"".join(np.asarray(x).tobytes()
                                               for x in jax.tree_util.tree_leaves(tree))).hexdigest()
    n = b.pos
    return {"n": int(model.num_timesteps), "resets": int(model.reset_idx), "rows": int(n), "full": bool(b.full),
            "actor": sha((p.actor_state.params, p.actor_state.opt_state)),
            "critic": sha((p.qf_state.params, p.qf_state.target_params, p.qf_state.opt_state)),
            "memory": sha([x[:n] for x in (b.observations, b.next_observations, b.actions, b.rewards, b.dones,
                                           b.timeouts)])}


def _child(role, home, out, plant=""):
    from EpisodicMemory import EpisodicMemory
    from experiments import pilot_b as pb
    from experiments import any_moment as am
    pb._single_thread()
    home, kw = Path(home), dict(ent_coef="auto", learning_starts=STARTS)
    if role == "unbroken":
        home.mkdir()
        venv = _venv(EpisodicMemory(path=home / "diary.jsonl"))
        venv.seed(SEED)
        m = pb.make_b(venv, SEED, T, param_resets=list(range(EVERY, T, EVERY)), **kw)
        m.learn(T)
        Path(out).write_text(json.dumps(_print_of(m)))
        return
    if plant == "keeps_unsaved":
        real = am.Memory.reopen.__func__

        def reopen(cls, path, mark, buffer):
            whole = am.Memory(path)
            n = sum(1 for _ in whole._read(Path(path).stat().st_size))
            return real(cls, path, {"rows": n, "bytes": Path(path).stat().st_size,
                                    "sha256": whole.sha.hexdigest()}, buffer)
        am.Memory.reopen = classmethod(reopen)
    if plant == "forgets_on_growing":
        am.Memory.replay_into = lambda self, buffer: None
    every = None if plant == "no_calendar" else EVERY
    if (home / "life").exists() or (home / "life.old").exists():
        venv = _venv(None)
        b = am.Being.wake(home, lambda d: am.BrainB.load(d, venv, every),
                          lambda b: [e.unwrapped for e in b.model.env.envs])
    else:
        diary = home / "diary.jsonl"
        home.mkdir(exist_ok=True)
        diary.unlink(missing_ok=True)
        diary = EpisodicMemory(path=diary)
        venv = _venv(diary)
        venv.seed(SEED)
        b = am.Being.born(home, am.BrainB(pb.make_b(venv, SEED, T, buffer_size=ROOM, **kw), venv, every), diary)
    if plant == "dies_saving":
        real_save = b.brain.save

        def save(d):
            real_save(d)
            if b.brain.decisions >= 256:
                (d / "life.pkl").write_bytes(b"half")
                os.kill(os.getpid(), signal.SIGKILL)
        b.brain.save = save
    print("awake", b.brain.decisions, flush=True)
    say = lambda b: print("round", b.brain.decisions, flush=True)
    b.live(until=T, every_s=float(os.environ.get("EVERY_S", "0.4")), on_round=say)
    print("asleep", b.brain.decisions, flush=True)
    if b.brain.decisions >= T:
        Path(out).write_text(json.dumps(dict(_print_of(b.brain.model), room=b.brain.model.buffer_size)))


def _run(role, home, out, plant="", kill_at=None, sig=signal.SIGKILL, delay=0.0, env=None):
    """-> (exit code, decisions at waking, decisions last seen)"""
    p = subprocess.Popen([sys.executable, __file__, "child", role, str(home), str(out), plant], cwd=REPO, text=True,
                         stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                         env=dict(os.environ, PYTHONPATH=str(REPO), **(env or {})))
    woke, seen, sent = None, 0, False
    for line in p.stdout:
        w = line.split()
        if len(w) == 2 and w[0] in ("awake", "round", "asleep"):
            woke, seen = (int(w[1]) if woke is None else woke), int(w[1])
            if kill_at is not None and not sent and seen >= kill_at and w[0] == "round":
                time.sleep(delay)
                p.send_signal(sig)
                sent = True
    err = p.stderr.read()
    rc = p.wait()
    assert rc in (0, -signal.SIGKILL), (role, plant, rc, err[-2500:])
    return rc, woke, seen


def _rows(path):
    return [{k: v for k, v in json.loads(x).items() if k != "t"} for x in Path(path).read_text().splitlines()]


def test_any_moment(t):
    rng = random.Random(7)
    _run("unbroken", t / "u", t / "u.json")
    want, home = json.loads((t / "u.json").read_text()), t / "h"
    diary = _rows(t / "u" / "diary.jsonl")
    assert want["resets"] == 3 and want["rows"] == T and len(diary) >= 4, (want, len(diary))
    lost = []
    for at in (40, 150, 330):                               # SIGKILL, anywhere inside the next round or its save
        rc, woke, seen = _run("lives", home, t / "h.json", kill_at=at, delay=rng.uniform(0, .5))
        assert rc == -signal.SIGKILL
        lost.append((woke, seen))
        if at == 150:
            rc, woke, _ = _run("lives", home, t / "h.json", plant="dies_saving")
            assert rc == -signal.SIGKILL and (home / "life.tmp").exists()
    shutil.copytree(home, t / "house2")
    shutil.rmtree(home)
    home = t / "house2"
    before = LB.check(home / "life")
    rc, woke, seen = _run("lives", home, t / "h.json", kill_at=400, sig=signal.SIGTERM, env={"EVERY_S": "9999"})
    assert rc == 0 and woke <= 400 <= seen < T and LB.check(home / "life") != before
    rc, woke, _ = _run("lives", home, t / "h.json")
    assert rc == 0 and woke == seen, "the polite stop lost something"
    got = json.loads((t / "h.json").read_text())
    assert got.pop("room") == 768, "his room never grew"
    assert got == want, (got, want)
    assert _rows(home / "diary.jsonl") == diary
    print(f"  {len(diary)} deaths, 3 resets, room 96 -> 768; woke/seen at the kills: {lost}; same life")


def test_mutants(t):
    _run("unbroken", t / "u", t / "u.json")
    want = json.loads((t / "u.json").read_text())
    for plant in ("forgets_on_growing", "no_calendar"):
        _run("lives", t / plant, t / "x.json", plant=plant, env={"EVERY_S": "9999"})
        got = json.loads((t / "x.json").read_text())
        assert got["actor"] != want["actor"], plant
    # a save at 256 at the latest, then rows no save names, then a wake that keeps them
    _run("lives", t / "k", t / "x.json", kill_at=192, sig=signal.SIGTERM, env={"EVERY_S": "9999"})
    _run("lives", t / "k", t / "x.json", kill_at=288, delay=.3, env={"EVERY_S": "9999"})
    shutil.copytree(t / "k", t / "k2")
    _run("lives", t / "k", t / "x.json", plant="keeps_unsaved", env={"EVERY_S": "9999"})
    assert json.loads((t / "x.json").read_text())["rows"] > T
    _run("lives", t / "k2", t / "y.json", env={"EVERY_S": "9999"})
    got = json.loads((t / "y.json").read_text())
    got.pop("room")
    assert got == want


def test_refusals(t):
    import numpy as np
    from experiments import any_moment as am

    class Buf:
        def __init__(self):
            self.rows = []

        def add(self, *row):
            self.rows.append([np.array(x) for x in row[:5]] + [row[5][0].get("TimeLimit.truncated", False)])
    a, m = Buf(), am.Memory(t / "m.bin")
    m.tap(a)
    look = np.zeros((1, 3), np.float32)
    for i in range(6):
        if i == 3:
            look = look + 100                               # a new life: his look is not the last one's next
        nxt = look + 1
        a.add(look, nxt, np.full((1, 2), i, np.float32), np.array([i / 3]), np.array([i == 2]),
              [{"TimeLimit.truncated": i == 5}])
        look = nxt
    mark = m.mark()
    a.add(look, look, np.zeros((1, 2), np.float32), np.array([0.]), np.array([False]), [{}])
    m.mark()
    size = (t / "m.bin").stat().st_size
    shutil.copy(t / "m.bin", t / "ok.bin")
    b = Buf()
    again = am.Memory.reopen(t / "m.bin", mark, b)
    assert (t / "m.bin").stat().st_size == mark["bytes"] < size and again.mark() == mark
    assert len(b.rows) == 6 and all(np.array_equal(x, y) for p, q in zip(a.rows, b.rows) for x, y in zip(p, q))
    raw = (t / "ok.bin").read_bytes()
    bad = {"flipped": raw[:200] + bytes([raw[200] ^ 1]) + raw[201:], "cut": raw[:mark["bytes"] - 5], "gone": None}
    for k, v in bad.items():
        p = t / f"{k}.bin"
        if v is not None:
            p.write_bytes(v)
        try:
            am.Memory.reopen(p, mark, Buf())
        except LB.CorruptLife:
            continue
        raise AssertionError(f"{k}: not refused")
    try:
        am.Memory(t / "ok.bin").write(look, look, look, look, look, [False])
    except LB.CorruptLife:
        pass
    else:
        raise AssertionError("wrote on top of another memory")
    (t / "home" / "life").mkdir(parents=True)
    try:
        am.Being.born(t / "home", None, None)
    except LB.CorruptLife:
        return
    raise AssertionError("born on top of a life")


if __name__ == "__main__":
    if sys.argv[1:2] == ["child"]:
        _child(*sys.argv[2:])
    else:
        for k in sys.argv[1:] or ("test_refusals", "test_any_moment", "test_mutants"):
            with tempfile.TemporaryDirectory(dir="/data/tmp") as x:
                globals()[k](Path(x))
            print("PASS", k, flush=True)
