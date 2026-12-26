"""J14 (b): brain A in his world — a SMOKE, no reading of behaviour.

Question it answers, and only this: does the pinned runner (`sheeprl==0.8.5`, `algo=dreamer_v3_5`,
preset `dreamer_v3_5_1M`, the SAME overrides as A's known-answer rows in `rows.py` BASE except the
environment) run UNMODIFIED on `jack_env` for 20,000 decisions, take gradient steps without a
non-finite loss, and at what decisions/s?

DONE = all of, written 2026-11-18 before the first run:
  (1) STEPS     the runner exits rc 0 having reached algo.total_steps (its last logged step
                >= 0.9 x total), no cut.
  (2) LEARNS    gradient steps happened: `Loss/world_model_loss` logged at >= 2 distinct steps.
  (3) NO NaN    every logged Loss/* value is finite, and no "nan"/"inf" episode return.
  (4) SPEED     decisions/s = total decisions / wall seconds of the runner process, reported.
Anything about meals, lives or return is NOT read: 20k decisions is a smoke (philosophy 4 —
nothing here may be quoted as A eating or not).

His world (J11 ruling 39's pilot world, arm K's settings): `food_floor_only=True`,
`random_layout=True`, `spawn_clear` 1.55 m, d0 = 0.75, reward `dr100-eat`, random needs 1/6,
movement drain ramped in (`move_cost_dial`, arm K), `lazy_contact_audio` + `native_substep`
(speed, decisions proven identical), and the body-frame eye (`eye_frame="body"`, 16 rays).
`motor_frame="body"` too — the INBOX default proposed 11-18 07:40 for the pilot's learner arms
(no ruling yet); `--motor world` gives today's world-frame push.

Settings that differ from A's rows (ours beside theirs): environment `jack_env` via sheeprl's own
`env=gym` config (the id is `experiments.brain_a.in_world:JackWorld-v0`; gymnasium imports the
module, which registers it — the runner is not edited); `env.action_repeat=1` (one decision is
already 40 physics sub-steps; DMC's 2 is a property of DMC's control rate); a life ends at death
(terminated) — no time limit; `algo.total_steps=20000` = decisions summed over the 4 envs
(sheeprl counts policy_step = decisions x envs, rows.py's unit check), i.e. 5,000 per env;
buffer size 20,000 and no buffer checkpoint (the rows' 500k memmap is sized for 200k runs).

DESIGN NOTE — brain A fed one key per sense (Next-up 3, PUBLISHED_PRIORS §18 item 2; 2026-11-19).
TEXT ONLY: nothing above changes; the frozen A1–A3 rows and this smoke keep the one flat key.
  Today: `JackEnv._obs` concatenates SENSES into one Box(74); sheeprl's gym path wraps a Box as
  {mlp_keys.encoder[0]: obs} and, given >1 mlp key on a Box, WARNS and keeps only the first
  (sheeprl 0.8.5 utils/env.py:192-202). So A sees one key `state`: one decoder head, no per-sense
  loss, no way to hide one sense.
  The keys (widths measured 11-19 on make(0).reset, w.observe()): vision 32 (body-frame eye),
  audio 16, touch 8, proprio 12, needs 6 = 74. Language (cores.MODALITIES, 32) is
  empty today and gets no key until it carries something.
  How, with the runner unedited: a `keys=per_sense` path in `make` returning
  spaces.Dict({k: Box(width_k)}) from `w.observe()` (a Dict env passes sheeprl's wrapper as is),
  and overrides `algo.mlp_keys.encoder=[vision,audio,touch,proprio,needs]` + the same list for
  `algo.mlp_keys.decoder`. sheeprl then builds one encoder MLP over the concatenated keys and one
  decoder head per key (agent.py:842-868, 909-935) — the official Dreamer form.
  The loss, ours beside theirs: dreamer_v3_5.py:155-156 SUMS symlog_mse over keys, each summed
  over its numbers, at one `observation_scale` — a sense's pull is its width (official rssm/agent
  likewise; §18). At equal per-number error vision pulls 32/74 = 43 %, audio 22 %, proprio 16 %, touch 11 %,
  needs 8 % — the sense §18 says must not be hidden gets the least. The width-normalised loss
  (CoRAL 2302.05342; M3L 2311.00924) = each key's sum divided by its width (equal 20 % each) has
  NO knob in sheeprl: it is a one-line change at :156 and therefore a CHANGED RUNNER, a setting
  that differs from Dreamer's recipe, to be listed as such and raced (sum vs width-normalised),
  never assumed. Whole-sense dropout (TORCS 1705.10422) cannot be done env-side without also
  zeroing the decoder's TARGET (the env feeds both); it too needs an encoder-side mask = runner
  change. Hide-at-test (§18 "record does NOT answer") is env-side and needs no edit: zero /
  shuffle / matched-noise one key in the wrapper, eval lives only.
  Order when it is run (after J11, not before): arm keys-sum (no edit) first, its smoke must
  reproduce this file's DONE (1)–(4); keys-norm and dropout only as raced arms beside it.
  BUILT 11-20 (arm keys-sum, no runner edit): `make(keys="per_sense")` / `overrides(keys=...)` /
  `smoke N --per-sense`. Box smoke 1,200 decisions, CPU, compile off: rc 0, sheeprl prints
  "Encoder MLP keys" and "Decoder MLP keys" = [vision, audio, touch, proprio, needs], no
  only-the-first-key warning; STEPS yes, NO NaN yes (all 8 Loss/* finite at step 1200,
  reward_loss 5.537 = the flat smoke's), LEARNS not decidable at one logged step — the same
  reading as the flat smoke, left to a GPU kernel. 2.2 dec/s on a loaded box: no speed claim.
  Gymnasium sorts a Dict's keys alphabetically; sheeprl reads by name, so nothing depends on it.

J14 (d) — THE REPLAY TRAVELS WITH THE CHECKPOINT (2026-11-21). `overrides(ckpt_every=N)` swaps the
three no-checkpoint settings for sheeprl's own `buffer.checkpoint=True`, `checkpoint.every=N`,
`checkpoint.save_last=True` and adds `checkpoint.memmap_buffer=copy`; `resume_from=` resumes. Off
(the default) the list is byte-identical to before (checked against HEAD's module). `resume-test`
(box, CPU, 3 runs, ~2 min): save 400 decisions -> resume to 480 -> buffer per env 100 -> 120 rows,
first 100 bit-identical on every key but `truncated` = PASS; CONTROL fresh 80-decision run = 20
rows, every key differs = FAIL as it must. Tests the BUFFER only (learning_starts 1,024 > both runs:
no gradient step). Found: a resume merges the old run's config, so it logs into the SAVED run's
log_root, not its own — `last_checkpoint` looks in both.
"""
from __future__ import annotations

import json as _json
import os as _os
import re as _re
import subprocess as _sp
import sys as _sys
import time as _time

ENV_ID = "JackWorld-v0"
GYM_ID = "experiments.brain_a.in_world:" + ENV_ID
SMOKE_DECISIONS = 20_000
NUM_ENVS = 4


KEYS = ("flat", "per_sense")
WORLDS = ("pilot", "s2", "e2", "e2nb", "e2h", "e2hz", "v7", "v7z")  # "s2" = stage 2's race world (J37 timing cell); default unchanged
# "e2hz" (a_pilot_hz.md, 12-23) = e2h with every eye number zeroed: A's blind twin on H
# "v7" / "v7z" (a_pilot_v7.md) = J68's L7-B / L7-Z worlds: J67's room on bins16, and the same with the eye zeroed
# "e2nb" (J54 (2), a_pilot_e2.md) = E2-B with J53's eye fix, paint "namebits" (pilot_b2.PILOT_E2NB_ARMS)
# "e2" (J54, ruling 210) = E2's world: S2-B with ONE change, the eye is row128 on the name paint
# (pilot_b2.PILOT_E2_ARMS["E2-B"]; E2's deviation 2 — no dark eye, jack_env's blackout is bins16-only)
PRESETS = ("rows", "a2off")       # "a2off" = A2-off's preset (replay_ratio 1.0, ruling 154); default rows


def per_sense_keys() -> list:
    """The sheeprl mlp keys of the per-sense path, in JackEnv's concatenation order."""
    from experiments.jack_env import SENSES
    return list(SENSES)


def _per_sense(env):
    """Next-up 3 (design note above): the flat Box(74) split back into one Box per sense, as a
    gymnasium Dict, by the widths `w.observe()` reports at construction. JackEnv builds every
    observation (reset, step, the dying body) with `_obs` = concatenate(SENSES), so the split is
    exact: concatenating the Dict's values in SENSES order returns the flat vector bit for bit
    (planted test). Nothing in the world or the runner changes."""
    import gymnasium as gym
    import numpy as np
    from experiments.jack_env import SENSES
    o = env.w.observe()
    widths = [int(np.asarray(o[k]).size) for k in SENSES]
    assert sum(widths) == env.observation_space.shape[0], (widths, env.observation_space.shape)
    cuts = np.cumsum([0] + widths)
    space = gym.spaces.Dict({k: gym.spaces.Box(-np.inf, np.inf, (w,), np.float32)
                             for k, w in zip(SENSES, widths)})

    def split(flat):
        return {k: np.asarray(flat[cuts[i]:cuts[i + 1]], np.float32) for i, k in enumerate(SENSES)}

    return gym.wrappers.TransformObservation(env, split, space)


def make(seed: int = 0, motor_frame: str = "body", render_mode=None, keys: str = "flat",
         world: str = "pilot", life_log: str = None, eye_log: str = None, eye_every: int = 0, **_ignored):
    """One pilot-world JackEnv (arm K). `render_mode` is accepted and ignored: sheeprl's gym config
    passes render_mode="rgb_array" and vectors-only needs no renderer. `keys="per_sense"` hands
    sheeprl a Dict of one Box per sense (vision, audio, touch, proprio, needs) instead of one flat
    Box; the default "flat" is the frozen rows' and the 11-18 smoke's form, unchanged."""
    from experiments.jack_env import JackEnv, NEEDS_S_TRP, SPAWN_CLEAR_R
    from experiments.pilot_b2 import DIFFICULTY, PILOT_ARMS
    if keys not in KEYS:
        raise ValueError(f"keys must be one of {KEYS}, got {keys!r}")
    if world not in WORLDS:
        raise ValueError(f"world must be one of {WORLDS}, got {world!r}")
    if world != "pilot":
        env = _s2_world(seed, {"s2": "S2-B", "e2": "E2-B", "e2nb": "E2NB-B", "e2h": "E2CM-H", "e2hz": "E2CM-H",
                               "v7": "L7-B", "v7z": "L7-Z"}[world])
        if world == "e2hz":
            env = _blind_h(env)
        if _os.environ.get("JACK_UNBROKEN", "") == "1":   # J60 (c): world half of an unbroken life
            from experiments.brain_a.env_snapshot_probe import WorldSnap   # (below LifeLog; opt-in)
            env = WorldSnap(env)
        if eye_log:                   # the owner's window: what eye H has learned, beside each saved brain
            env = EyeLog(env, eye_log, eye_every)
        if life_log:                  # J37 pilot: one JSON line per life, the world's own meal count
            env = LifeLog(env, life_log)
        return _per_sense(env) if keys == "per_sense" else env
    arm = PILOT_ARMS["K"]
    env = JackEnv(seed=seed, difficulty=DIFFICULTY, reward=arm["reward"],
                  random_needs=NEEDS_S_TRP, random_layout=True, lazy_contact_audio=True,
                  spawn_clear=SPAWN_CLEAR_R, move_cost_dial=arm["move_cost_dial"],
                  food_floor_only=True, eye_frame="body", motor_frame=motor_frame,
                  native_substep=True)
    return _per_sense(env) if keys == "per_sense" else env


def _s2_world(seed: int, arm: str = "S2-B"):
    """J37's in-band branch (old J33 (1)): stage 2's race world exactly as B's chains build it —
    `pilot_world("S2-B", PILOT_RULE frames)` (bins16 eye, kind paint, terminal_obs dying, J34's dark
    eye, arm-K reward and drain, body frames, native substep). Not wrapped in B's life logger, so a
    life is NOT capped at B's LIFE_CAP: sheeprl ends an episode at death only (a timing cell reads no
    behaviour, so the cap moves no number it reports). `motor_frame` is PILOT_RULE's, not the arg."""
    from experiments.pilot_b2 import PILOT_RULE, pilot_world
    if arm not in ("S2-B", "E2-B", "E2NB-B", "E2CM-H", "L7-B", "L7-Z"):
        raise ValueError(f"A's stage-2 worlds are S2-B, E2-B, E2NB-B, E2CM-H, L7-B and L7-Z only, got {arm!r}")
    return pilot_world(arm, PILOT_RULE["food_floor_only"], PILOT_RULE["eye_frame"],
                       PILOT_RULE["motor_frame"], PILOT_RULE["native_substep"])(seed)


def _blind_h(env):
    """A's blind twin on H (a_pilot_hz.md): H's own env, its eye numbers handed over as zeros, nothing else.
    NOT B's E2CM-Z: that one is the raw 1,152-wide eye zeroed, so A's nets would change size with the sight."""
    import gymnasium as gym
    import numpy as np
    # MouthEye swaps the raw eye (n_vision numbers) for its own block; the body numbers behind it are untouched
    n = env.observation_space.shape[0] - (env.env.observation_space.shape[0] - env.n_vision)
    if n != 256:
        raise RuntimeError(f"H's eye is 256 numbers wide; found {n}")

    class _BlindH(gym.ObservationWrapper):
        def observation(self, o):
            o = np.array(o, dtype=np.float32, copy=True)
            o[:n] = 0.0
            return o

        def __getattr__(self, name):              # the world's own attributes (w, counters) read through
            if name == "env" or name.startswith("__"):
                raise AttributeError(name)
            return getattr(self.env, name)

    return _BlindH(env)


def _life_log_cls():
    import gymnasium as gym

    class _LifeLog(gym.Wrapper):
        """J37 pilot (`a_pilot_s2.md` "owed before launch"): appends one JSON line per life to
        `<dir>/lives_<pid>.jsonl` (sheeprl's envs live in subprocesses; one file each, no lock) —
        env-local `start` step and `decisions`, `meals` = the world's own `meals_this_life`, `cause`.
        A life still running at close() is written with cause "unfinished". Observations, rewards
        and actions pass through untouched."""

        def __init__(self, env, path):
            super().__init__(env)
            _os.makedirs(path, exist_ok=True)
            self._f = _os.path.join(path, f"lives_{_os.getpid()}_{id(self)}.jsonl")
            self._t, self._start, self._seed, self._meals = 0, 0, None, 0
            # J60 (c), 12-21: a resumed segment's process starts counting at 0, so without this a
            # 2-segment life's segment-2 lives would read as EARLY (read_lives' window). The launcher
            # writes the checkpoint's env-local step here before the resumed run (write_resume_offset).
            self._segment = 0
            # J60 (c), 12-22: under JACK_UNBROKEN=1 a life still running at close() is a CUT, not an
            # end: written with cause "cut", carried across in `jack_life_state` (start, meals, seed),
            # and recorded whole when it ends in the resumed segment; read_lives drops the cut prefix.
            self._unbroken = _os.environ.get("JACK_UNBROKEN", "") == "1"
            off = _os.path.join(path, RESUME_OFFSET)
            if _os.path.isfile(off):
                o = _json.load(open(off))
                self._t = self._start = int(o["env_step"])
                self._segment = int(o["segment"])

        def _write(self, rec):
            import multiprocessing as _mp
            # sheeprl's training envs live in AsyncVectorEnv worker processes; the env in the MAIN
            # process is its end-of-run test episode (box smoke 12-05: one 2,638-decision "life"
            # written after the workers closed) — marked, so the reader never counts it.
            train = _mp.current_process().name != "MainProcess"
            with open(self._f, "a") as f:
                f.write(_json.dumps(dict(rec, seed=self._seed, train=train,
                                         **({"segment": self._segment} if self._segment else {})))
                        + "\n")

        def reset(self, *, seed=None, options=None):
            if seed is not None:
                self._seed = int(seed)
            o, info = self.env.reset(seed=seed, options=options)
            self._start, self._meals = self._t, 0
            return o, info

        def step(self, action):
            o, r, te, tr, info = self.env.step(action)
            self._t += 1
            self._meals = int(info.get("meals_this_life", self._meals))
            if te:
                self._write({"start": self._start, "decisions": self._t - self._start,
                             "meals": self._meals, "cause": info.get("death_cause") or "terminated"})
                self._start, self._meals = self._t, 0
            return o, r, te, tr, info

        @property
        def jack_life_state(self) -> dict:
            """J60 (c): the logger's half of an unbroken life (read between decisions, per worker)."""
            return {"t": self._t, "start": self._start, "meals": self._meals, "seed": self._seed}

        @jack_life_state.setter
        def jack_life_state(self, s: dict) -> None:
            # the resume offset (written before the segment) and the snapshot must name the same step
            if int(s["t"]) != self._t:
                raise RuntimeError(f"LifeLog: snapshot step {s['t']} != this segment's clock {self._t} "
                                   f"(write_resume_offset missing or for another checkpoint)")
            self._start, self._meals, self._seed = int(s["start"]), int(s["meals"]), s["seed"]

        def close(self):
            if self._t > self._start:
                self._write({"start": self._start, "decisions": self._t - self._start,
                             "meals": self._meals, "cause": "cut" if self._unbroken else "unfinished"})
                self._start = self._t
            return self.env.close()

    return _LifeLog


def LifeLog(env, path):
    return _life_log_cls()(env, path)


def mouth_eye(env):
    """The MouthEye inside `env`, or None when this world has no such eye."""
    from experiments.mouth_eye import MouthEye
    for _ in range(20):
        if env is None or isinstance(env, MouthEye):
            return env
        env = getattr(env, "env", None)
    return None


def EyeLog(env, path, every, n_envs: int = NUM_ENVS):
    """Eye H's name tables are part of what he learned but live in the env, not in sheeprl's checkpoint. This
    writes them as `<path>/eye_<policy_step>_<env seed>.json` by sheeprl's own checkpoint rule (step - last >=
    every), so each saved brain has its eye beside it. Watching only: nothing passing through is touched."""
    import gymnasium as gym
    import multiprocessing as _mp
    eye = mouth_eye(env)
    if eye is None or every <= 0:
        raise ValueError("eye_log needs a world with MouthEye and eye_every > 0")

    class _EyeLog(gym.Wrapper):
        _t = _last = 0
        _seed = None
        _on = _mp.current_process().name != "MainProcess"      # not sheeprl's end-of-run test episode (LifeLog)

        def reset(self, *, seed=None, options=None):
            self._seed = seed if self._seed is None else self._seed
            return self.env.reset(seed=seed, options=options)

        def step(self, action):
            out = self.env.step(action)
            self._t += n_envs
            if self._on and self._t - self._last >= every:
                self._last = self._t
                _os.makedirs(path, exist_ok=True)
                f = _os.path.join(path, f"eye_{self._t}_{self._seed or 0}.json")
                with open(f + ".tmp", "w") as h:
                    _json.dump({"meal": eye.meal.tolist(), "base": eye.base.tolist()}, h)
                _os.replace(f + ".tmp", f)
            return out

    return _EyeLog(env)


RESUME_OFFSET = "resume_offset.json"


def write_resume_offset(path: str, ckpt_step: int, segment: int, n_envs: int = NUM_ENVS) -> dict:
    """Before a resumed segment runs: tell its LifeLogs where the life's clock stands. sheeprl's
    `policy_step` (the checkpoint's step) = decisions summed over n_envs lockstep envs, so each env's
    local step is ckpt_step / n_envs. Refuses a step that does not divide (a cut that is not a boundary)."""
    if segment < 1 or ckpt_step <= 0 or ckpt_step % n_envs:
        raise ValueError(f"resume offset: segment {segment}, ckpt_step {ckpt_step}, n_envs {n_envs}")
    _os.makedirs(path, exist_ok=True)
    rec = {"env_step": ckpt_step // n_envs, "ckpt_step": int(ckpt_step), "segment": int(segment),
           "n_envs": int(n_envs)}
    _json.dump(rec, open(_os.path.join(path, RESUME_OFFSET), "w"))
    return rec


PILOT_LATE = (150_000, 300_000)   # a_pilot_s2.md read 1: lives starting >= 150k, ending <= 300k


def read_lives(path: str, n_envs: int = NUM_ENVS, window=PILOT_LATE) -> dict:
    """The pilot's read 1 from a `life_log` dir. A life's run-wide decision = n_envs x its env-local
    step (sheeprl steps its envs in lockstep; policy_step = decisions summed over the envs), so the
    late window is the same 150k-300k of TOTAL decisions that J32's single-env B was cut at.
    Unfinished lives and the main process's test episode (`train` false) never count. Refuses an empty dir (a pilot that logged nothing is not 0 meals)."""
    import glob
    lives = []
    for f in sorted(glob.glob(_os.path.join(path, "lives_*.jsonl"))):
        lives += [_json.loads(x) for x in open(f) if x.strip()]
    test = [l for l in lives if not l.get("train", True)]
    lives = [l for l in lives if l.get("train", True)]
    if not lives:
        raise ValueError(f"no training lives logged under {path}")
    # J60 (c): a "cut" record is the pre-cut prefix of a life a later segment recorded whole (same seed,
    # same start) -> dropped, else its meals count twice. A cut never resumed stays, like "unfinished".
    whole = {(l.get("seed"), l["start"], l.get("segment", 0)) for l in lives if l["cause"] != "cut"}
    superseded = [l for l in lives if l["cause"] == "cut" and any(
        k[:2] == (l.get("seed"), l["start"]) and k[2] > l.get("segment", 0) for k in whole)]
    lives = [l for l in lives if not any(l is x for x in superseded)]
    lo, hi = window
    late = [l for l in lives if l["cause"] not in ("unfinished", "cut")
            and n_envs * l["start"] >= lo and n_envs * (l["start"] + l["decisions"]) <= hi]
    return {"lives": len(lives), "late_lives": len(late),
            "late_meals_a_life": (sum(l["meals"] for l in late) / len(late)) if late else None,
            "meals_total": sum(l["meals"] for l in lives), "test_lives_excluded": len(test),
            **({"cut_prefixes_dropped": len(superseded)} if superseded else {})}


def _register():
    import gymnasium as gym
    if ENV_ID not in gym.registry:
        gym.register(ENV_ID, entry_point=make)


_register()


def overrides(total: int = SMOKE_DECISIONS, seed: int = 0, motor: str = "body",
              device: str = "cuda", compile_on: bool = True, keys: str = "flat",
              ckpt_every: int = 0, resume_from: str = None, buffer_size: int = None,
              preset: str = "rows", world: str = "pilot", lr0: bool = False,
              life_log: str = None, extra: list = None, watch_every: int = 0) -> list:
    """rows.BASE with the DMC-only keys swapped for his world. The runner is never edited.
    keys="per_sense": the encoder AND decoder mlp keys become the five senses (the decoder is
    named explicitly though the preset defaults it to the encoder, so the arm cannot silently
    fall back) and the env wrapper gets `keys=per_sense`."""
    from experiments.brain_a.rows import BASE
    if keys not in KEYS:
        raise ValueError(f"keys must be one of {KEYS}, got {keys!r}")
    drop = ("env.wrapper.", "env.action_repeat=", "algo.compile.enabled=")
    if keys == "per_sense":
        drop = drop + ("algo.mlp_keys.",)
    if preset not in PRESETS:
        raise ValueError(f"preset must be one of {PRESETS}, got {preset!r}")
    if world not in WORLDS:
        raise ValueError(f"world must be one of {WORLDS}, got {world!r}")
    if preset == "a2off":
        # A2-off's off_base() = BASE with repeat 1 + replay_ratio 1.0; repeat is set to 1 below anyway
        from experiments.brain_a.a2_off import off_base
        base = off_base()
    else:
        base = BASE
    out = [o for o in base if not o.startswith(drop)]
    if keys == "per_sense":
        lst = "[" + ",".join(per_sense_keys()) + "]"
        out += [f"algo.mlp_keys.encoder={lst}", f"algo.mlp_keys.decoder={lst}",
                "+env.wrapper.keys=per_sense"]
    out = out + ["env=gym", f"env.id={GYM_ID}", "env.action_repeat=1",
                 "env.max_episode_steps=-1", f"+env.wrapper.motor_frame={motor}",
                 f"algo.compile.enabled={compile_on}",
                 f"seed={seed}", f"algo.total_steps={total}",
                 f"buffer.size={buffer_size or total}", "buffer.checkpoint=False", "buffer.memmap=False",
                 "checkpoint.every=1000000000", "checkpoint.save_last=False",
                 "metric.log_every=1000", f"fabric.accelerator={device}"]
    if ckpt_every:
        # J14 (d): the checkpoint carries the replay (sheeprl's own options, runner unedited);
        # memmap_buffer=copy so a memmapped buffer travels with its data, not by file reference
        # (a Kaggle kernel's resume is on another node). Off (ckpt_every=0) = the list above, byte for byte.
        swap = {"buffer.checkpoint=False": "buffer.checkpoint=True",
                "checkpoint.every=1000000000": f"checkpoint.every={int(ckpt_every)}",
                "checkpoint.save_last=False": "checkpoint.save_last=True"}
        out = [swap.get(o, o) for o in out] + ["checkpoint.memmap_buffer=copy"]
    if watch_every:
        # the owner's window (dashboard/watch): the brain alone every N decisions, no replay, never resumed from
        if ckpt_every or resume_from:
            raise ValueError("watch_every is not a resume: use it without ckpt_every / resume_from")
        out = [f"checkpoint.every={int(watch_every)}" if o == "checkpoint.every=1000000000" else o for o in out]
    if world != "pilot":
        out.append(f"+env.wrapper.world={world}")
    if resume_from:
        out.append(f"checkpoint.resume_from={resume_from}")
    if life_log:
        if world == "pilot":
            raise ValueError("life_log is the stage-2 pilots', every world but 'pilot'")
        out.append(f"+env.wrapper.life_log={life_log}")
    if lr0:
        # a_pilot_s2.md twin: EVERY optimiser's lr = 0 — same decisions, same gradient cost, no change.
        # dreamer_v3_5 has ONE optimizer for world model, actor and critic (`algo.optimizer`); the
        # per-part keys of dreamer_v3 do not exist here (box smoke 12-05: hydra refused them).
        out += ["algo.optimizer.lr=0"]
    if extra:
        # probe-only overrides (J60 (c) training-continuity probe: an early learning_starts); None = the
        # list above, byte for byte. A key already set above is refused (Hydra refuses a key twice anyway).
        keys_set = {o.split("=", 1)[0] for o in out}
        for o in extra:
            if o.split("=", 1)[0] in keys_set:
                raise ValueError(f"extra override {o!r} sets a key already set")
        out += list(extra)
    return out


def _scalars(logdir: str) -> dict:
    """tag -> [(step, value)] for Loss/* and Time/* scalars."""
    import glob
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    out = {}
    for f in glob.glob(_os.path.join(logdir, "**", "events.out.tfevents.*"), recursive=True):
        ea = EventAccumulator(_os.path.dirname(f), size_guidance={"scalars": 0})
        ea.Reload()
        for tag in ea.Tags().get("scalars", []):
            out.setdefault(tag, []).extend((e.step, e.value) for e in ea.Scalars(tag))
    return out


def judge(rec: dict, total: int) -> dict:
    """The four DONE clauses from a run record (rc, cut, last_step, losses, episodes, wall_s)."""
    import math
    losses = rec.get("losses") or {}
    wm = losses.get("Loss/world_model_loss", [])
    finite = all(math.isfinite(v) for vals in losses.values() for _, v in vals)
    ep_ok = all(math.isfinite(r) for _, r, _ in rec.get("episodes", []))
    c = {"steps": rec.get("rc") == 0 and not rec.get("cut") and (rec.get("last_step") or 0) >= 0.9 * total,
         "learns": len({s for s, _ in wm}) >= 2,
         "no_nan": bool(losses) and finite and ep_ok}
    dps = total / rec["wall_s"] if rec.get("wall_s") else None
    return {"clauses": c, "done": all(c.values()), "decisions_per_s": dps}


def run(out_dir: str, total: int = SMOKE_DECISIONS, seed: int = 0, motor: str = "body",
        device: str = "cuda", compile_on: bool = True, deadline_s: float = 3 * 3600,
        cmd_prefix: tuple = None, keys: str = "flat", ckpt_every: int = 0,
        resume_from: str = None, buffer_size: int = None, name: str = None,
        preset: str = "rows", world: str = "pilot", lr0: bool = False,
        life_log: str = None, extra: list = None, watch_every: int = 0) -> dict:
    from experiments.brain_a.rows import EP_RE
    _os.makedirs(out_dir, exist_ok=True)
    name = name or f"inworld_s{seed}_{motor}" + ("" if keys == "flat" else "_" + keys)
    logdir = _os.path.join(out_dir, "logs_" + name)
    if watch_every and world in ("e2h", "e2hz"):
        extra = list(extra or []) + [f"+env.wrapper.eye_log={_os.path.join(logdir, 'eyes')}",
                                     f"+env.wrapper.eye_every={int(watch_every)}"]
    cmd = list(cmd_prefix or [_sys.executable, "-m", "sheeprl"]) + overrides(
        total, seed, motor, device, compile_on, keys, ckpt_every, resume_from,
        buffer_size, preset, world, lr0, life_log, extra, watch_every) + [f"log_root={logdir}"]
    repo = _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
    env = dict(_os.environ, PYTHONPATH=repo + _os.pathsep + _os.environ.get("PYTHONPATH", ""),
               MUJOCO_GL="disable")
    logf = _os.path.join(out_dir, name + ".log")
    print("RUN", name, " ".join(cmd), flush=True)
    rec = {"name": name, "cmd": cmd, "cut": False, "total": total, "motor": motor, "device": device,
           "keys": keys}
    t0 = _time.time()
    with open(logf, "w") as log:
        p = _sp.Popen(cmd, cwd=out_dir, stdout=log, stderr=_sp.STDOUT, env=env)
        try:
            p.wait(deadline_s)
        except _sp.TimeoutExpired:
            rec["cut"] = True
            p.kill()
            p.wait()
    rec["wall_s"] = round(_time.time() - t0, 1)
    rec["rc"] = p.returncode
    text = open(logf, errors="replace").read()
    rec["episodes"] = [(int(m.group(1)), float(m.group(3)), int(m.group(2)))
                       for m in EP_RE.finditer(text)]
    try:
        sc = _scalars(logdir)
    except Exception as e:
        sc, rec["scalar_error"] = {}, repr(e)[:300]
    rec["losses"] = {k: v for k, v in sc.items() if k.startswith("Loss/")}
    rec["time"] = {k: v[-3:] for k, v in sc.items() if k.startswith("Time/")}
    steps = [s for v in sc.values() for s, _ in v] + [s for s, _, _ in rec["episodes"]]
    rec["last_step"] = max(steps) if steps else None
    if rec["rc"] != 0:
        rec["log_tail"] = text[-3000:]
    rec["verdict"] = judge(rec, total)
    if preset != "rows" or world != "pilot":
        # timing cell: a deadline cut still prices — decisions REACHED / wall (judge's total / wall
        # would overstate a cut run). sheeprl's policy_step = decisions summed over the 4 envs.
        rec["preset"], rec["world"] = preset, world
        rec["reached_decisions_per_s"] = (rec["last_step"] / rec["wall_s"]
                                          if rec.get("last_step") and rec.get("wall_s") else None)
    rec["logdir"] = logdir
    _json.dump(rec, open(_os.path.join(out_dir, name + ".json" if (keys != "flat" or ckpt_every
                                                                    or resume_from or preset != "rows"
                                                                    or world != "pilot")
                                       else "brain_a_inworld.json"), "w"), default=str)
    print("INWORLD", _json.dumps(rec["verdict"]), flush=True)
    return rec


def last_checkpoint(logdir: str):
    """(policy_step, ckpt path, its buffer file or None) of the latest `ckpt_<step>_0.ckpt` under logdir."""
    import glob
    best = None
    for c in glob.glob(_os.path.join(logdir, "**", "checkpoint", "ckpt_*_0.ckpt"), recursive=True):
        m = _re.search(r"ckpt_(\d+)_0\.ckpt$", c)
        if m and (best is None or int(m.group(1)) > best[0]):
            best = (int(m.group(1)), c)
    if best is None:
        return None
    buf = _os.path.join(_os.path.dirname(_os.path.dirname(best[1])), "checkpoint_buffers",
                        f"ckpt_{best[0]}_buffer_rank_0.pt")
    return best[0], best[1], (buf if _os.path.exists(buf) else None)


def buffer_rows(buf_path):
    """Per env: (rows filled, {key: array of the filled rows, oldest first}) of a saved
    EnvIndependentReplayBuffer. None when the checkpoint carried no buffer. `len()` of a sheeprl
    buffer is its CAPACITY, so filled = capacity if full else `_pos` (read, not assumed)."""
    if not buf_path:
        return None
    import numpy as np
    import torch
    rb = torch.load(buf_path, weights_only=False)
    out = []
    for b in rb.buffer:
        n = b.buffer_size if b.full else b._pos
        assert not b.full, "resume test sizes its buffer so it never wraps"
        out.append((int(n), {k: np.array(b[k][:n]) for k in b.buffer.keys()}))
    return out


def resume_check(saved, resumed, added_per_env: int) -> dict:
    """J14 (d) clause: the resumed run's buffer = the saved one, then `added_per_env` new rows.
    PASS iff every env's filled rows = saved + added AND its first `saved` rows equal the saved
    rows bit for bit on every key except `truncated` (sheeprl's checkpoint writes truncated=1 on
    the last saved row of each env, by design: the env state is not saved)."""
    import numpy as np
    if saved is None or resumed is None:
        return {"pass": False, "why": "a checkpoint carried no buffer", "saved": saved is not None,
                "resumed": resumed is not None}
    per_env = []
    for (ns, rs), (nr, rr) in zip(saved, resumed):
        same = {k: bool(np.array_equal(rs[k], rr[k][:ns])) for k in rs if k != "truncated"}
        per_env.append({"saved": ns, "resumed": nr, "len_ok": nr == ns + added_per_env,
                        "content_ok": all(same.values()), "keys_differ": [k for k, v in same.items() if not v]})
    ok = len(saved) == len(resumed) and all(e["len_ok"] and e["content_ok"] for e in per_env)
    return {"pass": ok, "per_env": per_env}


RT_SAVE, RT_MORE = 400, 80   # decisions summed over the 4 envs: 100 rows/env saved, +20 resumed


def resume_test(out_dir: str, cmd_prefix=None) -> dict:
    """Box, CPU: (A) run RT_SAVE decisions, checkpoint at the end with the replay; (B) resume A's
    checkpoint to RT_SAVE + RT_MORE, checkpoint again; (C, CONTROL, must fail) a FRESH run of
    RT_MORE decisions with the same options — what a resume without the replay amounts to.
    learning_starts (1,024) > both runs: random play, no gradient step — this tests the buffer only."""
    import shutil
    shutil.rmtree(out_dir, ignore_errors=True)
    kw = dict(device="cpu", compile_on=False, deadline_s=1800, cmd_prefix=cmd_prefix,
              ckpt_every=RT_SAVE, buffer_size=4 * RT_SAVE)
    rec = {"save": RT_SAVE, "more": RT_MORE}
    a = run(out_dir, total=RT_SAVE, name="rt_save", **kw)
    ca = last_checkpoint(a["logdir"])
    rec["A"] = {"rc": a["rc"], "ckpt": ca, "wall_s": a["wall_s"]}
    if a["rc"] != 0 or not ca:
        rec["verdict"] = "VOID: the save run did not checkpoint"
        rec["A"]["log_tail"] = a.get("log_tail")
        return rec
    b = run(out_dir, total=RT_SAVE + RT_MORE, name="rt_resume", resume_from=ca[1], **kw)
    cb = last_checkpoint(b["logdir"]) or last_checkpoint(a["logdir"])
    if cb and cb[0] <= ca[0]:
        cb = None
    rec["B"] = {"rc": b["rc"], "ckpt": cb, "wall_s": b["wall_s"], "log_tail": b.get("log_tail")}
    c = run(out_dir, total=RT_MORE, name="rt_control_fresh", **kw)
    cc = last_checkpoint(c["logdir"])
    rec["C"] = {"rc": c["rc"], "ckpt": cc, "wall_s": c["wall_s"]}
    sa = buffer_rows(ca[2])
    per = RT_MORE // NUM_ENVS
    rec["check"] = resume_check(sa, buffer_rows(cb[2]) if cb else None, per)
    rec["control"] = resume_check(sa, buffer_rows(cc[2]) if cc else None, per)
    rec["verdict"] = ("PASS" if rec["check"]["pass"] and not rec["control"]["pass"] else
                      "FAIL" if not rec["control"]["pass"] else "VOID: control passed")
    return rec


_KERNEL_TAIL = r'''
from experiments.brain_a.in_world import run
_r = run(WORK, device="cuda")
print("RESULT " + json.dumps({"rc": _r["rc"], "verdict": _r["verdict"], "episodes": len(_r["episodes"])}), flush=True)
print("DONE", flush=True)
'''


# J37's in-band branch (old J33 (1), ruling 145's cell): A at A2-off's preset in stage 2's world,
# TIMING ONLY — seconds per 1k decisions, peak GPU memory, last losses finite. Seed 0 (not a race
# seed: stage 2 lives 3001-3021). 20k decisions or a 35-min runner deadline, whichever first; the
# cell reads no behaviour. Est. <= 45 T4-min with install.
TIMING_DECISIONS = 20_000
TIMING_DEADLINE_S = 35 * 60
TIMING_NAME = "a_timing_s2_a2off"
_TIMING_TAIL = r'''
import subprocess as _smi, threading as _th
_PEAK = {"mib": 0, "polls": 0}
def _poll():   # the runner is a child process: peak GPU memory is read from nvidia-smi every 10 s
    while not _PEAK.get("stop"):
        try:
            o = _smi.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True, timeout=20).stdout.split()
            _PEAK["mib"] = max([_PEAK["mib"]] + [int(x) for x in o if x.strip().isdigit()])
            _PEAK["polls"] += 1
        except Exception as _e:
            _PEAK["err"] = repr(_e)[:200]
        time.sleep(10)
_th.Thread(target=_poll, daemon=True).start()
from experiments.brain_a.in_world import run, TIMING_DECISIONS, TIMING_DEADLINE_S, TIMING_NAME
_r = run(WORK, total=TIMING_DECISIONS, seed=0, device="cuda", deadline_s=TIMING_DEADLINE_S,
         name=TIMING_NAME, preset="a2off", world="s2")
_PEAK["stop"] = True
_last = {k: (v[-1] if v else None) for k, v in (_r.get("losses") or {}).items()}
print("TIMING " + json.dumps({"rc": _r["rc"], "cut": _r["cut"], "wall_s": _r["wall_s"],
      "last_step": _r["last_step"], "reached_decisions_per_s": _r.get("reached_decisions_per_s"),
      "verdict": _r["verdict"], "peak_gpu_mib": _PEAK, "last_losses": _last}, default=str), flush=True)
print("DONE", flush=True)
'''



# J50 (1): two A lives side by side in ONE Kaggle GPU session — timing only, no behaviour read.
# Seeds 4201/4202 (not race 3001-3021, not pilot 4101/4102). Each life is its own child process; with
# >= 2 GPUs visible each child is pinned to one (CUDA_VISIBLE_DEVICES), else both share GPU 0 and the
# json says so. Alone rate is J37's cell (`jack-ladder-1796466596`): 15.21 dec/s (13.69 steady).
PAIRED_SEEDS = (4201, 4202)
PAIRED_DECISIONS = 20_000
PAIRED_DEADLINE_S = 40 * 60
PAIRED_NAME = "a_timing_s2_paired"
PAIRED_E2_NAME = "a_timing_e2_paired"   # J54 (1): the same cell, E2's eye (row128, name paint)
PAIRED_E2H_NAME = "a_timing_e2h_paired"  # J58 (3): the same cell, e2c's mouth-named eye H (E2CM-H)
_PAIRED_TAIL = r"""
import subprocess as _sp2, sys as _sys2
import experiments.brain_a.in_world as _iw   # `experiments` is a namespace package: no __file__
_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(_iw.__file__))))
from experiments.brain_a.in_world import PAIRED_SEEDS, PAIRED_DECISIONS, PAIRED_DEADLINE_S, PAIRED_NAME
_PNAME, _PWORLD = PAIRED_NAME, "s2"
try:
    _L = _sp2.run(["nvidia-smi", "-L"], capture_output=True, text=True, timeout=30).stdout.strip().splitlines()
except Exception as _e:
    _L = ["ERR " + repr(_e)[:200]]
_NG = sum(1 for _x in _L if _x.startswith("GPU "))
_procs = []
for _i, _s in enumerate(PAIRED_SEEDS):
    _env = dict(os.environ, PYTHONPATH=_REPO + os.pathsep + os.environ.get("PYTHONPATH", ""))
    if _NG >= 2:
        _env["CUDA_VISIBLE_DEVICES"] = str(_i)
    _src = ("import json; from experiments.brain_a.in_world import run; "
            f"r = run({WORK!r}, total={PAIRED_DECISIONS}, seed={_s}, device='cuda', "
            f"deadline_s={PAIRED_DEADLINE_S}, name='{_PNAME}_s{_s}', preset='a2off', world={_PWORLD!r}); "
            "print('LIFE ' + json.dumps({k: r.get(k) for k in ('rc','cut','wall_s','last_step',"
            "'reached_decisions_per_s')}, default=str), flush=True)")
    _procs.append((_s, _sp2.Popen([_sys2.executable, "-c", _src], env=_env, cwd=_REPO,
                                  stdout=_sp2.PIPE, stderr=_sp2.STDOUT, text=True)))
_out = {"cell": "J50 paired timing", "timing_only": True, "world": _PWORLD, "gpus": _L, "n_gpus": _NG,
        "placement": "one GPU each" if _NG >= 2 else "shared GPU 0", "lives": {}}
for _s, _p in _procs:
    _txt = _p.communicate()[0]
    _life = [json.loads(_x[5:]) for _x in _txt.splitlines() if _x.startswith("LIFE ")]
    _out["lives"][str(_s)] = {"proc_rc": _p.returncode, "life": _life[-1] if _life else None,
                              "tail": _txt[-1500:]}
json.dump(_out, open(os.path.join(WORK, _PNAME + ".json"), "w"), default=str)
print("PAIRED " + json.dumps({k: _out[k] for k in ("n_gpus", "placement")}) + " " + json.dumps(
      {s: v["life"] for s, v in _out["lives"].items()}, default=str), flush=True)
print("DONE", flush=True)
"""


# J37 PILOT (`docs/research/prereg/a_pilot_s2.md`, FROZEN): brain A as reproduced, world s2, seeds
# 4101, 4102 + an lr-0 twin on 4101, N = 300k decisions, ONE Kaggle session a life. The runner is cut
# at 8.2 h (a cut life still reads: unfinished lives never count, and the run json says `cut`).
PILOT_SEEDS = (4101, 4102)
PILOT_TWIN_SEED = 4101
PILOT_N = 300_000
PILOT_DEADLINE_S = int(8.2 * 3600)


# J54 (2) PILOT ON THE FIXED EYE (`docs/research/prereg/a_pilot_e2.md`): a_pilot_s2's shape and bar,
# only the world differs (e2nb = E2-B + paint "namebits"); seeds 4103, 4104 + an lr-0 twin on 4103.
V7_SEEDS = (5201, 5205, 5209, 5213)      # 4 apart: A lives in worlds s .. s+3 at once (ruling 268)
EYE_SEEDS = tuple(range(4111, 4143, 4))  # a_eye_paired.md: eight pairs on H, 4 apart too
PILOTS = {"s2": {"world": "s2", "seeds": (4101, 4102), "twin": 4101},
          "e2": {"world": "e2nb", "seeds": (4103, 4104), "twin": 4103},
          # J58 (a_pilot_h.md, DRAFT): the e2 pilot with ONLY the eye moved to e2c's H (world e2h)
          "h": {"world": "e2h", "seeds": (4103, 4104), "twin": 4103},
          # J60 (c) A-H2 (a_pilot_h2.md, DRAFT 12-22): the h pilot on two MORE seeds, nothing else moved.
          # No twin of its own: the h twin (4103 lr 0) was read once at 1.37 and its floor stands.
          "h2": {"world": "e2h", "seeds": (4105, 4106), "twin": None},
          # a_pilot_hz.md (DRAFT 12-23, OVERSIGHT F1): h2's life on 4105 with the eye zeroed, cut at 4.0 h
          "hz": {"world": "e2hz", "seeds": (4105,), "twin": None, "deadline_s": int(4.0 * 3600)},
          # a_pilot_v7.md (J69): J67's room, each seeing life beside its own blind twin; read by a_v7.py, not a_pilot_read
          "v7": {"world": "v7", "seeds": V7_SEEDS, "twin": None, "deadline_s": int(3.9 * 3600)},
          "v7z": {"world": "v7z", "seeds": V7_SEEDS, "twin": None, "deadline_s": int(3.9 * 3600)},
          # a_eye_paired.md (J69): h2's life and hz's blind one, both on fresh seeds; read by a_eye.py
          "eh": {"world": "e2h", "seeds": EYE_SEEDS, "twin": None, "deadline_s": int(3.9 * 3600)},
          "ehz": {"world": "e2hz", "seeds": EYE_SEEDS, "twin": None, "deadline_s": int(3.9 * 3600)}}
# The T4-h each pilot's life declares to the budget (a submit refuses when the week has less left).
# s2/e2: 6.5 as launched. h (a_pilot_h.md §Price, J58 timing 12-16): H's paired rate 13.16-13.36
# dec/s = e2's 13.13-13.20, and the three real e2nb lives billed 3.85-3.95 h -> worst case 4.0.
PILOT_EST_H = {"s2": 6.5, "e2": 6.5, "h": 4.0, "h2": 4.0, "hz": 4.2, "v7": 4.0, "v7z": 4.0, "eh": 4.0, "ehz": 4.0}   # h2: h's life, the same price


def pilot_name(seed: int, lr0: bool = False, pilot: str = "s2") -> str:
    if pilot not in PILOTS:
        raise ValueError(f"unknown pilot {pilot!r}; known {tuple(PILOTS)}")
    P = PILOTS[pilot]
    if seed not in P["seeds"]:
        raise ValueError(f"A's {pilot} pilot runs seeds {P['seeds']} only; refused: {seed}")
    if lr0 and P["twin"] is None:
        raise ValueError(f"the {pilot} pilot has no lr-0 twin of its own (it reuses a read twin)")
    if lr0 and seed != P["twin"]:
        raise ValueError(f"the {pilot} pilot's lr-0 twin is seed {P['twin']} only")
    return f"a_pilot_{pilot}_s{seed}" + ("_lr0" if lr0 else "")


_PILOT_TAIL = r'''
from experiments.brain_a.in_world import run, read_lives, PILOT_N, PILOT_DEADLINE_S
_NAME, _SEED, _LR0, _WORLD = __NAME__, __SEED__, __LR0__, "s2"
_LIVES = os.path.join(WORK, "lives_" + _NAME)
_r = run(WORK, total=PILOT_N, seed=_SEED, device="cuda", deadline_s=PILOT_DEADLINE_S, name=_NAME,
         preset="a2off", world=_WORLD, lr0=_LR0, life_log=_LIVES)
_rec = json.load(open(os.path.join(WORK, _NAME + ".json")))
_raw = []
for _f in sorted(os.listdir(_LIVES)) if os.path.isdir(_LIVES) else []:
    _raw += [json.loads(_x) for _x in open(os.path.join(_LIVES, _f)) if _x.strip()]
_rec["lives"], _rec["lr0"], _rec["seed"] = _raw, _LR0, _SEED
try:
    _rec["read"] = read_lives(_LIVES)
except Exception as _e:
    _rec["read"] = {"error": repr(_e)[:300]}
json.dump(_rec, open(os.path.join(WORK, _NAME + ".json"), "w"), default=str)
print("PILOT " + json.dumps({"rc": _r["rc"], "cut": _r["cut"], "wall_s": _r["wall_s"],
      "last_step": _r["last_step"], "read": _rec["read"]}, default=str), flush=True)
print("DONE", flush=True)
'''


def pilot_kernel_body(seed: int, lr0: bool = False, pilot: str = "s2") -> str:
    """kernel_body()'s preamble, byte-equal up to its tail, + the pilot tail for one life.
    pilot="e2" (J54 (2)): the same tail, only the name and the world move."""
    name = pilot_name(seed, lr0, pilot)
    flat = kernel_body("flat")
    tail = (_PILOT_TAIL.replace("__NAME__", repr(name)).replace("__SEED__", str(int(seed)))
            .replace("__LR0__", repr(bool(lr0))))
    if pilot != "s2":
        old = f'{bool(lr0)!r}, "s2"\n'
        assert tail.count(old) == 1, old
        tail = tail.replace(old, f'{bool(lr0)!r}, {PILOTS[pilot]["world"]!r}\n')
    if "deadline_s" in PILOTS[pilot]:
        old = "deadline_s=PILOT_DEADLINE_S,"
        assert tail.count(old) == 1, old
        tail = tail.replace(old, f"deadline_s={PILOTS[pilot]['deadline_s']},")
    return flat[: flat.index(_KERNEL_TAIL)] + tail


def timing_kernel_body() -> str:
    """kernel_body()'s preamble, byte-equal up to its tail, + the timing tail."""
    flat = kernel_body("flat")
    return flat[: flat.index(_KERNEL_TAIL)] + _TIMING_TAIL


def paired_timing_kernel_body(world: str = "s2") -> str:
    """kernel_body()'s preamble, byte-equal up to its tail, + J50's paired-lives timing tail.
    world="e2" (J54 step 1): the same cell on E2's eye; only the world and the json name move."""
    if world not in ("s2", "e2", "e2h"):
        raise ValueError(f"the paired cell times worlds s2/e2/e2h only, got {world!r}")
    flat = kernel_body("flat")
    nm = {"e2": "PAIRED_E2_NAME", "e2h": "PAIRED_E2H_NAME"}.get(world)
    tail = _PAIRED_TAIL if world == "s2" else _PAIRED_TAIL.replace(
        '_PNAME, _PWORLD = PAIRED_NAME, "s2"', f'_PNAME, _PWORLD = {nm}, "{world}"').replace(
        "PAIRED_DEADLINE_S, PAIRED_NAME\n", f"PAIRED_DEADLINE_S, PAIRED_NAME, {nm}\n")
    return flat[: flat.index(_KERNEL_TAIL)] + tail


def kernel_out_name(keys: str = "flat") -> str:
    """The json `run` writes on the GPU for `keys` (the flat name predates the per-sense path)."""
    if keys not in KEYS:
        raise ValueError(f"keys must be one of {KEYS}, got {keys!r}")
    return "brain_a_inworld.json" if keys == "flat" else f"inworld_s0_body_{keys}.json"


def kernel_body(keys: str = "flat") -> str:
    """rows.kernel_body's tested preamble (speed._JOB before `def one(`), plus jack_env's pins.
    keys="flat" is byte-identical to the body before the `keys` arg (11-20, tested); any other
    value only adds `keys=` to the one `run` call."""
    from experiments.brain_a import speed
    from experiments.pilot_b2 import KERNEL_PINS
    head = speed._JOB.split("\ndef one(")[0]
    assert "INSTALL" in head and "WORK =" in head, "speed._JOB preamble moved"
    head = (head.replace("__DEV__", repr("cuda")).replace("__RUNS__", "[]")
            .replace("__BASE__", "[]").replace("__PIP__", repr(["sheeprl==0.8.5"] + KERNEL_PINS)))
    kernel_out_name(keys)   # validates keys
    tail = _KERNEL_TAIL if keys == "flat" else _KERNEL_TAIL.replace(
        'run(WORK, device="cuda")', f'run(WORK, device="cuda", keys={keys!r})')
    return head + "\nprint('VERSIONS', json.dumps(_versions()), flush=True)\n" + tail


OUT = "/data/jack-logs/brain_a/in_world"
PROBE_PY = "/data/venvs/jack-a-probe/bin/python"   # the box's sheeprl==0.8.5


def main(argv) -> int:
    """smoke [N] [--per-sense]   box, CPU, compile off, N decisions (default 600): the plumbing only
    kernel [--per-sense]  Kaggle GPU: the 20k-decision smoke (J14 b), harvested to OUT/inworld.json
    kernel --pilot SEED [--lr0] [--e2]  Kaggle GPU: J37's pilot life (a_pilot_s2.md; 4101, 4102, twin 4101);
                 --e2: J54's on the fixed eye (a_pilot_e2.md; 4103, 4104, twin 4103)
    kernel --timing       Kaggle GPU: J37's timing cell (A2-off preset, stage 2's world, seed 0,
                          <= 20k decisions / 35 min) -> OUT/a_timing_s2_a2off.json
                          (--per-sense: OUT/inworld_per_sense.json, Next-up 1 item (2))
    resume-test           box, CPU: J14 (d) — save with the replay, resume, buffer equal + a fresh
                          control that must fail -> OUT/resume_test.json"""
    _os.makedirs(OUT, exist_ok=True)
    cmd = argv[1] if len(argv) > 1 else ""
    if cmd == "smoke":
        try:
            import tensorboard  # noqa: F401  (the judge reads the runner's scalars with it)
        except ImportError:
            if _os.path.exists(PROBE_PY) and _os.path.realpath(_sys.executable) != _os.path.realpath(PROBE_PY):
                # found 11-20: from the project venv the smoke ran but could not read its losses
                _os.execv(PROBE_PY, [PROBE_PY, "-m", "experiments.brain_a.in_world"] + list(argv[1:]))
        keys = "per_sense" if "--per-sense" in argv else "flat"
        rest = [a for a in argv[2:] if not a.startswith("--")]
        n = int(rest[0]) if rest else 600
        prefix = (PROBE_PY, "-m", "sheeprl") if _os.path.exists(PROBE_PY) else None
        r = run(_os.path.join(OUT, "smoke"), total=n, device="cpu", compile_on=False, deadline_s=1800,
                cmd_prefix=prefix, keys=keys)
        print(_json.dumps({k: v for k, v in r.items() if k not in ("losses", "episodes")}, default=str)[:3000])
        return 0 if r["verdict"]["done"] else 1
    if cmd == "resume-test":
        try:
            import tensorboard  # noqa: F401
        except ImportError:
            if _os.path.exists(PROBE_PY) and _os.path.realpath(_sys.executable) != _os.path.realpath(PROBE_PY):
                _os.execv(PROBE_PY, [PROBE_PY, "-m", "experiments.brain_a.in_world"] + list(argv[1:]))
        prefix = (PROBE_PY, "-m", "sheeprl") if _os.path.exists(PROBE_PY) else None
        r = resume_test(_os.path.join(OUT, "resume_test"), prefix)
        _json.dump(r, open(_os.path.join(OUT, "resume_test.json"), "w"), default=str, indent=1)
        print("RESUME_TEST", r["verdict"], _json.dumps({k: r.get(k) for k in ("check", "control")},
                                                       default=str)[:2000], flush=True)
        return 0 if r["verdict"] == "PASS" else 1
    if cmd == "kernel" and "--pilot" in argv:
        # J37 pilot: `kernel --pilot SEED [--lr0]`, one life a session -> OUT/a_pilot_s2_s<SEED>[_lr0].json
        from experiments.gpu import build_job, result_json, submit
        # `--e2` (J54 (2), a_pilot_e2.md): the same life on the fixed eye -> OUT/a_pilot_e2_s<SEED>[_lr0].json
        seed, lr0 = int(argv[argv.index("--pilot") + 1]), "--lr0" in argv
        pilot = ("ehz" if "--ehz" in argv else "eh" if "--eh" in argv else "v7z" if "--v7z" in argv else "v7" if "--v7" in argv else "hz" if "--hz" in argv else "h2" if "--h2" in argv else "h" if "--h" in argv     # --h: J58 a_pilot_h.md; --h2: A-H2
                 else ("e2" if "--e2" in argv else "s2"))
        name = pilot_name(seed, lr0, pilot)       # refuses a seed outside the prereg before any push
        fname = name + ".json"
        sub = submit(build_job(pilot_kernel_body(seed, lr0, pilot)), prefer="kaggle", est_hours=PILOT_EST_H[pilot],
                     timeout_s=10 * 3600, fetch=[fname])
        print("SUBMIT", sub.backend, sub.ok, sub.job_id, sub.message, flush=True)
        if not sub.ok:
            return 1
        dst = _os.path.join(OUT, fname)
        open(dst, "w").write(_json.dumps(result_json(sub, fname)))
        print("WROTE", dst, flush=True)
        return 0
    if cmd == "kernel" and "--paired-timing" in argv:
        # J50 (1): two A lives in one session, 20k decisions each -> OUT/a_timing_s2_paired.json
        # `--e2` (J54 (1)): the same cell on E2's eye -> OUT/a_timing_e2_paired.json
        from experiments.gpu import build_job, result_json, submit
        # `--e2h` (J58 (3)): the same cell on e2c's mouth-named eye H -> OUT/a_timing_e2h_paired.json
        pw = "e2h" if "--e2h" in argv else ("e2" if "--e2" in argv else "s2")
        fname = {"s2": PAIRED_NAME, "e2": PAIRED_E2_NAME, "e2h": PAIRED_E2H_NAME}[pw] + ".json"
        sub = submit(build_job(paired_timing_kernel_body(pw)), prefer="kaggle", est_hours=0.9,
                     timeout_s=2 * 3600, fetch=[fname])
        print("SUBMIT", sub.backend, sub.ok, sub.job_id, sub.message, flush=True)
        if not sub.ok:
            return 1
        dst = _os.path.join(OUT, fname)
        open(dst, "w").write(_json.dumps(result_json(sub, fname)))
        print("WROTE", dst, flush=True)
        return 0
    if cmd == "kernel" and "--timing" in argv:
        from experiments.gpu import build_job, result_json, submit
        fname = TIMING_NAME + ".json"
        sub = submit(build_job(timing_kernel_body()), prefer="kaggle", est_hours=0.75,
                     timeout_s=3600, fetch=[fname])
        print("SUBMIT", sub.backend, sub.ok, sub.job_id, sub.message, flush=True)
        if not sub.ok:
            return 1
        dst = _os.path.join(OUT, TIMING_NAME + ".json")
        open(dst, "w").write(_json.dumps(result_json(sub, fname)))
        print("WROTE", dst, flush=True)
        return 0
    if cmd == "kernel":
        from experiments.gpu import build_job, result_json, submit
        keys = "per_sense" if "--per-sense" in argv else "flat"
        fname = kernel_out_name(keys)
        sub = submit(build_job(kernel_body(keys)), prefer="kaggle", est_hours=1.0,
                     timeout_s=4 * 3600, fetch=[fname])
        print("SUBMIT", sub.backend, sub.ok, sub.job_id, sub.message, flush=True)
        if not sub.ok:
            return 1
        dst = _os.path.join(OUT, "inworld.json" if keys == "flat" else f"inworld_{keys}.json")
        open(dst, "w").write(_json.dumps(result_json(sub, fname)))
        print("WROTE", dst, flush=True)
        return 0
    print(main.__doc__)
    return 2


if __name__ == "__main__":
    _sys.exit(main(_sys.argv))
