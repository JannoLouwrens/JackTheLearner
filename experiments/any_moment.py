"""J66 (docs/research/WORKING_BRAIN.md, gap 2): a life that can be stopped at any moment, and has no last day.

Plumbing (ruling 248: brain B is a tool here, no seat moves, nothing here learns). Until now B could be cut only
every 20,000 decisions (67 minutes of his time), each save wrote his whole memory again, and his memory and his
resets were sized for a run of known length. On a person's machine none of that holds. Here:

  * he lives in ROUNDS, the learner's own smallest whole step (B: 32 decisions, 6.4 s of his time, then 32 updates);
  * what he lived is written ONCE, as he lives it, to the end of `memory.bin`; a save adds only what is small (nets,
    optimiser, noise keys, world, diary) and the length and sha256 of the memory so far, so its cost does not grow
    with the memory;
  * a stop signal finishes the round and saves; a kill loses what he lived since the last save, and he lives it again
    exactly (same machine and versions; Kaggle's machines are known to differ, `experiments/same_life.py`);
  * when the memory's room is full it is given twice the room, and the next reset is always on the calendar.

One folder is the whole creature:  home/{life/, memory.bin, diary.jsonl}.  Copy it (stopped) and he has moved.

    being = Being.born(home, brain, diary)      or      Being.wake(home, load, worlds)
    being.live(until=None, every_s=60)          SIGTERM / SIGINT / SIGHUP: whole round, save, return

A brain must give (`BrainB` is one; A would fill the same four, not tried):
    .round()          live and learn one whole step       .decisions     how many he has lived
    .save(d)          everything but the memory           .memory        a buffer with SB3's `add`, rebuilt by
                                                                         `.regrow(n)` and re-adding every row
"""
from __future__ import annotations

import hashlib
import json
import os
import signal
import time
from pathlib import Path

import numpy as np

from experiments import living_brain as LB

FIELDS = ("obs", "next_obs", "action", "reward", "done", "cut")


class Memory:
    """Every row given to a buffer's `add`, appended to one file. A look is written once: a row carries its `obs`
    only where that is not the row before's `next_obs` (a new life). First line: the fields' types."""

    def __init__(self, path):
        self.path, self.f, self.head, self.last, self.rows = Path(path), None, None, None, 0
        self.sha = hashlib.sha256()

    def _put(self, b: bytes) -> None:
        self.f.write(b)
        self.sha.update(b)

    def tap(self, buffer) -> None:
        """From now on what the buffer is given is also written down."""
        inner = type(buffer).add.__get__(buffer)

        def add(obs, next_obs, action, reward, done, infos):
            self.write(obs, next_obs, action, reward, done,
                       [bool(i.get("TimeLimit.truncated", False)) for i in infos])
            inner(obs, next_obs, action, reward, done, infos)
        buffer.add = add

    def write(self, *row) -> None:
        row = [np.asarray(x) for x in row]
        kinds = [[n, x.dtype.str, list(x.shape)] for n, x in zip(FIELDS, row)]
        if self.head is None:
            if self.path.exists():
                raise LB.CorruptLife(f"{self.path} already holds a life's memory; wake it, or move it away")
            self.f, self.head = open(self.path, "ab"), kinds
            self._put(json.dumps(kinds).encode() + b"\n")
        elif kinds != self.head:
            raise ValueError(f"a row of another shape: {kinds} after {self.head}")
        b = [x.tobytes() for x in row]
        new = b[0] != self.last
        self._put(b"".join([b"\1" if new else b"\0", b[0] if new else b"", *b[1:]]))
        self.last, self.rows = b[1], self.rows + 1

    def mark(self) -> dict:
        """On the disk up to here; what a save must remember of it."""
        if self.f is None:
            return {"rows": 0, "bytes": 0, "sha256": self.sha.hexdigest()}
        self.f.flush()
        os.fsync(self.f.fileno())
        return {"rows": self.rows, "bytes": self.f.tell(), "sha256": self.sha.hexdigest()}

    def _read(self, n: int):
        with open(self.path, "rb") as f:
            left = n

            def take(k):
                nonlocal left
                b = f.read(k)
                left -= k
                if len(b) != k or left < 0:
                    raise LB.CorruptLife(f"{self.path} is shorter than the save says, or ends inside a row")
                self.sha.update(b)
                return b
            head = f.readline()
            left -= len(head)
            self.sha.update(head)
            try:
                self.head = json.loads(head)
            except ValueError:
                raise LB.CorruptLife(f"{self.path}: its first line cannot be read") from None
            size = [int(np.dtype(t).itemsize * np.prod(s, dtype=int)) for _, t, s in self.head]
            rest = sum(size[1:])
            while left > 0:
                if take(1) == b"\1":
                    self.last = take(size[0])
                b, at, out = take(rest), 0, []
                for (_, t, s), k in zip(self.head, [0, *size[1:]]):
                    out.append(np.frombuffer(b[at:at + k] if out else self.last, t).reshape(s))
                    at += k
                self.last, self.rows = b[:size[1]], self.rows + 1
                yield out

    def replay_into(self, buffer) -> None:
        """Every row so far, given again in order: the same buffer, its own draws included."""
        self.mark()
        again = Memory(self.path)
        if self.rows:
            for *row, cut in again._read(self.f.tell()):
                type(buffer).add(buffer, *row, [{"TimeLimit.truncated": bool(c)} for c in cut])
        if again.sha.digest() != self.sha.digest():
            raise LB.CorruptLife(f"{self.path} was changed while he lived")

    @classmethod
    def reopen(cls, path, mark: dict, buffer) -> "Memory":
        """The memory as it stood at the save: checked, given to the buffer, and what came after it cut off."""
        m = cls(path)
        if not mark["rows"]:
            m.path.unlink(missing_ok=True)
            return m
        if not m.path.exists():
            raise LB.CorruptLife(f"{path}: his memory is missing")
        for *row, cut in m._read(mark["bytes"]):
            type(buffer).add(buffer, *row, [{"TimeLimit.truncated": bool(c)} for c in cut])
        if (m.rows, m.sha.hexdigest()) != (mark["rows"], mark["sha256"]):
            raise LB.CorruptLife(f"{path} changed since the save")
        m.f = open(path, "r+b")
        m.f.truncate(mark["bytes"])
        m.f.seek(mark["bytes"])
        return m


class BrainB:
    """The working brain (SBX SAC + resets) behind the four doors. `reset_every` None = the model's own list;
    `whole_life` False = the model's buffer is bounded on purpose and is never given more room (the file keeps all)."""

    def __init__(self, model, venv, reset_every: int | None = None, whole_life: bool = True):
        self.model, self.venv, self.reset_every, self.whole_life = model, venv, reset_every, whole_life
        self.meta = {"reset_every": reset_every, "whole_life": whole_life}

    @property
    def decisions(self) -> int:
        return int(self.model.num_timesteps)

    @property
    def memory(self):
        return self.model.replay_buffer

    def round(self) -> None:
        m, k = self.model, self.model.train_freq.frequency
        if self.reset_every:
            m.param_resets = m.param_resets or []
            while (m.param_resets or [0])[-1] <= self.decisions + k:
                m.param_resets.append((m.param_resets or [0])[-1] + self.reset_every)
        m.learn(total_timesteps=k, reset_num_timesteps=self.decisions == 0)

    def room(self) -> bool:
        return not self.whole_life or self.decisions + self.model.train_freq.frequency <= self.model.buffer_size

    def regrow(self, n: int):
        m = self.model
        m.replay_buffer = None                                  # the old room goes before the new one is made
        m.buffer_size = int(n)
        m.replay_buffer = m.replay_buffer_class(int(n), m.observation_space, m.action_space, device=m.device,
                                                n_envs=m.n_envs, optimize_memory_usage=m.optimize_memory_usage,
                                                **m.replay_buffer_kwargs)
        return m.replay_buffer

    def save(self, d) -> None:
        from stable_baselines3.common.buffers import ReplayBuffer
        from experiments.forge import r1_run as rr
        m, whole = self.model, self.model.replay_buffer
        m.replay_buffer = ReplayBuffer(1, m.observation_space, m.action_space)     # the carry wants a file there
        try:
            rr._carry_save(d, m, self.venv, [], self.meta)
        finally:
            m.replay_buffer = whole
        self.venv.save(str(d / "normaliser.pkl"))               # this and the next line: a save needs no maker to
        (d / "kind.json").write_text(json.dumps([type(m).__module__, type(m).__qualname__]))   # wake: `moving_house`

    @classmethod
    def load(cls, d, venv, reset_every: int | None = None, whole_life: bool = True, algo=None) -> "BrainB":
        from experiments.forge import r1_run as rr
        if algo is None:
            from sbx import SAC as algo
        no_memory = type(algo.__name__, (algo,), {"load_replay_buffer": lambda self, path: None})
        m = rr._carry_load(d, venv, no_memory, {"reset_every": reset_every, "whole_life": whole_life})[0]
        m.__class__ = algo                      # his buffer is the empty one of the right kind and room
        return cls(m, venv, reset_every, whole_life)


class Being:
    def __init__(self, home, brain, diary, memory: Memory):
        self.home, self.brain, self.diary, self.memory = Path(home), brain, diary, memory
        self.saves, self.save_s, self.stop = 0, 0.0, False
        memory.tap(brain.memory)

    @classmethod
    def born(cls, home, brain, diary) -> "Being":
        home = Path(home)
        if (home / "life").exists() or (home / "life.old").exists() or brain.decisions:
            raise LB.CorruptLife(f"{home} already holds a life, or this brain has already lived")
        home.mkdir(parents=True, exist_ok=True)
        (home / "memory.bin").unlink(missing_ok=True)           # a birth killed before its first save
        return cls(home, brain, diary, Memory(home / "memory.bin"))

    @classmethod
    def wake(cls, home, load, worlds) -> "Being":
        """load(brain_dir) -> brain; worlds(brain) -> [JackEnv, ...]"""
        home, got = Path(home), {}

        def load_brain(d):
            b = load(d)
            got["memory"] = Memory.reopen(home / "memory.bin", json.loads((d / "memory.json").read_text()), b.memory)
            return b
        brain = LB.resume(home / "life", load_brain, home / "diary.jsonl", worlds)
        return cls(home, brain, worlds(brain)[0].diary, got["memory"])

    def save(self) -> None:
        t0 = time.time()
        mark = self.memory.mark()                               # the memory is safe before a save names it

        def save_brain(d):
            self.brain.save(d)
            (d / "memory.json").write_text(json.dumps(mark))
        LB.save(self.home / "life", save_brain, self.diary)
        self.saves, self.save_s = self.saves + 1, self.save_s + time.time() - t0

    def round(self) -> None:
        if not self.brain.room():
            self.memory.replay_into(self.brain.regrow(2 * self.brain.model.buffer_size))
            self.memory.tap(self.brain.memory)
        self.brain.round()

    def live(self, until: int | None = None, every_s: float = 60.0, on_round=None) -> None:
        def ask(*_):
            self.stop = True
        old = {s: signal.signal(s, ask) for s in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP)}
        last = time.time()
        try:
            while not self.stop and (until is None or self.brain.decisions < until):
                self.round()
                if time.time() - last >= every_s:
                    self.save()
                    last = time.time()
                if on_round:
                    on_round(self)
            self.save()
        finally:
            for s, h in old.items():
                signal.signal(s, h)
