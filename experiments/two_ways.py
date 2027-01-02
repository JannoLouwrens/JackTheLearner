"""Brain B with a second way to move: the net that teaches itself to get to things (lab_own_way.py) takes the wheel for some turns (LAB 12-28). Opt-in; only forge/plate_job's page "ways" flies it (J75).

TwoWays      wraps his world. Who pushes: brain B, or his own Way net going to what his own meals have paid for. switch "coin": every TURN decisions, by chance SHARE;
             switch "hunger": the Way net whenever he feels his energy under LOW (12-29: on the dry lives that is 15 of 24 fed). The Way net learns from everything he lived, whoever pushed. What was really pushed is told in info["pushed"].
PushedTurned both memories in one, for the seat's learner: it holds the push that was made, and turns it with the look on the draw (page ways2)
PushedReplay SB3's memory, same draws; a row holds the push that was MADE, so brain B learns from the turns it did not drive (off-policy, as IBRL 2311.02198 and
             JSRL 2204.02372 do with another's policy; here the other is himself).
  mode "own"    his Way net, target by our rule (a count for each kind, the nearest of it)
  mode "choice" his Way net, and what to go to is his own learned choice too (lab_own_choice.py's C; ruling 308)
  mode "shuffled" THE TWIN of "choice": he gets to places as well, but each meal is dealt to another thing he stood at (lab_own_choice.py's S)
  mode "alone"  "choice" drives always and there is no brain B (run_alone); no coin, and a goal is dropped only when he arrives, is stuck or dies
  mode "lame"   page ways2's control: "choice", but the net that should get him there is taught with shuffled lessons (the way, not the choice, is wrong)
  mode "false"  THE TWIN of "own": the same net taught with shuffled lessons: as many turns away from brain B, as much other pushing, no knowledge in it
  mode "off"    the coin is thrown and brain B always drives: today's learner, number for number (tests/test_two_ways.py)
"""
from __future__ import annotations

import json
import sys
import time

import numpy as np
from stable_baselines3.common.buffers import ReplayBuffer

from experiments import lab_own_choice as C
from experiments import lab_own_way as W
from experiments.lab_turned_learn import TurnedReplay
from experiments.pilot_b import _Wrapper

TURN, SHARE, MODES = 32, .25, ("own", "choice", "shuffled", "alone", "lame", "false", "off")
EVERY, RECENT = 1_000, 50_000              # he takes lessons every EVERY decisions, from his last RECENT

ENERGY, LOW = -6, .25                      # where he feels his energy; hand_over.py's "dry"


class Wheel(W.Jack):
    """lab_own_way's Jack, who may also only watch; its memory forgets beyond RECENT."""

    def __init__(self, arm, seed):
        super().__init__(arm, seed)
        self.learns = False                                                    # its own clock is not used: see watch()

    def drive(self, o):
        self.t = max(self.t, W.BABBLE)
        return self.act(o)

    def watch(self, o, push):
        """Brain B pushed: the moment is a lesson all the same, and a meal pays the nearest thing."""
        ring = np.asarray(o[:80], float).reshape(5, 16)
        self.recent = (self.recent + [(float(ring.max()), int(ring.max(1).argmax()))])[-W.BACK:]
        if self.t and float(o[W.E_DOT]) > 0:
            self.paid[max(self.recent)[1]] += 1
        self.past.add(o, push)
        self.t += 1

    def lessons(self):
        P = self.past
        if len(P.look) > RECENT:
            for k in ("look", "v", "turn", "push", "life"):
                setattr(P, k, getattr(P, k)[-RECENT:])
        self.way.learn(P)


class ChoiceWheel(C.Jack):
    """lab_own_choice's Jack, who may also only watch: what brain B walked up to is a lesson for his choice as well."""

    def __init__(self, seed, kind="C", lame=False):
        super().__init__(kind, seed)
        if lame:
            self.way = W.Way(seed, True)                                       # the same net at birth; only its lessons are dealt wrongly
        self.learns = False

    drive = Wheel.drive

    def watch(self, o, push):
        self.past.see(o)
        self.fed.append(bool(self.t and float(o[W.E_DOT]) > 0))
        self.trip.append((0, 0, 0))
        self.marks.append(np.zeros(16, np.float32))
        self.past.add(o, push)
        self.t += 1

    def lessons_now(self):
        for P, names in ((self.past, ("look", "v", "turn", "push", "life")), (self, ("fed", "trip", "marks"))):
            for k in names:
                setattr(P, k, getattr(P, k)[-RECENT:])
        self.way.learn(self.past)
        self.choice.learn(*self.lessons())


class TwoWays(_Wrapper):
    FORWARD_SET = ("_pending_obs", "_truncated", "_died")                      # as handed_sense.HandedSense

    def __getattr__(self, name):
        if name == "env" or name.startswith("__"):
            raise AttributeError(name)
        return getattr(self.env, name)

    def __setattr__(self, name, value):
        if name in TwoWays.FORWARD_SET and "env" in self.__dict__:
            setattr(self.env, name, value)
        else:
            object.__setattr__(self, name, value)

    def __init__(self, env, mode="own", seed=0, share=SHARE, switch="coin", turn=TURN, half=0):
        if mode not in MODES or switch not in ("coin", "hunger"):
            raise ValueError((mode, switch))
        super().__init__(env)
        self.mode, self.share, self.switch, self.turn, self.half, self.coin = mode, share, switch, turn, half, np.random.default_rng([seed, 0x2A75])
        self.me = None if mode == "off" else ChoiceWheel(seed, "S" if mode == "shuffled" else "C", mode == "lame") if mode in ("choice", "shuffled", "alone", "lame") else Wheel("X" if mode == "false" else "O", seed)
        self.n, self.mine, self.turns, self.late, self.fed, self.o = 0, False, [0, 0], [0, 0], [], None      # fed: (decision, was it his second way that drove)

    def reset(self, **kw):
        e = self.env
        going_on = bool(getattr(e, "_truncated", False) and not getattr(e, "_died", False))
        o, info = e.reset(**kw)
        if self.me and not going_on and self.n:
            self.me.new_life()
        self.o = np.asarray(o, float)
        return o, info

    def step(self, action):
        u = np.asarray(action, np.float32)
        if self.mode == "alone":
            self.mine = True                                                   # from birth: his own infancy too
        elif self.switch == "hunger":
            was, self.mine = self.mine, self.me is not None and self.me.way.ready and bool(self.o[ENERGY] < LOW)
            if self.mine and not was:
                self.me._fresh()
        elif self.n % self.turn == 0:
            self.mine = bool(self.coin.random() < self.share) and self.me is not None and self.me.way.ready
            if self.me:
                self.me._fresh()
        if self.mine:
            u = (self.me.act if self.mode == "alone" else self.me.drive)(self.o).astype(np.float32)
        elif self.me:
            self.me.watch(self.o, u[6:8])
        self.late[int(self.mine)] += self.n >= self.half
        self.n += 1
        self.turns[int(self.mine)] += 1
        o, r, term, trunc, info = self.env.step(u)
        self.o = np.asarray(o, float)
        if self.o[W.E_DOT] > 0:
            self.fed.append((self.n, int(self.mine)))
        if self.me and self.n >= W.BABBLE and (self.n % EVERY == 0 or self.mode == "alone" and self.n == W.BABBLE):       # alone, nobody else can push till the next one
            (self.me.lessons_now if isinstance(self.me, ChoiceWheel) else self.me.lessons)()
        return o, r, term, trunc, dict(info, pushed=u)


class PushedReplay(ReplayBuffer):
    def add(self, obs, next_obs, action, reward, done, infos):
        action = np.stack([i.get("pushed", a) for i, a in zip(infos, np.asarray(action))])
        super().add(obs, next_obs, action, reward, done, infos)


class PushedTurned(PushedReplay, TurnedReplay):
    """add() is PushedReplay's, the draw TurnedReplay's."""


def remembering(own):
    """pilot_b.make_b with the memory that holds the push that was made."""
    return lambda venv, *a, **k: own(venv, *a, **dict(k, replay_buffer_class=PushedReplay))


def run_alone(seed, T, world=None, partial_path=None, **brain_b) -> dict:
    """pilot_b.run_b's place taken by nobody: the world's own "alone" driver lives T decisions. brain_b's settings are not used."""
    from experiments.pilot_b import PilotLives, _world_stamp
    w, still = PilotLives(world(seed), partial_path=partial_path), np.zeros(8, np.float32)
    w.reset(seed=seed)
    t_wall, t_cpu = time.time(), time.process_time()
    for _ in range(int(T)):
        _, _, term, trunc, info = w.step(still)
        if term or trunc:
            w.reset()
    lives = list(w.lives) + ([w._life_row({"ate_total": dict(w.env.w.drives.ate_total)}, "unfinished")] if w.n else [])
    return dict(arm="alone", seed=seed, T=int(T), decisions=int(T), wall_s=round(time.time() - t_wall, 1), cpu_s=round(time.process_time() - t_cpu, 1), world=_world_stamp(w.env), lives=lives)


def cell(arm, seed, decisions) -> dict:
    """One life of brain B + K1 in round 4's room, born_free. S the seat (no wrapper), O his own second way, F the twin."""
    from experiments import pilot_b as b, pilot_b2 as b2
    from experiments.forge.plate_job import BRAIN, redraws
    R, own_make, own_b, own_cfg, held = b2.PILOT_RULE, b2.make_world, b.make_b, b2.arm_cfg, {}
    mode = {"S": None, "O": "own", "F": "false"}[arm]

    def make_world(s, *a, room=None, **k):
        env = own_make(s, *a, room=dict(room or {}, born_free=True), **k)
        if mode:
            env = held["w"] = TwoWays(env, mode, s)
        return env

    def make_b(venv, *a, **k):
        return own_b(venv, *a, **(dict(k, replay_buffer_class=PushedReplay) if mode else k))
    b2.make_world, b.make_b = make_world, make_b
    b2.arm_cfg = lambda a: dict(own_cfg(a), param_resets=redraws(own_cfg(a)["param_resets"], decisions))
    try:
        r = b2.run_pilot_cell(BRAIN, seed, R["food_floor_only"], T=decisions, eye_frame=R["eye_frame"], motor_frame=R["motor_frame"], native_substep=R["native_substep"])
    finally:
        b2.make_world, b.make_b, b2.arm_cfg = own_make, own_b, own_cfg
    r.pop("trace", None)
    r.update(two_ways=arm, born_free=True)
    if mode:
        r.update(turns=held["w"].turns, fed=held["w"].fed, paid=held["w"].me.paid.tolist(), effort=held["w"].me.effort.tolist())
    return r


if __name__ == "__main__":                                 # python -m experiments.two_ways ARM SEED DECISIONS OUT.json
    r = cell(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]))
    json.dump(r, open(sys.argv[4], "x"), indent=1, default=str)
    print({k: v for k, v in r.items() if k != "lives"})
