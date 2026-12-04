"""J31 (2): stage 2's memory arm (B-mem, chunk 64,32) living in S2-B's world, carried.

DRAFT machinery (prereg/stage2_a_vs_b.md is NOT frozen; ruling 168). Nothing here
launches a race seed. `run_mem_cell` drives the SAME world S2-B lives in
(`pilot_b2.pilot_world("S2-B", PILOT_RULE...)`, wrapped in the picklable
`CarriedLives` so a life row is logged exactly as S2-B's are) one decision at a
time through `brain_b_mem.Life`, and can be cut at any decision and resumed bit
for bit (tests.test_s2_mem).

Settings that differ from the published recipe (pomdp-baselines' train loop,
which B-7/B-7c reproduce on Pendulum-V) — each a line for the draft:
  * a life = an episode (his world, not a 200-step episode); the life cap is
    PilotLives' cap (truncated, new body in the same world), as S2-B's;
  * ONE update per decision once `warmup` decisions are lived (the recipe does
    1.0 updates per env step, but in a block after each episode); per-decision
    is the stepping S2-B's sbx learner also uses (train_freq 1);
  * random actions for the first `warmup` decisions (recipe: init_eps random
    episodes; a life has no fixed length, so it is counted in decisions);
  * no update until a life >= L has been stored (a window never pads); a life
    < L is SKIPPED and counted (`skipped_lives`);
  * K1 resets (B's keep, BY VERDICT J18) at the same decisions as S2-B
    (`param_resets`): actor, critic, target critic and their two Adam states
    re-initialised; replay (with its stored LSTM states, now stale — burn-in
    refreshes them) and the temperature + its optimiser KEPT, as sbx's
    `param_resets` keeps replay and temperature;
  * NO observation normaliser (S2-B runs VecNormalize, clip 10; the recipe has
    none). An OPEN line: same normaliser for both arms, or each its own recipe.
"""
from __future__ import annotations

import json
import os
import pickle
from pathlib import Path

import numpy as np
import torch

from experiments.brain_b_mem import CFG, BrainBMem, Actor, Critic, Life

S2_MEM_CHUNK = (64, 32)
_NET_MODS = ("actor", "critic", "critic_t", "oa", "oc")


def mem_cfg(chunk=S2_MEM_CHUNK, **over) -> dict:
    return dict(CFG, chunk=tuple(int(x) for x in chunk), **over)


def k1_reset(b: BrainBMem) -> None:
    """Full net reset; replay, temperature and its optimiser kept (see module doc).
    Draws from torch's global RNG, which the carry holds."""
    c, od, ad = b.c, b.od, b.ad
    b.actor, b.critic, b.critic_t = (m.to(b.dev) for m in (Actor(od, ad, c), Critic(od, ad, c), Critic(od, ad, c)))
    b.critic_t.load_state_dict(b.critic.state_dict())
    b.oa = torch.optim.Adam(b.actor.parameters(), c["lr"])
    b.oc = torch.optim.Adam(b.critic.parameters(), c["lr"])


def s2_world(seed: int, arm: str = "S2-B", cap=None):
    """S2-B's world for `seed`, in the picklable life logger (as j24_chain builds it)."""
    from experiments.forge import r1_run as rr
    from experiments.pilot_b2 import PILOT_RULE, pilot_world
    world = pilot_world(arm, PILOT_RULE["food_floor_only"], PILOT_RULE["eye_frame"],
                        PILOT_RULE["motor_frame"], PILOT_RULE["native_substep"])
    return rr.carried_lives_cls()(world(seed), **({} if cap is None else {"cap": int(cap)}))


def _fresh(seed, T, c, warmup, resets, make_env):
    env = make_env(seed)
    o, _ = env.reset(seed=int(seed))
    od, ad = int(np.prod(env.observation_space.shape)), int(np.prod(env.action_space.shape))
    b = BrainBMem(seed, c, od=od, ad=ad)
    life = Life(b, o, random=warmup > 0)
    meta = dict(seed=int(seed), T=int(T), cfg=json.loads(json.dumps(c)), warmup=int(warmup),
                param_resets=[int(x) for x in resets], od=od, ad=ad)
    return env, b, life, dict(meta, decisions=0, updates=0, resets_done=0, lives_ended=0)


def _save(carry, env, b, life, st):
    tmp = Path(str(carry) + ".tmp")
    tmp.mkdir(parents=True, exist_ok=True)
    life.b = None                             # the brain is saved once, below
    try:
        torch.save(dict(brain=b.state(), skipped=getattr(b, "skipped_lives", 0), life=life),
                   tmp / "brain.pt")
    finally:
        life.b = b
    with open(tmp / "world.pkl", "wb") as f:
        pickle.dump(env, f, protocol=pickle.HIGHEST_PROTOCOL)
    (tmp / "carry.json").write_text(json.dumps(st) + "\n")
    import shutil
    shutil.rmtree(carry, ignore_errors=True)
    os.replace(tmp, carry)


def _load(carry, c, want):
    st = json.loads((Path(carry) / "carry.json").read_text())
    bad = [k for k, v in want.items() if st.get(k) != v]
    if bad:
        raise ValueError(f"s2_mem: the carry at {carry} is another run's: {bad} differ")
    with open(Path(carry) / "world.pkl", "rb") as f:
        env = pickle.load(f)
    blob = torch.load(Path(carry) / "brain.pt", weights_only=False)
    b = BrainBMem(st["seed"], c, od=st["od"], ad=st["ad"])
    b.load_state(blob["brain"]); b.skipped_lives = blob["skipped"]
    life = blob["life"]; life.b = b
    return env, b, life, st


def run_mem_cell(seed: int, T: int, *, carry=None, stop_at=None, warmup=5000,
                 resets=(), c=None, make_env=None) -> dict:
    """One B-mem cell in S2-B's world for T decisions. With `carry`: resumes from it
    if whole; with `stop_at` (a decision count) cuts there and saves. Returns a record."""
    c = c or mem_cfg()
    make_env = make_env or s2_world
    resets = sorted(int(x) for x in resets)
    if carry and (Path(carry) / "carry.json").is_file():
        want = dict(seed=int(seed), T=int(T), cfg=json.loads(json.dumps(c)), warmup=int(warmup),
                    param_resets=resets)
        env, b, life, st = _load(carry, c, want)
    else:
        env, b, life, st = _fresh(seed, T, c, warmup, resets, make_env)
    while st["decisions"] < T:
        if stop_at is not None and st["decisions"] >= stop_at:
            if not carry:
                raise ValueError("s2_mem: a cut run needs a carry")
            _save(carry, env, b, life, st)
            return dict(st, cut=True)
        n = st["decisions"]
        if st["resets_done"] < len(resets) and n == resets[st["resets_done"]]:
            k1_reset(b); st["resets_done"] += 1
        if life.random and n >= warmup:       # warmup ends inside a life: the actor takes
            life.random = False               # over from the state its encoder has tracked
            life.h = life.hs_a[-1] if life.store else None
        a = life.act()
        o, r, te, tr, _ = env.step(a)
        life.observe(a, r, o, te)
        st["decisions"] = n + 1
        if te or tr:
            life.end(); st["lives_ended"] += 1
            o, _ = env.reset()
            life = Life(b, o, random=st["decisions"] < warmup)
        if st["decisions"] >= warmup and b.eps:   # Life.end stores only lives >= L
            b.update(); st["updates"] += 1
    return dict(st, cut=False, skipped_lives=getattr(b, "skipped_lives", 0),
                lives=list(getattr(env, "lives", [])))
