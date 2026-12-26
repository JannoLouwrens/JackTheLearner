"""J24 (5): one J24 learner cell that can be cut and carried on (ORDERS J24 (5)).

`pilot_b2.run_pilot_cell` runs a cell in ONE `model.learn` call; a 500k cell
does not fit one Kaggle session, so the order says: "carry through `save_life`
(`forge/r1_run.py`'s carry; one whole carry or refuse)". This module is that
carry for the J24 arms and nothing else — the forge's machinery reused, not
rewritten: `carried_lives_cls` (the picklable PilotLives), `_carry_save`,
`_carry_load` (whole-or-refuse, another run's carry refused, sbx's actor alias
and SDE keys put back, the normaliser carried), `chunk_rule`, `carry_whole`.

What differs from the forge's `_run_carried`: the learner is built by
`pilot_b.make_b` from the J24 arm's own config exactly as `run_b` builds it
(not from a round spec), the world is `pilot_world(arm, PILOT_RULE frames)` —
so the blind / shuffled-bins wrappers (and ShuffledBins' own RNG) are inside
the carried life — and the finished record is `run_b`'s record + the keys
`run_pilot_cell` adds, so `j17_late_meals` reads it unchanged.

Identity (tests/test_j24_chain.py): a cell cut after chunk 1 and 2, each
segment a new process, == the unbroken `run_pilot_cell` — every life row,
every trace row, every actor weight — for all three J24 arms.
"""
from __future__ import annotations  # `X | None` on the 3.9 box venv (S35 b)
import json
import os
import time
from pathlib import Path

from experiments.forge import r1_run as rr

CHUNK = rr.CHUNK                 # 20,000 = lcm(train_freq 32, trace window 5,000)
SEG_WALL_S = rr.SEG_WALL_S
CHUNK_MARGIN = rr.CHUNK_MARGIN
J24_ONLY = ("K-bins16", "K-bins16-blind", "K-bins16-shuffled")
# J24 follow-up DRAFT (prereg/eye_bins16_k1.md, NOT frozen): the same three
# cells with forge K1's resets. sbx keeps `param_resets` / `reset_idx` on the
# model, and SB3's save/load carries both (tests/test_j24_chain.py proves a
# carried K1 cell IS the unbroken one, a reset in every segment).
J24K1_ONLY = ("K1-bins16", "K1-bins16-blind", "K1-bins16-shuffled")
# J32 DRAFT (prereg/pilot_b20.md): J30's sighted K1 cell and its blind twin at
# 1M with terminal_obs="dying" (pilot_b2.PILOT_B20_ARMS). Same carry path.
B20_ONLY = ("B20-bins16", "B20-bins16-blind")
# J34 DRAFT (prereg/memory_floor.md): J30's sighted cell + eye_blackout; the
# DarkScorer runs on the brain env and on a keep-heading SHADOW env stepped
# once per brain step, both carried bit-equal in `memfloor.pkl`.
MF_ONLY = ("MF-bins16",)
# J38 DRAFT (prereg/eye_race.md, NOT frozen): the eye race's five arms
# (pilot_b2.PILOT_ER_ARMS) on the relocated world. A counter callback reads
# each step's info (meals, relocated) and is carried in `racecount.json`; it
# touches no learner state (tests/test_eye_race_chain.py).
ER_ONLY = ("H-bins16", "C-hind", "T-randlit", "T-noext", "F-blind")
# J31 (2) DRAFT (prereg/stage2_a_vs_b.md, NOT frozen): stage 2's B arm = J32's
# cell + the race world's eye_blackout, 1M; the MF carry path (memfloor.pkl)
# scores the dark, keyed on the cfg's eye_blackout as MF-bins16 is.
S2_ONLY = ("S2-B", "S2-F-blind")
# J63 DRAFT (prereg/stage2_race_h.md, ruling 242 (i)): the race's B arm and floor on eye H
# (pilot_b2.PILOT_S2H_ARMS) — S2's carry path (memfloor.pkl, keyed on eye_blackout) plus the
# MouthEye tables riding the pickled world as E2CM-H's do; late_from = S2's 500k.
S2H_ONLY = ("S2H-B", "S2H-F-blind")
# J65 (prereg/h_1m.md): e2c's Z and H at 1M; late_from = S2's 500k (not in E2CM_ONLY).
H1M_ONLY = ("H1M-Z", "H1M-H")
# J43 forge r2 DRAFT (experiments/forge/drafts/r2_spec.json, NOT frozen): rung S's
# arms (pilot_b2.PILOT_R2_ARMS). C5's batch/tau/warm-up ride make_b and SB3's
# save/load; P2's life-reset callback re-derives its next mark from the carried
# model's param_resets, which the carry stores and checks (life_resets_at).
R2_ONLY = ("R2-BK1", "R2-BK1-lr0", "R2-P0", "R2-P2", "R2-P6", "R2-C5")
# J52 forge r3 DRAFT (experiments/forge/drafts/r3_spec.json, NOT frozen): rung M's
# arms (pilot_b2.PILOT_R3_ARMS) at 1M — the SAME changes as r2's on J32's cell, so
# the same carry path: K1's resets ride param_resets, P2's life_resets_at is stored
# and checked, C5's batch/tau/warm-up ride make_b (tests/test_r3_chain.py).
R3_ONLY = ("R3-BK1", "R3-BK1-lr0", "R3-P2", "R3-P6", "R3-C5")
# J52 r3's rung-S SIDE line (draft side_S.P7): r2's B+K1 minus wipes + optax.adamw
# weight_decay 1e-2 (pilot_b2.PILOT_R3S_ARMS). The ONLY carried arms that take
# `optimizer` / `weight_decay`: both ride make_b, SB3's saved policy_kwargs carry
# them, and a load whose policy_kwargs lost either is REFUSED (tests/test_r3s_chain.py).
R3S_ONLY = ("R3S-P7",)
# J49 E2 DRAFT (prereg/e2_unlabelled_eye.md, NOT frozen): S2-B and its blind
# twin on row128/name paint (pilot_b2.PILOT_E2_ARMS); same MF carry path.
E2_ONLY = ("E2-B", "E2-F-blind")
# J55 DRAFT (prereg/k1_bounded_buffer.md, NOT frozen): S2-B + K1 with a bounded
# replay (pilot_b2.PILOT_K1B_ARMS). The FIFO and the reservoir (its slots,
# seen-count, fill and insertion rng) ride SB3's replay pickle in the carry;
# the load checks the class, both bounds and seen == decisions
# (tests/test_k1b_chain.py).
K1B_ONLY = ("K1B-W", "K1B-F", "K1B-R", "K1B-W-lr0")
K1B_KEYS = ("buffer_size", "replay_buffer", "reservoir_size")
# J64 forge r4 (experiments/forge/rounds/r4/spec.json): rung S's arms at 500k, the changes r3 and K1B already carried. R4-K1R is
# K1B-R's bounded replay without the dark eye, so it takes the same buffer path and checks (tests/test_r4_chain.py).
R4_ONLY = ("R4-BK1", "R4-BK1-lr0", "R4-P6", "R4-K1R", "R4-C5")
R4W_ONLY = ("R4-W50",)      # J64: K1-R's batches with nothing dropped (prereg/r4w_forget_or_mix.md)
BOUNDED = K1B_ONLY + ("R4-K1R",) + R4W_ONLY
# J53 DRAFT (prereg/e2b_why_blind.md, NOT frozen): E2-B's world on the namebits
# eye, four arms (pilot_b2.PILOT_E2B_ARMS): Z eye zeroed, N NoiseEye (its own
# stream rides the pickled world in the carry), NB the eye, S NB + the conv_s
# critic (the ONLY arms whose `critic` key is carried; tests/test_e2b_chain.py).
E2B_ONLY = ("E2B-Z", "E2B-N", "E2B-NB", "E2B-S")
# J53 ruling 216 (prereg/e2c_mouth_eye.md, DRAFT): LAB's MouthEye family (pilot_b2.
# PILOT_E2CM_ARMS) — H, its yoked must-fail twin HY, its own Z. The eye's meal/base
# tables, recent ring and yoke rng ride the pickled world in the carry
# (tests/test_e2cm_chain.py: cut == whole; a carry that forgets them differs).
E2CM_ONLY = ("E2CM-Z", "E2CM-H", "E2CM-HY")
# E3 DRAFT (prereg/e3_teacher_labels.md, ruling 227, NOT frozen): e2c's H actor + a critic
# that also sees kind labels (pilot_b2.PILOT_E3_ARMS, experiments/teacher_labels.py). The
# label wrapper's ring, derangement, ring count and teacher clock `t` ride the pickled world
# like the mouth's tables; `critic: "teacher"` is the ONLY other carried critic
# (tests/test_e3_chain.py: cut == whole for A across the teacher leaving and for X; a carry
# that forgets the ring or the clock differs).
E3_ONLY = ("E3-A", "E3-X")
# E4 part (b) (prereg/e4_learned_eye.md, part (b) DRAFT; J61): the learned filters D / G / A and
# their noise twins (pilot_b2.PILOT_E4_ARMS). G needs its own SAC class on load too: a carry
# loaded as plain SAC would stop handing the critic's gate to the actor (tests/test_e4b_chain.py).
# So does A: on plain SAC its pruned weights would grow back.
E4_ONLY = ("E4-D", "E4-D-N", "E4-G", "E4-G-N", "E4-A", "E4-A-N")
E4R_ARMS = ("E4-D", "E4-D-N", "E2CM-Z", "E2CM-H")      # J61's repeat (prereg/e4_d_repeat.md): arms already carried, no new one
E41M_ONLY = ("E41M-D",)                                # J61's 1M page (prereg/e4_d_1m.md, DRAFT): E4-D, late from 500k
FILTERED = E4_ONLY + E41M_ONLY                         # every arm whose critic is a learned filter
# J68 L7 (prereg/l7_learnable.md): B+K1 in J67's room, plain / told / wrongly told / blind. The room keeps the gate's dark
# spells, but no DarkScorer or shadow body is flown (no `memfloor` in the record): nothing here reads the dark.
L7_ONLY = ("L7-B", "L7-BT", "L7-BTx", "L7-Z", "L7-R", "L7-Rx")
L7R_ARMS = ("L7-B", "L7-R", "L7-Rx")
# J66 LF.04b (prereg/lf04b_living_teaches_b.md): r3's cell and its twins on lf04b.LivingSAC, which marks the nets at every
# reset and deals S's outcomes. A carry loaded as plain SAC would lose both, so the load takes the class (tests/test_lf04b.py).
LF4_ONLY = ("LF4-L", "LF4-A", "LF4-B", "LF4-N", "LF4-S")
CARRIED_ARMS = (J24_ONLY + J24K1_ONLY + B20_ONLY + MF_ONLY + ER_ONLY + S2_ONLY + R2_ONLY
                + R3_ONLY + R3S_ONLY + E2_ONLY + K1B_ONLY + E2B_ONLY + E2CM_ONLY + E3_ONLY
                + S2H_ONLY + H1M_ONLY + FILTERED + L7_ONLY + LF4_ONLY + R4_ONLY + R4W_ONLY)
MF_FILE = "memfloor.pkl"
ER_FILE = "racecount.json"
ER_WINDOW = 50_000                # beside-table window (prereg "Beside")
# The shadow's lit act (memory_floor.md build 2, OPEN -> chosen 12-02): the
# brain's OWN stochastic draw. With use_sde, sbx samples with the policy's
# held `noise_key` and a stochastic predict does not split it, so on the same
# obs the shadow acts exactly as the brain acts (the test checks it on every
# step, and catches the deterministic mean as a mutant). The deterministic
# mean would hand keep-heading a cleaner heading than B ever had: a stronger
# floor, i.e. a looser must-fail control.
MF_LIT_DETERMINISTIC = False      # tests only (the mutant)
MF_CHECK_LIT = False              # tests only
MF_LIT_ATOL = 0.0                # exact: measured max |diff| 0.0 over 810 steps


def _mf_lit_act(model, norm_obs):
    import numpy as np
    return np.asarray(model.predict(norm_obs, deterministic=MF_LIT_DETERMINISTIC)[0][0],
                      dtype=np.float32)


def _mf_fresh(world, seed: int) -> dict:
    from experiments.memory_floor import DarkScorer
    from experiments.forge import r1_run as _rr
    sh = _rr.carried_lives_cls()(world(seed))
    sobs, _ = sh.reset(seed=seed)
    return {"bs": DarkScorer(), "ks": DarkScorer(), "shadow": sh, "sobs": sobs,
            "kh_last": None, "sdark": False, "bprev": None}


def _mf_callback(model, venv, st: dict):
    """Per brain step: score the brain env, then step the keep-heading shadow
    once (lit: `_mf_lit_act` on the shadow obs, normalised by the brain's
    normaliser without updating it; dark: the last lit action). Touches no
    learner state, no replay, no RNG key (tests/test_memfloor_chain.py)."""
    import numpy as np
    from stable_baselines3.common.callbacks import BaseCallback
    if not getattr(model.policy, "use_sde", False):
        raise rr.Refused("j24_chain: memfloor's shadow needs use_sde (a plain-SAC "
                         "stochastic predict would split the brain's key)")

    class MF(BaseCallback):
        def _on_training_start(self):
            if st["bprev"] is None:
                st["bprev"] = np.array(venv.get_original_obs()[0], copy=True)

        def _on_step(self):
            info, done = self.locals["infos"][0], bool(self.locals["dones"][0])
            # tests: the shadow's act on the brain's obs (warm-up acts are random)
            if MF_CHECK_LIT and model.num_timesteps > model.learning_starts:
                # SB3 stores new_obs into _last_obs AFTER on_step: here it is
                # still the obs the brain's action was chosen from
                got = _mf_lit_act(model, model._last_obs)
                ck = st.setdefault("lit_check", [0, 0, 0.0])
                dif = float(np.max(np.abs(got - np.asarray(self.locals["actions"][0],
                                                           dtype=np.float32))))
                ck[0] += 1
                ck[1] += int(dif <= MF_LIT_ATOL)
                ck[2] = max(ck[2], dif)
            st["bs"].step(model.env.envs[0].unwrapped, st["bprev"], None, done, info)
            st["bprev"] = np.array(venv.get_original_obs()[0], copy=True)
            sh = st["shadow"]
            if st["sdark"] and st["kh_last"] is not None:
                a = st["kh_last"]
            else:
                a = _mf_lit_act(model, venv.normalize_obs(st["sobs"][None]))
                st["kh_last"] = a
            o2, _r, term, trunc, sinfo = sh.step(a)
            sdone = bool(term or trunc)
            st["ks"].step(sh.unwrapped, st["sobs"], o2, sdone, sinfo)
            st["sdark"] = bool(sinfo.get("eye_dark", 0))
            st["sobs"] = o2
            if sdone:
                st["sobs"], _ = sh.reset()
                st["sdark"] = False
            return True
    return MF()


def _mf_record(st: dict, T: int) -> dict:
    from experiments.memory_floor import compare, late_means
    out = {}
    for k, name in (("bs", "brain"), ("ks", "keep_heading")):
        sc = st[k]
        out[name] = {"rows": sc.rows, "unseen": sc.unseen, "cut": sc.cut,
                     "touching": sc.touching, "late": late_means(sc.rows, T)}
    out["compare"] = compare(out["brain"]["late"], out["keep_heading"]["late"])
    out["shadow_lit_act"] = "deterministic" if MF_LIT_DETERMINISTIC else "brain_stochastic"
    if "lit_check" in st:
        out["lit_check"] = list(st["lit_check"])
    return json.loads(json.dumps(out, default=float))


def _er_fresh(T: int) -> dict:
    """The race counter. late_from = T // 2 (ruling 65's late half; 250,000 at 500k)."""
    return {"prev": None, "meals": 0, "late_meals": 0, "meal_steps": 0,
            "meal_steps_alive": 0, "relocated": 0, "eats_on_death": 0,
            "late_from": int(T) // 2, "windows": {}}


def _er_callback(model, st: dict):
    """Per brain step: meals eaten this step (diff of the world's cumulative
    `info["meals"]`), relocations (`info["relocated"]`). Decision index =
    model.num_timesteps (SB3 increments it before on_step); a meal at index
    > late_from is late. Reads info only."""
    from stable_baselines3.common.callbacks import BaseCallback

    class ER(BaseCallback):
        def _on_training_start(self):
            if st["prev"] is None:
                st["prev"] = int(model.env.envs[0].unwrapped._meals())

        def _on_step(self):
            info, done = self.locals["infos"][0], bool(self.locals["dones"][0])
            if "relocated" not in info:
                raise rr.Refused("j24_chain: an eye-race cell without relocate_after_meal")
            m = int(info["meals"])
            eats = m - st["prev"]
            if eats < 0:
                raise RuntimeError(f"j24_chain: the world's meal count fell {st['prev']} -> {m}")
            st["prev"] = m
            st["relocated"] += int(info["relocated"])
            if eats:
                n = int(model.num_timesteps)
                st["meals"] += eats
                st["meal_steps"] += 1
                # a done that is not SB3's truncation (the life cap) is a death
                if done and not info.get("TimeLimit.truncated", False):
                    st["eats_on_death"] += eats
                else:
                    st["meal_steps_alive"] += 1
                if n > st["late_from"]:
                    st["late_meals"] += eats
                w = str((n - 1) // ER_WINDOW)
                st["windows"][w] = st["windows"].get(w, 0) + eats
            return True
    return ER()


def er_cell(rec: dict) -> dict:
    """A finished (or cut / failed) carried record -> the reader's cell contract
    `er_<arm>_s<seed>.json` (experiments/eye_race_read.py). `complete` only for
    a record that ran all T decisions with no error; anything else is written
    with complete False, never invented."""
    T = int(rec.get("T") or 0)
    race = rec.get("race") or {}
    complete = bool(race and not rec.get("cut") and not rec.get("error")
                    and rec.get("rc", 0) == 0 and int(rec.get("decisions", -1)) == T)
    out = {"arm": rec.get("pilot_arm"), "seed": rec.get("seed"), "T": T, "complete": complete}
    if not race:
        return out
    late_n = T - int(race["late_from"])
    out.update(late_rate=1000.0 * race["late_meals"] / late_n if late_n > 0 else float("nan"),
               meals=int(race["meals"]), relocations=int(race["relocated"]),
               meal_steps_alive=int(race["meal_steps_alive"]),
               eats_on_death=int(race["eats_on_death"]), late_meals=int(race["late_meals"]),
               late_from=int(race["late_from"]), windows=race["windows"],
               hindsight=rec.get("hindsight"))
    return out


S2_READER_ARM = {"S2-B": "B", "S2-F-blind": "F-blind",   # chain arm -> stage2_read arm
                 "S2-Bmem": "B-mem",                     # s2_mem.run_mem_cell_carried
                 "E2-B": "B", "E2-F-blind": "F-blind",   # J49 E2: same reader contract
                 # J53 e2b / e2c (300k): read by experiments.e2b_read, files per variant dir
                 "E2B-Z": "Z", "E2B-N": "N", "E2B-NB": "NB", "E2B-S": "S",
                 "E2CM-Z": "Z", "E2CM-H": "H", "E2CM-HY": "HY",
                 # E4 (b): read by experiments.e4b_read, against e2b's and e2c's Z
                 "E4-D": "D", "E4-D-N": "D-N", "E4-G": "G", "E4-G-N": "G-N",
                 "E4-A": "A", "E4-A-N": "A-N",
                 # E3 (prereg e3_teacher_labels.md, ruling 228): its own reader, same contract
                 "E3-A": "E3-A", "E3-X": "E3-X",
                 # J63 race on H (stage2_race_h.md): stage2_read's B / F-blind contract
                 "S2H-B": "B", "S2H-F-blind": "F-blind",
                 # J65: read by experiments.h1m_read
                 "H1M-Z": "Z", "H1M-H": "H", "E41M-D": "D"}
S2_LATE_FROM = 500_000
E3_LATE_TO = 300_000      # prereg/e3_teacher_labels.md: E3's late ends where the teacher leaves
E2B_LATE_FROM = 150_000   # prereg/e2b_why_blind.md + e2c_mouth_eye.md "The bar": late = lives >= 150k
S2_WINDOW = 50_000


def s2_cell(rec: dict) -> dict:
    """A carried stage-2 record -> stage2_read's cell contract `s2_<arm>_s<seed>.json`:
    `late_meals_per_life` (meals a finished life over lives STARTING at decision
    >= 500,000 — >= 150,000 for J53's e2b/e2c arms, their preregs' bar; nan if none — the reader then counts it NOT eating), `late_lives`,
    `best_window_meals_per_life` (max over the 50k windows of meals a life, a life
    in the window it ENDS in — J32's table), `complete` (all T decisions, uncut,
    no error, rc 0, lives summing to T). Anything else is written complete False,
    never invented."""
    from experiments import pilot_b_report as R
    T = int(rec.get("T") or 0)
    lives = rec.get("lives") or []
    complete = bool(T and lives and not rec.get("cut") and not rec.get("error")
                    and rec.get("rc", 0) == 0 and int(rec.get("decisions", -1)) == T
                    and sum(int(l["decisions"]) for l in lives) == T)
    out = {"arm": S2_READER_ARM.get(rec.get("pilot_arm")), "chain_arm": rec.get("pilot_arm"),
           "seed": rec.get("seed"), "T": T, "complete": complete}
    if not complete:
        return out
    arm = rec.get("pilot_arm")
    late_from = E2B_LATE_FROM if arm in E2B_ONLY + E2CM_ONLY + E3_ONLY + E4_ONLY else S2_LATE_FROM
    # E3 (prereg "The bar", ruling 228): late = lives STARTING in [150k, 300k) — the teacher
    # present; tail = lives starting in [300k, 360k) (E3-A only, labels zeroed).
    late_to = E3_LATE_TO if arm in E3_ONLY else None
    t, late, tail, rows = 0, [], [], [[] for _ in range(max(T // S2_WINDOW, 1))]
    for life in lives:
        if life["cause"] != "unfinished" and t >= late_from and (late_to is None or t < late_to):
            late.append(R._meals(life))
        elif life["cause"] != "unfinished" and late_to is not None and t >= late_to:
            tail.append(R._meals(life))
        t += int(life["decisions"])
        rows[min((t - 1) // S2_WINDOW, len(rows) - 1)].append(R._meals(life))
    win = [sum(r) / len(r) for r in rows if r]
    out.update(late_meals_per_life=(sum(late) / len(late)) if late else float("nan"),
               late_lives=len(late), late_from=late_from,
               best_window_meals_per_life=max(win) if win else float("nan"),
               windows=[round(sum(r) / len(r), 3) if r else None for r in rows])
    if late_to is not None:                  # E3 only; every other variant's cell unchanged
        out.update(late_to=late_to, tail_lives=len(tail),
                   tail_meals_per_life=(sum(tail) / len(tail)) if tail else float("nan"))
    if rec.get("memfloor") is not None:
        out["memfloor"] = rec["memfloor"]
    return out


def carry_name(arm: str, seed: int) -> str:
    return f"j24carry_{arm}_s{seed}"


S2_MEM_CARRY_NEEDS = ("brain.pt", "world.pkl", "carry.json")   # s2_mem._save's files


def carry_whole(arm: str, d) -> bool:
    """Is `d` a whole carry FOR THIS ARM? B-mem's runner (s2_mem) saves its own
    three files, not sbx's CARRY_NEEDS — read by r1's rule alone, every B-mem
    carry looked broken and a chain could never resume it (J31, 12-04)."""
    if arm == "S2-Bmem":
        return d is not None and all((Path(d) / n).is_file() for n in S2_MEM_CARRY_NEEDS)
    return rr.carry_whole(d)


def _learner_kw(c: dict) -> dict:
    """run_pilot_cell's kwargs for run_b, for a learner arm (same order, same keys)."""
    kw = {} if c["lr"] is None else {"lr": c["lr"]}
    if c.get("trace"):
        kw["trace"] = True
    if "ent_coef" in c:
        kw["ent_coef"] = c["ent_coef"]
    for k in ("policy", "policy_kwargs", "use_sde", "optimizer", "critic",
              "param_resets", "batch_size", "tau", "learning_starts",
              "life_reset_every", "weight_decay") + K1B_KEYS:
        if k in c:
            kw[k] = c[k]
    return kw


def _check_buffer(model, buf: dict, decisions: int, where) -> None:
    """A loaded learner's replay is the arm's: class, FIFO bound, reservoir
    bound, and every decision so far offered to the reservoir."""
    rb = model.replay_buffer
    want_cls = "FifoReservoirBuffer" if buf.get("replay_buffer") else "ReplayBuffer"
    if type(rb).__name__ != want_cls:
        raise rr.Refused(f"j24_chain: the carry at {where} holds a {type(rb).__name__}, "
                         f"not the arm's {want_cls}")
    if buf.get("buffer_size") is not None and int(rb.buffer_size) != int(buf["buffer_size"]):
        raise rr.Refused(f"j24_chain: the carry at {where} has a {rb.buffer_size} FIFO, "
                         f"not {buf['buffer_size']}")
    if buf.get("replay_buffer"):
        if int(rb.reservoir_size) != int(buf["reservoir_size"]) or \
                int(rb.reservoir.buffer_size) != int(buf["reservoir_size"]):
            raise rr.Refused(f"j24_chain: the carry at {where} has the wrong reservoir size")
        if int(rb.n_seen) != int(decisions) or \
                int(rb.res_filled) != min(int(decisions), int(rb.reservoir_size)):
            raise rr.Refused(f"j24_chain: the carry at {where} lost its reservoir count "
                             f"(seen {rb.n_seen}, filled {rb.res_filled}, decisions {decisions})")


GUARD_STEPS = 100     # zero-gradient updates the load guard measures (~1 s)


def decay_shrink(model, n: int = GUARD_STEPS) -> dict:
    """{net: (min, max) |new|/|old| over leaves} after n all-zero-gradient updates
    of the model's OWN tx, from a fresh moment state carrying the LOADED state's
    injected hyperparameters (sbx wraps the optimizer in optax.inject_hyperparams,
    so the weight decay an update uses is the one in opt_state, not the closure).
    Decoupled decay alone moves the weights: each leaf x (1 - lr*wd)^n."""
    import jax
    import numpy as np
    out = {}
    for name, st in (("actor", model.policy.actor_state), ("qf", model.policy.qf_state)):
        params = p0 = st.params
        opt = st.tx.init(params)
        if hasattr(st.opt_state, "hyperparams"):
            opt = opt._replace(hyperparams=st.opt_state.hyperparams)
        for _ in range(int(n)):
            g = jax.tree_util.tree_map(lambda x: x * 0.0, params)
            upd, opt = st.tx.update(g, opt, params)
            params = jax.tree_util.tree_map(lambda p, u: p + u, params, upd)
        r = [float(np.linalg.norm(np.asarray(b)) / np.linalg.norm(np.asarray(a)))
             for a, b in zip(jax.tree_util.tree_leaves(p0), jax.tree_util.tree_leaves(params))
             if float(np.linalg.norm(np.asarray(a))) > 0]
        out[name] = (min(r), max(r))
    return out


def _check_optimizer(model, opt: dict, where) -> None:
    """A loaded R3S learner still DECAYS at the arm's rate, actor and critics:
    the carried opt_state's injected weight_decay equals the arm's, and n zero-
    gradient updates through the loaded tx shrink every leaf by (1 - lr*wd)^n.
    A carry that fell back to adam (no decay) or optax's token 1e-4 would run P7
    without its one change and still finish 'whole'. (12-15: SB3's saved
    policy_kwargs are NOT the evidence -- sbx pickles the whole train state, so
    a rebuilt policy_kwargs without the decay still decays at 1e-2.)"""
    import numpy as np
    wd = float(opt["weight_decay"])
    for name, st in (("actor", model.policy.actor_state), ("qf", model.policy.qf_state)):
        hp = dict(getattr(st.opt_state, "hyperparams", None) or {})
        got = float(np.asarray(hp["weight_decay"])) if "weight_decay" in hp else None
        if got is None or abs(got - wd) > 1e-6 * wd:
            raise rr.Refused(f"j24_chain: the carry at {where} lost its optimizer: {name} "
                             f"weight_decay {got!r}, not {wd}")
    want = (1 - float(model.learning_rate) * wd) ** GUARD_STEPS
    for name, (lo, hi) in decay_shrink(model).items():
        if abs(lo - want) > 2e-5 or abs(hi - want) > 2e-5:
            raise rr.Refused(f"j24_chain: the carry at {where} lost its optimizer: {name} "
                             f"shrinks {lo:.6f}..{hi:.6f} per {GUARD_STEPS}, want {want:.6f}")


def run_cell_carried(arm: str, seed: int, T: int, *, carry_dir, resume_from=None,
                     deadline: float | None = None, chunk: int = CHUNK,
                     max_chunks: int | None = None, partial_path=None, plant=()) -> dict:
    """One J24 cell in whole chunks. Loads a whole carry from `resume_from` (or
    `carry_dir`) if there is one; when the next chunk would not fit before
    `deadline` (epoch s), saves to `carry_dir` and returns a `cut` record.
    `max_chunks` / `plant` exist for the tests only."""
    if arm == "S2-Bmem":                         # J31 (2): B-mem, its own carried runner
        if plant or max_chunks is not None:
            raise rr.Refused("j24_chain: S2-Bmem takes no plant / max_chunks")
        from experiments import s2_mem
        return s2_mem.run_mem_cell_carried(seed, T, carry_dir=carry_dir,
                                           resume_from=resume_from, deadline=deadline)
    if arm not in CARRIED_ARMS:
        raise rr.Refused(f"j24_chain: {arm} is not a J24 arm {CARRIED_ARMS}")
    from experiments import pilot_b as pb
    from experiments.pilot_b2 import PILOT_RULE, arm_cfg, pilot_world
    c = arm_cfg(arm)
    if c.get("eye_blackout") is not None and c.get("eye", "bins16") != "bins16":
        # J63 12-22: memory_floor.food_seen reads obs[FOOD_BINS] = bins16's food bins. On row128/H
        # those slots are MouthEye outputs, so every dark window would open on noise. Refused
        # until an eye-aware gate exists (tests/test_s2h_arms.py plants this refusal).
        raise rr.Refused(f"j24_chain: {arm}'s dark-eye scorer gates on bins16 food bins; "
                         f"eye {c.get('eye')!r} has none (build an eye-aware food_seen first)")
    kw = _learner_kw(c)
    lr = kw.pop("lr", 3e-4)
    trace = kw.pop("trace", False)
    ent_coef = kw.pop("ent_coef", 0.1)
    param_resets = kw.pop("param_resets", None)
    c5 = {k: kw.pop(k) for k in ("batch_size", "tau", "learning_starts") if k in kw}
    buf = {k: kw.pop(k, None) for k in K1B_KEYS}
    if any(v is not None for v in buf.values()) and arm not in BOUNDED:
        raise rr.Refused(f"j24_chain: {arm} carries a bounded replay but is not a K1B arm")
    pb.assert_buffer_args(buf["replay_buffer"], buf["reservoir_size"])
    life_every = kw.pop("life_reset_every", None)
    critic = kw.pop("critic", None) if arm in E2B_ONLY + E3_ONLY + FILTERED else None
    opt = ({k: kw.pop(k) for k in ("optimizer", "weight_decay") if k in kw}
           if arm in R3S_ONLY else {})
    if (critic not in (None, "conv_s", "teacher", "ray_dec", "gate", "sparse")
            or (critic == "teacher") != (arm in E3_ONLY)
            or (critic in ("ray_dec", "gate", "sparse")) != (arm in FILTERED)):
        raise rr.Refused(f"j24_chain: critic {critic!r} is not carried")
    if life_every is not None and param_resets is not None:
        raise rr.Refused("j24_chain: life_reset_every and param_resets are two reset arms")
    if set(kw):                                  # J24 arms set none of these
        raise rr.Refused(f"j24_chain: learner options {sorted(kw)} are not carried")
    trace_every = pb.TRACE_EVERY if trace else pb.TRAIN_FREQ
    rr.chunk_rule(int(T), int(chunk), pb.TRAIN_FREQ, trace_every)
    pb._single_thread()
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
    from sbx import SAC
    world = pilot_world(arm, PILOT_RULE["food_floor_only"], PILOT_RULE["eye_frame"],
                        PILOT_RULE["motor_frame"], PILOT_RULE["native_substep"])
    src = next((d for d in (resume_from, carry_dir) if rr.carry_whole(d)), None)
    venv = VecNormalize(DummyVecEnv([lambda: rr.carried_lives_cls()(
                            world(seed), partial_path=partial_path)]),
                        norm_obs=True, norm_reward=False, clip_obs=10.0)
    mf = c.get("eye_blackout") is not None and arm not in L7_ONLY
    er = arm in ER_ONLY
    want = {"j24_arm": arm, "seed": int(seed), "T": int(T), "cfg": json.loads(json.dumps(c)),
            "chunk": int(chunk), "warmup": int(pb.WARMUP), "trace_every": int(pb.TRACE_EVERY)}
    if src is None:
        venv.seed(seed)
        model = pb.make_b(venv, seed, T, lr, use_sde=True, gamma=c["gamma"],
                          ent_coef=ent_coef, param_resets=param_resets, **c5,
                          **({} if critic is None else {"critic": critic}), **opt,
                          buffer_size=buf["buffer_size"],
                          **pb._replay_kw(buf["replay_buffer"], buf["reservoir_size"], seed))
        if arm in LF4_ONLY:
            from experiments.lf04b import adopt
            adopt(model, c.get("outcomes"), bool(c.get("noise_moved")))
        tr, meta = [], dict(want, wall_s=0.0, cpu_s=0.0, segments=[])
        mst = _mf_fresh(world, seed) if mf else None
        est = _er_fresh(T) if er else None
    else:
        algo = SAC
        if arm in FILTERED and "plain_sac" not in plant:   # plant: tests only
            from experiments.learned_eye import ALGO
            algo = ALGO[critic]
        if arm in LF4_ONLY and "plain_sac" not in plant:
            from experiments.lf04b import LivingSAC as algo
        model, tr, meta = rr._carry_load(src, venv, algo, want, plant=plant)
        if opt:
            _check_optimizer(model, opt, src)
        if int(model.num_timesteps) != meta["decisions"] or meta["decisions"] % chunk:
            raise rr.Refused(f"j24_chain: the carry at {src} does not sit on a chunk boundary")
        # P2's schedule grows as lives end: the carry's own record is the reference.
        want_resets = (meta.get("life_resets_at") if life_every is not None
                       else list(param_resets or []))
        if (list(getattr(model, "param_resets", None) or []) != want_resets
                or int(getattr(model, "reset_idx", 0)) != meta.get("param_resets_done", 0)):
            raise rr.Refused(f"j24_chain: the carry at {src} lost its reset schedule")
        if arm in BOUNDED:
            rb = model.replay_buffer
            if "drop_seen" in plant:             # tests only: a carry that forgot its count
                rb.n_seen = 0
            if "fresh_reservoir" in plant:       # tests only: a carry that lost the reservoir
                rb.reservoir.reset()
                rb.reservoir.pos = 0
                rb.reservoir.observations[:] = 0
                rb.reservoir.rewards[:] = 0
            _check_buffer(model, buf, meta["decisions"], src)
        if "reseed_noise" in plant:          # tests only: a carry that lost N's own stream
            import numpy as np
            e = model.env.envs[0]
            while not hasattr(e, "SEED_OFFSET"):
                e = e.env
            e.rng = np.random.default_rng(int(seed) + e.SEED_OFFSET)
        if "forget_mouth" in plant:          # tests only: a carry that lost the mouth's tables
            e = model.env.envs[0]
            while not hasattr(e, "YOKED"):
                e = e.env
            e.meal[:] = 0
            e.base[:] = 0
        if {"forget_ring", "reset_teacher_clock"} & set(plant):   # tests only: E3 carries
            e = model.env.envs[0]
            while not hasattr(e, "leaves_at"):
                e = e.env
            if "forget_ring" in plant:       # a carry that lost X's ring of past labels
                e.ring[:] = 0
            if "reset_teacher_clock" in plant:   # a carry whose teacher clock restarted
                e.t = 0
        mst = None
        if mf:
            import pickle
            if not (Path(src) / MF_FILE).is_file():
                raise rr.Refused(f"j24_chain: the carry at {src} has no {MF_FILE}")
            with open(Path(src) / MF_FILE, "rb") as f:
                mst = pickle.load(f)
        est = None
        if er:
            if not (Path(src) / ER_FILE).is_file():
                raise rr.Refused(f"j24_chain: the carry at {src} has no {ER_FILE}")
            est = json.loads((Path(src) / ER_FILE).read_text())
            if est.get("late_from") != int(T) // 2:
                raise rr.Refused(f"j24_chain: the carry at {src} counts late from "
                                 f"{est.get('late_from')}, not {int(T) // 2}")
    w = model.env.envs[0]
    if er and est["prev"] is not None and int(w.unwrapped._meals()) != est["prev"]:
        raise rr.Refused("j24_chain: the carried race counter does not match the carried world")
    w.partial_path = None if partial_path is None else Path(partial_path)
    if trace:
        w.trace_ref = tr
    watch = None
    if os.environ.get("JACK_WATCH"):         # the owner's window: small copies of the actor, reads only
        from experiments.watch_b import saver
        watch = saver(os.environ["JACK_WATCH"], arm, seed, T, model, venv)
    start, slowest, n = int(model.num_timesteps), 0.0, 0
    t_wall, t_cpu = time.time(), time.process_time()
    while model.num_timesteps < T:
        if max_chunks is not None and n >= max_chunks:
            break
        if deadline is not None and n > 0 and time.time() + CHUNK_MARGIN * slowest > deadline:
            break
        if deadline is not None and n == 0 and time.time() >= deadline:
            break
        t0 = time.time()
        cbs = ([pb._trace_callback(tr, pb.TRACE_EVERY)] if trace else []) + (
            [_mf_callback(model, venv, mst)] if mf else []) + (
            [_er_callback(model, est)] if er else []) + (
            [pb.life_resets_callback(life_every)] if life_every is not None else []) + (
            [watch] if watch is not None else [])
        model.learn(total_timesteps=int(chunk), progress_bar=False,
                    reset_num_timesteps=model.num_timesteps == 0,
                    **({"callback": cbs[0] if len(cbs) == 1 else cbs} if cbs else {}))
        slowest, n = max(slowest, time.time() - t0), n + 1
        if model.num_timesteps % chunk:
            raise RuntimeError(f"j24_chain: a chunk ended off its boundary at "
                               f"{model.num_timesteps}")
    wall = meta["wall_s"] + time.time() - t_wall
    cpu = meta["cpu_s"] + time.process_time() - t_cpu
    segs = meta["segments"] + [{"start": start, "end": int(model.num_timesteps),
                                "code_head": rr._code_head(),
                                "resumed_from": src and str(src)}]
    lives = list(w.lives)
    if model.num_timesteps < T:
        rr._carry_save(carry_dir, model, venv, tr,
                       dict(want, decisions=int(model.num_timesteps), wall_s=wall, cpu_s=cpu,
                            segments=segs,
                            **({} if param_resets is None else
                               {"param_resets_done": int(model.reset_idx)}),
                            **({} if life_every is None else
                               {"life_resets_at": [int(x) for x in model.param_resets],
                                "param_resets_done": int(model.reset_idx)})),
                       plant=plant)
        if mf:
            import pickle
            with open(Path(carry_dir) / (MF_FILE + ".tmp"), "wb") as f:
                pickle.dump(mst, f, protocol=pickle.HIGHEST_PROTOCOL)
            os.replace(Path(carry_dir) / (MF_FILE + ".tmp"), Path(carry_dir) / MF_FILE)
        if er:
            (Path(carry_dir) / (ER_FILE + ".tmp")).write_text(json.dumps(est))
            os.replace(Path(carry_dir) / (ER_FILE + ".tmp"), Path(carry_dir) / ER_FILE)
        return {"arm": "b", "pilot_arm": arm, "seed": int(seed), "T": int(T), "cut": True,
                "resumable": True, "decisions": int(model.num_timesteps),
                "lives": lives, "carry": carry_name(arm, seed), "wall_s": round(wall, 1),
                "segments": segs}
    if w.n > 0:
        lives.append(w._life_row({"ate_total": dict(w.env.w.drives.ate_total)},
                                 "unfinished"))
    # run_b's record, key for key (lr / gamma / ent_coef as run_b writes them) ...
    rec = {"arm": "b", "seed": seed, "T": int(T), "lr": lr,
           "decisions": int(model.num_timesteps), "wall_s": round(wall, 1),
           "cpu_s": round(cpu, 1),
           "decisions_per_s": round(model.num_timesteps / wall, 2),
           "decisions_per_cpu_s": round(model.num_timesteps / cpu, 2),
           "pink_draws": int(getattr(model.policy, "n_pink", 0)),
           **({} if c["gamma"] is None else {"gamma": float(model.gamma)}),
           "world": pb._world_stamp(w.env),
           **({"trace": tr, "trace_every": pb.TRACE_EVERY} if trace else {}),
           **({} if ent_coef == 0.1 else {"ent_coef_setting": str(ent_coef)}),
           **({} if param_resets is None else
              {"param_resets": [int(x) for x in param_resets],
               "param_resets_done": int(getattr(model, "reset_idx", 0))}),
           **{k: v for k, v in (("batch_size", model.batch_size), ("tau", model.tau),
                                ("learning_starts", model.learning_starts)) if k in c5},
           **({} if life_every is None else
              {"life_reset_every": int(life_every),
               "life_resets_at": [int(x) for x in model.param_resets],
               "param_resets_done": int(getattr(model, "reset_idx", 0))}),
           "lives": lives}
    # ... + what run_pilot_cell adds for a J24 arm
    rec["pilot_arm"] = arm
    rec["food_floor_only"] = bool(PILOT_RULE["food_floor_only"])
    rec["eye_frame"], rec["motor_frame"] = PILOT_RULE["eye_frame"], PILOT_RULE["motor_frame"]
    rec["eye"], rec["blind"] = c["eye"], bool(c.get("blind"))
    if c.get("eye_noise"):               # J53 e2b arm N only, as run_pilot_cell adds it
        rec["eye_noise"] = True
    if c.get("mouth_eye"):               # J53 e2c arms H / HY only, as run_pilot_cell adds it
        rec["mouth_eye"] = c["mouth_eye"]
    if c.get("teacher"):                 # E3 arms A / X only, as run_pilot_cell adds it
        rec["teacher"] = c["teacher"]
        if c.get("teacher_leaves_at") is not None:
            rec["teacher_leaves_at"] = c["teacher_leaves_at"]
    if c.get("shuffled"):
        rec["shuffled"] = True if c["shuffled"] is True else c["shuffled"]
    rec["paint"] = c["paint"]
    rec["segments"] = segs
    if arm in R2_ONLY + R3_ONLY + R3S_ONLY + E2B_ONLY + E2CM_ONLY + E3_ONLY + FILTERED + R4_ONLY + R4W_ONLY:   # as run_pilot_cell adds it
        rec["terminal_obs"] = c.get("terminal_obs")
    if opt:                              # R3S-P7 only, as run_b records them
        rec["optimizer"] = opt["optimizer"]
        rec["weight_decay"] = float(opt["weight_decay"])
    if critic is not None:               # E2B-S / E3 / E4 only, as run_b records it
        rec["critic"] = critic
    if arm in LF4_ONLY:
        from experiments.lf04b import net_mark
        rec["terminal_obs"] = c.get("terminal_obs")
        rec["outcomes"], rec["noise_moved"] = c.get("outcomes"), bool(c.get("noise_moved"))
        rec["net_marks"], rec["net_end"] = model.net_marks, net_mark(model)
    if arm in L7_ONLY:
        rec["terminal_obs"], rec["room"] = c["terminal_obs"], c["room"]
        rec["eye_blackout"] = c["eye_blackout"]
        if c.get("told"):
            rec["told"] = dict(w.env.told, arrow=c["told"])
    if arm in BOUNDED:                   # as run_b + run_pilot_cell add them
        rec["terminal_obs"] = c.get("terminal_obs")
        if buf["buffer_size"] is not None:
            rec["buffer_size"] = int(buf["buffer_size"])
        if buf["replay_buffer"] is not None:
            rec["replay_buffer"] = buf["replay_buffer"]
            rec["reservoir_size"] = int(buf["reservoir_size"])
            rec["reservoir_seen"] = int(model.replay_buffer.n_seen)
    if mf:
        rec["eye_blackout"] = c["eye_blackout"]
        rec["memfloor"] = _mf_record(mst, int(T))
    if er:
        u = w.unwrapped
        rec["terminal_obs"] = c.get("terminal_obs")
        rec["relocate_after_meal"] = bool(c.get("relocate_after_meal"))
        rec["hindsight"] = c.get("hindsight")
        rec["race"] = dict({k: v for k, v in est.items() if k != "prev"},
                           env_meals=int(u._meals()), env_relocations=int(u.relocations))
    return rec
