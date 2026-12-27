"""J24 (5): the kernel side of J24's three self-advancing chains (ORDERS J24 (5)).

"One seed's three cells a kernel, carry through `save_life`." This module is
the job a Kaggle CPU kernel runs for ONE seed: the three J24 arms as three
child processes (`j24_chain.run_cell_carried`), each saving its carry into the
kernel's output before the segment's wall and, in segment n > 0, resuming from
the ONE whole carry segment n-1 left (mounted under /kaggle/input). Shapes are
the forge's (`r1_run.run_parallel` / `job_body` / `find_carry`), reused where
they are not tied to a forge round.

The freeze guard: a job is built only for a pinned commit whose
`docs/research/prereg/eye_bins16.md` says `STATUS: FROZEN` — a learner seed
(941–943) never runs on a draft (ORDERS J24 (3): "Freeze BEFORE any learner
seed"). Smoke seeds never get a job either.

`kernel(seed, pin, segment)` submits one segment (Kaggle CPU), writes its
payload to OUT/segments, and assembles OUT/j24_s<seed>.json with the forge's
`r1_run.assemble` once nothing is left to carry or the last segment is home.
`chain(seeds, pin)` runs each seed's segments back to back in one session.
"""
from __future__ import annotations  # `X | None` on the 3.9 box venv (S35 b)
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from experiments import j24_chain as jc
from experiments.forge import r1_run as rr

REPO = Path(__file__).resolve().parent.parent
PREREG = "docs/research/prereg/eye_bins16.md"
STAMP = "**STATUS:"   # the line a variant's prereg must begin `<STAMP> FROZEN` with
SEEDS = (941, 942, 943)
SUMMARY = "j24_summary.json"
OUT = Path("/data/jack-logs/j24/chains")
ARMS = jc.J24_ONLY
TAG = "j24"          # round label + file prefix of segments/raw files

# J24 follow-up DRAFT (prereg/eye_bins16_k1.md, NOT frozen): the same chains
# for the K1 cells, under their OWN prereg (the freeze guard reads it), own
# folder and own labels. `set_variant("j24")` (the default) changes nothing.
VARIANTS = {
    "j24": {"prereg": PREREG, "arms": jc.J24_ONLY, "out": OUT, "tag": "j24",
            "timing": Path("/data/jack-logs/j24/timing_kernel.json")},
    "k1": {"prereg": "docs/research/prereg/eye_bins16_k1.md", "arms": jc.J24K1_ONLY,
           "out": Path("/data/jack-logs/j24k1/chains"), "tag": "j24k1",
           "timing": Path("/data/jack-logs/j24k1/timing_kernel.json")},
    # J32 DRAFT (prereg/pilot_b20.md): 25 cells (B20-bins16 on 2001-2020, its
    # blind twin on 2001-2005) packed 3 a kernel in order -> 9 kernel UNITS
    # (8 x 3 + 1 x 1). A unit id stands where a seed stands in j24/k1; files
    # are b20_s<unit>*. T = 1M (pilot_b2.B20_T).
    "b20": {"prereg": "docs/research/prereg/pilot_b20.md", "arms": jc.B20_ONLY,
            "out": Path("/data/jack-logs/pilot_b20/chains"), "tag": "b20",
            "timing": Path("/data/jack-logs/pilot_b20/timing_kernel.json")},
    # J34 DRAFT (prereg/memory_floor.md): MF-bins16 (J30's cell + eye_blackout)
    # on 2101-2103, 500k, DarkScorer + keep-heading shadow in the carry.
    "memfloor": {"prereg": "docs/research/prereg/memory_floor.md", "arms": jc.MF_ONLY,
                 "out": Path("/data/jack-logs/memory_floor/chains"), "tag": "mf",
                 "timing": Path("/data/jack-logs/memory_floor/timing_kernel.json")},
    # J38 DRAFT (prereg/eye_race.md, NOT frozen): 55 cells (H-bins16 + C-hind on
    # 3201-3220, T-randlit / T-noext / F-blind on 3201-3205) packed 3 a kernel
    # (er_pack: a pair + a twin, then pairs) -> 19 UNITS; 500k (pilot_b2.ER_T). `export` writes the
    # reader's cell files er_<arm>_s<seed>.json into OUT/cells.
    "race": {"prereg": "docs/research/prereg/eye_race.md", "arms": jc.ER_ONLY,
             "out": Path("/data/jack-logs/j38/race/chains"), "tag": "er",
             "timing": Path("/data/jack-logs/j38/race/timing_kernel.json")},
    # J38 OPEN 5 DRAFT (prereg/eye_spread_probe.md): the race's holder H-bins16 on
    # 3291-3295 + F-blind on 3291 (ersp_pack, 2 units of 3), 500k, own folder.
    # Same arms/world as "race"; seeds disjoint from the race's, so no peek.
    "spread": {"prereg": "docs/research/prereg/eye_spread_probe.md", "arms": jc.ER_ONLY,
               "out": Path("/data/jack-logs/j38/spread/chains"), "tag": "ersp",
               "timing": Path("/data/jack-logs/j38/race/timing_kernel.json")},
    # J31 (2) DRAFT (prereg/stage2_a_vs_b.md, NOT frozen; ruling 168): stage 2's
    # B arm S2-B on 3001-3021 + floor S2-F-blind on 3001-3005 (s2_pack, 9 units), 1M.
    # `export` writes stage2_read's cell files s2_<B|F-blind>_s<seed>.json. The rule's prereg has
    # no `**STATUS: FROZEN` line until a sitting writes one, so every job refuses.
    # S10 (freeze sheet: "one < 1 kernel-h timing unit on the freeze day"): the
    # timing kernel times a UNIT's shape — 3 S2-B cells a kernel, dark-eye shadow
    # on (never run 3 a kernel) — on timing seeds 951-953 (no race seed), into
    # its OWN file. Before 12-06 it timed ARMS x 951 (S2-B + F-blind, 2 cells)
    # into J32's pilot_b20 path, shared with b20 and r2.
    "stage2": {"prereg": "docs/research/prereg/stage2_a_vs_b.md", "arms": jc.S2_ONLY,
               "out": Path("/data/jack-logs/stage2/chains"), "tag": "s2",
               "timing": Path("/data/jack-logs/stage2/timing_kernel.json"),
               "timing_cells": (("S2-B", 951), ("S2-B", 952), ("S2-B", 953))},
    # J63 DRAFT (prereg/stage2_race_h.md, ruling 242 (i)): the race on eye H, B's side —
    # S2H-B on 3001-3021 + S2H-F-blind on 3001-3005 (s2h_pack = s2_pack's shape, 9 units), 1M,
    # S2's late_from 500k. Its own stamp line: A's arm stays an open section of the same file,
    # so the file's first STATUS line is not B's; every job refuses until `**STATUS-B: FROZEN`.
    # Timing: one unit's shape (3 S2H-B cells) on timing seeds 954-956 (no race seed).
    "stage2h": {"prereg": "docs/research/prereg/stage2_race_h.md", "arms": jc.S2H_ONLY,
                "out": Path("/data/jack-logs/stage2h/chains"), "tag": "s2h",
                "timing": Path("/data/jack-logs/stage2h/timing_kernel.json"),
                "timing_cells": (("S2H-B", 954), ("S2H-B", 955), ("S2H-B", 956)),
                "stamp": "**STATUS-B:"},
    # J31 (2) DRAFT (same prereg; ruling 168): stage 2's memory arm S2-Bmem on S2-B's
    # own seeds 3001-3021 at S2-B's 1M (s2m_pack, 3 a unit -> 7 units), own folder.
    # Its SIZE is OPEN S17 (GPU / ratio / n / life): this variant is the draft's
    # terms as written, and every job refuses until a sitting stamps the rule.
    "stage2mem": {"prereg": "docs/research/prereg/stage2_a_vs_b.md", "arms": ("S2-Bmem",),
                  "out": Path("/data/jack-logs/stage2mem/chains"), "tag": "s2m",
                  "timing": Path("/data/jack-logs/j31/memtime/timing_kernel.json"),
                  # J45 / ruling 188: the timing kernel times a B-mem UNIT's shape —
                  # 3 S2-Bmem cells in one kernel — on timing seeds 961-963 (no race
                  # seed). `timing` is not a race job: it needs no STATUS-BMEM stamp.
                  "timing_cells": (("S2-Bmem", 961), ("S2-Bmem", 962), ("S2-Bmem", 963)),
                  # ruling 185/188 (12-06): the shared prereg's `**STATUS: FROZEN` line
                  # stamps B's arms ONLY; B-mem needs its own stamp line.
                  "stamp": "**STATUS-BMEM:",
                  # J48 / ruling 198: a 3-cell B-mem unit at 10.0-10.4 dec/s needs
                  # 27.8-37.0 kernel-h = 4-5 sessions; r1_run's 3 would cut it.
                  "max_segments": 6},
    # J43 forge r2 DRAFT (experiments/forge/drafts/r2_spec.json): rung S's 30 cells
    # (pilot_b2.r2_cells: 5 arms x 1451-1455 + the lr-0 twin on 1451-1455, seed-
    # major, every unit mixed) 3 a kernel -> 10 UNITS, 300k. The "prereg" is the
    # round's spec in rounds/r2/ — it does not exist there until the freeze moves
    # it (forge: the commit IS the freeze) and its status must begin "FROZEN",
    # so every job refuses before then.
    # J49 E2 DRAFT (prereg/e2_unlabelled_eye.md): E2-B + its blind twin E2-F-blind
    # on seeds 3101-3103, one seed + its twin a unit (3 units), 1M, max_segments 4.
    # Timing (rulings 86, 99): one unit's shape on timing seed 971 (no probe seed).
    # Every job refuses until the prereg's STATUS line reads FROZEN.
    "e2": {"prereg": "docs/research/prereg/e2_unlabelled_eye.md", "arms": jc.E2_ONLY,
           "out": Path("/data/jack-logs/e2/chains"), "tag": "e2",
           "timing": Path("/data/jack-logs/e2/timing_kernel.json"),
           "timing_cells": (("E2-B", 971), ("E2-F-blind", 971)),
           "max_segments": 4},
    # J53 DRAFT (prereg/e2b_why_blind.md, NOT frozen): Z / N / NB / S on seeds
    # 3101-3103, one seed's four cells a unit, 300k. Timing first (the shape is
    # new: 4 cells, 1194 wide, a conv critic): the four arms on timing seed 972
    # (no prereg seed), into its OWN file. Every job refuses until STATUS: FROZEN.
    "e2b": {"prereg": "docs/research/prereg/e2b_why_blind.md", "arms": jc.E2B_ONLY,
            "out": Path("/data/jack-logs/e2b/chains"), "tag": "e2b",
            "timing": Path("/data/jack-logs/e2b/timing_kernel.json"),
            "timing_cells": tuple((a, 972) for a in jc.E2B_ONLY),
            # S is the slow cell: box 3.95 dec/s (b063aff5) x Kaggle 0.78 -> 20k in
            # ~1.8 h before 4-cell contention; the default 1 h / 3 h would cut it.
            "timing_est_h": 2.5, "timing_timeout_s": 6 * 3600,
            # Ruling 217: ONE Kaggle-T4 probe (<= 1 T4-h) of S and Z on the same timing
            # seed, its OWN file; e2b goes to GPU only by the switch rule in ORDERS J53.
            "gpu_timing_cells": (("E2B-S", 972), ("E2B-Z", 972)),
            "gpu_timing": Path("/data/jack-logs/e2b/timing_kernel_gpu.json"),
            # 12-15 the switch FIRED (probe jack-ladder-1797302291: S 45.58, Z 50.35 dec/s;
            # 3 kernels 5.8 T4-h, 11.3 with every rate halved): the race venue is the
            # VARIANT's, never a flag — one venue for every arm of every seed (217 (e)).
            "venue": "kaggle-gpu", "est_hours": 3.8,
            "max_segments": 2},
    # J53 ruling 216, FROZEN 12-15 08:45 (prereg/e2c_mouth_eye.md): LAB's MouthEye family —
    # H / HY / its own Z on e2b's seeds 3101-3103, one seed's three cells a unit, 300k.
    # Timing on seed 973 (no prereg seed), its OWN file. Seated only after e2b's units.
    "e2c": {"prereg": "docs/research/prereg/e2c_mouth_eye.md", "arms": jc.E2CM_ONLY,
            "out": Path("/data/jack-logs/e2c/chains"), "tag": "e2c",
            "timing": Path("/data/jack-logs/e2c/timing_kernel.json"),
            "timing_cells": tuple((a, 973) for a in jc.E2CM_ONLY),
            # Ruling 220: ONE Kaggle-T4 probe (<= 1 T4-h, NO retry) of Z / H / HY as the
            # three cells of one kernel, timing seed 973, its OWN file. The race venue
            # stays CPU (no "venue" key) unless the switch rule in ORDERS J53 fires.
            "gpu_timing_cells": tuple((a, 973) for a in jc.E2CM_ONLY),
            "gpu_timing": Path("/data/jack-logs/e2c/timing_kernel_gpu.json"),
            # CPU timing 12-15 (jack-cpu-1797322820): Z binds at 22.82 dec/s -> 300k ~3.65 h,
            # one segment with 2x headroom; cap 2 = one carry for a slow host.
            "max_segments": 2},
    # J65 (prereg/h_1m.md): e2c's Z and H at 1M on 3201-3205, one seed's pair a unit -> 5
    # units. Rate priced from e2c / E3's kernels; the NEW thing is a ~12 GB carry, probed by
    # experiments.h1m_carry_probe on seed 975 before a unit is seated. Cap 4: a slow host
    # (Z 10.5 dec/s, e2c s3102) needs 26.5 h.
    "h1m": {"prereg": "docs/research/prereg/h_1m.md", "arms": jc.H1M_ONLY,
            "out": Path("/data/jack-logs/h1m/chains"), "tag": "h1m",
            "timing": Path("/data/jack-logs/h1m/timing_kernel.json"),
            "timing_cells": tuple((a, 975) for a in jc.H1M_ONLY),
            "max_segments": 4},
    # J66 LF.04b (prereg/lf04b_living_teaches_b.md): the pilot (A / B / N on 4600, one unit, sets the margin) and the
    # claim (4601-4603, five arms, 15 cells). The claim has its OWN stamp: it stays shut until the pilot's margin is on the
    # page. L / B / S of a seed share a kernel (their nets are compared), A / N fill the other two. Shape and price: r3's.
    "lf4p": {"prereg": "docs/research/prereg/lf04b_living_teaches_b.md", "arms": ("LF4-A", "LF4-B", "LF4-N"),
             "out": Path("/data/jack-logs/lf04b/chains"), "tag": "lf4p",
             "timing": Path("/data/jack-logs/lf04b/timing_kernel.json"), "max_segments": 4},
    "lf4": {"prereg": "docs/research/prereg/lf04b_living_teaches_b.md", "arms": jc.LF4_ONLY, "stamp": "**STATUS-CLAIM:",
            "out": Path("/data/jack-logs/lf04b/chains"), "tag": "lf4",
            "timing": Path("/data/jack-logs/lf04b/timing_kernel.json"), "max_segments": 4},
    # E4 part (b) DRAFT (prereg/e4_learned_eye.md; J61, ruling 254): the learned filters D / G /
    # A and their noise twins on e2c's seeds 3101-3103, 300k, three cells a unit (seed-major) ->
    # 6 units. The file's own STATUS lines are the whole
    # draft's and part (a)'s, so this race has its own stamp and refuses until it reads FROZEN.
    # Timing on seed 976 (no prereg seed), one kernel, its OWN file.
    "e4b": {"prereg": "docs/research/prereg/e4_learned_eye.md", "arms": jc.E4_ONLY,
            "stamp": "**STATUS-B:",
            "out": Path("/data/jack-logs/e4/b/chains"), "tag": "e4b",
            "timing": Path("/data/jack-logs/e4/b/timing_kernel.json"),
            "timing_cells": (("E4-D", 976), ("E4-G", 976), ("E4-A", 976))},
    # E3 DRAFT (prereg/e3_teacher_labels.md, ruling 227, NOT frozen): E3-A / E3-X on e2c's
    # seeds 3101-3103, one seed's two cells a unit. Timing (ruling 227 (3)): both arms on
    # timing seed 974 (no prereg seed), its OWN file. E3-A's cell is 300k + the 60k tail and
    # E3-X's 300k: per-arm T (ARM_T, 12-15 22:40) reaches the kernel as {arm: T} (a timing
    # cell is 20k for both, unaffected). Every job refuses until FROZEN.
    "e3": {"prereg": "docs/research/prereg/e3_teacher_labels.md", "arms": jc.E3_ONLY,
           "out": Path("/data/jack-logs/e3/chains"), "tag": "e3",
           "timing": Path("/data/jack-logs/e3/timing_kernel.json"),
           "timing_cells": tuple((a, 974) for a in jc.E3_ONLY),
           "max_segments": 2},
    # J55 FROZEN 12-15 10:09 (prereg/k1_bounded_buffer.md): K1B-W / F / R on seeds
    # 3301-3303, one seed's three cells a unit, + the lr-0 twin (3301) its own unit, 1M.
    # Timing (prereg item 4; the reservoir is a new shape): W / F / R on 3391 / 3392 /
    # 3393 (no prereg seed), its OWN file. Cap 4: 1M at S10's 17.8 dec/s is ~15.6 h
    # of a 3-cell kernel, which 3 segments hold only if none is cut short; the
    # timing cell + the freeze set the final cap. Every job refuses until FROZEN.
    "k1b": {"prereg": "docs/research/prereg/k1_bounded_buffer.md", "arms": jc.K1B_ONLY,
            "out": Path("/data/jack-logs/k1b/chains"), "tag": "k1b",
            "timing": Path("/data/jack-logs/k1b/timing_kernel.json"),
            "timing_cells": (("K1B-W", 3391), ("K1B-F", 3392), ("K1B-R", 3393)),
            # CPU timing 12-15 (jack-cpu-1797326588): W binds at 19.69 dec/s -> 1M ~14.1 h,
            # two 7.5-h segments; cap 4 = 2x slack for a slow host or a cut segment.
            "max_segments": 4},
    "r2": {"prereg": "experiments/forge/rounds/r2/spec.json", "arms": jc.R2_ONLY,
           "out": Path("/data/jack-logs/forge/r2/chains"), "tag": "r2",
           "timing": Path("/data/jack-logs/pilot_b20/timing_kernel.json")},
    # J52 forge r3 DRAFT (experiments/forge/drafts/r3_spec.json): rung M's 50 cells
    # (pilot_b2.r3_cells: 4 arms x 1461-1470 + the lr-0 twin on every seed, seed-
    # major, every unit mixed) 3 a kernel -> 17 UNITS (the last holds 2), 1M. The
    # "prereg" is rounds/r3/spec.json — absent until the freeze moves it there, and
    # its status must begin "FROZEN", so every job refuses before then. Price source
    # is J32's 1M units (no timing kernel owed); its own timing file all the same,
    # never J32's. Cap 4: J32's 1M 3-cell units took 2-3 of r1_run's 3 kernels
    # (8.45-14.88 h at SEG_WALL_S 7.5 h), so one slow host would lose a run at 3.
    "r3": {"prereg": "experiments/forge/rounds/r3/spec.json", "arms": jc.R3_ONLY,
           "out": Path("/data/jack-logs/forge/r3/chains"), "tag": "r3",
           "timing": Path("/data/jack-logs/forge/r3/timing_kernel.json"),
           "max_segments": 4},
    # J52 r3's rung-S SIDE line (draft side_S.P7): R3S-P7 on 1451-1455 at 300k, 3 + 2
    # cells -> 2 UNITS, r2's chain shape (r2's units took 2.66-4.56 h: one 7.5-h
    # segment each, r1_run's default cap). Same freeze guard as r3 (the side line is
    # frozen WITH the round); its OWN folder, never r3's M chains nor r2's rows.
    "r3s": {"prereg": "experiments/forge/rounds/r3/spec.json", "arms": jc.R3S_ONLY,
            "out": Path("/data/jack-logs/forge/r3/side_S/chains"), "tag": "r3s",
            "timing": Path("/data/jack-logs/forge/r3/side_S/timing_kernel.json")},
    # J64 forge r4 (rounds/r4/spec.json, ruling 264): rung S's 50 cells (pilot_b2.r4_cells: 4 arms + the lr-0 twin on 1471-1480)
    # three a unit -> 17 units (the last holds 2), 500k. No timing kernel owed: r3's and k1b's 1M units, halved, are 6-10 h, so a
    # unit may take a second segment (SEG_WALL_S 7.5 h); r1_run's cap of 3 stands.
    "r4": {"prereg": "experiments/forge/rounds/r4/spec.json", "arms": jc.R4_ONLY,
           "out": Path("/data/jack-logs/forge/r4/chains"), "tag": "r4",
           "timing": Path("/data/jack-logs/forge/r4/timing_kernel.json")},
    # J64's rerun (spec "rerun"): rung S's one climber, P6, and B+K1 on 1481-1500 at 500k, 40 cells three a unit -> 14 units.
    "r4r": {"prereg": "experiments/forge/rounds/r4/spec.json", "arms": ("R4-BK1", "R4-P6"),
            "out": Path("/data/jack-logs/forge/r4/rerun/chains"), "tag": "r4r",
            "timing": Path("/data/jack-logs/forge/r4/timing_kernel.json")},
    # J64 beside round 4 (prereg/r4w_forget_or_mix.md; ruling 271): W50 on the round's own ten seeds, 500k, three a unit -> 4 units.
    "r4w": {"prereg": "docs/research/prereg/r4w_forget_or_mix.md", "arms": jc.R4W_ONLY,
            "out": Path("/data/jack-logs/forge/r4/w50/chains"), "tag": "r4w",
            "timing": Path("/data/jack-logs/forge/r4/timing_kernel.json")},
    # J61's repeat of E4-D (prereg/e4_d_repeat.md): D, its noise twin, a fresh blind row and eye H on 3111-3115, 300k, a seed's four
    # cells in one kernel on one Kaggle T4 (e2b's shape) -> 5 units, one serial chain. Timing on seed 977, its own file.
    "e4r": {"prereg": "docs/research/prereg/e4_d_repeat.md", "arms": jc.E4R_ARMS,
            "out": Path("/data/jack-logs/e4/r/chains"), "tag": "e4r",
            "timing": Path("/data/jack-logs/e4/r/timing_kernel.json"),
            "timing_cells": tuple((a, 977) for a in jc.E4R_ARMS),
            "gpu_timing_cells": tuple((a, 977) for a in jc.E4R_ARMS),
            "gpu_timing": Path("/data/jack-logs/e4/r/timing_kernel_gpu.json"),
            "venue": "kaggle-gpu", "est_hours": 3.9, "max_segments": 2},
    # L7's cleaner pair (prereg/l7_places.md): plain, told, wrongly told on 5221-5230, 300k, two seeds' six
    # cells in one kernel on one Kaggle T4 -> 5 units, one serial chain (scripts/t4_fly.sh).
    "l7r": {"prereg": "docs/research/prereg/l7_places.md", "arms": jc.L7R_ARMS,
            "out": Path("/data/jack-logs/j68/l7r/chains"), "tag": "l7r",
            "timing": Path("/data/jack-logs/j68/l7r/timing_kernel.json"),
            "timing_cells": tuple((a, 978) for a in jc.L7R_ARMS),
            "gpu_timing_cells": tuple((a, s) for s in (978, 979) for a in jc.L7R_ARMS),
            "gpu_timing": Path("/data/jack-logs/j68/l7r/timing_kernel_gpu.json"),
            "venue": "kaggle-gpu", "est_hours": 2.8, "max_segments": 2},
    # J61's 1M page (prereg/e4_d_1m.md, DRAFT): D on ten seeds, H on the fresh five, 1M, Kaggle CPU -> 10 units, ONE D a kernel:
    # its replay is as wide as Z's (9.6 GB), and two would pass the 19 GB a cut may weigh (h1m_carry_probe).
    "e41m": {"prereg": "docs/research/prereg/e4_d_1m.md", "arms": ("E41M-D", "H1M-H"),
             "out": Path("/data/jack-logs/e4/1m/chains"), "tag": "e41m",
             "timing": Path("/data/jack-logs/e4/1m/timing_kernel.json"),
             "timing_cells": (("E41M-D", 980), ("H1M-H", 980)), "max_segments": 5},
    # J72 (prereg/l7_machine.md, ruling 289): plain L7-B again, 300k, Kaggle CPU, ten cells -> 4 units. The page is checked at --pin;
    # the kernel runs l7r's own commit (`code_pin`), whose own page is the file its hash check reads.
    "l7m": {"prereg": "docs/research/prereg/l7_machine.md", "arms": ("L7-B",),
            "out": Path("/data/jack-logs/j72/chains"), "tag": "l7m",
            "timing": Path("/data/jack-logs/j72/timing_kernel.json"), "est_hours": 4.5,
            "code_pin": "12211a68ad905056b86d5c4fabd7dfb8a916d568", "code_page": "docs/research/prereg/l7_places.md"},
}


def r2_pack() -> dict:
    """{unit: [(arm, seed), ...]} — pilot_b2.r2_cells() three a unit -> 10 units."""
    from experiments.pilot_b2 import r2_cells
    flat = r2_cells()
    return {i // 3 + 1: flat[i:i + 3] for i in range(0, len(flat), 3)}


def r4_pack() -> dict:
    """{unit: [(arm, seed), ...]} — pilot_b2.r4_cells() three a unit -> 17 units (16 x 3 + 1 x 2)."""
    from experiments.pilot_b2 import r4_cells
    flat = r4_cells()
    return {i // 3 + 1: flat[i:i + 3] for i in range(0, len(flat), 3)}


def r4r_pack() -> dict:
    """{unit: [(arm, seed), ...]} — the spec's rerun seeds, seed-major, three a unit -> 14 units (13 x 3 + 1)."""
    from experiments.pilot_b2 import R4_RERUN_SEEDS
    flat = [(a, s) for s in R4_RERUN_SEEDS for a in ("R4-BK1", "R4-P6")]
    return {i // 3 + 1: flat[i:i + 3] for i in range(0, len(flat), 3)}


def r4w_pack() -> dict:
    """{unit: [("R4-W50", seed), ...]} — round 4's ten seeds, three a unit -> 4 units (3 x 3 + 1)."""
    from experiments.pilot_b2 import R4_SEEDS
    return {i // 3 + 1: [(a, s) for a in jc.R4W_ONLY for s in R4_SEEDS[i:i + 3]] for i in range(0, len(R4_SEEDS), 3)}


def e4r_pack() -> dict:
    """{unit: [(arm, seed), ...]} — seed 3111+i's four cells, a unit -> 5 units."""
    from experiments.pilot_b2 import E4R_SEEDS
    return {i + 1: [(a, s) for a in jc.E4R_ARMS] for i, s in enumerate(E4R_SEEDS)}


def e41m_pack() -> dict:
    """{unit: [(arm, seed), ...]} — units 1-5 = D and H on a fresh seed, units 6-10 = D alone on a home seed of h_1m.md."""
    from experiments.pilot_b2 import E41M_FRESH, H1M_SEEDS
    units = [[("E41M-D", s), ("H1M-H", s)] for s in E41M_FRESH] + [[("E41M-D", s)] for s in H1M_SEEDS]
    return {i + 1: u for i, u in enumerate(units)}


def l7r_pack() -> dict:
    """{unit: [(arm, seed), ...]} — two seeds' six cells, a unit -> 5 units (a seed's three stay together)."""
    from experiments.pilot_b2 import L7R_SEEDS
    return {i // 2 + 1: [(a, s) for s in L7R_SEEDS[i:i + 2] for a in jc.L7R_ARMS] for i in range(0, len(L7R_SEEDS), 2)}


def l7m_pack() -> dict:
    """{unit: [("L7-B", seed), ...]} — old (5201-5205) and new (5221-5225) seeds mixed in every kernel -> 4 units."""
    from experiments.l7_machine import UNITS
    return {i + 1: [("L7-B", s) for s in u] for i, u in enumerate(UNITS)}


def r3_pack() -> dict:
    """{unit: [(arm, seed), ...]} — pilot_b2.r3_cells() three a unit -> 17 units (16 x 3 + 1 x 2)."""
    from experiments.pilot_b2 import r3_cells
    flat = r3_cells()
    return {i // 3 + 1: flat[i:i + 3] for i in range(0, len(flat), 3)}


def r3s_pack() -> dict:
    """{unit: [(arm, seed), ...]} — pilot_b2.r3s_cells() three a unit -> 2 units (3 + 2)."""
    from experiments.pilot_b2 import r3s_cells
    flat = r3s_cells()
    return {i // 3 + 1: flat[i:i + 3] for i in range(0, len(flat), 3)}


def b20_pack() -> dict:
    """{unit: [(arm, seed), ...]} — sighted 2001-2020 then blind 2001-2005, 3 a unit."""
    from experiments.pilot_b2 import B20_BLIND_SEEDS, B20_SEEDS
    flat = ([("B20-bins16", s) for s in B20_SEEDS]
            + [("B20-bins16-blind", s) for s in B20_BLIND_SEEDS])
    return {i // 3 + 1: flat[i:i + 3] for i in range(0, len(flat), 3)}


def er_pack() -> dict:
    """{unit: [(arm, seed), ...]} — 19 units for 55 cells. Units 1-15: the pair
    (H-bins16, C-hind) of seed 3201+i plus ONE twin/floor cell (T-randlit,
    T-noext, F-blind on 3201, then 3202, ...); then the pairs of 3216-3220 three
    a unit in order. 18 of 20 pairs share a kernel (same machine, same load);
    every arm meets the same 3-cell kernels."""
    from experiments.pilot_b2 import ER_SEEDS, ER_TWIN_SEEDS
    twins = [(a, s) for s in ER_TWIN_SEEDS for a in ("T-randlit", "T-noext", "F-blind")]
    pairs = [[("H-bins16", s), ("C-hind", s)] for s in ER_SEEDS]
    units = [pairs[i] + [twins[i]] for i in range(len(twins))]
    rest = [c for p in pairs[len(twins):] for c in p]
    units += [rest[i:i + 3] for i in range(0, len(rest), 3)]
    return {i + 1: u for i, u in enumerate(units)}


def ersp_pack() -> dict:
    """{unit: [(arm, seed), ...]} — holder on 3291-3295 then the blind floor on
    3291, three a unit in order -> 2 units."""
    from experiments.pilot_b2 import ERSP_FLOOR_SEEDS, ERSP_SEEDS
    flat = ([("H-bins16", s) for s in ERSP_SEEDS]
            + [("F-blind", s) for s in ERSP_FLOOR_SEEDS])
    return {i // 3 + 1: flat[i:i + 3] for i in range(0, len(flat), 3)}


def s2_pack() -> dict:
    """{unit: [(arm, seed), ...]} — stage 2's B arm on 3001-3021 then its blind
    floor S2-F-blind on 3001-3005 (OPEN S20's default), 3 a unit -> 9 units
    (8 x 3 + 1 x 2). The floor rides AFTER every B run, as J32's twins did."""
    from experiments.pilot_b2 import S2_FLOOR_SEEDS, S2_SEEDS
    flat = ([("S2-B", s) for s in S2_SEEDS]
            + [("S2-F-blind", s) for s in S2_FLOOR_SEEDS])
    return {i // 3 + 1: flat[i:i + 3] for i in range(0, len(flat), 3)}


def s2h_pack() -> dict:
    """{unit: [(arm, seed), ...]} — J63 race on H: s2_pack's units and seeds exactly, each S2
    arm replaced by its H twin (S2-B -> S2H-B, S2-F-blind -> S2H-F-blind), so unit u on H pairs
    with stage 2's unit u by seed."""
    swap = {"S2-B": "S2H-B", "S2-F-blind": "S2H-F-blind"}
    return {u: [(swap[a], s) for a, s in cells] for u, cells in s2_pack().items()}


def e2_pack() -> dict:
    """{unit: [(arm, seed), ...]} — J49 E2: seed 3101+i and its blind twin, a unit -> 3 units."""
    from experiments.pilot_b2 import E2_SEEDS
    return {i + 1: [("E2-B", s), ("E2-F-blind", s)] for i, s in enumerate(E2_SEEDS)}


def e2b_pack() -> dict:
    """{unit: [(arm, seed), ...]} — J53 e2b (DRAFT): seed 3101+i's Z / N / NB / S, a unit -> 3
    units, paired with E2's lives by seed. T 300k is the draft's (E2B_T below)."""
    from experiments.pilot_b2 import E2_SEEDS
    return {i + 1: [(a, s) for a in jc.E2B_ONLY] for i, s in enumerate(E2_SEEDS)}


E2B_T = 300_000   # prereg/e2b_why_blind.md "Seeds, size" (DRAFT)


def k1b_pack() -> dict:
    """{unit: [(arm, seed), ...]} — J55 k1b (DRAFT): seed 3301+i's W / F / R, a unit -> 3
    units, then the lr-0 twin on 3301 alone (unit 4). T 1M (pilot_b2.K1B_T)."""
    from experiments.pilot_b2 import K1B_SEEDS, K1B_TWIN_SEEDS
    units = [[("K1B-W", s), ("K1B-F", s), ("K1B-R", s)] for s in K1B_SEEDS]
    units += [[("K1B-W-lr0", s)] for s in K1B_TWIN_SEEDS]
    return {i + 1: u for i, u in enumerate(units)}


def e2c_pack() -> dict:
    """{unit: [(arm, seed), ...]} — J53 e2c (DRAFT, ruling 216): seed 3101+i's Z / H / HY, a
    unit -> 3 units, paired with E2's and e2b's lives by seed. T 300k = e2b's."""
    from experiments.pilot_b2 import E2_SEEDS
    return {i + 1: [(a, s) for a in jc.E2CM_ONLY] for i, s in enumerate(E2_SEEDS)}


def h1m_pack() -> dict:
    """{unit: [(arm, seed), ...]} — J65: seed 3201+i's Z / H, a unit -> 5 units."""
    from experiments.pilot_b2 import H1M_SEEDS
    return {i + 1: [(a, s) for a in jc.H1M_ONLY] for i, s in enumerate(H1M_SEEDS)}


def lf4_pack() -> dict:
    """{unit: [(arm, seed), ...]} — J66 LF.04b's claim: units 1-3 = a seed's L / B / S, units 4-5 = the A / N cells."""
    from experiments.pilot_b2 import LF4_SEEDS
    units = [[(a, s) for a in ("LF4-L", "LF4-B", "LF4-S")] for s in LF4_SEEDS]
    rest = [(a, s) for s in LF4_SEEDS for a in ("LF4-A", "LF4-N")]
    return {i + 1: u for i, u in enumerate(units + [rest[:3], rest[3:]])}


def e3_pack() -> dict:
    """{unit: [(arm, seed), ...]} — E3 (ruling 228): units 1-5 = seed 3101+i's E3-A / E3-X;
    units 6-7 = E3's OWN comparison rows on 3104 / 3105 (E2CM-Z / H / HY at e2c's frozen
    settings). 3101-3103 pair with e2c's rows by seed (not re-run)."""
    from experiments.pilot_b2 import E3_SEEDS, E3_CMP_SEEDS
    units = [[(a, s) for a in jc.E3_ONLY] for s in E3_SEEDS]
    units += [[(a, s) for a in jc.E2CM_ONLY] for s in E3_CMP_SEEDS]
    return {i + 1: u for i, u in enumerate(units)}


def e4b_pack() -> dict:
    """{unit: [(arm, seed), ...]} — E4 (b): seed 3101+i's D / D-N / G / G-N / A / A-N, seed-major,
    three a unit -> 6 units. Paired with e2b's and e2c's rows by seed (not re-run)."""
    from experiments.pilot_b2 import E2_SEEDS
    flat = [(a, s) for s in E2_SEEDS for a in jc.E4_ONLY]
    return {i // 3 + 1: flat[i:i + 3] for i in range(0, len(flat), 3)}


def s2m_pack() -> dict:
    """{unit: [(arm, seed), ...]} — B-mem on S2-B's seeds 3001-3021 in order, 3 a
    unit -> 7 units. Same seeds as B, so B vs B-mem is paired by world seed."""
    from experiments.pilot_b2 import S2_SEEDS
    flat = [("S2-Bmem", s) for s in S2_SEEDS]
    return {i // 3 + 1: flat[i:i + 3] for i in range(0, len(flat), 3)}


# Tags whose cells use stage2_read's contract (jc.s2_cell): stage 2's arms and
# J49's E2 (same late-meals reader, seed + blind twin). Everything else: er_cell.
S2_TAGS = ("s2", "s2m", "e2", "e2b", "e2c", "e3", "s2h", "h1m", "e4b", "e4r", "l7r", "l7m", "lf4", "lf4p")   # s2h (J63): S2's 500k; e2b/e2c/e3: s2 contract, late >= 150k (jc.E2B_LATE_FROM)
# e3 added 12-16 (J57, before its freeze): E3 records carry `lives`, not `race`, so under
# er_cell `_whole` read EVERY E3 cell not whole and a chain would carry a finished unit.
PACK = None          # {unit: cells} for a packed variant; None = one seed's ARMS a kernel
# The eye race's rule line 1: a cell not home whole "after one relaunch from its
# last whole carry" VOIDs the race. 12-05: unit 10 lost H-bins16_s3210 and
# T-randlit_s3204 at 0 decisions (parallel cells raced to build the native .so;
# fixed in native_substep.build) -> no carry, so ONE relaunch from scratch as
# unit 110, on a pin holding the fix. {relaunch unit: (base unit, cells)}.
ER_RELAUNCH = {110: (10, (("H-bins16", 3210), ("T-randlit", 3204)))}
# Stage 2 (J31): prereg "one relaunch a unit; a seed not whole after it is VOID
# by name". Empty until a cell lands not whole; its entry names the cells.
S2_RELAUNCH = {}
RELAUNCH = {}        # the variant's ER_RELAUNCH / S2_RELAUNCH; never in SEEDS (no default chain runs one)
# Ruling 208 (12-14): B-mem units 1-3 ran segment 0 at RESUME_FROM_PIN, then every
# segment-1 cell died LOADING its carry (KeyError 'obj2': drives.RESPAWN_S is module
# state, not pickled; fixed RESUME_MIN_PIN). Each unit resumes segment 1 from its
# OWN seg-0 carry on a pushed pin holding the fix — the one place a run's pin may
# move, checked against the seg-0 receipt (seed, decisions) before any cell runs.
# The dead segment-1 records were moved unread to segments/dead_seg1_61c69a41/.
# {unit: provisional}: units 1/2 are PROVISIONAL — flown, never exported or read
# until a sitting rules them counted or void (ruling 207(d)); unit 3 is its one
# relaunch (ruling 197) and counts as usual.
S2M_RESUME = {1: True, 2: True, 3: False}
# Ruling 209 (12-14): units 1/2 COUNT — decided before any B-mem number was seen
# (both losses were machine faults that killed every cell alike). {unit: ruling}
# lifts the PROVISIONAL export hold; a provisional unit NOT named here is still
# held. Their relaunch allowance is spent: any further cut -> `--void` by name.
S2M_COUNTED = {1: 209, 2: 209}
COUNTED = {}         # the variant's S2M_COUNTED (stage2mem only)
RESUME_FROM_PIN = "61c69a4145f7d63a938ad30474eae766f2bae706"
RESUME_MIN_PIN = "104b14825a0a63e57f8c2f5bfdf126a786ec4156"
RESUME = {}          # the variant's S2M_RESUME (stage2mem only)
RUN_T = None         # the variant's decisions a cell; None = pilot_b2.J24_T
ARM_T = {}           # per-arm T overriding RUN_T (e3: E3-A's 300k + tail); {} = one T a kernel
# Kernels a run may take, per variant (J31 12-06 QUESTION): a variant's
# `max_segments` key, else r1_run's 3. Controller-side only — the kernel body
# never reads it. Set today: e2 (4), stage2mem (6) — neither has flown a race job.
MAX_SEGS = rr.MAX_SEGMENTS


def set_variant(name: str) -> None:
    global PREREG, ARMS, OUT, SEGS, TAG, TIMING_FILE, SEEDS, PACK, RUN_T, RELAUNCH, TIMING_CELLS, STAMP, MAX_SEGS
    global RESUME, COUNTED, TIMING_EST_H, TIMING_TIMEOUT_S, GPU_TIMING_CELLS, GPU_TIMING_FILE
    global VENUE, EST_HOURS, ARM_T, CODE_PIN, CODE_PAGE
    if name not in VARIANTS:
        raise rr.Refused(f"j24_launch: no variant {name!r} (have {sorted(VARIANTS)})")
    v = VARIANTS[name]
    PREREG, ARMS, OUT, TAG, TIMING_FILE = (v["prereg"], v["arms"], v["out"], v["tag"],
                                           v["timing"])
    SEGS = OUT / "segments"
    STAMP = v.get("stamp", "**STATUS:")
    MAX_SEGS = int(v.get("max_segments", rr.MAX_SEGMENTS))
    TIMING_CELLS = v.get("timing_cells")       # None = every arm on TIMING_SEED
    TIMING_EST_H = float(v.get("timing_est_h", 1.0))
    TIMING_TIMEOUT_S = int(v.get("timing_timeout_s", 3 * 3600))
    GPU_TIMING_CELLS = v.get("gpu_timing_cells")   # None = this variant has no GPU venue
    GPU_TIMING_FILE = v.get("gpu_timing")
    CODE_PIN, CODE_PAGE = v.get("code_pin"), v.get("code_page")   # None = the kernel runs --pin itself
    VENUE = v.get("venue", "kaggle-cpu")       # the race kernels' venue (ruling 217 (e))
    if VENUE not in VENUES:
        raise rr.Refused(f"j24_launch: variant {name!r} venue {VENUE!r}; have {VENUES}")
    EST_HOURS = float(v.get("est_hours", 7.5))
    RELAUNCH = (dict(ER_RELAUNCH) if name == "race"
                else dict(S2_RELAUNCH) if name == "stage2" else {})
    RESUME = dict(S2M_RESUME) if name == "stage2mem" else {}
    COUNTED = dict(S2M_COUNTED) if name == "stage2mem" else {}
    if name == "b20":
        from experiments.pilot_b2 import B20_T
        PACK, RUN_T = b20_pack(), B20_T
        SEEDS = tuple(sorted(PACK))
    elif name == "race":
        from experiments.pilot_b2 import ER_T
        PACK, RUN_T = er_pack(), ER_T
        SEEDS = tuple(sorted(PACK))
    elif name == "spread":
        from experiments.pilot_b2 import ER_T
        PACK, RUN_T = ersp_pack(), ER_T
        SEEDS = tuple(sorted(PACK))
    elif name == "stage2":
        from experiments.pilot_b2 import S2_T
        PACK, RUN_T = s2_pack(), S2_T
        SEEDS = tuple(sorted(PACK))
    elif name == "stage2h":
        from experiments.pilot_b2 import S2_T
        PACK, RUN_T = s2h_pack(), S2_T
        SEEDS = tuple(sorted(PACK))
    elif name == "stage2mem":
        from experiments.pilot_b2 import S2_T
        PACK, RUN_T = s2m_pack(), S2_T
        SEEDS = tuple(sorted(PACK))
    elif name == "r2":
        from experiments.pilot_b2 import R2_T
        PACK, RUN_T = r2_pack(), R2_T
        SEEDS = tuple(sorted(PACK))
    elif name == "r3":
        from experiments.pilot_b2 import R3_T
        PACK, RUN_T = r3_pack(), R3_T
        SEEDS = tuple(sorted(PACK))
    elif name == "r4":
        from experiments.pilot_b2 import R4_T
        PACK, RUN_T = r4_pack(), R4_T
        SEEDS = tuple(sorted(PACK))
    elif name == "r4r":
        from experiments.pilot_b2 import R4_T
        PACK, RUN_T = r4r_pack(), R4_T
        SEEDS = tuple(sorted(PACK))
    elif name == "r4w":
        from experiments.pilot_b2 import R4_T
        PACK, RUN_T = r4w_pack(), R4_T
        SEEDS = tuple(sorted(PACK))
    elif name == "e4r":
        PACK, RUN_T = e4r_pack(), E2B_T
        SEEDS = tuple(sorted(PACK))
    elif name == "l7r":
        from experiments.pilot_b2 import L7_T
        PACK, RUN_T = l7r_pack(), L7_T
        SEEDS = tuple(sorted(PACK))
    elif name == "r3s":
        from experiments.pilot_b2 import R3S_T
        PACK, RUN_T = r3s_pack(), R3S_T
        SEEDS = tuple(sorted(PACK))
    elif name == "e2":
        from experiments.pilot_b2 import E2_T
        PACK, RUN_T = e2_pack(), E2_T
        SEEDS = tuple(sorted(PACK))
    elif name == "e2b":
        PACK, RUN_T = e2b_pack(), E2B_T
        SEEDS = tuple(sorted(PACK))
    elif name == "e2c":
        PACK, RUN_T = e2c_pack(), E2B_T
        SEEDS = tuple(sorted(PACK))
    elif name == "e4b":
        PACK, RUN_T = e4b_pack(), E2B_T
        SEEDS = tuple(sorted(PACK))
    elif name in ("lf4", "lf4p"):
        from experiments.pilot_b2 import LF4_PILOT_SEED, LF4_T
        PACK, RUN_T = (lf4_pack() if name == "lf4" else {1: [(a, LF4_PILOT_SEED) for a in ARMS]}), LF4_T
        SEEDS = tuple(sorted(PACK))
    elif name == "h1m":
        from experiments.pilot_b2 import H1M_T
        PACK, RUN_T = h1m_pack(), H1M_T
        SEEDS = tuple(sorted(PACK))
    elif name == "l7m":
        from experiments.pilot_b2 import L7_T
        PACK, RUN_T = l7m_pack(), L7_T
        SEEDS = tuple(sorted(PACK))
    elif name == "e41m":
        from experiments.pilot_b2 import H1M_T
        PACK, RUN_T = e41m_pack(), H1M_T
        SEEDS = tuple(sorted(PACK))
    elif name == "e3":
        from experiments.pilot_b2 import E3_LEAVES_AT, E3_TAIL
        PACK, RUN_T = e3_pack(), E2B_T
        SEEDS = tuple(sorted(PACK))
    elif name == "k1b":
        from experiments.pilot_b2 import K1B_T
        PACK, RUN_T = k1b_pack(), K1B_T
        SEEDS = tuple(sorted(PACK))
    elif name == "memfloor":
        from experiments.pilot_b2 import MF_SEEDS, MF_T
        PACK, RUN_T, SEEDS = None, MF_T, MF_SEEDS
    else:
        PACK, RUN_T, SEEDS = None, None, (941, 942, 943)
    # E3-A runs past the teacher's leaving (prereg "The teacher leaves"); E3-X stops at RUN_T
    ARM_T = {"E3-A": E3_LEAVES_AT + E3_TAIL} if name == "e3" else {}


def cells(seed: int) -> list:
    if int(seed) in RELAUNCH:
        return [tuple(c) for c in RELAUNCH[int(seed)][1]]
    if int(seed) not in SEEDS:
        raise rr.Refused(f"j24_launch: seed {seed} is not one of the prereg's {SEEDS}")
    if PACK is not None:
        return [tuple(c) for c in PACK[int(seed)]]
    return [(a, int(seed)) for a in ARMS]


def cell_file(arm: str, seed: int) -> str:
    return f"j24_{arm}_s{seed}.json"


def prereg_at(pin: str) -> bytes | None:
    p = subprocess.run(["git", "-C", str(REPO), "show", f"{pin}:{PREREG}"],
                       capture_output=True)
    return p.stdout if p.returncode == 0 else None


def frozen(text: bytes | None) -> bool:
    """The prereg's STATUS line (first one) begins `**STATUS: FROZEN`."""
    if not text:
        return False
    if text.lstrip().startswith(b"{"):   # a forge round spec (r2): its "status"
        try:
            spec = json.loads(text)
        except ValueError:
            return False
        return isinstance(spec, dict) and str(spec.get("status", "")).startswith("FROZEN")
    for line in text.decode().splitlines():
        if line.startswith(STAMP):
            return line.startswith(STAMP + " FROZEN")
    return False


def find_carry(root, arm: str, seed: int) -> Path:
    """The ONE whole J24 carry for (arm, seed) under `root`; none or two -> Refused."""
    name = jc.carry_name(arm, seed)
    hits = sorted(Path(d) for d, _dirs, _f in os.walk(root)
                  if Path(d).name == name and jc.carry_whole(arm, d))
    if len(hits) != 1:
        raise rr.Refused(f"j24_launch: {len(hits)} whole carries named {name} under "
                         f"{root}: {[str(h) for h in hits]}")
    return hits[0]


def check_receipt(carry, arm: str, seed: int, decisions: int) -> None:
    """Ruling 197 (a): a carry relaunch resumes ONLY the carry its base segment's
    receipt names — same run (arm, seed) at exactly the receipt's decision count.
    A stale carry (an earlier save of the same run) or a foreign one refuses."""
    meta = json.loads((Path(carry) / "carry.json").read_text())
    # s2_mem._save writes no "j24_arm" (its runner has one arm): the dir name
    # find_carry matched is that arm's, so only S2-Bmem may lack the field
    got = (meta.get("j24_arm", "S2-Bmem" if arm == "S2-Bmem" else None),
           meta.get("seed"), meta.get("decisions"))
    if got != (arm, int(seed), int(decisions)):
        raise rr.Refused(f"j24_launch: the carry at {carry} is (arm, seed, decisions) {got}; "
                         f"the base receipt says {(arm, int(seed), int(decisions))} — "
                         "a stale or foreign carry is never relaunched")


def host_chip(path="/proc/cpuinfo") -> dict:
    """The kernel's processor. Kaggle mixes chips, and he does not live the same life on all of them (`same_life`)."""
    try:
        d = dict(tuple(x.strip() for x in ln.split(":", 1)) for ln in Path(path).read_text().split("\n\n")[0].splitlines() if ":" in ln)
    except OSError:
        d = {}
    return {"model": d.get("model name", "unknown"), "avx512": "avx512f" in d.get("flags", "").split() if "flags" in d else None}


def run_parallel(cell_list: list, outdir, T, carry_root, resume_root=None,
                 deadline: float | None = None, expect=None,
                 cap_s: float | None = None) -> dict:
    """The seed's cells at once as child processes; one missing carry in a
    continuation refuses the whole kernel before any cell runs. `expect`
    [(arm, seed, decisions), ...] = a carry relaunch (ruling 197): every cell's
    mounted carry must match its base receipt, checked before any cell runs.
    `cap_s` (the GPU timing probe only) replaces CHILD_TIMEOUT_S: a cell still
    running at the cap is killed and marked `capped_at_s` — its rate is then
    BELOW T / cap, which is itself a reading. `T` is one int, or {arm: T} (e3's per-arm
    T): a dict that does not name a cell's arm raises before any cell starts."""
    from experiments.pilot_b import CHILD_TIMEOUT_S, from_partial, partial_file
    limit = CHILD_TIMEOUT_S if cap_s is None else float(cap_s)
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    src = ({c: find_carry(resume_root, *c) for c in map(tuple, cell_list)}
           if resume_root is not None else {})
    if expect is not None:
        exp = {(a, int(sd)): int(n) for a, sd, n in expect}
        if resume_root is None or set(exp) != set(src):
            raise rr.Refused(f"j24_launch: a carry relaunch names {sorted(exp)}; "
                             f"the kernel runs {sorted(src)}")
        for c, d in src.items():
            check_receipt(d, c[0], c[1], exp[c])
    if isinstance(T, dict) and any(a not in T for a, _ in cell_list):
        raise rr.Refused(f"j24_launch: per-arm T {T} does not name every cell {cell_list}")
    procs = []
    for arm, seed in cell_list:
        f = outdir / cell_file(arm, seed)
        argv = [sys.executable, "-m", "experiments.j24_launch", "cell", "--arm", arm,
                "--seed", str(seed), "--out", str(f),
                "--T", str(int(T[arm] if isinstance(T, dict) else T)),
                "--partial", str(partial_file(f)),
                "--carry-dir", str(Path(carry_root) / jc.carry_name(arm, seed))]
        if deadline is not None:
            argv += ["--deadline", repr(float(deadline))]
        if (arm, seed) in src:
            argv += ["--resume-from", str(src[(arm, seed)])]
        procs.append((arm, seed, f, subprocess.Popen(
            argv, cwd=REPO, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)))
    res, t0 = {}, time.time()
    for arm, seed, f, p in procs:
        capped = False
        try:
            _, err = p.communicate(timeout=max(1, limit - (time.time() - t0)))
        except subprocess.TimeoutExpired:
            p.kill()
            _, err = p.communicate()
            capped = True
        rec = (json.loads(f.read_text()) if f.exists()
               else from_partial(arm, seed, partial_file(f)))
        if capped and cap_s is not None:
            rec["capped_at_s"] = float(cap_s)
        rec["rc"], rec["host"] = p.returncode, host_chip()
        if p.returncode != 0:
            rec["error"] = f"rc={p.returncode}: {err.decode()[-800:]}"
        res[f"{arm}_s{seed}"] = rec
        print(f"{arm} s{seed}: rc {p.returncode}, {len(rec.get('lives') or [])} lives", flush=True)
    return res


_JOB = r"""
import subprocess as _s, sys as _y, time as _t
_T0 = _t.time()
_PIN = __PIN__
if _s.run(["git", "-C", "/tmp/jack", "checkout", "-q", _PIN]).returncode != 0:
    _s.run(["git", "-C", "/tmp/jack", "fetch", "-q", "--depth", "1", "origin", _PIN], check=True)
    _s.run(["git", "-C", "/tmp/jack", "checkout", "-q", _PIN], check=True)
_got = _s.run(["git", "-C", "/tmp/jack", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
assert _got == _PIN, ("j24 pin not checked out", _got, _PIN)
print("J24_PIN", _got, flush=True)
_s.run([_y.executable, "-m", "pip", "install", "-q"] + __PINS__, check=True)
import hashlib, json, os
os.chdir("/tmp/jack")
assert hashlib.sha256(open(__PREREG__, "rb").read()).hexdigest() == __PREREG_SHA__, "prereg moved"
from experiments.forge.r1_run import SEG_WALL_S
from experiments.j24_launch import run_parallel
from experiments.brain_b import versions
r = run_parallel(__CELLS__, os.environ["JACK_OUT"], __T__,
                 carry_root=os.path.join(os.environ["JACK_OUT"], "carry"),
                 resume_root=__RESUME__, deadline=_T0 + SEG_WALL_S, expect=__EXPECT__)
json.dump({"cells": r, "versions": versions(), "round": __ROUND__, "rung": "J24",
           "pin": _PIN, "spec_sha256": __PREREG_SHA__, "segment": __SEGMENT__},
          open(os.path.join(os.environ["JACK_OUT"], __SUMMARY__), "w"))
print("DONE", flush=True)
"""


def kernel_T(cl: list, base: int):
    """The kernel's T: one int (every variant but e3 — its CPU body stays byte-equal), or,
    when the variant names per-arm T (ARM_T), {arm: T} over the kernel's cells. Every T
    must be whole carry chunks: a carried cell refuses anything else, AFTER the seat is paid."""
    if not ARM_T:
        return int(base)
    t = {a: int(ARM_T.get(a, base)) for a, _ in cl}
    bad = {a: v for a, v in t.items() if v <= 0 or v % jc.CHUNK}
    if bad:
        raise rr.Refused(f"j24_launch: per-arm T {bad} is not whole {jc.CHUNK}-decision chunks")
    return t


def job_body(seed: int, pin: str, segment: int = 0, T: int | None = None,
             cl: list | None = None, expect: list | None = None) -> str:
    """One seed's kernel, segment `segment` (0 = fresh, n > 0 = resume from the
    mounted segment n-1). Refuses a short pin, a segment out of range, a seed
    not the prereg's, and a pin whose prereg is not FROZEN."""
    from experiments.pilot_b import KERNEL_PINS
    from experiments.pilot_b2 import J24_T
    if len(pin) != 40 or any(c not in "0123456789abcdef" for c in pin):
        raise rr.Refused("j24_launch: --pin must be a full 40-hex commit sha")
    if not 0 <= int(segment) < MAX_SEGS:
        raise rr.Refused(f"j24_launch: segment {segment}; at most {MAX_SEGS} kernels a run")
    full = cells(seed)
    if cl is None:
        cl = full
    else:   # a continuation runs ONLY the runs its prior segment carried (12-02:
            # unit 1's seg 2 re-ran its finished s2001, found no carry, refused)
        cl = [tuple(c) for c in cl]
        if not cl or any(c not in full for c in cl):
            raise rr.Refused(f"j24_launch: cells {cl} are not a part of seed {seed}'s {full}")
    text = prereg_at(pin)
    if not frozen(text):
        raise rr.Refused(f"j24_launch: {PREREG} at {pin[:10]} is not FROZEN — "
                         "no learner seed runs on a draft")
    if expect is not None:   # ruling 197: a carry relaunch is segment 0 of its own unit,
        ok = ((not segment and int(seed) in RELAUNCH)        # resuming the base's mounted carry;
              or (int(segment) == 1 and int(seed) in RESUME))  # ruling 208: seg 1 on a moved pin
        if not ok:
            raise rr.Refused("j24_launch: a carry receipt is checked only at segment 0 of a "
                             "relaunch unit or segment 1 of a ruling-208 resume")
        expect = [(str(a), int(sd), int(n)) for a, sd, n in expect]
        if sorted((a, sd) for a, sd, _ in expect) != sorted(map(tuple, cl)):
            raise rr.Refused(f"j24_launch: relaunch receipts {expect} are not the cells {cl}")
    page, code = PREREG, pin
    if CODE_PIN:             # the page is frozen at `pin`; the kernel runs CODE_PIN and hashes a page that commit has
        page, code = CODE_PAGE, CODE_PIN
        text = subprocess.run(["git", "-C", str(REPO), "show", f"{code}:{page}"], capture_output=True, check=True).stdout
    job = _JOB
    if VENUE == "kaggle-gpu":   # ruling 217 (e): the probe's splice; CPU bodies byte-equal
        first = job.index("\n", job.index("+ __PINS__, check=True)")) + 1
        job = _GPU_ENV + job[:first] + _GPU_TRIO + job[first:]
    return (job.replace("__RESUME__", repr("/kaggle/input" if segment or expect else None))
            .replace("__EXPECT__", repr(expect))
            .replace("__SEGMENT__", repr(int(segment)))
            .replace("__CELLS__", repr([tuple(c) for c in cl]))
            .replace("__T__", repr(kernel_T(cl, T or RUN_T or J24_T)))
            .replace("__PINS__", repr(list(KERNEL_PINS)))
            .replace("__PREREG__", repr(page))
            .replace("__PREREG_SHA__", repr(hashlib.sha256(text).hexdigest()))
            .replace("__SUMMARY__", repr(SUMMARY))
            .replace("__ROUND__", repr(TAG))
            .replace("__PIN__", repr(code)))


CODE_PIN = CODE_PAGE = None   # the variant's (`code_pin`); set_variant resets them
EST_HOURS = 7.5   # the variant's (`est_hours`); set_variant resets it
VENUE = "kaggle-cpu"
SEGS = OUT / "segments"


def seg_file(seed: int, segment: int) -> Path:
    return SEGS / f"{TAG}_s{seed}_seg{segment}.json"


def raw_file(seed: int) -> Path:
    return OUT / f"{TAG}_s{seed}.json"


def kernel(seed: int, pin: str, segment: int = 0) -> dict:
    """One segment of one seed's chain -> SEGS (and OUT/j24_s<seed>.json when done)."""
    from experiments.gpu import build_job, result_json, submit
    from experiments.pilot_b import partial_file
    cl = cells(seed)
    if raw_file(seed).exists():
        raise rr.Refused(f"j24_launch: {raw_file(seed)} is already home — a seed runs once")
    if seg_file(seed, segment).exists():
        raise rr.Refused(f"j24_launch: {seg_file(seed, segment)} is already home")
    prior = [json.loads(seg_file(seed, i).read_text()) for i in range(segment)
             if seg_file(seed, i).exists()]
    if len(prior) != segment:
        raise rr.Refused(f"j24_launch: segment {segment} of s{seed} needs 0..{segment - 1} home")
    rl = relaunch_ok(seed) if int(seed) in RELAUNCH else None
    if rl and rl["mode"] == "carry" and segment:
        raise rr.Refused(f"j24_launch: relaunch {seed} from a carry is ONE segment (ruling 197)")
    sources = None
    if rl and rl["mode"] == "carry":
        sources = [rl["mount"]]
    moved = None
    if segment:
        if prior[-1].get("pin") != (CODE_PIN or pin):
            moved = pin_move(seed, segment, prior, pin)
        cl = rr.resumable(prior[-1])
        if not cl:
            raise rr.Refused(f"j24_launch: segment {segment - 1} of s{seed} carried nothing")
        if moved:
            moved["expect"] = [(a, sd, int(prior[-1]["cells"][f"{a}_s{sd}"]["decisions"]))
                               for a, sd in cl]
        job = (prior[-1].get("kernel") or {}).get("job_id")
        if not job or "/" not in str(job):
            raise rr.Refused(f"j24_launch: segment {segment - 1} names no kernel to mount")
        sources = [job]
    body = job_body(seed, pin, segment, cl=cl if segment else None,
                    expect=(moved["expect"] if moved
                            else rl["expect"] if rl and rl["mode"] == "carry" else None))
    fetch = [SUMMARY] + [n for a, sd in cl
                         for n in (cell_file(a, sd), partial_file(Path(cell_file(a, sd))).name)]
    if VENUE == "kaggle-gpu":   # ruling 217: Kaggle T4 only, never Colab, never CPU
        from experiments.gpu import no_failover
        if not no_failover():
            raise rr.Refused(f"j24_launch: {TAG}'s race venue is Kaggle T4 only (ruling 217): "
                             "set JACK_NO_FAILOVER=1 so submit never tries Colab")
        kw = dict(prefer="kaggle", gpu="T4")
    else:
        kw = dict(prefer="kaggle-cpu")
    sub = submit(build_job(body), est_hours=EST_HOURS,
                 timeout_s=rr.REMOTE_TIMEOUT_S, fetch=fetch, kernel_sources=sources,
                 fetch_only=True, **kw)
    if not sub.ok and not sub.artifacts:
        sub = reattach_errored(sub, body, fetch, sources) or sub
    if sub.ok and SUMMARY in sub.artifacts:
        r = result_json(sub, SUMMARY)
    else:
        r = _from_artifacts(sub.artifacts, cl)
        if r is None:
            raise RuntimeError(f"j24 kernel s{seed} seg{segment}: {sub.message}")
        r.update(round=TAG, rung="J24", pin=CODE_PIN or pin, segment=int(segment),
                 spec_sha256=hashlib.sha256(prereg_at(pin)).hexdigest())
    r["kernel"] = {"job_id": sub.job_id, "duration_s": sub.duration_s,
                   "charge_seconds": sub.charge_seconds, "name": f"{TAG}_s{seed}", "pin": pin}
    if moved:
        r["resumed"] = moved
    for k, rec in r["cells"].items():
        print(f"{k}: {len(rec.get('lives') or [])} lives" + (" (cut)" if rec.get("cut") else "")
              + (" (carried on)" if rec.get("resumable") else "")
              + (f" ERROR {rec['error']}" if "error" in rec else ""), flush=True)
    SEGS.mkdir(parents=True, exist_ok=True)
    seg_file(seed, segment).write_text(json.dumps(r, indent=1) + "\n")
    bad = rr.failed_cells(r, [f"{a}_s{sd}" for a, sd in cl])   # S36: never "home"
    if rr.resumable(r) and segment + 1 < MAX_SEGS and not (rl and rl["mode"] == "carry"):
        if bad:                                  # S36: a failed segment does not advance
            rr.segment_failed(f"{TAG}_s{seed}", segment, bad, r)
        r["next_segment"] = segment + 1
        return r
    raw = assemble_segs(seed, prior + [r])
    raw_file(seed).write_text(json.dumps(raw, indent=1) + "\n")
    if bad:                                      # the record is kept; the chain is told
        rr.segment_failed(f"{TAG}_s{seed}", segment, bad, r)
    return raw


def _is_ancestor(old: str, new: str) -> bool:
    return subprocess.run(["git", "-C", str(REPO), "merge-base", "--is-ancestor", old, new],
                          capture_output=True).returncode == 0


def pin_move(seed: int, segment: int, prior: list, pin: str) -> dict:
    """Ruling 208: the ONE pin move a run may make — segment 1 of a RESUME unit
    whose segment 0 ran at RESUME_FROM_PIN, onto a pin holding RESUME_MIN_PIN.
    Anything else refuses as before ("a continuation runs the pin its run
    started on")."""
    if (int(seed) not in RESUME or int(segment) != 1
            or prior[0].get("pin") != RESUME_FROM_PIN):
        raise rr.Refused("j24_launch: a continuation runs the pin its run started on")
    if not _is_ancestor(RESUME_MIN_PIN, pin):
        raise rr.Refused(f"j24_launch: ruling 208 resumes on a pin holding {RESUME_MIN_PIN[:8]} "
                         f"(the carry-load fix); {pin[:10]} does not")
    return {"ruling": 208, "from_pin": RESUME_FROM_PIN, "pin": pin,
            "provisional": bool(RESUME[int(seed)])}


def assemble_segs(seed: int, segs: list) -> dict:
    """`rr.assemble`, except a ruling-208 resume: segment 0 at RESUME_FROM_PIN,
    segments 1.. on ONE later pin whose segment 1 carries the `resumed` record.
    The raw names every segment's pin and the resume; its `pin` is the resumed one."""
    rs = segs[1].get("resumed") if len(segs) > 1 else None
    if not rs or int(seed) not in RESUME:
        return rr.assemble(segs)
    tail = segs[1:]
    if segs[0].get("pin") != RESUME_FROM_PIN or any(p.get("pin") != rs["pin"] for p in tail):
        raise rr.Refused(f"j24_launch: s{seed}'s resumed segments do not run one pin after "
                         f"{RESUME_FROM_PIN[:8]}: {[p.get('pin') for p in segs]}")
    raw = rr.assemble([dict(segs[0], pin=rs["pin"])] + tail)
    raw.update(pins=[p.get("pin") for p in segs], resumed=rs)
    return raw


TIMING_SEED = 951
TIMING_T = 20000   # ONE whole carry chunk (jc.CHUNK). 5k failed on Kaggle 11-26 14:39:
                   # chunk_rule refuses T < a chunk, and 5k = WARMUP would time no training.
TIMING_FILE = Path("/data/jack-logs/j24/timing_kernel.json")
TIMING_CELLS = None   # the variant's; None = [(arm, TIMING_SEED) for arm in ARMS]
TIMING_EST_H = 1.0          # the variant's; a slow cell (e2b's S) needs more
TIMING_TIMEOUT_S = 3 * 3600  # Kaggle CPU sessions allow 12 h; the watcher waits this long
# Ruling 217 (J53): the GPU timing venue — ONE Kaggle T4 probe, <= 1 T4-h. Cells are
# killed at GPU_CAP_S (a capped cell's rate is < T / cap: a NO for the switch rule,
# which needs S >= ~21 dec/s); setup (clone, pins, jax-cuda) fits the remainder.
GPU_TIMING_CELLS = None      # the variant's; None = no GPU venue
GPU_TIMING_FILE = None
GPU_TIMING_EST_H = 1.0
GPU_CAP_S = 45 * 60
GPU_TIMING_TIMEOUT_S = 70 * 60
VENUES = ("kaggle-cpu", "kaggle-gpu")
# 12-15 probe jack-ladder-1797299887 died at install, 3 min in: gpu.py's Pascal fix
# (prepended to every Kaggle GPU kernel) pins torch==2.5.1 via PIP_CONSTRAINT, and
# KERNEL_PINS' stable-baselines3==2.9.2 needs torch>=2.8 -> ResolutionImpossible (the
# image is now py3.13, torch 2.11.0 + torchvision 0.26.0 which needs torch==2.11.0).
# The cells compute in JAX; SB3 only imports torch. So the probe re-pins torch to the
# image's own 2.11.0 as a CPU wheel (no nvidia libs to fight jax[cuda12]'s), constraint
# rewritten FIRST (the old one would refuse the install), before the clone/pins.
_GPU_TORCH = ('import subprocess as _ts, sys as _tsy\n'
              'open("/tmp/jack_torch_pin.txt", "w").write("torch==2.11.0\\n")\n'
              '_o.environ["PIP_CONSTRAINT"] = "/tmp/jack_torch_pin.txt"\n'
              '_ts.run([_tsy.executable, "-m", "pip", "install", "-q", "--no-deps", '
              '"torch==2.11.0", "--index-url", "https://download.pytorch.org/whl/cpu"], '
              'check=True)\n')
# JAX on cuda before anything imports it (pilot_b's thread hygiene only SETDEFAULTs
# cpu); no XLA preallocation (cells share one GPU); every `cell` child refuses to
# run unless jax's backend is the GPU. jax trio = the box venv's (j17_h0_gpu scar:
# Kaggle's preinstalled jax 0.11.1 broke sbx's flax).
_GPU_ENV = ('import os as _o; _o.environ["JAX_PLATFORMS"] = "cuda"; '
            '_o.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"; '
            '_o.environ["JACK_REQUIRE_GPU"] = "1"\n' + _GPU_TORCH)
_GPU_TRIO = ('_s.run([_y.executable, "-m", "pip", "install", "-q", "jax[cuda12]==0.11.2", '
             '"flax==0.12.12", "optax==0.2.9"], check=True)\n')


def timing_cells(venue: str = "kaggle-cpu") -> list:
    if venue == "kaggle-gpu":
        if GPU_TIMING_CELLS is None or GPU_TIMING_FILE is None:
            raise rr.Refused(f"j24_launch: variant {TAG!r} has no GPU timing venue "
                             "(rulings 217/220 opened one for e2b and e2c only)")
        cl = [tuple(c) for c in GPU_TIMING_CELLS]
    elif venue != "kaggle-cpu":
        raise rr.Refused(f"j24_launch: venue {venue!r}; have {VENUES}")
    else:
        cl = ([tuple(c) for c in TIMING_CELLS] if TIMING_CELLS is not None
              else [(a, TIMING_SEED) for a in ARMS])
    learner = ({int(sd) for unit in PACK.values() for _, sd in unit} if PACK is not None
               else {int(sd) for sd in SEEDS})          # a packed variant's SEEDS are unit ids
    learner |= {int(sd) for _, cl_ in RELAUNCH.values() for _, sd in cl_}
    bad = [c for c in cl if int(c[1]) in learner]
    if bad:
        raise rr.Refused(f"j24_launch: timing cells {bad} use a learner seed of the prereg")
    return cl


def timing_body(pin: str, T: int = TIMING_T, venue: str = "kaggle-cpu") -> str:
    """J24 (4)'s kernel half (ruling 99: "one kernel 5k a cell"): the three J24
    cells of the SMOKE seed only, T decisions each, fresh, no carry resumed.
    Needs no frozen prereg because no learner seed (941-943) can run in it —
    the seed is fixed here, not an argument. It measures speed, not eating.
    T is one whole chunk (20k, as the box half ran): the carried cell refuses
    anything that is not whole chunks, which is what sank the 5k kernel."""
    if len(pin) != 40 or any(c not in "0123456789abcdef" for c in pin):
        raise rr.Refused("j24_launch: --pin must be a full 40-hex commit sha")
    if int(T) != jc.CHUNK:
        raise rr.Refused(f"j24_launch: a timing cell is exactly one carry chunk ({jc.CHUNK} "
                         f"decisions): a cell runs in whole chunks, and WARMUP {5000} alone "
                         f"would time no training")
    from experiments.pilot_b import KERNEL_PINS
    body = _JOB.split('assert hashlib.sha256(open(__PREREG__')[0]
    body += (
        "from experiments.j24_launch import run_parallel\n"
        "from experiments.brain_b import versions\n"
        "_T1 = _t.time()\n"
        "r = run_parallel(__CELLS__, os.environ['JACK_OUT'], __T__,\n"
        "                 carry_root=os.path.join(os.environ['JACK_OUT'], 'carry'))\n"
        "json.dump({'cells': r, 'versions': versions(), 'round': 'j24-timing', 'pin': _PIN,\n"
        "           'setup_s': _T1 - _T0, 'run_wall_s': _t.time() - _T1, 'nproc': os.cpu_count()},\n"
        "          open(os.path.join(os.environ['JACK_OUT'], __SUMMARY__), 'w'))\n"
        "print('DONE', flush=True)\n")
    body = body.replace("import hashlib, json, os", "import json, os")
    cl = timing_cells(venue)
    if venue == "kaggle-gpu":   # ruling 217; the CPU body above stays byte-equal
        first = body.index("\n", body.index("+ __PINS__, check=True)")) + 1
        body = _GPU_ENV + body[:first] + _GPU_TRIO + body[first:]
        body = body.replace(
            "carry_root=os.path.join(os.environ['JACK_OUT'], 'carry'))\n",
            "carry_root=os.path.join(os.environ['JACK_OUT'], 'carry'), cap_s=__CAP__)\n")
        body = body.replace("'round': 'j24-timing'", "'round': 'j24-timing-gpu'")
        body = body.replace("__CAP__", repr(float(GPU_CAP_S)))
    return (body.replace("__CELLS__", repr(cl))
            .replace("__T__", repr(int(T)))
            .replace("__PINS__", repr(list(KERNEL_PINS)))
            .replace("__SUMMARY__", repr(SUMMARY))
            .replace("__PIN__", repr(pin)))


def timing(pin: str, T: int = TIMING_T, venue: str = "kaggle-cpu") -> dict:
    """Submit the timing kernel (Kaggle CPU; `kaggle-gpu` = ruling 217's one T4
    probe, Kaggle only, its own file) and write the variant's timing file."""
    from experiments.gpu import build_job, no_failover, result_json, submit
    gpu = venue == "kaggle-gpu"
    cl = timing_cells(venue)                 # refuses a variant with no GPU venue
    dest = GPU_TIMING_FILE if gpu else TIMING_FILE
    if dest.exists():
        raise rr.Refused(f"j24_launch: {dest} is already home")
    if gpu and not no_failover():
        raise rr.Refused("j24_launch: the GPU timing probe is Kaggle-only (ruling 217): "
                         "set JACK_NO_FAILOVER=1 so submit never tries Colab")
    kw = (dict(prefer="kaggle", gpu="T4", est_hours=GPU_TIMING_EST_H,
               timeout_s=GPU_TIMING_TIMEOUT_S) if gpu else
          dict(prefer="kaggle-cpu", est_hours=TIMING_EST_H, timeout_s=TIMING_TIMEOUT_S))
    sub = submit(build_job(timing_body(pin, T, venue)), fetch=[SUMMARY], fetch_only=True, **kw)
    if not (sub.ok and SUMMARY in sub.artifacts):
        raise RuntimeError(f"j24 timing kernel: {sub.message}")
    r = result_json(sub, SUMMARY)
    if gpu:
        return _gpu_timing_out(r, pin, T, cl, sub, dest)
    rates = {k: c.get("decisions_per_s") for k, c in r["cells"].items()}
    out = {"what": f"J24 (4) kernel half: 3 cells in parallel on one Kaggle CPU kernel, "
                   f"cells {timing_cells()}, {T} decisions each",
           "pin": pin, "kernel": {"job_id": sub.job_id, "duration_s": sub.duration_s},
           "setup_s": r.get("setup_s"), "run_wall_s": r.get("run_wall_s"),
           "nproc": r.get("nproc"), "decisions_per_s": rates,
           "slowest_decisions_per_s": min(v for v in rates.values() if v) if any(rates.values()) else None,
           "line_written_before": "below 19.3 decisions/s the 1.5M extension cannot fit 3 segments",
           "cells": r["cells"]}
    TIMING_FILE.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: out[k] for k in ("decisions_per_s", "slowest_decisions_per_s", "setup_s")}), flush=True)
    return out


def _gpu_timing_out(r: dict, pin: str, T: int, cl: list, sub, dest: Path) -> dict:
    """Ruling 217's read of the T4 probe. A cell whose jax backend is not the GPU
    (or that never said) makes the probe NOT a GPU price: written beside the file as
    `.failed_<job>.json` (so the one jax-cuda re-push stays possible) and raised.
    A capped cell is a bound, rate < T / cap, never a number it did not reach."""
    cells = r.get("cells") or {}
    bad = {k: (c.get("jax_backend"), str(c.get("error", ""))[-300:]) for k, c in cells.items()
           if c.get("jax_backend") != "gpu"}
    out = {"what": f"J53 ruling 217 GPU timing probe: cells {cl} at once on one Kaggle T4, "
                   f"{T} decisions each, cell cap {GPU_CAP_S} s",
           "venue": "kaggle-gpu", "pin": pin,
           "kernel": {"job_id": sub.job_id, "duration_s": sub.duration_s},
           "setup_s": r.get("setup_s"), "run_wall_s": r.get("run_wall_s"), "nproc": r.get("nproc"),
           "devices": {k: c.get("jax_devices") for k, c in cells.items()},
           "decisions_per_s": {k: (None if c.get("capped_at_s") else c.get("decisions_per_s"))
                               for k, c in cells.items()},
           "rate_below": {k: T / c["capped_at_s"] for k, c in cells.items() if c.get("capped_at_s")},
           "cells": cells}
    if bad or not cells:
        fail = dest.with_name(f"{dest.stem}.failed_{sub.job_id}.json")
        fail.write_text(json.dumps(dict(out, not_gpu=bad), indent=1) + "\n")
        raise RuntimeError(f"j24 GPU timing: not a GPU price {bad or 'no cells'} -> {fail}")
    dest.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: out[k] for k in ("decisions_per_s", "rate_below", "setup_s")}), flush=True)
    return out


def device_check() -> dict:
    """`JACK_REQUIRE_GPU=1` (the GPU timing body): jax's backend, read BEFORE the cell
    runs; anything but the GPU refuses the cell (ruling 217: FAILS if not GPU)."""
    if os.environ.get("JACK_REQUIRE_GPU", "") != "1":
        return {}
    import jax
    got = {"jax_backend": jax.default_backend(), "jax_devices": [str(d) for d in jax.devices()]}
    print("JAX_DEVICE", got, flush=True)
    if got["jax_backend"] != "gpu":
        raise SystemExit(f"j24_launch: GPU timing cell on {got} — not a GPU, refused")
    return got


def errored_job(log=None, pid=None) -> str | None:
    """The Kaggle kernel THIS process last saw end `status=error`, read from its
    own result receipt (attempt ids carry the pid). `submit`'s final result drops
    the job id when every backend failed, so the receipt is where it survives."""
    from experiments import gpu
    log = Path(log or gpu.SUBMISSION_LOG)
    tag = f"-{pid or os.getpid()}-kaggle-cpu"
    job = None
    if log.exists():
        for line in log.read_text().splitlines():
            try:
                e = json.loads(line)
            except ValueError:
                continue
            if (e.get("phase") == "result" and str(e.get("attempt_id", "")).endswith(tag)
                    and str(e.get("message", "")).startswith("status=error")
                    and "/" in str(e.get("job_id", ""))):
                job = e["job_id"]
    return job


def reattach_errored(sub, body: str, fetch: list, sources):
    """J48 12-09: a stage2mem kernel at pin 16906915 wrote every cell file and
    carry, then raised in `run_parallel`'s print (a cut B-mem record has no
    `lives`), so Kaggle marked it ERROR — and `submit`'s final "all backends
    failed" result carries no artifacts (a reattach's fetched files are dropped
    there too). So pull ONLY the named `fetch` files of the kernel this
    process's own receipt says ended status=error (the reattach fetcher's own
    path) and hand them to `_from_artifacts`, which reads only what the kernel
    wrote — never invented. None = nothing to fetch."""
    import tempfile
    from experiments import gpu
    job = errored_job()
    if not job or "status=error" not in str(sub.message):
        return None
    print(f"j24: {job} ended ERROR with nothing fetched — fetching the files it wrote",
          flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="errfetch_", dir=OUT))
    outdir, note = gpu._kaggle_fetch_output(job, work, list(fetch), True)
    artifacts, log_path, _, _ = gpu._kaggle_collect(outdir, job.split("/")[-1])
    if note:
        print(f"j24: {job}: {note}", flush=True)
    return gpu.JobResult("kaggle-cpu", False, artifacts=artifacts, job_id=job,
                         log_path=log_path, message=f"status=error (files fetched: "
                         f"{sorted(artifacts)})")


def _from_artifacts(artifacts: dict, cl: list) -> dict | None:
    """No summary: per-cell files, final else partial (cut) else not_found — never invented."""
    from experiments.pilot_b import from_partial, partial_file
    res, found = {}, 0
    for arm, seed in cl:
        final = cell_file(arm, seed)
        part = partial_file(Path(final)).name
        if final in artifacts:
            rec, found = json.loads(Path(artifacts[final]).read_text()), found + 1
        elif part in artifacts:
            rec, found = from_partial(arm, seed, Path(artifacts[part])), found + 1
        else:
            rec = from_partial(arm, seed, Path("/nonexistent") / part)
        rec["from_cell_file"] = True
        res[f"{arm}_s{seed}"] = rec
    return {"cells": res, "assembled": True} if found else None


def _whole(rec: dict) -> bool:
    return (jc.s2_cell(rec) if TAG in S2_TAGS else jc.er_cell(rec))["complete"]


def relaunch_ok(unit: int) -> dict:
    """A relaunch unit runs only cells its base unit brought home NOT whole.
    Either every cell is lost at 0 decisions with no carry -> {"mode": "scratch"}
    (ruling 197 (e); unit 110), or every cell was cut at the segment cap with a
    carry -> {"mode": "carry", "mount": the base's LAST segment kernel,
    "expect": [(arm, seed, decisions), ...]} (ruling 197 (a)): ONE segment from
    that carry. The receipt is the base's last segment file; it must agree with
    the assembled raw on the kernel and on each cell's decisions."""
    base, cl = RELAUNCH[int(unit)]
    if not raw_file(base).exists():
        raise rr.Refused(f"j24_launch: relaunch {unit} needs unit {base} home first")
    raw = json.loads(raw_file(base).read_text())
    got, modes, expect = raw["cells"], set(), []
    for a, sd in cl:
        rec = got.get(f"{a}_s{sd}")
        if rec is None or _whole(rec):
            raise rr.Refused(f"j24_launch: {a}_s{sd} of unit {base} is whole or absent — "
                             "a whole cell is never re-run")
        if not rec.get("resumable") and not rec.get("lives") and not rec.get("decisions"):
            modes.add("scratch")
        elif (rec.get("cut") and rec.get("resumable") and not rec.get("error")
              and int(rec.get("decisions") or 0) > 0):
            modes.add("carry")
            expect.append((a, int(sd), int(rec["decisions"])))
        else:
            raise rr.Refused(f"j24_launch: {a}_s{sd} of unit {base} is neither lost at 0 "
                             "decisions nor cut with a carry — nothing to relaunch from")
    if len(modes) != 1:
        raise rr.Refused(f"j24_launch: relaunch {unit} mixes scratch and carry cells")
    if modes == {"scratch"}:
        return {"mode": "scratch"}
    n = int(raw.get("segments") or 0)
    if n != MAX_SEGS:
        raise rr.Refused(f"j24_launch: unit {base} assembled after {n} segments, not at the "
                         f"cap {MAX_SEGS} — a cut below the cap is carried on, not relaunched")
    last = seg_file(base, n - 1)
    if not last.exists():
        raise rr.Refused(f"j24_launch: {last} (the base receipt) is not home")
    seg = json.loads(last.read_text())
    job = (seg.get("kernel") or {}).get("job_id")
    jobs = (raw.get("kernel") or {}).get("job_id")
    if not job or "/" not in str(job) or not isinstance(jobs, list) or jobs[-1] != job:
        raise rr.Refused(f"j24_launch: unit {base}'s last segment names kernel {job}, "
                         f"its raw {jobs} — no receipt to mount")
    for a, sd, d in expect:
        r = seg["cells"].get(f"{a}_s{sd}") or {}
        if not (r.get("resumable") and int(r.get("decisions") or -1) == d):
            raise rr.Refused(f"j24_launch: {a}_s{sd}: the last segment's receipt says "
                             f"{r.get('decisions')} decisions, the raw {d}")
    return {"mode": "carry", "mount": job, "expect": expect}


def resume_point(seed: int) -> int:
    """First segment of `seed` not home (0 = nothing home). Segments are
    contiguous by construction (kernel refuses a gap)."""
    n = 0
    while seg_file(seed, n).exists():
        n += 1
    return n


def assemble_home(seed: int, pin: str) -> dict:
    """A seed whose segments are all home and whose last carries nothing on ->
    OUT/<tag>_s<seed>.json via `rr.assemble` (its refusals intact). Refuses a seed
    already assembled, one with nothing home, a last segment still carrying
    (unless it is the last allowed), and a pin other than the run's."""
    if raw_file(seed).exists():
        raise rr.Refused(f"j24_launch: {raw_file(seed)} is already home — a seed runs once")
    n = resume_point(seed)
    if not n:
        raise rr.Refused(f"j24_launch: s{seed} has no segment home")
    segs = [json.loads(seg_file(seed, i).read_text()) for i in range(n)]
    mine = segs[1:] if n > 1 and segs[1].get("resumed") else segs   # ruling 208
    if any(p.get("pin") != pin for p in mine):
        raise rr.Refused("j24_launch: assembling a run on a pin it did not run on")
    if rr.resumable(segs[-1]) and n < MAX_SEGS:
        raise rr.Refused(f"j24_launch: s{seed} segment {n - 1} still carries "
                         f"{rr.resumable(segs[-1])} on — run segment {n}")
    raw = assemble_segs(seed, segs)
    raw_file(seed).write_text(json.dumps(raw, indent=1) + "\n")
    return raw


def export_race(units=None) -> list:
    """race variant: every assembled unit raw file -> OUT/cells/er_<arm>_s<seed>.json
    (`jc.er_cell`, the reader's contract). Writes a cell once; a unit not home is
    skipped (the reader refuses a missing cell, it is never invented)."""
    if TAG not in ("er", "ersp"):
        raise rr.Refused("j24_launch: export is the race/spread variants' (--variant race|spread)")
    out, wrote = OUT / "cells", []
    out.mkdir(parents=True, exist_ok=True)
    redo = {b: (r, {f"{a}_s{sd}" for a, sd in cl}) for r, (b, cl) in RELAUNCH.items()}
    for u in units or list(SEEDS):
        if not raw_file(u).exists():
            continue
        raw = json.loads(raw_file(u).read_text())
        want = {f"{a}_s{sd}" for a, sd in cells(u)}
        if set(raw["cells"]) != want:
            raise rr.Refused(f"j24_launch: unit {u} holds {sorted(raw['cells'])}, not {sorted(want)}")
        for key, rec in raw["cells"].items():
            arm, _, sd = key.rpartition("_s")
            f = out / f"er_{arm}_s{sd}.json"
            if f.exists():
                continue
            cell = jc.er_cell(rec)
            cell.update(unit=int(u), pin=raw.get("pin"), job_id=raw["kernel"]["job_id"])
            r, keys = redo.get(int(u), (None, ()))
            if key in keys and not cell["complete"]:
                if not raw_file(r).exists():
                    continue     # its one relaunch is not home: written then, never twice
                rr_ = json.loads(raw_file(r).read_text())
                cell = jc.er_cell(rr_["cells"][key])
                cell.update(unit=int(r), pin=rr_.get("pin"), job_id=rr_["kernel"]["job_id"],
                            relaunch_of=int(u), first_error=str(rec.get("error", ""))[:300])
            f.write_text(json.dumps(cell, indent=1) + "\n")
            wrote.append(f.name)
    return wrote


def export_s2(units=None) -> list:
    """stage2 variant: every assembled unit raw file -> OUT/cells/s2_<B|F-blind>_s<seed>.json
    (`jc.s2_cell`, stage2_read's contract; `python -m experiments.stage2_read OUT/cells LOOK`).
    Writes a cell once; a unit not home is skipped (the reader refuses a missing
    run — it is never invented)."""
    if TAG not in S2_TAGS:
        raise rr.Refused("j24_launch: export_s2 is the stage2-contract variants' (--variant stage2|stage2mem|e2|e2b|e2c)")
    out, wrote = OUT / "cells", []
    out.mkdir(parents=True, exist_ok=True)
    redo = {b: (r, {f"{a}_s{sd}" for a, sd in cl}) for r, (b, cl) in RELAUNCH.items()}
    for u in units or list(SEEDS):
        if not raw_file(u).exists():
            continue
        raw = json.loads(raw_file(u).read_text())
        if ((raw.get("resumed") or {}).get("provisional") or RESUME.get(int(u))) \
                and int(u) not in COUNTED:
            print(f"unit {u}: PROVISIONAL (ruling 208) — held for the sitting, not exported",
                  flush=True)
            continue
        want = {f"{a}_s{sd}" for a, sd in cells(u)}
        if set(raw["cells"]) != want:
            raise rr.Refused(f"j24_launch: unit {u} holds {sorted(raw['cells'])}, not {sorted(want)}")
        for key, rec in raw["cells"].items():
            arm, _, sd = key.rpartition("_s")
            f = out / f"s2_{jc.S2_READER_ARM[arm]}_s{sd}.json"
            if f.exists():
                continue
            cell = jc.s2_cell(rec)
            cell.update(unit=int(u), pin=raw.get("pin"), job_id=raw["kernel"]["job_id"])
            r, keys = redo.get(int(u), (None, ()))
            if key in keys and not cell["complete"]:
                if not raw_file(r).exists():
                    continue     # its one relaunch is not home: written then, never twice
                rr_ = json.loads(raw_file(r).read_text())
                cell = jc.s2_cell(rr_["cells"][key])
                cell.update(unit=int(r), pin=rr_.get("pin"), job_id=rr_["kernel"]["job_id"],
                            relaunch_of=int(u), first_error=str(rec.get("error", ""))[:300])
            f.write_text(json.dumps(cell, indent=1) + "\n")
            wrote.append(f.name)
    return wrote


def chain(seeds: list, pin: str, sleep=time.sleep, kernel_fn=None) -> dict:
    """Each seed's segments back to back (one Kaggle session held). A refused or
    failed seed is logged and the chain goes on; the launcher's guard (dirt,
    unpushed HEAD) is waited out, never bypassed."""
    kernel_fn = kernel_fn or kernel
    done = {}
    for seed in seeds:
        seg, waits = resume_point(seed), 0   # a re-launched chain picks up where its
        if seg and not raw_file(seed).exists() and not rr.resumable(   # segments stop
                json.loads(seg_file(seed, seg - 1).read_text())):
            try:                             # all home, nothing carried: assemble only
                last = json.loads(seg_file(seed, seg - 1).read_text())
                assemble_home(seed, pin)
                bad = rr.failed_cells(last, list(last.get("cells") or {}))
                if bad:                          # S36: "home" only from the cell records
                    rr.segment_failed(f"{TAG}_s{seed}", seg - 1, bad, last)
                done[seed] = "home"
            except rr.Refused as e:
                done[seed] = f"refused: {e}"
            except rr.SegmentFailed as e:
                done[seed] = f"failed: {e}"
            print(f"CHAIN {TAG} s{seed}: {done[seed]}", flush=True)
            continue
        while True:
            try:
                r = kernel_fn(seed, pin, seg)
                if isinstance(r, dict) and r.get("next_segment"):
                    seg = r["next_segment"]
                    print(f"s{seed}: segment {seg - 1} home, carrying on", flush=True)
                    continue
                done[seed] = "home"
            except rr.Refused as e:
                done[seed] = f"refused: {e}"
            except RuntimeError as e:
                guard = ("Uncommitted changes" in str(e) or "Untracked experiment" in str(e)
                         or "is not on origin" in str(e))
                if guard and waits < rr.GUARD_RETRIES:
                    waits += 1
                    print(f"s{seed}: launcher guard; waiting {rr.GUARD_WAIT_S}s "
                          f"[{waits}/{rr.GUARD_RETRIES}]", flush=True)
                    sleep(rr.GUARD_WAIT_S)
                    continue
                done[seed] = f"failed: {str(e)[:300]}"
            break
        print(f"CHAIN {TAG} s{seed}: {done[seed]}", flush=True)
    print("CHAIN DONE", json.dumps({str(k): v for k, v in done.items()}), flush=True)
    return done


def main(argv):
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["cell", "job", "kernel", "chain", "timing", "assemble",
                                      "export"])
    p.add_argument("--arm")
    p.add_argument("--seed", type=int)
    p.add_argument("--T", type=int)
    p.add_argument("--out")
    p.add_argument("--partial", default=None)
    p.add_argument("--carry-dir", default=None)
    p.add_argument("--resume-from", default=None)
    p.add_argument("--deadline", type=float, default=None)
    p.add_argument("--pin")
    p.add_argument("--segment", type=int, default=0)
    p.add_argument("--seeds", type=int, nargs="+", default=None)  # None = the variant's
    p.add_argument("--variant", default="j24", choices=sorted(VARIANTS))
    p.add_argument("--venue", default="kaggle-cpu", choices=VENUES)   # timing only (ruling 217)
    a = p.parse_args(argv)
    set_variant(a.variant)
    if a.venue != "kaggle-cpu" and a.cmd != "timing":
        raise rr.Refused("j24_launch: --venue is the timing kernel's only")
    if a.cmd == "cell":
        if a.carry_dir is None:
            raise rr.Refused("j24_launch: a J24 cell always carries: --carry-dir")
        dev = device_check()
        rec = jc.run_cell_carried(a.arm, a.seed, a.T, carry_dir=a.carry_dir,
                                  resume_from=a.resume_from, deadline=a.deadline,
                                  partial_path=a.partial)
        rec.update(dev)
        Path(a.out).write_text(json.dumps(rec) + "\n")
    elif a.cmd == "job":
        print(job_body(a.seed, a.pin, a.segment))
    elif a.cmd == "kernel":
        kernel(a.seed, a.pin, a.segment)
    elif a.cmd == "chain":
        rr.chain_exit(chain(a.seeds or list(SEEDS), a.pin))
    elif a.cmd == "assemble":
        for sd in a.seeds or list(SEEDS):
            try:
                assemble_home(sd, a.pin)
                print(f"s{sd}: assembled -> {raw_file(sd)}", flush=True)
            except rr.Refused as e:
                print(f"s{sd}: refused: {e}", flush=True)
    elif a.cmd == "export":
        print("wrote", (export_s2 if TAG in S2_TAGS else export_race)(a.seeds), flush=True)
    elif a.cmd == "timing":
        timing(a.pin, a.T or TIMING_T, a.venue)


if __name__ == "__main__":
    main(sys.argv[1:])
