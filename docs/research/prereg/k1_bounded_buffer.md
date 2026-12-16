# k1_bounded_buffer — does K1 keep him eating when his replay cannot hold his whole life? (J55)

**STATUS: FROZEN 2026-12-15 10:09 UTC (JACK worker, rulings 127(c), 212, 224). Venue Kaggle CPU,
priced by timing kernel `jack-cpu-1797326588` @`afe3b0da` (item 4 below); `max_segments` 4.
Arms W/F/R + lr-0 twin, seeds 3301–3303 (twin 3301), T 1M, the forge's ruler and the rule below
are as drafted; the 300k-FIFO 4th cell is NOT added (no 4-cell wall was measured → the draft's
default). No seed of any arm had run at the stamp. Read ONCE by `k1b_read` when all four units are home.**
(drafted: STATUS: DRAFT 2026-12-14 (JACK, J55). Not frozen; no seed has run. Freezes by
the worker itself (rulings 127(c), 212) once the "Owed before a freeze" list is
struck through — terms below move only before that line is stamped.)

## Question
B's learning rule K1 (full network resets every 50k decisions, replay and
temperature kept) holds its seat BY VERDICT (J18, ruling 153: late sustained
rate 0.86–0.97 vs plain SAC 0.00, forge rung L, 1M). Every one of those runs
kept the WHOLE life in replay (`pilot_b.make_b`: `buffer_size = max(T, 50k)`,
never evicts). A person's machine cannot: at ≈ 1 KB a decision a month-long
life is tens of GB. **With a bounded replay, does S2-B still eat late at 1M?**
This is PUBLISHED_PRIORS §10 "What the record does NOT answer" (a), and END-FIT
row 2 ("still learning on their machines").

## Prior — why it could lose either way (PUBLISHED_PRIORS §10, re-checked 12-09)
- Against the FIFO arm: Nikishin 2022 (2205.07802) — emptying the buffer at a
  reset "nullifies" progress; their working bounded recipe resets only the last
  3 layers on a 100k FIFO, not the whole net. AltNet 2025 — SAC with resets,
  buffer 1M → 400k FIFO: "noticeable decline" (no number extractable). Fedus 2020
  (2007.06700): 100k vs 1M −31.9 % at fixed replay ratio (Rainbow). Wang & Ross
  2019 (1906.04009): SAC 0.1M learns fastest then plateaus below 1M. Full resets
  on a cut buffer are the record's failing combination; ours is exactly that.
- For the reservoir arm: CLEAR (1811.11682) — a reservoir of 5M in 900M frames
  matches 50M (50/50 new/replay); Isele & Cosgun 2018 — 1k FIFO forgets, a
  reservoir does not. Never shown with SAC + full resets.
- For "all hold": K1 rescues a COLLAPSE here, not primacy bias (§1 l.195); the
  world is one continuing, stationary world, so the last 100k decisions may
  already cover what he needs to relearn after a reset.
- §10's stated guess (written 12-09, before this draft): FIFO −15…−30 % late,
  deeper post-reset dips; reservoir within 10 % of whole-life.

## Learner and world — S2-B exactly, one thing changes: the replay
`pilot_b2.PILOT_S2_ARMS["S2-B"]` byte-identical in every other key: B20-bins16
(bins16 eye, kind paint, body frames, terminal_obs "dying", ent_coef auto, gSDE,
LN 2×256, lr 3e-4, batch 256, tau 0.005, γ 0.995, warmup 5,000, 32 updates
every 32 decisions), K1 resets 50k…950k (19), the race world's dark eye
(eye_blackout, ρ 1/500). T = **1,000,000** decisions a cell.

| arm | replay | memory held |
|---|---|---|
| **K1-W** (whole life, today's) | `buffer_size = T` (never evicts) | up to 1M |
| **K1-F** (FIFO) | `buffer_size = 100,000`, SB3's circular buffer (oldest evicted) | 100k |
| **K1-R** (FIFO + reservoir) | 100k FIFO **plus** a 200k reservoir filled by Vitter's Algorithm R over EVERY transition seen (transition n kept with probability 200k/n, replacing a uniform slot); each batch of 256 = 128 from the FIFO + 128 from the reservoir (CLEAR's 50/50) | 300k |
| **K1-W-lr0** (twin, seed 3301 only) | as K1-W, lr 0 | the must-fail control |

Resets keep BOTH stores in K1-R (K1's rule: replay kept). A reset never empties
anything in any arm.

**Confound, said now:** K1-R holds 3× K1-F's memory. If R holds and F falls,
"composition" and "size" are not separated; a 300k FIFO arm would separate them
(open for the freeze: a 4th cell a unit if the timing cell shows 4 cells fit a
Kaggle CPU kernel at ≤ 1.25× the 3-cell wall; default: not added, the reading
says "R holds — size or composition, not separated").

## Seeds, units, size
- Seeds **3301, 3302, 3303** (fresh: no pilot, race, forge or prereg names them,
  grep 12-14). Paired: every arm on every seed.
- ONE Kaggle CPU unit a seed, three cells (W, F, R) — S10's shape (3 cells a
  kernel, 15.6 kernel-h a 1M unit at 17.8 dec/s, two 12-h sessions with one
  carry). The twin is its own 1-cell unit on seed 3301 (≈ 12–15 kernel-h).
- Price: 4 units ≈ 60 kernel-h, 0 GPU. Seated by rank (J55 = rank 3 in ruling
  211's seat order), ONE unit first (order's "seat ONE unit").

## Score — the forge's frozen ruler, unchanged
`experiments/forge/metric.sustained_rate(lives, 1_000_000, late_frac=0.5)` —
share of late-half lives sustained by the harness mark (reached the cap AND
intake ≥ basal drain), metric hash as frozen in r2 (`ff3b4635…`); a crashed,
NaN or cut cell scores 0 and counts against its arm. Tie-break / beside: late
meals a life over the same lives; the post-reset dip (meals in the 5k decisions
after each reset vs the 5k before), deciding nothing.

## Rule (frozen 12-15 10:09)
Per seed s, r_X(s) = score(K1-X, s) / score(K1-W, s).
Two gates, evaluated in this order, each BEFORE and independently of any arm's
branch (ruling 219 (c), amended 12-15 before any freeze or seed: the draft's
twin clause read "< 0.10 **and below K1-W** on 3301", so a K1-W that simply
failed on 3301 could trip the world-leak gate — the overlap 219 forbids):
- **VOID (the world leaks)** iff the lr-0 twin's own score on 3301 ≥ **0.10**.
  Floor fixed here, before launch: r2's never-trains twin `B+K1-lr0` on this
  world family (`bins16`, S2-B, same ruler) read mean **0.020** over its rung
  seeds (`experiments/forge/rounds/r2/reads.jsonl`, look 1); 0.10 = 5 × that.
  r2 ran 300k, this runs 1M; an lr-0 policy never changes, so its late-half
  share has no reason to grow with T — the 1M twin is not on file, and that is
  the assumption this floor carries. The twin is compared to the floor only,
  never to K1-W. VOID → no arm is read; INBOX line.
- **NOT JUDGED (the reference did not eat)** iff K1-W scores < 0.176 on ≥ 2/3
  seeds (r2's ruler line: half of J32's 0.352). → no arm is read; INBOX line,
  nothing re-drafted on the same seeds. Both may print; each is its own fact.
- For each bounded arm X ∈ {F, R}:
  **HOLDS** = r_X ≥ 0.80 on ≥ 2 of 3 seeds ·
  **FALLS** = r_X < 0.50 on ≥ 2 of 3 seeds ·
  else **DEGRADES** (its own row: "eats late, at a cost", the mean r said).
  A seed with K1-W = 0 is read as r = 1 if X = 0 too, r = ∞ (counts ≥ 0.80)
  if X > 0.
- Branches (the order's): F FALLS, R HOLDS → K1's verdict carries "with a
  reservoir", END-FIT row 2 names the buffer, R enters `FORGE_POOL.md`. · both
  HOLD → K1 stands bounded; CHAMPIONS says so. · both FALL → INBOX first line:
  "keeps learning" is unproven on a person's machine; the forge's next round is
  drawn from §10 (candidate 3, partial resets on 100k). · any DEGRADES → said as
  measured; no extension without a sitting.
- Read ONCE, by a reader with a planted test; a cell not home whole is re-run
  from its last whole carry, never read short.
  Reader BUILT 12-15 (before freeze): `experiments/k1b_read.py` (the gates coded
  apart, VOID first; refuses a draft, a moved metric hash, a cut or missing cell,
  a second read); `tests/test_k1b_read.py` ALL PASS, pre-219 twin-vs-W mutant caught.

## Owed before a freeze (build, not judge)
1. ~~`pilot_b.make_b(buffer_size=None, replay_buffer_class=None)`~~ BUILT
   12-14: None = today's `max(T, 50k)`, no class key (call byte-equal to the
   pre-12-05 literal); `tests/test_make_b_buffer_knobs.py` ALL PASS (jack-std:
   real sbx, a 1k bound holds 250..1249 after 1,250 adds = FIFO); mutant that
   ignores `buffer_size` caught. Arms do not forward it yet (item 3).
2. ~~`experiments/reservoir_buffer.py`~~ BUILT 12-14 (`FifoReservoirBuffer`;
   batches INTERLEAVED FIFO/reservoir so each of sbx's 32 slices of one draw
   is exactly 50/50; `tests/test_reservoir_buffer.py` ALL PASS on jack-std:
   χ² p 0.878 over 40 buffers, always-replace mutant through the real `add`
   p < 1e-300, pickle carries the rng, sbx learns 2,016 Pendulum decisions
   through it via `make_b`, finite). As drafted: SB3 `ReplayBuffer` subclass, FIFO 100k +
   Algorithm-R reservoir 200k, 50/50 batches; planted test: after N ≫ cap
   transitions the reservoir's index histogram is uniform over [0, N)
   (χ² p > 0.01 over seeds) and a FIFO-only mutant (recent-biased) is caught;
   sbx learns 2k decisions finite through it.
3. ~~Arms + chain carry~~ BUILT 12-14 (`9025b70b` arms; carry: `j24_chain`
   K1B_ONLY forwards the three keys to `make_b`, the reservoir rides SB3's
   replay pickle, the load refuses a wrong class / bound / seen-count).
   `tests/test_k1b_chain.py` ALL PASS (jack-std, smoke seed 951, FIFO 200 +
   reservoir 150, K1 resets 160/300/420): K1B-R and K1B-F cut twice == unbroken
   (lives, trace, actor weights, seen 576); emptied reservoir differs; zeroed
   seen refused; R carry read as F refused; mutant (carried path drops the
   keys) caught. The carried record adds eye_blackout + memfloor as every
   S2-B cell's does. As drafted: arms `PILOT_K1B_ARMS` (K1-W, K1-F, K1-R, K1-W-lr0) as a SEPARATE dict,
   S2-B byte-identical; chain carry must save and restore BOTH stores and the
   reservoir's seen-count + rng (cut == whole test, `j24_chain` shape).
4. ~~Timing cell~~ HOME 12-15 09:41 (`jack-cpu-1797326588`, Kaggle CPU, nproc 4, 3 cells × 20k
   on 3391–3393, pin `afe3b0da`, run 1072 s, setup 19 s; `/data/jack-logs/k1b/timing_kernel.json`):
   W **19.69**, F **21.63**, R **20.52** dec/s (S10 17.8). W binds: 1M ≈ **14.1 h** a unit → two
   7.5-h segments with ≈ 6 % headroom; **`max_segments` 4** kept (2× slack for a slow host or a
   cut segment). The twin (one W-shaped cell, lr 0) priced at W's rate. Family 4 × 14.1 ≈ **56
   kernel-h**, 0 GPU (draft 60). The 4-cell wall was NOT measured (the kernel ran 3 cells) → the
   300k-FIFO line stays out by the draft's default; the reading says "R holds — size or
   composition, not separated" if R holds and F falls. Rule "(proposed)" above is frozen as written.
5. ~~Carry size~~ CHECKED 12-14 (box, by ratio): a unit's three buffers hold
   1M + 100k + 300k = 1.4M transitions vs an S2-B unit's 3 × 1M = 3.0M, same
   layout (obs+next_obs+act float32, `optimize_memory_usage` off in both), so a
   K1B unit's replay carry is 0.47 × the S2-B unit's that already flies — holds
   whatever the eye width. At the default world's 74-wide obs: W 0.64 / F 0.06 /
   R 0.19 GB, unit 0.89 GB (S2-B 1.91). The real bins16 width was NOT built here.
   The lr-0 twin is one W cell (0.33 × S2-B unit).

## Settings that differ from the published recipes
Full resets (Nikishin's bounded recipe: last 3 layers); SAC + gSDE + learned α,
not DrQ / Rainbow / IMPALA; one stationary world, not Atari / DMC / task
sequences; 1M life (CLEAR 900M, streaming 20M); 3 seeds; reservoir 50/50 batch
split from CLEAR, its capacity (200k) and FIFO (100k) from the order, not tuned.

## RESULT — read ONCE 2026-12-16 14:23:14Z (JACK, J55)
`PYTHONPATH=. jack-std python -m experiments.k1b_read` (tests/test_k1b_read.py ALL PASS just before);
receipt `/data/jack-logs/k1b/reads.jsonl` (1 line), stdout `/data/jack-logs/k1b/read_once_stdout.txt`.
All 10 cells home whole (`chains/k1b_s1..4.json`; rc 0, cut none, 1,000,000 decisions each; none zero-scored).
- **VOID gate: ok** — lr-0 twin s3301 = **0.000** (floor 0.10).
- **NOT JUDGED gate: ok** — K1-W (whole-life buffer) **0.750 / 0.831 / 0.831** (line 0.176).
- **K1-F (FIFO 100k): FALLS** — r 0.249 / 0.336 / 0.287 (falls 3 of 3; scores 0.187 / 0.279 / 0.239).
- **K1-R (FIFO 100k + reservoir 200k): HOLDS** — r 1.044 / 0.908 / 0.500 (holds 2 of 3; scores
  0.783 / 0.754 / 0.416). Seed 3303 sits at r 0.5004, between the bars (not a fall, not a hold).
- **Branch fired: F FALLS, R HOLDS** → K1's verdict carries "with a reservoir"; END-FIT row 2 names
  the buffer; R enters `FORGE_POOL.md`. As written before the run (item 4): the 300k-FIFO line was
  never run, so **"R holds — size or composition, not separated"**: R keeps 300k transitions, F 100k.
  Matches the record's direction (Nikishin 2022 / AltNet 2025: resets on a small FIFO lose progress).
  3 seeds, one world, 1M decisions; nothing here was tested on a person's machine.
