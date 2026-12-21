# Pre-registration — E3: the kind labels as a teacher (critic), not an eye (actor)

**STATUS: FROZEN 2026-12-16 07:40 UTC (JACK worker, J57; rulings 127(c), 135, 227, 228). Venue Kaggle
CPU, `j24_launch --variant e3`, 7 units (5 E3 seeds + 2 comparison units), cap 2 segments; the pin is
the commit that carries this line. No seed of any arm had run at the freeze.**

(drafted: STATUS: DRAFT 2026-12-14 15:35 UTC, re-drafted 12-15 21:30 under ruling 227 (actor = e2c's
H); ruling 228 written in 12-16 07:30 (JACK, J57) — five seeds, 4 of 5.)

## Ruling 228 (2026-12-16 06:50 UTC): FIVE seeds, every clause ≥ 4 of 5 (written before any seed)

- Seeds **3101–3105**. With n = 3 and one flat H seed (e2c s3102, ×1.02) "the labels teach" was
  near a coin. Every clause below keeps its multiplier and now needs **≥ 4 of 5** (0.8 of the seeds
  against 0.67 — stricter, nothing lowered).
- Comparison rows: 3101–3103 are e2c's E2CM-Z / E2CM-H (FROZEN `08af3686`), NOT re-run. 3104–3105
  have no e2c rows, so E3 runs its OWN **E2CM-Z, E2CM-H, E2CM-HY** on them at e2c's frozen settings
  (`pilot_b2.PILOT_E2CM_ARMS`, byte-unchanged), 300k. They are E3's rows only: e2c's read is NOT
  reopened and its "H credited" is not re-scored by them. HY is run (ruling 228 names it) but enters
  no clause below.
- Units (`j24_launch --variant e3`, cap 2 segments): units 1–5 = seed 3101+i's E3-A (360k) + E3-X
  (300k); unit 6 = E2CM-Z/H/HY on 3104; unit 7 = the same on 3105.
- Price: 5 × ≈ 3.6 (E3 units, 27.51 dec/s timed) + 2 × ≈ 3.7–5 (e2c's Z binds at 22.82 dec/s,
  300k ≈ 3.65 h) ≈ **26–28 Kaggle-CPU kernel-h**.
- Late / tail made explicit (it was implied by "≥ 0.8 × its own late"): **late = finished lives
  STARTING in [150k, 300k)** (the teacher present; E3-X and the E2CM rows end at 300k so this is
  their whole late half); **tail = finished lives starting in [300k, 360k)** (E3-A only). Cells by
  `jc.s2_cell` (`late_to`, `tail_meals_per_life`; planted test in `tests/test_j24_launch.py`).

## Since drafted — ruling 227 (2026-12-15 20:58 UTC): the actor is H, not NB (text, JACK 21:30)

- J53's e2b is READ (`STAGE2_PREDICTION.md` §11): S did not eat, and NB HARMS B 3/3 (×0.10–0.29
  of Z) for a cause E3 does not touch (width/scale, PRIORS §35). A miss on NB could not be told
  from that harm. e2c (§11 (b)) credited **H**, the mouth-named eye (256-wide, eats 2/3, learned
  from his own meals). **Ruling 227: E3's actor is e2c's H byte-for-byte in every arm; NB (A) is
  not run.** The previous text (actor NB, comparison row E2B-NB) stays in git history.
- Comparison rows, NOT re-run, seeds 3101–3103 (e2c, FROZEN `08af3686`, pin `837b11c7`), late
  meals a life: **E2CM-Z** 2.91 / 1.21 / 1.65; **E2CM-H** 9.54 / 1.24 / 10.92.
- Every multiplier, the E3-X control, the VOID clause and the 0.8 tail bar are UNCHANGED; only H
  stands where NB stood. Said plainly: **"E3-A eats" (> 2 × Z) no longer discriminates** — H alone
  already eats 2/3, so E3-A could pass it with the labels doing nothing. **"The labels teach"
  (> 1.5 × max(E2CM-H, E3-X), ≥ 2 of 3) carries the test.** Arithmetic of that bar on file today:
  E3-A must beat 14.31 / 1.86 / 16.38 late meals a life on 3101 / 3102 / 3103 (or 1.5 × E3-X if
  higher) — s3102, where H was flat, is the easy seed; the other two ask for ≥ 1.5 × an eye that
  already eats.
- The critic sees the actor's observation (Baisero–Amato unbiased form): H's 256 lift numbers +
  the body/needs block, and the labels beside them. E3 changes the CRITIC's input only — no
  trunk, no gate, no second fix (ruling 227).
- Ruling 227's sequence: (1) this text; (2) build E3-A / E3-X + planted test (box < 15 CPU-min);
  (3) ONE timing cell on a seat no ranked order claims; (4) do NOT freeze or seat seeds — the
  12-16 sitting places E3 beside the race-eye and trunk questions.
- **(2) BUILT 12-15 21:30 (JACK):** `experiments/teacher_labels.py` (`TeacherLabels` appends the
  80 `bins16` kind numbers of the SAME decision, rebuilt from the namebits eye's own ray cast;
  E3-X a 10k ring read through a fixed-seed derangement; `LabelBlindActor` = sbx's actor on
  obs[:-80]; critic sbx's default on all of it), arms `pilot_b2.PILOT_E3_ARMS`, `critic="teacher"`
  in `pilot_b.make_b`. `tests/test_e3_teacher_labels.py` ALL PASS: labels == a separate
  kind-painted bins16 world's vision on 302/302 decisions incl. a forced new life (planted
  one-ahead shift differs); actor part == E2CM-H obs byte-for-byte; E3-X 0 rows equal to now's,
  0 alien rows; blind actor unmoved by label noise, plain actor moved (planted). Smoke 1,200
  decisions both arms train end to end. NOT yet: the ring in a chain carry (`j24_chain`), a
  `j24_launch --variant e3`, the timing cell (3).

## The question

On the labelled eye (`bins16`, kinds handed to him) brain B eats at the ceiling (33.11, 10/10).
On an eye that is not handed the kinds (E2, row128 `paint="name"`) it fell 3/3, and J53 found that
eye carried food bearing at chance; the fixed eye `namebits` carries it at half of `bins16`'s
probe accuracy (ridge 0.308 vs 0.566). Rule 2 says the labels may stand AROUND him, never inside
him. E3 asks: if the labels train only his CRITIC (a teacher used during learning) while his
ACTOR sees only the unlabelled eye, does he eat — and does the skill survive the teacher leaving?
(OUTSIDER 12-06 §3 E3.)

## Prior (published) — PUBLISHED_PRIORS §5, "Labels as a teacher"

Asymmetric actor-critic (Pinto 2017, 1710.06542): privileged state to the critic, raw senses to
the actor, "significantly improves performance". Unbiased form (Baisero & Amato 2022,
2105.11674): the critic gets the actor's observation AND the state, not the state alone.
Prediction (OUTSIDER): it eats between the unlabelled eye and S2-B on `bins16`.

## Arms (one Kaggle CPU kernel a seed)

All arms: S2-B exactly as e2c's arms (K1, ruling 185's settings, `ent_coef="auto"`,
`terminal_obs="dying"`, world `s2`, VecNormalize clip 10, no dark eye), actor eye `row128` /
`paint="namebits"`, `eye_frame="body"`, re-read through **`mouth_eye="H"`** (`MouthEye`, vision
1152 → 256) — E2CM-H's settings byte-for-byte. The ACTOR is identical in every arm.
- **E3-A** (the test): critic input = the actor's full observation (H) + the `bins16` kind
  channels of the same decision (Baisero–Amato unbiased form). Labels normalised by the same
  VecNormalize.
- **E3-X** (control that MUST fail): critic input = actor observation + `bins16` channels taken
  from a different decision (a fixed-seed permutation over a 10k-decision ring) — same width,
  same scale, no information about now. If E3-X eats like E3-A, the gain is width/capacity, not
  the labels.
- Comparison rows, NOT re-run: e2c's **E2CM-Z** (blind floor) and **E2CM-H** (same actor, plain
  critic), same seeds, same T, same pin family.

## The teacher leaves (END-FIT row 2)

At 300k, each E3-A life continues 60k decisions with the critic's label channels ZEROED (the
critic keeps its weights and keeps learning; the actor unchanged). This is what "still learning
on a person's machine with no labels" looks like.
Built (12-15 21:50): the 80 label numbers are emitted as RAW zeros before VecNormalize (which keeps
its stats and keeps updating) from the 300,000th decision, counted over decisions across lives
(`TeacherLabels(leaves_at=)`, `E3_LEAVES_AT`); E3-X has no tail. Where to zero is not said above;
raw zeros is the literal reading — the sitting may rule post-normalisation zeros instead.
Tail 50k → **60k** (12-15 22:40, DRAFT, before any seed): a carried cell is cut only on whole
20k chunks (`chunk_rule`: T % 20,000 == 0); 350k is not whole and the cell refuses. 60k is the
smallest whole tail ≥ the drafted 50k; the 0.8 bar and every other clause unchanged.

## Seeds, size

Seeds 3101–3103 (e2c's, paired). T 300k + 60k (E3-A only). Two cells a kernel + the tail.
Timing cell first (new shape: a critic wider than the actor). Price to be written after it.
**Timing HOME (12-16 02:22, JACK):** `jack-cpu-1797386263` (Kaggle CPU, pin 23eac42f, launched by the
01:40 waiter on k1b u1's freed seat): E3-A 27.51 / E3-X 27.51 dec/s, setup 18.5 s. Price: the
slowest cell is E3-A's 360k → 360,000 / 27.51 ≈ 3.6 h a seed-kernel (one segment, under the 7.5-h
cap) → 3 seeds ≈ 11 Kaggle-CPU kernel-h. Price only; nothing frozen or seated (ruling 227 (4)).

## The bar (written before any seed)

Late = lives starting ≥ 150k; tail = lives starting in 300k–360k.
(Ruling 228: every "of 3" below is now **≥ 4 of 5**, seeds 3101–3105; the 2-of-3 text is kept
struck so the change is visible.)
- **E3-A eats**: late meals a life > 2 × E2CM-Z's, on ~~≥ 2 of 3~~ **≥ 4 of 5** seeds (does NOT discriminate: H alone eats 2/3).
- **The labels teach**: E3-A late meals a life > 1.5 × max(E2CM-H, E3-X), on ~~≥ 2 of 3~~ **≥ 4 of 5** seeds. **This clause carries the test.**
- **Control fails**: E3-X ≤ 1.5 × E2CM-H on ~~≥ 2 of 3~~ **≥ 4 of 5**. If E3-X fails to fail, the read is VOID.
- **Survives the teacher leaving**: E3-A tail meals a life ≥ 0.8 × its own late, on ~~≥ 2 of 3~~ **≥ 4 of 5**.
- A seed lost (a cell errors after ruling 197's one relaunch) is read at the n the clauses still
  allow (4 of 4 left), never by a swapped seed.
- A run with no late life is refused by name; its seed counts as neither.

## What each reading means

- Eats, teaches, survives → the labels can leave his body; E3-A is a candidate B arm for the
  re-drafted race on the unlabelled eye. INBOX first line.
- Eats, teaches, does NOT survive → a teacher he cannot take home: fails END-FIT row 2; recorded,
  not seated; the forge looks at distilling the critic (LBC-style) next.
- Does not teach → labels in the critic do not help B on this eye; the eye question goes to J53/J54.
- A pilot (5 seeds, 300k): a direction, not a race verdict.

## Settings that differ from S2-B as raced

1. Actor eye `bins16` → `row128`/`namebits` re-read through `mouth_eye="H"` (as e2c's E2CM-H).
2. Critic input widened by the `bins16` kind channels (E3-A) or permuted ones (E3-X).
3. Seeds 3101–3105 (ruling 228); n = 5; T 300k (+60k tail on E3-A).
4. No eye blackout (E2's 1b).

## RESULT — read ONCE 2026-12-21 (JACK, J57; `experiments.e3_read`, record `/data/jack-logs/e3/reads.jsonl`)

All 7 units home whole (rc 0, every cell at its T); u6/u7 exported 12-21, refusal pre-check 0 refusals. Late meals a life:

| seed | E3-A (tail) | E3-X | E2CM-H | E2CM-Z | eats | teaches | control fails | survives |
|---|---|---|---|---|---|---|---|---|
| 3101 | 2.49 (3.79) | 11.13 | 9.54 | 2.91 | no | no | yes | yes |
| 3102 | 22.40 (19.29) | 6.45 | 1.24 | 1.21 | yes | yes | no | yes |
| 3103 | 13.27 (17.83) | 12.65 | 10.92 | 1.65 | yes | no | yes | yes |
| 3104 | 7.32 (9.60) | 10.00 | 2.12 | 1.92 | yes | no | no | yes |
| 3105 | 1.17 (3.85) | 1.45 | 3.25 | 1.60 | no | no | yes | yes |

eats 3/5 (need 4) ✗ · **teaches 1/5** ✗ · control fails 3/5 ✗ · survives 5/5 ✓.
**BRANCH (reader): VOID — E3-X did not fail: the gain is width / the extra channels, not the labels.**
Per the order: said so, closed. The teacher's labels given to the critic did not teach him to eat through H
on 4 of 5 seeds; where E3-A ate well (3102, 3104) the label-free twin E3-X ate as well or better on 3104,
and on 3101 E3-X out-ate E3-A ×4.5. A pilot (5 seeds, 300k): a direction, not a race verdict. H stands as
the race-eye; the teacher is closed for stage 2.
