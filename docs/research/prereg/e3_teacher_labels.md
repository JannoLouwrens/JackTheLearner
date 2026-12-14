# Pre-registration — E3: the kind labels as a teacher (critic), not an eye (actor)

**STATUS: DRAFT 2026-12-14 15:35 UTC (JACK worker, ORDERS Next-up 2). NOT frozen. No run before
J53's four-eye read (`e2b_why_blind.md`) is written (order). Nothing below is built. No seed of
any arm has run.**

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

All arms: S2-B exactly as J53's arms (K1, ruling 185's settings, `ent_coef="auto"`,
`terminal_obs="dying"`, world `s2`, VecNormalize, no dark eye), actor eye `row128` /
`paint="namebits"`, `eye_frame="body"`. The ACTOR is identical in every arm.
- **E3-A** (the test): critic input = the actor's full observation + the `bins16` kind channels
  of the same decision (Baisero–Amato unbiased form). Labels normalised by the same VecNormalize.
- **E3-X** (control that MUST fail): critic input = actor observation + `bins16` channels taken
  from a different decision (a fixed-seed permutation over a 10k-decision ring) — same width,
  same scale, no information about now. If E3-X eats like E3-A, the gain is width/capacity, not
  the labels.
- Comparison rows, NOT re-run: J53's **E2B-Z** (blind floor) and **E2B-NB** (same actor, plain
  critic), same seeds, same T, same pin family. If J53's S arm eats, BOTH E3 arms use S's conv
  encoder for the actor and the critic's eye part (the labels concatenated after it), and the
  comparison row is E2B-S instead of E2B-NB — fixed at freeze, before any seed.

## The teacher leaves (END-FIT row 2)

At 300k, each E3-A life continues 50k decisions with the critic's label channels ZEROED (the
critic keeps its weights and keeps learning; the actor unchanged). This is what "still learning
on a person's machine with no labels" looks like.

## Seeds, size

Seeds 3101–3103 (J53's, paired). T 300k + 50k (E3-A only). Two cells a kernel + the tail.
Timing cell first (new shape: a critic wider than the actor). Price to be written after it.

## The bar (written before any seed)

Late = lives starting ≥ 150k; tail = lives starting in 300k–350k.
- **E3-A eats**: late meals a life > 2 × E2B-Z's, on ≥ 2 of 3 seeds.
- **The labels teach**: E3-A late meals a life > 1.5 × max(E2B-NB, E3-X), on ≥ 2 of 3 seeds.
- **Control fails**: E3-X ≤ 1.5 × E2B-NB on ≥ 2 of 3. If E3-X fails to fail, the read is VOID.
- **Survives the teacher leaving**: E3-A tail meals a life ≥ 0.8 × its own late, on ≥ 2 of 3.
- A run with no late life is refused by name; its seed counts as neither.

## What each reading means

- Eats, teaches, survives → the labels can leave his body; E3-A is a candidate B arm for the
  re-drafted race on the unlabelled eye. INBOX first line.
- Eats, teaches, does NOT survive → a teacher he cannot take home: fails END-FIT row 2; recorded,
  not seated; the forge looks at distilling the critic (LBC-style) next.
- Does not teach → labels in the critic do not help B on this eye; the eye question goes to J53/J54.
- A pilot (3 seeds, 300k): a direction, not a race verdict.

## Settings that differ from S2-B as raced

1. Actor eye `bins16` → `row128`/`namebits` (as J53's NB).
2. Critic input widened by the `bins16` kind channels (E3-A) or permuted ones (E3-X).
3. Seeds 3101–3103; n = 3; T 300k (+50k tail on E3-A).
4. No eye blackout (E2's 1b).
