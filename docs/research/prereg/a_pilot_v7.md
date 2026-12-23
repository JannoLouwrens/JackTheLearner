# A-V7: does brain A find food by his eye in the new room? (ORDERS J69, ruling 260)

**STATUS: DRAFT 2026-12-23 (JACK worker). Nothing has flown. The 12-24 sitting freezes, changes or drops it; if usage stops the sittings before 12-25, a worker may freeze
it as written once both launch conditions hold.** A pilot: no verdict on brains, no ledger row.

## Prior

- Published: DreamerV3 leads where memory is needed at ≤ 1M decisions (PUBLISHED_PRIORS §1, §36). Its own egocentric foraging rows (DMLab, regrowing mushrooms) are at 25M
  decisions with a 200M-parameter model (§5). We found no published blind twin of a world-model learner that forages (`a_eye_paired.md`).
- Ours, on eye H in today's room, late meals per 1k decisions **lived** (see "The unit"): A seeing 1.55 / 2.02 / 2.23 / 1.88, one blind A 0.86, one A that never trains 0.38.
- In THIS room no learner has lived. Hand foragers (`stage2_venue_own.md`, all meals per 1k): told and remembering 5.78, plain 2.33.
- **Prediction: NOT SHOWN.** Food is seen at 1.5 m only, so the eye helps less here than on H, where the one pair we have was 2.6 ×.

## Terms

| term | value |
|---|---|
| learner | brain A as every pilot flew it (`a2off`, 300,000 decisions, four worlds at once) |
| world | `v7` = J68's `L7-B`, byte for byte: 18 m, anchored food, food seen at 1.5 m, walls and water at 8 m, `bins16`, dark spells |
| blind twin | `v7z` = J68's `L7-Z`: the eye's numbers are zeros, all else identical, same input width, so the same nets |
| seeds | **5201, 5205, 5209, 5213** (ruling 268), a seeing and a blind life on each = 8 lives, pair by pair, who flies first alternating |
| venue | Kaggle T4 only, one life a session, cut at 3.9 h; W52's 30 h (opens Sat 12-26 00:00Z) |
| number | meals per 1,000 decisions lived in 150k–300k, all four worlds together, every life prorated, unfinished ones too |

## Rule, read once (`experiments.brain_a.a_v7 read`)

**"A eats here by his eye" ⇔ seeing ≥ 2 × its own blind twin on ≥ 3 of 4 seeds.** Seeing must be above zero. Otherwise "not shown", which does not mean he ignores the eye.
- A life counts if it lived ≥ 100,000 of its 150,000 late decisions. A pair with a life that does not count is lost, and no life is flown twice. If the lost pairs could have
  decided it, the read says "not answered".
- Beside, deciding nothing: both curves by 50k.

How often the rule says yes (simulated, 200,000 draws; "scatter" = sd / mean between seeds, unknown here):

| true seeing / blind | scatter 0.15 seeing, 0.35 blind | 0.35 both | 0.6 both |
|---|---|---|---|
| 1 (the eye is worth nothing) | 0.000 | 0.002 | 0.023 |
| 2 | 0.39 | 0.31 | 0.31 |
| 2.5 | 0.77 | 0.61 | 0.50 |
| 3 | 0.94 | 0.82 | 0.65 |

So a yes can be trusted; a no is weak: a true doubling is missed about two times in three.

## It launches only if

(12-23 11:38: J67's gate did NOT name V7, so as written this page does not launch.) `a_v7 may` says so, from the once-only read records: this page is FROZEN, J67's gate names V7, and L7 says B eats or told pays. Each life also needs
4.5 h left by `kaggle quota` (priced 4.0 + 0.5). A meter that cannot be read counts as no hours.
`a_v7 fly`, detached from a clean worktree at the frozen pin, does all eight and the read unattended. A life that is not whole stops it.

    git worktree add --detach /data/wt/jack-a-v7 PIN
    JACK_REPO=/data/wt/jack-a-v7 JACK_WATCHER=gpu scripts/launch_detached.sh /data/jack-logs/brain_a/a_pilot_v7.log \
        /data/venvs/jackthelearner/bin/python -m experiments.brain_a.a_v7 fly

**Price.** The last five lives took 3.45–3.54 h. This room costs 3 % more CPU a decision than H's (7.4 against 7.2 ms, box). 8 × ≈ 3.55 ≈ **28.4 T4-h of 30**. No spare life
fits. If the lives run long, the eighth meets the 4.5 h floor and waits for the next week.

## The unit (found while building this reader, 12-23)

Brain A's rates in `a_pilot_h2.md`, `a_pilot_hz.md` and the pages that quote them are **4 × too small**: they divided by run-wide steps summed over A's four worlds (600,000)
where he lived 150,000 decisions. Every line on those pages compares A with A, so no line moves. Every comparison with brain B's rates was wrong. This reader counts decisions lived,
as B's do, and a known-answer test holds it there.

## The seeds (ruled 12-23, 268)

**As ordered, 5201–5204, the four seeds were not four separate worlds.** sheeprl gives A's four worlds the seeds s, s+1, s+2, s+3 (`dreamer_v3_5.py:537`; the h lives' own logs show it). So 5201 and 5202 share three of
four rooms and their order of layouts. Ruled: **5201, 5205, 5209, 5213**, 16 different rooms at the same price; a test holds them at least 4 apart. The older A pilots
(4103–4106) had the same overlap.

## What it cannot show

A against B (B lives one world at a time, on another machine); that A remembers or plans; that he learned anything the never-trains twin would not do: no such twin flies here. A
yes says the eye doubles his meals in this room at 300,000 decisions, no more.

## Checked

`tests/test_a_v7.py` (jack-std): the seeing world equals J68's byte for byte through a death, and the blind one differs in the eye alone; the job equals A-H2's but for name, seed,
world and cut; each line is reached; a short, foreign, dead or missing life does not count; nothing flies on a draft, a missing read, a failed gate, a failed L7 or an unreadable
meter; no life flies twice; it reads once. Not shown: a gradient step in this room (the input shape is A-S2's, which flew).

## RESULT

(not read)
