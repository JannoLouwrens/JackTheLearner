# Pre-registration — the same lives judged by staying alive, beside meals (no new life; OUTSIDER 12-23 E3, OVERSIGHT 12-26 finding 1)

**STATUS: FROZEN 2026-12-26 (JACK), before any judged cell was home.** It launches nothing and moves no other page's rule, bar or verdict.

Plan: part Learning to eat, stage 2, step 4. Serves M3; philosophy 1 (a world that can kill him) and 4.

## Why
Every open race counts meals. A meal on a full stomach counts too, so B eats 3.7 × what he burns and still starves. Two readers said our ruler may be picking the best glutton.
Nobody had checked whether staying alive would pick differently.

## Prior
- Published (PUBLISHED_PRIORS §38): paid per food, an agent ate most and lived shortest; paid by the change in need, it lived longest (PPO, 150M steps, one study).
- Ours: OUTSIDER predicted that B told the way starves at most half as often as B. OVERSIGHT's look at L7 after its read: 0.41 ×.

## Number and rule (`experiments/stay_alive.py`)
Starvations per 100k decisions lived in the late half: lives that end for lack of energy, booked at the decision they ended.
**A keeps him alive better than B** ⇔ the paired differences B − A, summed over seeds, beat 95 % of all sign flips, AND A's sum ≤ 0.67 × B's (§38's size). Each pair is read alone.

## The look: races already read (made 12-26 after their reads; it decides nothing)
| pair | starves | p | seeds lower / higher | meals |
|---|---|---|---|---|
| L7: true arrow against scrambled | **0.50 ×** | .031 | 5 / 0 | 1.72 × |
| L7: true arrow against plain B | **0.41 ×** | .031 | 5 / 0 | 2.21 × |
| L7: plain B against blind | 0.68 × | .063 | 4 / 1 | **4.97 ×** |
| E4: learned eye D against its noise twin | 0.54 × | .125 (3 seeds: the least possible) | 3 / 0 | 3.41 × |
| E4: gate, sparse layer against theirs | 1.20 ×, 1.21 × | 1.0 | 0 / 3, 0 / 3 | 0.64 ×, 0.56 × |
| H against blind, 1M | **0.52 ×** | .031 | 5 / 0 | 2.09 × |
| forge r3: P6 against the seat | 0.88 × | .23 | 5 / 4 | **1.17 ×, p .001** |
| forge r4: P6 against the seat | 0.94 × | .41 | 4 / 6 | 1.08 × |
| forge r3, r4: C5 against the seat | 0.98 ×, 1.22 × | .49, .77 | 5 / 5, 5 / 4 | 0.99 ×, 0.97 × |
| forge r4: K1-R against the seat | 2.17 × | 1.0 | 0 / 10 | 0.71 × |
| the seat against its never-trained twin, r3, r4 | **0.08 ×, 0.19 ×** | .001 | 10 / 0 | 8.7 ×, 7.8 × |

What it says:
- **No pair turns round.** No arm shown to eat more starves more, so no verdict on file is upside down.
- **Meals flatter the size.** In V7 plain B eats five times what a blind one does and starves two thirds as often. "He eats" there is not "he lives".
- **P6's gain is food, not life, so far:** 17 % more meals on ten seeds with no sure change in starving.
- H is steadier by this count than by meals (5 of 5 seeds, against 4 of 5 at the bar exactly).

## The prospective reads (once each, only after the race's own read is on file)
| race | pairs | judged seeds |
|---|---|---|
| `l7r`, 300k | R against Rx; R against B | **5223–5230** (eight) |
| `r4r`, 500k | P6 against B+K1 | 1481–1500 (twenty) |

Seeds 5221 and 5222 are home in a file nobody opened, but the launcher's log prints how many lives each cell held, which gives starvation away, and I saw three of those numbers
(5222) before writing this. Both seeds are shown beside and never judged. J61's repeat has five seeds, one of them seen the same way; four seeds cannot reach 95 %, so it is not judged here.

What the rule can show (whole seeds redrawn from the look, 4,000 draws; rough, since L7 gives five seeds an arm):
| if the truth is | `l7r` | `r4r` |
|---|---|---|
| as the look | R over Rx 89 %, R over B 99 % | 5 % |
| a true half | — | 96 % |
| a true 0.67 × | 46 % | 51 % |
| no effect | 1 % | 0.2 % |

**Said before the reads:** `l7r`, yes on both pairs. `r4r`, no: if P6 is as it looked, this will say "not shown".
A weakness: a newborn who never eats lasts ≈ 2,700–3,300 decisions, so the count cannot pass ≈ 35 per 100k and gaps near a blind creature are squeezed.

## Branches (for the sitting; nothing flies)
- `l7r` R over both → a told place keeps him alive as well as fed, whatever the meal rule says beside it; the V7 room can be asked its question in lives.
- `l7r` R over B only → any arrow helps him live; the place is not shown.
- Meals say yes and this says no (or the reverse), on either race → the two rulers part, and the PAY sitting must choose one before another race is frozen.
- `r4r` says no while meals name P6 → name P6 for food only.

## RESULT
**`l7r`, read ONCE 2026-12-27 00:23Z, eight judged seeds: the true place keeps him alive better than a FALSE one; better than NO arrow is NOT shown.**

| pair | starves | p | seeds lower / higher | shown |
|---|---|---|---|---|
| R against Rx | **0.654 ×** (asked ≤ 0.67) | .027 | 6 / 2 | **yes**, barely on size |
| R against B | 0.818 × | .12 | 5 / 3 | **no** |

Mean per 100k over the judged seeds: B 11.9, R 9.8, Rx 14.9. With seeds 5221 and 5222 beside: 0.644 × (p .018) and 0.822 × (p .12), the same answers.
Both rulers agree here. I had predicted yes on both pairs; wrong on the second. None of the branches above names this pair of answers, so nothing follows from this page; ORDERS J68 has the branch ("not of use").

`r4r` (read ONCE 2027-01-01 20:12Z, twenty seeds): **NOT SHOWN.** P6 against B + K1: starvations .846 ×, lower on 12 seeds, higher on 8, p = .12 (asked: p ≤ .05 and ≤ .67 ×). As forecast.
