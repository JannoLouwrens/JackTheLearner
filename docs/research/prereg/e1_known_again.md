# E1's known answer, asked again (`experiments/critic_known.py`; J71, proposal under ruling 295)

**STATUS: DRAFT 2026-12-27. Written after a miss, so only a sitting may take it (114). No birth below has been lived; no dry life has been lived under a critic's pick.**

**The first miss, printed beside whatever comes:** on 2,039 looks in 17 fed lives the critic's best heading was near food 844 times, his own push 846, luck a quarter. The line was "at least as often": MISSED.

**What a known answer must do here.** E1 calls it CRITIC when the picking feeds him in ≤ 8 of 24 dry lives. That is only fair if picking among sixteen headings can feed him at all, where he is known to
eat. The first line compared headings while his own push steered. This one lets the pick steer, as E1 will, in moments that are not the ones in question.

**Births.** 120 new ones, 30 a brain (1464, 1465, 1466, 1468): seeds 22100 + 100k + 0…29, k = 0…3. Energy .4 at birth, today's weak body, as `hungry_strong`. **A life stops at his first meal or the moment
he goes dry (energy .25, decision 450)**, so no dry decision is seen and E1 stays blind. Each birth is lived three times, the noise on his pushes shared:
**W** his own push · **C** the critic's best of 16 headings from the first decision · **R** the same scores dealt out to the headings afresh each decision.

**Rule** (unit = the birth's life, fed or not; exact one-sided sign-flip, p ≤ .05; one read, no extension).
- **The room can tell** iff W feeds more than R. If not: CANNOT TELL, E1 stays stopped.
- **PASS** iff C feeds more than halfway between R and W: the pick keeps more than half of his own lead over no aim. **MISS** otherwise.
- **Must fail:** R in C's place. It sits at the bottom of the margin, and passes 0 of 2,000 draws below.

**Why half.** It is the usual margin where a new treatment is held against a proven one: keep at least half of the proven one's gain over nothing (from memory of drug-trial practice, not looked up). It was not taken from the
.4139 and .4149, which are about headings; no fed count under a pick exists. The sitting may ask for more than half before a life is lived, not after.

**Odds** (`critic_known odds`, 2,000 draws; his own fed share by brain from the 28 births on file: .43 .29 .86 .71; the twin's share is unknown until lived).
| the pick truly | twin feeds .1 | .2 | .3 |
|---|---|---|---|
| feeds him as often as he does (sound) | PASS 1.00 | .98 | .83 |
| keeps three quarters of his lead | .75 | .52 | .36 |
| keeps half | .04 | .04 | .04 |
| is the twin | 0 | 0 | 0 |

**Price.** ≈ 100 decisions a second here (timed on the two development births 20001–20002, his own push only), so ≈ 20 CPU-min at most 27, inside J71's 30.

**Branches.** PASS → E1's 24 dry lives as written: rule, twin and "read once" do not move. · MISS → no third known answer: E1 closes without a verdict, "the critic picks" loses its instrument, and the sitting weighs
`r5_hard_starts.md` on the published record alone. Four brains fed badly by the pick even on easy births is itself a fact against that cure. · CANNOT TELL → as MISS, without that fact.

**To build once taken:** `critic_picks known` gains these births, the stop at dry and the R arm; `play` then asks for this PASS. The rule and its tests are built (`tests/test_j71_drafts.py`).

## RESULT
(empty)
