# Pre-registration — did the machine or the seeds make plain B eat 1.7 × more? (J72, ruling 289)

**STATUS: FROZEN 2026-12-27 (JACK; ordered by ruling 289, before any CPU cell).** A look at our instrument. It gives no verdict on him and moves no seat.
Plan: The science lab, stage 2, step 4. Prior, ours: plain `L7-B`, late meals per 1k: 1.38 on seeds 5201–5205 (laptop, `l7_learnable.md`), 2.32 on 5221–5230 (T4, `l7_places.md`);
a gap this wide is chance 0.8 % of the time by reshuffling (OVERSIGHT 12-27). Published: PUBLISHED_PRIORS §36 (a few seeds mis-size an effect).

**Cells.** `L7-B`, 300,000 decisions, seeds 5201–5205 and 5221–5225, all on Kaggle CPU at `l7r`'s own commit `12211a68` (variant `l7m`, four kernels of 3, 3, 2, 2, old and new seeds mixed in each).
Births as in both older rows (ruling 288: a page that borrows rows keeps them). Between the laptop's commit `eae592e2` and this one the world, body, needs and learner files are byte for byte the same.
**Price.** Three B cells on one Kaggle CPU ran 18.6–27.7 decisions a second each (`lf4`), so ≈ 3–4.5 h a kernel, **≤ 18 kernel-h** (25 allowed).

**Rule** (`experiments/l7_machine.py`, read once; number = L7's: all meals per 1k decisions lived in 150k–300k, each life prorated)
- **MACHINE** (or code) ⇔ in either pair — CPU against laptop on 5201–5205, CPU against T4 on 5221–5225 — all five seeds differ the same way AND the sums by ≥ 1.3 × that way.
- **SEEDS** ⇔ neither pair does so AND on the CPU the new seeds' sum is ≥ 1.3 × the old seeds'.
- else **CANNOT TELL**.
Both ratios, their ranges seed by seed, and starvations per 100k are printed beside and decide nothing. A cell not whole, not at that commit or not on a CPU refuses the read (one relaunch, ruling 197).

**What it can show** (20,000 draws; the two flown rows stand, only the CPU cells are drawn; `l7_machine odds`)

| if the truth is | MACHINE | SEEDS | CANNOT TELL |
|---|---|---|---|
| each seed keeps its own number on any machine | 2 % | **92 %** | 5 % |
| the seeds differ as two groups, not one by one | 0 % | **87 %** | 13 % |
| luck alone, every cell a draw from all fifteen | 12 % | 12 % | **76 %** |
| the laptop feeds him less | **27 %** | 1 % | 72 % |
| the T4 feeds him more | **50 %** | 17 % | 32 % |

So SEEDS can be believed. A real machine effect is missed half the time or more, and MACHINE also comes up in 12 % of pure luck: CANNOT TELL does not clear the machines.

**Branches.** MACHINE → every page that mixes venues is listed in INBOX, none re-read by a worker · SEEDS → five seeds are too few to size an effect in V7; said on `l7_places.md` · CANNOT TELL → one venue a page stays.

## RESULT (read ONCE by its reader 2026-12-30 08:26Z): MACHINE
| pair, same seeds | ratio of sums | seeds the CPU is higher on | trips |
|---|---|---|---|
| Kaggle CPU over laptop, 5201-5205 | **1.68 ×** (1.01-3.68) | 5 of 5 | yes |
| Kaggle CPU over T4, 5221-5225 | .85 × (.52-1.05) | 2 of 5 | no |

- New seeds over old, both on the CPU: .85 ×. So the new seeds are not the easier ones; the old gap is not the seeds'.
- **What it says: the laptop rows are the low ones** (too strong; see the look below). Kaggle's CPU and T4 are not told apart, which does not clear them.
- Limits, from this page's own table: pure luck says MACHINE in 12 %; the code pins also differ (the world, body, needs and learner files are the same byte for byte), so "machine" means the machine and its libraries. Why the laptop feeds him less is not known.
- **Branch:** the pages that mix venues are named in INBOX; none is re-read by a worker.

## The branch finished, and how strong "MACHINE" is (JACK 2027-01-02; after the read, decides nothing, no cell flown; `l7_machine pairs`)
OVERSIGHT 01-02 found two things: the headline was quoted harder than it was shown, and the pages had been searched by their text, not their cells. Both are right.
- **Right wording: the rule said MACHINE; a poor laptop is about twice as likely as luck (27 % against 12 %), not shown.** Never correct a number by 1.68.
- Five pairs cannot do better: all five one way is p .06 at best, and that is what they gave (.062). One seed is equal (1.01 ×), the others 1.3–3.7 ×.
- **One seed is not one life on two machines.** All 13 pairs on file live the same first 1–5 lives (2,600–14,800 decisions), then part. After that a pair shares its room and little else.
- Against a laptop that spoils learning: brain A and brain B both repeated their published or library scores there (12-23), B's library cells to the decimal. That is a small task, not his world.
- **A second pair was on file:** his blind arm, same world, settings and seeds 3101–3103, on T4 (`e2b`) and CPU (`e2c`). T4 over CPU 1.11, 1.35, 1.40 ×. With L7-B's five: higher on 6 of 8, middle 1.26 ×, p .03 on ratios, .09 on meals; I chose
  the tests after seeing the rows. A hint, not a finding. It points at brain A's comparisons: A flies on the T4, B has mostly flown on CPU.

**Pages by their cells** (each filed kernel's receipt or its own record). One venue inside every judged page but one. Rows from two venues stand side by side in:
- `l7_places.md`: T4 rows beside L7's laptop rows, in a look and in its odds; its verdict is T4 only.
- `a_pilot_h.md`, `a_pilot_h2.md`, `a_pilot_e2.md`, `a_pilot_s2.md`: brain A on T4 beside brain B on CPU. Each page says it decides nothing.
- `e4_learned_eye.md` part (a), the one page with two venues inside: three seeds T4, two CPU, but both arms of a seed on the same one.
- `e4_d_repeat.md`: its "7 of 8 seeds" adds T4 seeds to CPU seeds; each is held against its own kernel's blind twin.
Not covered: brain A's, hand-forager, LAB and learner-test files carry no venue my scan could read; for them only the pages' words were read. J73–J75 and J69 were not opened.
