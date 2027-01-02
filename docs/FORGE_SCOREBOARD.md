# FORGE SCOREBOARD — what the lab's rounds found, and what they cost

Written by `scripts/forge_scoreboard.py`; do not edit by hand. Rungs S and M only decide who climbs. Only rung L, through `experiments/harness`, says anything about Jack.

## The one number

The current baseline's sustained-life rate at the entry rung, beside its floor.

| date | baseline | sustained-life rate | floor | source |
|---|---|---|---|---|
| 2026-11-20 | brain B (SAC), arm K world, fixed entropy bonus | 0 (0 sustained lives in any of 25 learner runs, 300k decisions) | not measured as a rate; the same brain never learning eats 0.82 meals a life, the learners 0.08-0.16 | pilot 2 (J11, b4aa10f3), read by its frozen rule |
| 2026-12-04 | brain B (SAC) + K1 full resets every 50k decisions (B's keep by verdict, ruling 153), E-food world | 0.92 (late half of 1M decisions, 10 fresh seeds 1431-1440, 0.86-0.97; keepers 10/10, Boschloo p < 0.0001) | never-trains twin 0.007 (2 seeds); the old baseline 0.000 on all 20 seeds (learns to eat once, then forgets) | r1L look 2 + Test A (J18, read once, 521d13db1a8d); behaviour look f6a7dc65fd51: eats 73-83 meals a late life, but a life its own reset cuts fails 20.5% vs 6.3% (placebo grids 1.5-3.0%) |
| 2026-12-22 | brain B (SAC) + K1 resets every 50k, ent_coef auto, terminal_obs dying, bins16 eye (ruling 171's base; r3's B+K1), E-food world | 0.809 (late half of 1M decisions, 10 fresh seeds 1461-1470, 0.72-0.93; late meals 31.7 a life) | never-trains twin 0.009 (all 10 seeds, 0.00-0.02); plain variation C5 0.814 sits above the base, best arm P6 (fixed temperature 0.1) 0.833 — 0.02 over C5: near the ceiling at 1M | r3 rung M (J52, read once by r3_waiter 12-21 22:32Z, look 1 accc81cd751a); per-seed values from r3_read.rows_from on the same unit files, means equal the read's to the digit. NOT comparable with the 12-04 row (old fixed-0.1 / reborn base) |
| 2027-01-02 | brain B (SAC) + K1 resets every 50k + turned memories (the learning-rule seat since 2027-01-01, ruling 303 a), same world and eye | 0.788 (late half of 500k decisions, 20 seeds 1481-1500, 0.66-0.93; 3.86 meals per 1k, 2.56 starvations per 100k) | the base before it, same seeds and length: 0.538 (2.83 meals, 7.0 starvations); never-trains twin 0.010 (round 4's ten seeds, 500k) | round 5 (read once 12-29, d0e2c7cac745), scored by turned_base.py from the read's own cells. 500k, so NOT comparable with the 1M rows above; the new base has not been flown at 1M |

## Rounds

### r1 — REFUSED

Not read: the judge moved since the lock e49bfd366d: ['experiments/registry.py']

### r1L — LONG LIFE on E-food: does K1 (periodic full resets, the record's best-supported setting) reach W = 2 consecutive sustained lives sooner than the baseline within 1,000,000 decisions — and, beside it and deciding nothing by test, which of K1/K2 still learns late in a long life?

Continuation of `r1` (lock `2eb2c0f4`; control: C1/C2 (plain variation, Random('forge-control-1'/'-2')) ran at r1 rungs S and M; rung M read under lock 2eb2c0f4, pin b9914a75 (705ea61f)). Baseline `E-food` · rung L 1,000,000 decisions × 20 seeds · candidates K1, K2 · budget 1440 core-h, 360 kernel-h

Primary: K1 against E-food by `harness.compare`, W = 2, T = 1,000,000.

**Look 1, attempt 1** (2026-11-28 09:23 UTC, reader output sha256 `80e5080dcd31`): the reader REFUSED — runs missing (re-run their kernel from 495a766d8c): [('E-food-lr0', 1421), ('E-food-lr0', 1422), ('K2', 1421), ('K2', 1422), ('K2', 1423), ('K2', 1424), ('K2', 1425), ('K2', 1426), ('K2', 1427), ('K2', 1428), ('K2', 1429), ('K2', 1430)]

Note: Refused: K2 x10 and the twin x2 were not yet home; not re-run (ruling 142).

**Look 1, attempt 2** (2026-12-02 13:23 UTC, reader output sha256 `fc22319fb854`): primary K1 against E-food — **NEEDS_LOOK_2**, p1 0.8376. This is the round's only verdict; the rate below decides nothing.

| arm | rung-M late-half sustained rate, mean (beside, decides nothing) | per seed |
|---|---|---|
| `K1` | 0.906 | 0.86 0.93 0.88 0.91 0.93 0.95 0.85 0.93 0.91 0.90 |
| `E-food` | 0.000 | 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 |
| `K2` | 0.827 | 0.87 0.88 0.92 0.98 0.90 0.91 0.92 0.00 0.96 0.93 |
| `E-food-lr0` | 0.007 | 0.00 0.01 |

```
PRIMARY K1 vs E-food: NEEDS_LOOK_2 at look 1  p1 0.8376  p2 nan  (n_perm 2000, seed 0, pin 495a766d8c)
check #13 books: {'K1': 10, 'E-food': 10, 'K2': 10, 'E-food-lr0': 2}  crossed: {'K1': 10, 'E-food': 9}  not ok: {}
  K1          rung-M late-half rate mean 0.906  0.86 0.93 0.88 0.91 0.93 0.95 0.85 0.93 0.91 0.90
  E-food      rung-M late-half rate mean 0.000  0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00
  K2          rung-M late-half rate mean 0.827  0.87 0.88 0.92 0.98 0.90 0.91 0.92 0.00 0.96 0.93
  E-food-lr0  rung-M late-half rate mean 0.007  0.00 0.01
```

Note: Measured after the read from the same records, NOT by the reader: K1 and the baseline cross at the identical decision on 9 of 10 seeds (20,560-47,411), all before K1's first reset at 50,000, when the paired runs are still the same program; only s1428 differs (K1 71,263, baseline never). The primary therefore measures 'learns to eat once', which the baseline also does before forgetting (late rate 0.000). Ruling 148: tranche 2 runs as frozen and is NOT read until the sitting rules on a late-rate primary judged on tranche 2's seeds only (draft prereg/r1L_late.md, not frozen).

**Look 2, attempt 1** (2026-12-04 12:38 UTC, reader output sha256 `521d13db1a8d`): two primaries from one command (ruling 153).

- Primary 1, frozen log-rank, K1 against E-food: **NOT_DISTINGUISHED** at look 2, p1 0.8376, p2 0.5912.
- Primary 2, Test A (late keepers, rate ≥ 0.5), seeds 1431-1440 only: **A_DIFFERS_LATE** — keepers 10/10 vs 0/10, Boschloo p 0.0000 (alpha 0.025).

| arm | late-half sustained rate per seed, 1431-1440 (Test A counts the runs ≥ 0.5) |
|---|---|
| `K1` | 0.96 0.90 0.91 0.96 0.86 0.91 0.90 0.97 0.88 0.93 |
| `E-food` | 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 |

Sanity, decides nothing: baseline forgetting REPRODUCED (< 3 of 10 keep).

```
PRIMARY 1 (frozen log-rank) K1 vs E-food: NOT_DISTINGUISHED at look 2  p1 0.8376  p2 0.5912  (n_perm 2000, seed 0, pin 495a766d8c; books {'K1': 20, 'E-food': 20, 'K2': 10, 'E-food-lr0': 2}; crossed {'K1': 20, 'E-food': 18}; not ok {})
PRIMARY 2 (r1L_late, Test A) K1 vs E-food on 1431-1440: A_DIFFERS_LATE  keepers 10/10 vs 0/10  Boschloo p 0.0000 (alpha 0.025)  not ok {}
  K1      late_rate 0.96 0.90 0.91 0.96 0.86 0.91 0.90 0.97 0.88 0.93
  E-food  late_rate 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00
  sanity (decides nothing): baseline forgetting REPRODUCED (< 3 of 10 keep)
```

Note: J18 ONCE: r1L_late_read, all 20 tranche-1+2 runs home (g2-2/g2-4 chains home 12-04); look 2 NOT_DISTINGUISHED p2 0.5912; Test A A_DIFFERS_LATE 10/10 vs 0/10

### r1M — HARNESS CHECK #2 (ORDERS J35, ruling 150): r1L's own E-food-lr0 twin, seeds 1423-1430, run byte-for-byte as r1L ran s1421/1422 (same code as pin 495a766d, every setting of r1L's rule unchanged), so compare_looks(r1L K1 tranche 1, E-food-lr0 x10) can be read at look 1 ONCE. This rule exists only because r1L's frozen tranches name no lr-0 cell past 1422 and r1_run refuses any cell its rule does not list. Original r1L question: LONG LIFE on E-food: does K1 (periodic full resets, the record's best-supported setting) reach W = 2 consecutive sustained lives sooner than the baseline within 1,000,000 decisions — and, beside it and deciding nothing by test, which of K1/K2 still learns late in a long life?

Continuation of `r1` (lock `2eb2c0f4`; control: C1/C2 (plain variation, Random('forge-control-1'/'-2')) ran at r1 rungs S and M; rung M read under lock 2eb2c0f4, pin b9914a75 (705ea61f)). Baseline `E-food` · rung L 1,000,000 decisions × 8 seeds · candidates K1, K2 · budget 160 core-h, 40 kernel-h

Primary: K1 against E-food by `harness.compare`, W = 2, T = 1,000,000.

**Look 1, attempt 1** (2026-12-03 22:23 UTC, reader output sha256 `c530f5f331ba`): harness check #2, K1 against E-food-lr0 — **A_DIFFERS** at look 1, p1 0.0015 → check **PASS**. This judges the judge (can it tell a never-trains copy from a learner?); it scores no candidate and moves no rung.

```
2026-12-03T22:22:58Z
CHECK #2 K1 vs E-food-lr0: A_DIFFERS at look 1  p1 0.0015  (n_perm 2000, seed 0; n (10, 10); crossed (10, 0); not ok {})  -> PASS
```

Note: Harness check #2 (ORDERS J35, ruling 150), run ONCE by JACK as check2_read --r1m-freeze d78ac7e7; the first line is the caller's UTC stamp, not the reader's. K1 = r1L tranche 1 (seen); lr-0 twin = r1L s1421/1422 + r1M s1423-1430. Recorded at 0875f2d1 in HARNESS_CHECKS #2 and STAGE1_READY 5a (13 of 13). It tests the judge, not a candidate.

### r2 — KEEP without the 50k wipe: on his own eye (bins16, kind paint), does a gentler keep line hold brain B's late-half eating as well as or better than B+K1 at 300k decisions — strictly above B+K1, its never-trains twin, and the plain-variation control C5?

Baseline `B+K1` · outcome `sustained_rate` (requires eating) · rung S 300,000 decisions × 5 seeds · budget 200 core-h, 50 kernel-h · read by its own reader, ruler first (base mean ≥ 0.176 or no arm is read).

**Look 1, attempt 1** (2026-12-06 15:35 UTC, reader output sha256 `36619f91b600`): ruler passed (base 0.2387 ≥ 0.176) → judged by `climb()`, **OK**, 2 climb: `P2`, `P6`. Plain variation (control mean) 0.2552.

| arm | source | mean | vs baseline | result |
|---|---|---|---|---|
| `B+K1` | baseline | 0.2387 | — | the thing to beat |
| `B+K1-lr0` | never trains | 0.01952 | -0.2191 | the twin to beat |
| `P2` | published | 0.3348 | +0.09612 | CLIMBS |
| `P6` | published | 0.3302 | +0.09156 | CLIMBS |
| `C5` | control | 0.2552 | +0.0165 | not in the top third (equal on the score at the cut 0.2552; tiebreak 10.13 vs 10.13) |
| `P0` | published | 0.07911 | -0.1596 | not in the top third (cut 0.2552) |

```
{
 "status": "OK",
 "baseline_mean": 0.23867226890756302,
 "climbers": [
  "P2",
  "P6"
 ],
 "means": {
  "B+K1": 0.23867226890756302,
  "P0": 0.07911138096621968,
  "P2": 0.33478810879190385,
  "P6": 0.3302292093871041,
  "C5": 0.255175983436853,
  "B+K1-lr0": 0.019523809523809523
 },
 "control_mean": 0.255175983436853,
 "reasons": {
  "P0": "not in the top third (cut 0.2552)",
  "P2": "CLIMBS",
  "P6": "CLIMBS",
  "C5": "not in the top third (equal on the score at the cut 0.2552; tiebreak 10.13 vs 10.13)"
 }
}
```

Note: THE read of record: r2_waiter ran the frozen r2_read ONCE at 15:35:50Z when all 10 units were home (30 cells x 300,000). Rung S filters, it does not judge Jack: seeds swing about 0.2. P2 and P6 go to round 3 rung M (1M x 10) as candidates; K1 keeps the seat. A duplicate hand read by JACK at 15:43 is not a second look (DUPLICATE_hand_read_jack_1543.json).

| source | in | climbed S | reached L | paying (beats plain variation's yield)? |
|---|---|---|---|---|
| published | 3 | 2 | 0 | yes |
| control | 1 | 0 | 0 | the yardstick |

### r3 — KEEP, rung M: at 1,000,000 decisions on 10 fresh seeds, does the life-boundary wipe (P2) or the fixed temperature (P6) hold brain B's late-half eating strictly above B+K1, its never-trains twin and plain variation (C5, the yardstick) — round 2's rung-S climbers, read at the length Jack lives?

Baseline `B+K1` · outcome `sustained_rate` (requires eating) · rung M 1,000,000 decisions × 10 seeds (entrants and yardstick named by rung S = round 2's read, not re-run) · side line `P7` 300,000 × 5 seeds, against round 2's rows · budget 1240 core-h, 310 kernel-h · read by its own reader, each part once, ruler first (base mean at M ≥ 0.398 or no arm is read).

**Look 1, attempt 1** (2026-12-21 22:32 UTC, reader output sha256 `accc81cd751a`):

- Rung M: ruler passed (base 0.8088 ≥ 0.398) → judged by `climb()`, **OK**, 1 climb: `P6`. Yardstick `C5` (control mean 0.8135). Cost (rung S's actual + M, the reader's sum): 281.65 of 310 kernel-h.

| arm | source | mean | late meals a life (tiebreak) | vs baseline | result |
|---|---|---|---|---|---|
| `B+K1` | baseline | 0.8088 | 31.73 | — | the thing to beat |
| `B+K1-lr0` | never trains | 0.008792 | 1.577 | -0.8 | the twin to beat |
| `P6` | published | 0.833 | 37.85 | +0.02418 | CLIMBS |
| `P2` | published | 0.7923 | 30.24 | -0.01651 | not in the top third (equal on the score at the cut 0.7923; tiebreak 30.24 vs 30.24) |
| `C5` | control | 0.8135 | 31.7 | +0.004711 | yardstick only |
- Side line P7: NOT HOME — 2 of 5 cells; nothing read.

```
rung M: {
 "part": "M",
 "baseline_mean": 0.8088180786284396,
 "ruler": 0.398,
 "zero_scored": [],
 "read_at": "2026-12-21T22:32:05Z",
 "status": "OK",
 "entrants": [
  "P2",
  "P6"
 ],
 "yardstick": "C5",
 "climbers": [
  "P6"
 ],
 "means": {
  "B+K1": 0.8088180786284396,
  "P2": 0.7923062505397858,
  "P6": 0.8329966611044164,
  "C5": 0.8135290783378611,
  "B+K1-lr0": 0.008791963816107803
 },
 "tiebreaks": {
  "B+K1": 31.726582705810397,
  "P2": 30.24241283178703,
  "P6": 37.85267678542823,
  "C5": 31.69558137602392,
  "B+K1-lr0": 1.5772829136213382
 },
 "control_mean": 0.8135290783378611,
 "reasons": {
  "P2": "not in the top third (equal on the score at the cut 0.7923; tiebreak 30.24 vs 30.24)",
  "P6": "CLIMBS"
 },
 "spent": {
  "core_hours": 0.0,
  "kernel_hours": 281.6485338151454
 }
}
side line P7: {
 "part": "side_S.P7",
 "status": "NOT HOME",
 "home": 2,
 "of": 5
}
```

Note: r3_waiter's read of rung M (frozen r3_read UNPATCHED, judge lock 6022e2ac, once); side line not home at this read

**Look 2, attempt 1** (2026-12-21 23:52 UTC, reader output sha256 `2990390a4e4e`):

- Rung M: the reader REFUSED — r3 rung M was already read once (/data/jack-logs/forge/r3/reads_M.jsonl); a second read is a sitting's line
- Side line P7: **FAILS** — mean 0.005263 (per seed 0.03 0.00 0.00 0.00 0.00) against round 2's `B+K1` 0.2387 ✗, `B+K1-lr0` 0.01952 ✗, `C5` 0.2552 ✗ (passes only strictly above all three).

```
rung M: REFUSED: r3 rung M was already read once (/data/jack-logs/forge/r3/reads_M.jsonl); a second read is a sitting's line
side line P7: {
 "part": "side_S.P7",
 "status": "FAILS",
 "P7_mean": 0.005263157894736842,
 "against": {
  "B+K1": 0.23867226890756302,
  "B+K1-lr0": 0.019523809523809523,
  "C5": 0.255175983436853
 },
 "strictly_above": {
  "B+K1": false,
  "B+K1-lr0": false,
  "C5": false
 },
 "P7_by_seed": {
  "1451": 0.02631578947368421,
  "1452": 0.0,
  "1453": 0.0,
  "1454": 0.0,
  "1455": 0.0
 },
 "zero_scored": [],
 "read_at": "2026-12-21T23:52:07Z"
}
```

Note: r3_waiter's read of the side line P7 (frozen r3_read UNPATCHED, once); rung M REFUSED as already read at look 1; rc=2 is that refusal, stderr empty

| source | in at M | climbed M | side line | paying at M (an entrant beat the yardstick)? |
|---|---|---|---|---|
| control | 0 | 0 | — | the yardstick |
| published | 2 | 1 | P7 FAILS | yes |

### r4 — KEEP, on a base with headroom: at 500,000 decisions (B+K1 on file 0.449, floor twin 0.004), does a fixed temperature (P6) or a bounded replay with a reservoir (K1-R) hold brain B's late-half eating strictly above B+K1, its never-trains twin and plain variation (C5)?

Baseline `B+K1` · outcome `sustained_rate` (requires eating) · rung S 500,000 decisions × 10 seeds · budget 1200 core-h, 300 kernel-h · read by its own reader, ruler first (base mean ≥ 0.225 or no arm is read). **A climb names nothing**: it buys a rerun of the climber and `B+K1` on 20 fresh seeds, and only that test names an arm.

**Look 1, attempt 1** (2026-12-25 05:30 UTC, reader output sha256 `5f0689254804`): Rung S, ruler passed (base 0.6387 ≥ 0.225) → judged by `climb()`: **worth a rerun, nothing named**: `P6`. Cost 121.50 of 300 kernel-h.

| arm | source | mean | late meals a life (tiebreak) | same-seed gap to base, 95 % (decides nothing) | result |
|---|---|---|---|---|---|
| `B+K1` | baseline | 0.6387 | 23.49 | — | the thing to beat |
| `P6` | published | 0.6636 | 26.54 | +0.0249 (-0.1444 to +0.1941) | CLIMBS |
| `C5` | control | 0.5792 | 22.66 | -0.0595 (-0.2424 to +0.1234) | not in the top third (equal on the score at the cut 0.5792; tiebreak 22.66 vs 22.66) |
| `K1-R` | published | 0.3741 | 13.68 | -0.2646 (-0.3726 to -0.1565) | not in the top third (cut 0.5792) |
| `B+K1-lr0` | never trains | 0.01044 | 1.423 | -0.6283 (-0.7342 to -0.5223) | the twin to beat |

```
{
 "read": "S",
 "seat_mean": 0.6387039307822613,
 "ruler": 0.225,
 "zero_scored": [],
 "status": "OK",
 "says": "WORTH A RERUN, nothing named: P6",
 "buys_rerun": [
  "P6"
 ],
 "climbers": [
  "P6"
 ],
 "means": {
  "B+K1": 0.6387039307822613,
  "P6": 0.6635543047969237,
  "K1-R": 0.3741452261453471,
  "C5": 0.579213580674027,
  "B+K1-lr0": 0.01043997485241967
 },
 "late_meals": {
  "B+K1": 23.492656673673885,
  "P6": 26.544252750454536,
  "K1-R": 13.675498303333566,
  "C5": 22.661131269879913,
  "B+K1-lr0": 1.4233409000327406
 },
 "reasons": {
  "P6": "CLIMBS",
  "K1-R": "not in the top third (cut 0.5792)",
  "C5": "not in the top third (equal on the score at the cut 0.5792; tiebreak 22.66 vs 22.66)"
 },
 "spent": {
  "core_hours": 0.0,
  "kernel_hours": 121.49552838590405
 },
 "beside_paired_gap": {
  "P6": {
   "mean": 0.0249,
   "ci95": [
    -0.1444,
    0.1941
   ]
  },
  "K1-R": {
   "mean": -0.2646,
   "ci95": [
    -0.3726,
    -0.1565
   ]
  },
  "C5": {
   "mean": -0.0595,
   "ci95": [
    -0.2424,
    0.1234
   ]
  },
  "B+K1-lr0": {
   "mean": -0.6283,
   "ci95": [
    -0.7342,
    -0.5223
   ]
  }
 },
 "read_at": "2026-12-25T05:30:30Z"
}
```

Note: THE read of record for rung S: r4_wait.sh ran the frozen r4_read once when all 17 units were home (50 cells x 500,000). It names nothing: P6 leads the seat by 0.025, paired gap -0.14 to +0.19, and only buys its rerun on seeds 1481-1500 (ruling 264; queued, J64). K1-R is clearly below the seat.

**Look 2, attempt 1** (2026-12-30 00:18 UTC, reader output sha256 `eff3c02abf9f`): Rerun on 20 fresh seeds, judged on those alone: **nothing named**; `B+K1` keeps the seat. Cost of the whole round 212.3 of 300 kernel-h.

| arm | source | mean | p (named at ≤ 0.05) | same-seed gap to base, 95 % (decides nothing) | result |
|---|---|---|---|---|---|
| `B+K1` | baseline | 0.5385 | — | — | the thing to beat |
| `P6` | published | 0.5946 | 0.1526 | +0.0561 (-0.0296 to +0.1418) | not named |

```
{
 "read": "rerun",
 "means": {
  "B+K1": 0.5384563112407349,
  "P6": 0.5945747745052193
 },
 "zero_scored": [],
 "kernel_hours_round": 212.3,
 "over_budget": false,
 "beside_paired_gap": {
  "P6": {
   "mean": 0.0561,
   "ci95": [
    -0.0296,
    0.1418
   ]
  }
 },
 "status": "OK",
 "p": {
  "P6": 0.15264236788160593
 },
 "line": 0.05,
 "better_than_the_seat": [],
 "read_at": "2026-12-30T00:18:00Z"
}
```

Note: THE read of record for the rerun: its waiter ran the frozen r4_read once, 12-30 00:18Z, 40 cells x 500,000 on seeds 1481-1500. P6 is not named and B+K1 keeps its place against it; a gain this small is missed more often than found. By lives (stay_alive read r4r): P6 starves .85 x, p .12: not shown.

| source | in | climbed S (buys a rerun) | named by the rerun | paying? |
|---|---|---|---|---|
| published | 2 | 1 | 0 | **NO** |
| control | 1 | 0 | 0 | the yardstick |

### r5 — At 500,000 decisions, does the seat (B+K1) eat more or starve less when every memory it studies is turned by a random number of eye bins?

Baseline `B+K1` · 500,000 decisions, the late half judged · 20 fresh seeds paired, the twin on 4 · priced 40 kernel-h · rule: `docs/research/prereg/r5_turned.md`. "Eats more": meals p ≤ 0.025 and no more starvations. "Lives longer": starvations p ≤ 0.025, at most 0.67 × the seat's, and no fewer meals. No plain-variation arm flew here, so this round cannot say whether its source beats plain variation.

**Look 1, attempt 1** (2026-12-29 21:25 UTC, reader output sha256 `d0e2c7cac745`): `T` **EATS MORE AND LIVES LONGER**.

| arm | seeds | late meals per 1k | late starvations per 100k | p, meals | p, starvations |
|---|---|---|---|---|---|
| `B+K1` | 20 | 2.832 | 7 | — | — |
| `T` (inventor) | 20 | 3.862 | 2.56 | 0 | 0 |
| `X` (twin, must fail: it did) | 4 | 0.5839 | 23.9 | — | — |

```
{
 "says": "EATS MORE AND LIVES LONGER",
 "meals": [
  3.8623,
  2.8324
 ],
 "meals_ratio": 1.3636,
 "p_meals": 0.0,
 "starvations": [
  2.56,
  7.0
 ],
 "p_starvations": 0.0,
 "twin_fails": true,
 "twin_meals": 0.5839,
 "T": {
  "1481": [
   3.654792888888889,
   2.4
  ],
  "1484": [
   3.5405795555555555,
   4.4
  ],
  "1489": [
   3.6682386666666664,
   1.6
  ],
  "1495": [
   3.8236497777777774,
   4.4
  ],
  "1490": [
   3.9663755555555555,
   2.8
  ],
  "1496": [
   3.813836444444444,
   3.2
  ],
  "1482": [
   4.133344,
   1.2
  ],
  "1485": [
   4.129253333333333,
   2.4
  ],
  "1491": [
   3.7318066666666665,
   4.0
  ],
  "1497": [
   3.683324,
   3.6
  ],
  "1486": [
   3.4707134394238586,
   3.2
  ],
  "1492": [
   4.1095093333333335,
   1.2
  ],
  "1498": [
   3.405699111111111,
   4.0
  ],
  "1483": [
   3.627096,
   2.0
  ],
  "1487": [
   4.221109812108559,
   2.8
  ],
  "1493": [
   4.234346666666666,
   1.2
  ],
  "1499": [
   4.172048,
   1.2
  ],
  "1488": [
   3.9817005806614487,
   2.0
  ],
  "1494": [
   3.933182888657028,
   2.8
  ],
  "1500": [
   3.9458384201077195,
   0.8
  ]
 },
 "S": {
  "1481": [
   2.6248848710449346,
   8.0
  ],
  "1482": [
   2.248,
   10.8
  ],
  "1495": [
   3.293516,
   4.8
  ],
  "1496": [
   3.1581941264310607,
   6.0
  ],
  "1497": [
   3.044777777777778,
   4.8
  ],
  "1498": [
   2.4673237661883096,
   8.8
  ],
  "1499": [
   2.713808,
   4.0
  ],
  "1500": [
   2.2614555555555556,
   10.0
  ],
  "1483": [
   2.8702357435197823,
   3.2
  ],
  "1484": [
   2.974005317577548,
   5.6
  ],
  "1485": [
   2.268083832335329,
   10.8
  ],
  "1486": [
   1.7309237555135477,
   15.6
  ],
  "1487": [
   3.7593613950691527,
   3.6
  ],
  "1488": [
   2.748,
   6.8
  ],
  "1489": [
   2.398448888888889,
   9.2
  ],
  "1490": [
   3.214847111111111,
   3.6
  ],
  "1491": [
   2.848,
   7.6
  ],
  "1492": [
   2.0899395555555556,
   11.6
  ],
  "1493": [
   4.192775013234515,
   2.4
  ],
  "1494": [
   3.7413308857273977,
   2.8
  ]
 },
 "X": {
  "1481": [
   0.5550384976525822,
   24.0
  ],
  "1484": [
   0.5,
   26.4
  ],
  "1482": [
   0.6179434797412324,
   22.8
  ],
  "1483": [
   0.6627201625190452,
   22.4
  ]
 }
}
```

Note: THE read of record: its waiter ran the frozen reader once, 12-29 21:25Z; the seat is the rerun's own B+K1 on the same seeds. By ruling 303 (a), written before the read, B + K1 + turned memories takes the learning-rule seat. p prints as 0.0 because it is rounded to four places.

| source | in | shown better than the seat? |
|---|---|---|
| inventor | 1 | yes; the sitting rules the seat |
