# Pre-registration — the venue gate with a control for staying put (ORDERS J63, V7)

**STATUS: DRAFT 2026-12-22 (JACK worker). A sitting freezes it; nothing has flown on its seeds.** An instrument: hand foragers measure a WORLD.
No learner runs, no brain is named.

## Why again

`stage2_venue_v6.md` RESULT: the bigger room with anchored food is the first world where a memory of true places pays on every seed, and no
world passed. Three faults of the GATE came out of the read, each named here before new seeds:

1. **The ruler left out food.** At d = 0.75 the room has three floor foods; meals were counted from two.
2. **The scrambled control was a coin.** A harmless one fails "< 1.2 R on ≥ 4 of 5" in 21–37 % of gates. More seeds do not help a vote:
   at ten seeds, ≥ 8, a harmless one still fails 22–46 %.
3. **No forager simply stayed where he ate**, though food grows back there.

## The gate

- World **V7** = V6s as flown: room 18 m, anchored food, sight 1.5 m, d = 0.75, `bins16`, body, needs and motor as the race. **V0**, today's world,
  is the control: it must FAIL. `stage2_venue_sitter.md` read PLACES NEEDED at five seeds, so the world stands as it is.
- Foragers P (told), R (reactive), M (remembers places), M-x (its places scrambled), W (blind), all unedited, and **S** (R, but stays where he ate).
- Ten fresh paired seeds **4521–4530**, 40,000 decisions: 2 worlds × 6 × 10 = 120 cells, on ONE machine. By the held cells' time ≈ 6 h
  on the laptop with two workers, longer when tradelab works. 0 GPU.
- Ruler: **all meals** per 1k decisions.

| clause | bar | read on | moved from V6? |
|---|---|---|---|
| (a) headroom | P ≥ 3 R | ≥ 8 of 10 seeds | no (4 of 5) |
| (b) memory pays | M ≥ 1.5 R | ≥ 8 of 10 | no |
| (b) staying does not | M ≥ 1.5 S | ≥ 8 of 10 | **new, stricter** |
| (b) wrong memories do not | M-x < 1.2 R | the ten seeds' summed meals | same bar; sum in place of a vote |
| (c) alive | R ≥ 2 W | ≥ 8 of 10 | no |

**The two changes that could make a pass easier, said plainly:** the all-meals ruler (V6s's held cells clear every old clause by it, which was SEEN
before this page), and the sum (a harmless control passes 99–100 %, one worth 1.4 R is caught ≥ 98 %, one worth just 1.1 R passes 86–94 %;
`stage2_venue_v6_result/control_size.py`). That is why the seeds are new and none of the 65 old cells is pooled in.

Runner, reader: `experiments/stage2_venue_v7.py` (refuses while this is a DRAFT; whole cells kept, a cut run goes on; one read).
`tests/test_venue_v7.py`: each of the five clauses fails the gate alone; V0 passing breaks it; a missing or short cell refuses.

## Branches

- **V7 passes** → INBOX first line. V7 is the venue candidate for the learner check, which a sitting freezes: B+K1, B-mem (its discount ruled
  first), blind twin, B with a clock, B-mem with its memory wiped each decision (`FIELD_WATCH.md` N1). `stage2_venue_own.md`'s question (his own
  senses lose him within a minute) is still open and comes before any seed of B-mem. ·
- **V0 passes** → the gate is broken. · **V7 fails** → which clause, on which seeds; no other sight or size by a worker.

## What a pass would NOT show

That he can learn there; that he can know where he is; that planning pays: it was measured and hardly does (a told planner eats 1.10 × P in this room,
`stage2_venue_planner.md` RESULT).
