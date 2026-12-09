# T201_FREED — what `T2.01`'s PASS unblocked, and whether any of it may run (J51 (2), ruling 200)

Written 2026-12-09 (JACK, J51). No spec was run, and no spec, bar or edge was changed.

**Why this list exists.** `T2.01` PASSed on Playground's published PPO and Playground's
HumanoidWalk in MJX. That is a reproduction, not his body, his world or his brain (rulings 165 and 200).
Every spec below lists T2.01 (directly or through another spec) in `depends_on` because, when
it was written, T2.01 meant "Jack walks". Ruling 200: none runs until this list says
whether it needs **Jack's own locomotion**. Default for an ambiguous spec: "stage 3".

**Count.** Ruling 186 called these "the 25 it frees", which was `run blocked`'s figure before
the PASS. Recomputed today from `registry.BY_ID`, T2.01's transitive dependents are
**38: 10 direct, 28 through another spec**. All 38 are listed, so the 25 are covered whichever
subset that figure counted. Readiness was read from `registry.ready(Ledger())` at HEAD.

**Result: 38 of 38 → stage 3, stays unrun. 0 test only an instrument.**

**Guard gap (sent to INBOX).** The 9 direct dependents marked **READY** below show up in
`ready()` now. Their only edge is T2.01, and it is PASS. So "stays unrun" is held by this
page and ruling 200 alone, and no tool enforces it.

| spec | dep on T2.01 | ready now | verdict | why |
|---|---|---|---|---|
| T2.16 Hindsight goal-reaching | direct | READY | stage 3 | reaches commanded outcomes with his flow head on his body |
| T2.17 Progress and success estimation | direct | READY | stage 3 | scores held-out rollouts *of his body*; there is nothing to score without them |
| T2.18 Chunking under latency | direct | READY | stage 3 | action-chunk length on his controller under latency |
| T3.02 Ablate proprioception | direct | READY | stage 3 | "removing proprioception hurts control", meaning his control |
| T3.04 Ablate the hierarchical planner | direct | READY | stage 3 | long-horizon tasks done by his body |
| T3.05 Ablate temporal memory | direct | READY | stage 3 | partially observed control tasks on his body |
| T4.04 Task interference | direct | READY | stage 3 | task A vs task B, both his skills (already Parked → stage 3) |
| T5.01 Physics pre-training transfers | direct | READY | stage 3 | downstream control sample-efficiency of his body |
| T5.07 Behaviour visibly changes | direct | READY | stage 3 | a rater compares trained vs untrained episodes *of him* |
| LT.08 The humanoid climbs | direct | — (LT.07, T2.02) | stage 3 | "on the full humanoid", his locomotion by its own title |
| T4.01 Modality dropout robustness | via T3.02 | — | stage 3 | his task performance with senses missing |
| T4.05 Full regression gate | via T4.04 | — | stage 3 | re-passes his tier 0–3 after composition |
| T5.02 Physics violation detection | via T5.01 | — | stage 3 | his model, trained through T5.01's body run |
| T5.03 Continual learning: forgetting | via T4.04 | — | stage 3 | his sequential tasks |
| T5.04 Plasticity does not die | via T5.03 | — | stage 3 | his consolidation cycles |
| T5.05 Sleep consolidation beats online-only | via T5.03 | — | stage 3 | his offline pass on his tasks |
| ME.7 Sleep consolidation (SIESTA) | via T5.03 | — | stage 3 | sits on T5.03's task stream; ambiguous → stage 3 |
| T5.08 Open-endedness does not saturate | via CU.2 | — | stage 3 | his mastered outcome clusters |
| T6.01 Full episode completes | via T4.05 | — | stage 3 | a companion session of *him*, not a harness smoke |
| T6.02 Long-run stability | via T6.01 | — | stage 3 | his behaviour over hours |
| T6.04 Everything at once | via T4.05/T5.07/T6.01 | — | stage 3 | he acts on a spoken instruction |
| T6.05 Companion battery | via T6.01 | — | stage 3 | his responses to a user avatar |
| CU.1 Goal babbling beats action babbling | via T2.16 | — | stage 3 | outcomes reached by his body |
| CU.2 Learning-progress curriculum | via CU.1 | — | stage 3 | stand → walk → push → ramp is his locomotion |
| CU.3 Curious without being trapped | via CU.2 | — | stage 3 | his exploration coverage |
| CU.4 Unsupervised skills | via CU.2 | — | stage 3 | his displacement skills (METRA on his trunk) |
| CU.5 VLM proposes, LP disposes | via CU.2 | — | stage 3 | goals for his body; the VLM is a teacher (philosophy 2) |
| CU.6 Affordances emerge | via CU.1 | — | stage 3 | his own interaction archive |
| CU.7 Lessons from failure | via CU.2 | — | stage 3 | his retries |
| BA.02 He catches himself | via LT.08 | — (VOID) | stage 3 | stays upright: balance needs his body |
| UB.1 No modality collapse | via T4.01 | — | stage 3 | tasks × senses matrix on his tasks |
| UB.2 Shared trunk beats late fusion | via UB.1 | — | stage 3 | his task success |
| UB.3 Cross-modal masking helps | via UB.2 | — | stage 3 | his task success, push recovery |
| UB.4 Hearing is load-bearing | via UB.1 | — | stage 3 | he turns toward a sound |
| UB.5 Touch is load-bearing | via UB.1 | — | stage 3 | his blind push-recovery |
| UB.6 Contrastive binding | via UB.4 | — | stage 3 | his hearing-task success |
| UB.7 UNISON | via UB.2/3/4 | — | stage 3 | the headline claim about his trunk |
| UB.8 Flow-head attention ablation | via UB.7 | — | stage 3 | "SmolVLA's ablation, reproduced", but on his flow head; ambiguous → stage 3 |

**What would make one runnable.** A row in his own body in his own world (ruling 165, stage 3)
that passes a locomotion bar. When one exists, a sitting can re-point these edges from T2.01
to that row. Re-pointing them is the sitting's call, not this list's.
