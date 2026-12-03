"""Round 1-L's SECOND primary — the LATE reader (ORDERS J18, ruling 153;
`docs/research/prereg/r1L_late.md`, FROZEN 12-03).

Does K1 still eat LATE in a 1M-decision life where the plain learner forgets?
Judged on tranche 2 ONLY (seeds 1431-1440, K1 and E-food, 10 runs an arm).
Per run `late_rate` = the frozen `metric.sustained_rate(lives, 1e6, 0.5)`,
taken from `r1_read.score_run` exactly as `r1L_read` computes it (a crashed,
NaN or cut run reads 0.0 and counts against its arm, never dropped). A run
KEEPS EATING iff `late_rate >= 0.5`. Test A: `harness.boschloo_p(kK1, 10,
kE, 10)` (two-sided, the locked function) — A_DIFFERS_LATE iff p <= 0.025 AND
K1 has more keepers; else NOT SHOWN LATE. One look, no extension. Sanity
line (decides nothing): the baseline keeping on >= 3 of 10 means tranche 1's
"baseline forgets 10/10" did not reproduce.

Adds no judge code: every number comes from locked functions. Refuses
  * any judge file moved since round 1-L's lock, or since THIS reader's own
    lock (`locks/r1L_late/judge_lock.json`, written at the freeze);
  * a prereg whose STATUS line is not FROZEN;
  * a kernel file that is not tranche 2's (`L_g2-*`), any seed outside
    1431-1440, any arm but K1/E-food — BEFORE a run is scored;
  * everything `r1L_read.read` refuses (spec freeze, metric hash, one pin,
    rung, settings, world, a run in two files, ANY run missing).

ONE command reads BOTH primaries (ruling 153: neither chosen on the other):
the frozen log-rank's look 2 (`r1L_read.read`, tranches 1,2, unchanged) and
this one. Writes nothing: it prints.

    python -m experiments.forge.r1L_late_read          # ONCE, when all 20 runs are home
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

from experiments.forge import Refused, check_lock
from experiments.forge import r1L_read as L
from experiments.harness import boschloo_p

REPO = Path(__file__).resolve().parents[2]
PREREG = REPO / "docs" / "research" / "prereg" / "r1L_late.md"
LATE_LOCK = Path(__file__).resolve().parent / "locks" / "r1L_late"
SEEDS = tuple(range(1431, 1441))
A, B = "K1", "E-food"
KEEP, ALPHA, SANITY = 0.5, 0.025, 3


def prereg_frozen(text: str) -> bool:
    status = next((ln for ln in text.splitlines() if ln.startswith("**STATUS:")), "")
    return status.startswith("**STATUS: FROZEN")


def late_verdict(rates: dict) -> dict:
    """{arm: [late_rate x 10]} -> Test A. Pure; the only arithmetic is a count."""
    ra, rb = rates[A], rates[B]
    if len(ra) != len(SEEDS) or len(rb) != len(SEEDS):
        raise Refused(f"Test A needs {len(SEEDS)} runs an arm, got {len(ra)}/{len(rb)}")
    ka, kb = sum(r >= KEEP for r in ra), sum(r >= KEEP for r in rb)
    p = boschloo_p(ka, len(ra), kb, len(rb))
    differs = p <= ALPHA and ka > kb
    return {"keep": (ka, kb), "p": p, "decision": "A_DIFFERS_LATE" if differs else "NOT SHOWN LATE",
            "baseline_reproduced_forgetting": kb < SANITY,
            "mean": (sum(ra) / len(ra), sum(rb) / len(rb))}


def read_late(spec: dict, files: dict, *, prereg_text: str, spec_sha: str, freeze_sha: str,
              code_hash: str | None = None) -> dict:
    if not prereg_frozen(prereg_text):
        raise Refused("prereg r1L_late.md is not FROZEN: the second primary is not judged")
    for name in sorted(files):
        if not name.startswith("L_g2-"):
            raise Refused(f"{name}: not a tranche-2 file (tranche 1 is seen, never judged here)")
        for key, rec in sorted((files[name].get("cells") or {}).items()):
            if rec.get("seed") not in SEEDS or rec.get("arm") not in (A, B):
                raise Refused(f"{name}: run {key} is not K1/E-food on seeds 1431-1440")
    out = L.read(spec, files, [2], spec_sha=spec_sha, freeze_sha=freeze_sha, code_hash=code_hash)
    rates = {arm: out["rate_M"][arm] for arm in (A, B)}
    return {"late": late_verdict(rates), "rates": rates, "not_ok": out["status"], "pin": out["pin"]}


def main(argv=None) -> int:
    sp = L.ROUND / "spec.json"
    try:
        check_lock(L.ROUND)     # ruling 130: no raw file is opened before the locks
        check_lock(LATE_LOCK)
        spec = json.loads(sp.read_text())
        kw = dict(spec_sha=hashlib.sha256(sp.read_bytes()).hexdigest(), freeze_sha=L.frozen_sha())
        every = {f.name: json.loads(f.read_text()) for f in sorted(L.RAW.glob("L_g*.json"))}
        late = read_late(spec, {n: p for n, p in every.items() if n.startswith("L_g2-")},
                         prereg_text=PREREG.read_text(), **kw)
        look2 = L.read(spec, every, [1, 2], **kw)
    except Refused as e:
        print(f"REFUSED: {e}")
        return 1
    v, t = look2["verdict"], late["late"]
    print(f"PRIMARY 1 (frozen log-rank) K1 vs E-food: {v.decision} at look {v.look}  "
          f"p1 {v.p1:.4f}  p2 {v.p2:.4f}  (n_perm {L.N_PERM}, seed {L.SEED}, pin {look2['pin'][:10]};"
          f" books {look2['books']}; crossed {look2['crossed']}; not ok {look2['status']})")
    print(f"PRIMARY 2 (r1L_late, Test A) K1 vs E-food on 1431-1440: {t['decision']}  "
          f"keepers {t['keep'][0]}/10 vs {t['keep'][1]}/10  Boschloo p {t['p']:.4f} (alpha {ALPHA})"
          f"  not ok {late['not_ok']}")
    for arm in (A, B):
        print(f"  {arm:<7} late_rate " + " ".join(f"{x:.2f}" for x in late["rates"][arm]))
    print("  sanity (decides nothing): baseline forgetting "
          + ("REPRODUCED (< 3 of 10 keep)" if t["baseline_reproduced_forgetting"]
             else "DID NOT REPRODUCE (>= 3 of 10 keep)"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
