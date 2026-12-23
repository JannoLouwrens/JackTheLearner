"""LF.04b — does living teach him, on the working brain (B with resets)? The successor to LF.04, which stays FAIL.

The rule, arms, seeds and margin are `docs/research/prereg/lf04b_living_teaches_b.md`; the reader is `experiments/lf04b_read.py`.
The 15 lives of 1,000,000 decisions fly on Kaggle CPU (`j24_launch --variant lf4`). This file flies nothing: it takes the
one read already made, judges the same raw records again and refuses to write a row if the two differ, or if there is no read.
"""
from __future__ import annotations

import json

from experiments import lf04b_read as R

IMPL_DEPS = ["experiments/lf04b.py", "experiments/lf04b_read.py", "experiments/lf04b_sizing.py", "experiments/protocol.py"]
SEEDS = R.SEEDS


def _judged() -> dict:
    f = R.BASE / "reads.jsonl"
    if not f.exists():
        raise SystemExit(f"LF.04b: not read yet ({f}); its state is in ORDERS J66")
    was = json.loads(f.read_text())
    c, away, bad = R.home([R.BASE / f"chains/lf4_s{u}.json" for u in range(1, 6)], [(a, s) for s in SEEDS for a in R.ARMS])
    if away or bad:
        raise SystemExit(f"LF.04b: the records behind the read are gone or changed: {away + bad}")
    now = json.loads(json.dumps(R.judge(c, was["M"])))
    if any(now[k] != was[k] for k in now):
        raise SystemExit("LF.04b: judged again, the records do not give the read on file")
    return now


def _experiment(seed: int) -> dict:
    o = _judged()
    p = o["per_seed"][str(SEEDS[seed])]
    late = {a: v[1] for a, v in p["early_late"].items()}
    return {"over_A": float(p["learner_over_A"]), "over_B": float(p["learner_over_B"]), "nets_right": float(not o["void"]),
            "margin_s": o["M"], "learner_early_s": p["early_late"]["L"][0], "learner_late_s": late["L"],
            "gain_over_A_s": late["L"] - p["late_twins_capped_double"]["A"],
            "gain_over_B_s": late["L"] - p["late_twins_capped_double"]["B"]}


def _control(seed: int) -> dict:
    p = _judged()["per_seed"][str(SEEDS[seed])]
    return {k: float(v) for k, v in p.items() if k.startswith("control_")}


def _check(m: dict, c: dict):
    from ..protocol import Status
    if m["nets_right"] != 1.0:
        return Status.VOID
    # flags are averaged over the seeds: 1.0 = every seed, 0.0 = none
    return bool(m["over_A"] == m["over_B"] == 1.0 and
                all(c[k] == 0.0 for k in ("control_B", "control_noise", "control_shuffled")))


def run(ledger=None):
    _judged()
    from ..protocol import run_spec
    from ..registry import BY_ID
    return run_spec(BY_ID["LF.04b"], _experiment, _check, control_fn=_control, ledger=ledger)
