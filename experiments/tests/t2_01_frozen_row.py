"""T2.01 — locomotion beats a random policy, read from the FROZEN row (ruling 186, 2026-12-06).

This is the re-registration ruling 165 made and ruling 186 carried into the registry. The task is the
w1_walker Playground HumanoidWalk row pre-registered in `docs/research/prereg/t201_mjx.md` (FROZEN
`799ea9c0`); it trains NOTHING here. The four row sessions (seeds 0, 1, 2 and the lr-0 twin) run on
Kaggle and are harvested to `t201_row_read.READ_DIR`; this module routes that one read through
`run_spec` via `experiments/body/t201_row_spec.py`.

The bar, side by side (no bar moved):
  frozen (t201_mjx.md)                         applied (t201_row_read / t201_row_spec._check)
  z = (trained - random) / sigma >= 5          R.SIGMA_BAR = 5.0, z from the row's last eval
  every seed beats the random mean             all_seeds_beat_random
  lr-0 twin clearing the bar -> VOID           twin_clears -> void_reason -> Status.VOID
  evaluated at E = 127,795,200 env steps       R.E = 127_795_200, asserted per file
  a session not home -> no verdict             RowNotHome raised -> the run is an ERROR

The old torch Gym-Humanoid implementation is `t201_torch_superseded.py`, unreachable from `run`.
"""
from __future__ import annotations

from ..body import t201_row_spec as _S
from ..protocol import Ledger

IMPL_DEPS = ["experiments/body/t201_row_spec.py", "experiments/body/t201_row_read.py"]

# Exposed so `_experiment/_control/_check` can be exercised without writing the ledger.
_experiment = _S._experiment
_control = _S._control
_check = _S._check


def run(ledger: Ledger | None = None):
    return _S.run(ledger)
