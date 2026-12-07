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
#
# Defined HERE as thin wrappers, not aliased (12-07 repair): `run_spec` stamps `impl_sha` from the
# source file of the experiment function it is handed (`protocol._impl_sha` -> getsourcefile), while
# `run stale` re-hashes the REGISTERED module (this file + IMPL_DEPS). Handing it
# `t201_row_spec._experiment` stamped the spec module's hash (d5beb098, without t201_row_read.py),
# so the 12-06 PASS read STALE from the moment it was written and no re-run could clear it.
# With the functions defined in this file the writer and the reader hash the same bytes.


def _experiment(seed: int) -> dict:
    return _S._experiment(seed)


def _control(seed: int) -> dict:
    return _S._control(seed)


def _check(m: dict, c: dict):
    return _S._check(m, c)


def run(ledger: Ledger | None = None):
    from ..protocol import run_spec
    from ..registry import BY_ID
    _S._CACHE.clear()
    return run_spec(BY_ID["T2.01"], _experiment, _check, control_fn=_control, ledger=ledger)
