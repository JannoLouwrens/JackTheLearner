#!/bin/bash
# The CLERICAL lane: re-buy cheap stale certificates on cron, with no model call.
#
# See scripts/regate.py for the full argument. In one line: a stale `cpu<10min`
# certificate costs 40 seconds to run and was costing an hour of an hourly Claude
# iteration to decide, out of a weekly pool this project measured its own share of
# at 9%. Clerical work should not cost a model call.
#
# Deliberately NOT gated on usage_gate/pace_gate: this process never calls a
# model, so rationing it against the model meter would starve a free lane to
# protect a resource it does not consume. It DOES honour `.paused`.
#
# Install:  43 */2 * * *  /home/opc/jackthelearner/scripts/regate.sh
#   :43 on even hours — clear of the builder (:07) and the audit desks (:37).
set -uo pipefail

REPO=/home/opc/jackthelearner
LOG=/data/jack-logs/regate.log
LOCK=/tmp/jack-regate.lock          # its own lock; it YIELDS the runner's
PY=/data/venvs/jackthelearner/bin/python
# S39: spec tests mkdtemp() without cleanup — ~120 dirs/day had piled 165 MB on /;
# on /data, tmp_reaper.sh reaps them after two idle days.
export TMPDIR=/data/tmp

mkdir -p "$(dirname "$LOG")"
say() { echo "$(date -Iseconds) $*" >> "$LOG"; }

# One sweep at a time. Non-blocking: a sweep still running after two hours is a
# problem to see in the log, not to queue behind.
exec 9>"$LOCK" || exit 0
flock -n 9 || { say "previous sweep still running — skipping"; exit 0; }

. "$REPO/scripts/lib_pause.sh"
pause_gate say || exit 0

cd "$REPO" || exit 0

# THE DEAD-MAN CHECK (lib_seal.sh's dead_man_check): every other liveness check
# lives inside an organ that needs a model, a readable meter and a login, so the
# failures that stop ALL of them were reported nowhere. This clerk needs none.
. "$REPO/scripts/lib_seal.sh"
dead_man_check /data/jack-logs/ladder.log say && git push -q origin HEAD 2>/dev/null

# Tenant safety, same floors the builder uses: this box serves paying customers
# and a clerical sweep is never worth making one of them slow.
LOAD=$(awk '{print $1}' /proc/loadavg)
awk -v l="$LOAD" 'BEGIN{exit !(l>6.0)}' && { say "load $LOAD too high — skipping"; exit 0; }
FREE_GB=$(df -BG --output=avail / | tail -1 | tr -dc '0-9')
[ "${FREE_GB:-0}" -lt 3 ] && { say "only ${FREE_GB}GB free on / — skipping"; exit 0; }

# S11: GPU job folders whose outputs already sit in /data/jack-logs are removed
# here, a day after their last write (scripts/reap_gpu_tmp.py). Touches no repo file.
say "gpu tmp: $(nice -n 19 "$PY" scripts/reap_gpu_tmp.py --apply 2>&1 | tail -1)"

# STREAM, DO NOT BUFFER: a buffered first version logged NOTHING for a sweep
# killed partway that had re-bought five certificates (2026-09-28). `-u` and the
# read loop append each line as it arrives; TMP keeps a copy for the commit
# message because the loop runs in a subshell.
TMP=$(mktemp) || exit 0
trap 'rm -f "$TMP"' EXIT
say "sweep start — $("$PY" scripts/regate.py --list 2>/dev/null | tail -1 | tr -d '\n')"
nice -n 19 timeout 3000 "$PY" -u scripts/regate.py 2>&1 | while IFS= read -r l; do
  say "$l"
  printf '%s\n' "$l" >> "$TMP"
done
OUT=$(cat "$TMP")

# Only the runner writes these files; this just commits what the runner wrote.
# The staged set is protocol.RUNNER_OUTPUTS — DERIVED, not hand-copied, because
# the hand-copied version ("ledger.json alone") orphaned cpu_budget.json and
# SO.10's bakeoff record in DECISIONS_RESOLVED.md on 2026-09-28: the sweep
# pushed a clean-looking commit and left a dirty tree behind it, which is the
# "evidence log that invalidates the evidence" scar (protocol.py documents four
# occurrences) minted a fifth way. Still explicit paths, never `git add -A` —
# another writer shares this tree (LESSONS.md, the 2026-08-24 double sweep);
# RUNNER_OUTPUTS is exactly the set no human hand writes mid-run. Diffed
# against HEAD, not the index, so a sweep killed between add and commit is
# still harvested next pass (ladder_loop's 28th-audit-B2 lesson).
STAGE=$("$PY" -c 'import os
from experiments.protocol import RUNNER_OUTPUTS
print(" ".join(p for p in RUNNER_OUTPUTS if not p.endswith(".tmp") and os.path.exists(p)))')
# shellcheck disable=SC2086
# A manager that is sitting right now may be half-way through a ruling in
# docs/DECISIONS_RESOLVED.md. That file is also a runner output, so this clerk
# used to stage it — and would have pushed half a ruling under "regate sweep".
# While a Director or auditor is alive, the file is theirs to commit.
if ps -eo args= | awk '/scripts\/(review|overseer)\.sh/ && !/awk/' | grep -q .; then
  STAGE=$(printf '%s\n' $STAGE | grep -vx 'docs/DECISIONS_RESOLVED.md' | tr '\n' ' ')
fi
if [ -n "$STAGE" ] && ! git diff --quiet HEAD -- $STAGE 2>/dev/null; then
  MOVED=$(printf '%s\n' "$OUT" | grep -o 'STATUS MOVED on .*' || true)
  # shellcheck disable=SC2086
  git add -- $STAGE
  git commit -q -m "regate sweep: cheap certificates re-bought mechanically (stale bills first, then the standing-PASS rotation)

$(printf '%s\n' "$OUT" | tail -12)

No model call, no judgment, no threshold touched — the runner produced every
verdict here and this lane only chose which cheap stale rows to ask for.
Staged: the changed protocol.RUNNER_OUTPUTS (ledger row + every receipt the
runner wrote beside it), nothing else.
${MOVED:+A status MOVED, which is the lane working: it keeps the scoreboard TRUE, not green.}" \
    -- $STAGE \
    && git push -q origin HEAD 2>/dev/null \
    && say "committed and pushed" || say "commit/push failed — rows are on the ledger, tree left for the loop"
else
  say "no runner-output change"
fi
