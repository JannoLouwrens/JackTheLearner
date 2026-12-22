#!/bin/bash
# THE REVIEW — weekly chief scientist: big-picture progress + test re-examination.
# Owner directive 2026-08-09: "recurring checks that rewrite tests and look at
# the bigger picture of progress." May STRENGTHEN specs, may never weaken —
# the overseer independently audits every spec diff, so the powers check each
# other. Runs DAILY at 06:37; FULL (Part 2, the test re-examination) on Sundays.
#
# Install:  37 6 * * *          /home/opc/jackthelearner/scripts/review.sh
#           22 9,12,15,18 * * * /home/opc/jackthelearner/scripts/review.sh --retry
# Read:     docs/PROGRESS.md
# Stop:     touch /home/opc/jackthelearner/.review-paused
set -uo pipefail
REPO=/home/opc/jackthelearner
. "$REPO/scripts/models.env"   # models AND which claude program — before any gate reads the meter
LOG=/data/jack-logs/review.log
PAUSE="$REPO/.review-paused"
say() { echo "$(date -Iseconds) $*" >> "$LOG"; }

# --- THE DEFERRED SITTING (99th audit B2): a sitting the gate refused leaves a
# marker; later same-day polls (--retry) hold it at most once, through the same
# pause/disk/load/usage gates. A poll with nothing deferred exits at once.
DEFER=/data/jack-logs/review-deferred
SAT=/data/jack-logs/review-last-sitting
TODAY=$(date -u +%F)
if [ "${1:-}" = "--retry" ]; then
  [ -f "$DEFER" ] && [ "$(cat "$DEFER" 2>/dev/null)" = "$TODAY" ] || exit 0
  if [ "$(cat "$SAT" 2>/dev/null)" = "$TODAY" ]; then rm -f "$DEFER"; exit 0; fi
  say "retry poll: the 06:37 sitting was deferred and has not been held — attempting it now (99th audit B2)"
fi

. "$REPO/scripts/lib_credits.sh"
. "$REPO/scripts/lib_usage.sh"
. "$REPO/scripts/lib_pause.sh"
. "$REPO/scripts/lib_seal.sh"
pause_gate say "$PAUSE" || exit 0
FREE_GB=$(df -BG --output=avail / | tail -1 | tr -dc '0-9')
[ "${FREE_GB:-0}" -lt 3 ] && { say "ABORT: ${FREE_GB}GB free on /"; exit 0; }
LOAD=$(awk '{print $1}' /proc/loadavg)
awk -v l="$LOAD" 'BEGIN{exit !(l>6.0)}' && { say "ABORT: load ${LOAD} — tenants first"; exit 0; }
# STOP AT 90%. Owner's rule, 2026-08-09: pause ALL agents at 90% weekly usage
# until the owner resumes them. Real number from `claude -p /usage`, not a
# proxy. Nothing else is throttled — this is the only limit.
# UNKNOWN IS NOT ZERO: if usage cannot be read, do NOT run. A meter that fails
# open is not a limit.
usage_gate say review || {
  echo "$TODAY" > "$DEFER"
  say "sitting DEFERRED — the usage gate refused it; a later --retry poll today may hold it once the meter allows (99th audit B2)"
  # A gate-deferred day must leave a labelled hole, not a silent gap
  # (review-defers-leave-no-labelled-hole, routed 2026-10-17). The 76th audit B4
  # fallback below is gated on an agent run's rc and this path exits before it,
  # so 10-12/14/15/16 — four of five consecutive days, every poll refused —
  # produced NO trend row and NO non-zero exit anywhere; the rows had to be
  # backfilled by a human reading review.log. One row per DAY, not per poll:
  # the same date guard B4 uses. A later --retry that actually HOLDS the
  # sitting appends the agent's own row after this one. A DEFERRED row is
  # never a tail receipt and never suppresses B4's INCOMPLETE row — both
  # readers exclude it by the word DEFERRED (lib_seal.sh:350, :180 below).
  # NOTE the cwd: this branch runs BEFORE `cd "$REPO"`, hence the -C/abs paths.
  if ! grep -q "^| $TODAY " "$REPO/docs/PROGRESS_LOG.md" 2>/dev/null; then
    DMODE=DAILY; [ "$(date +%u)" = "7" ] && DMODE=FULL
    echo "| $TODAY | $DMODE | — | — | — | — | DEFERRED — the usage gate refused today's first poll before any sitting was held; written by review.sh at that refusal (review-defers-leave-no-labelled-hole) so the trend has a labelled hole instead of a silent gap. If a later --retry poll held the sitting, the agent's own row for this date follows this one; the refused meter lines are in review.log. |" >> "$REPO/docs/PROGRESS_LOG.md"
    git -C "$REPO" add -- docs/PROGRESS_LOG.md 2>/dev/null
    git -C "$REPO" commit -q -m "review: usage-gate deferral recorded as a DEFERRED trend row (review-defers-leave-no-labelled-hole)

Committed by review.sh, not by an agent — no agent ran and nothing was spent.
A trend file that skips every gate-refused day is indistinguishable from a
file whose organ was never scheduled, which is how 10-12/14/15/16 vanished
until the 10-17 sitting happened to compare it against review.log." -- docs/PROGRESS_LOG.md 2>/dev/null \
      && say "wrote the DEFERRED trend row for $TODAY" \
      || say "WARNING: could not commit the DEFERRED trend row"
  fi
  exit 0
}
cd "$REPO" || exit 0
# Declare this run to procwatch (65th audit B5) — same reason as overseer.sh:
# an auditor's instrument call must not read as a builder leftover. Children
# of a declared pid are attributed; dead declarations are pruned.
. "$REPO/scripts/lib_procwatch.sh"
proc_declare $$ "review.sh consumer slot"
. "$REPO/scripts/lib_card.sh"   # THE CARD: the philosophy, prepended to every launch
card_readable || say "WARNING: THE CARD could not be read from GOAL.md — launching with the built-in fallback"
MODEL="${JACK_REVIEW_MODEL:-$MANAGER_MODEL}"
# A manager whose model is at its OWN weekly limit sits on the fallback instead of
# dying every day until the reset. Before 2026-11-11 the desks ran on opus, which
# has no separate meter, so this could not bite; on fable it can — week:Fable hit
# 100% in several measured weeks. Pre-flight here, and after the run any limit
# (credits, session, weekly model) retries once on the fallback.
model_gate "$MODEL" say || { say "manager model ${MODEL} is at its own weekly floor — sitting on ${MANAGER_FALLBACK}"; MODEL="$MANAGER_FALLBACK"; }
# Two gears, one organ (owner, 2026-08-09: "every 24 hours the loop must be
# reviewed... to fix itself... the senior engineer"). Steering rots in hours
# — the builder's map went stale twice in one day. Science needs a week of
# data. So: DAILY = the morning walk-through (steering only, ~15 min);
# FULL on Sundays = everything, including test re-examination.
# The turn budget is derived from the clock (6/min, above the ~4-5.5/min measured
# in the runs that died at max turns), so `timeout` is the ceiling that binds.
TURNS_PER_MIN=6
if [ "${JACK_REVIEW_MODE:-}" = "FULL" ] || [ "$(date +%u)" = "7" ]; then MODE=FULL; TMOUT=45m; MINUTES=45; else MODE=DAILY; TMOUT=30m; MINUTES=30; fi   # Director, 2026-11-11: was 40/20, and 40 of 81 sittings died on the clock
MAXTURNS=$(( MINUTES * TURNS_PER_MIN ))
# The sitting is now HAPPENING: stamp it and consume any deferral, so retry
# polls stop attempting today. Stamped before the agent runs, not after — a
# sitting that dies mid-run spent its budget and must not be re-held; the
# seal/INCOMPLETE-row machinery below already reports that death honestly.
echo "$TODAY" > "$SAT"
rm -f "$DEFER"
say "review start — mode ${MODE}, model ${MODEL}, cli ${CLAUDE_CLI}, ${TMOUT} / ${MAXTURNS} turns"
# The seal's sweep bound (74th audit B1): only dirty files whose mtime is at or
# after this moment are this run's own acts. Captured before the agent starts.
RUN_START=$(date +%s)
SITTING_BEFORE=$(grep -m1 '^Director sitting:' docs/ORDERS.md)
mark_log
usage_ledger review start "$MODEL"    # D15 (d): attribution; model passed, not env-read (76th B1)
nice -n 19 env TMPDIR=/data/tmp timeout "$TMOUT" claude -p "$(printf "REVIEW MODE TODAY: %s\n\n" "$MODE"; philosophy_card; cat "$REPO/scripts/review_prompt.md")" \
  --model "$MODEL" --dangerously-skip-permissions --max-turns "$MAXTURNS" >> "$LOG" 2>&1
RC=$?
# Only a FAILED run can have been limited. The detectors match limit wording
# anywhere in the run's output, and a Director that completes a sitting while
# REPORTING a refused slot quotes exactly that wording — which, without the exit
# code, would launch the whole sitting a second time and rewrite ORDERS twice.
if [ "$RC" -ne 0 ] && limit_hit && [ "$MODEL" != "$MANAGER_FALLBACK" ]; then
  say "LIMITED on ${MODEL} (credits, session or weekly model limit) — retrying on ${MANAGER_FALLBACK}"
  mark_log
  MODEL="$MANAGER_FALLBACK"   # the ledger append below must name what RAN (76th B1)
  nice -n 19 env TMPDIR=/data/tmp timeout "$TMOUT" claude -p "$(printf "REVIEW MODE TODAY: %s\n\n" "$MODE"; philosophy_card; cat "$REPO/scripts/review_prompt.md")" \
    --model "$MODEL" --dangerously-skip-permissions --max-turns "$MAXTURNS" >> "$LOG" 2>&1
  RC=$?
elif [ "$RC" -ne 0 ] && api_overloaded; then
  # Transient server-side 5xx (the 08-24 daily died on one 529 and never ran).
  # Same model, one retry, after a pause — this is not a credit event.
  say "API overloaded on ${MODEL} — waiting 120s, retrying once"
  sleep 120
  mark_log
  nice -n 19 env TMPDIR=/data/tmp timeout "$TMOUT" claude -p "$(printf "REVIEW MODE TODAY: %s\n\n" "$MODE"; philosophy_card; cat "$REPO/scripts/review_prompt.md")" \
    --model "$MODEL" --dangerously-skip-permissions --max-turns "$MAXTURNS" >> "$LOG" 2>&1
  RC=$?
fi
usage_ledger review end "$MODEL"      # D15 (d): after any retry, one line whatever RC says;
                                      # MODEL tracks the retry branch so this names what RAN
# rc=0 with the `Director sitting:` stamp unmoved is no sitting (S43): on 12-17 a
# usage hook refused the session in 25 s and a "sitting completed" row was written.
[ "$RC" -eq 0 ] && [ "$(grep -m1 '^Director sitting:' docs/ORDERS.md)" = "$SITTING_BEFORE" ] && RC=75
# A REFUSAL AT THE DOOR IS NOT A HELD SITTING (2026-09-18): a limit wording in this
# run's own log bytes, or rc 75, inside 120 s (real sittings run minutes) restores
# the deferral, so a later --retry poll may hold today's sitting through the same
# gates. A mid-run death stays spent; the 95% stop and one-HELD-sitting cap stand.
if [ "$RC" -ne 0 ] && { [ "$RC" -eq 75 ] || limit_hit; } && [ $(( $(date +%s) - RUN_START )) -le 120 ]; then
  echo "$TODAY" > "$DEFER"
  rm -f "$SAT"
  say "sitting REFUSED at the door in $(( $(date +%s) - RUN_START ))s — nothing was held; deferral restored so a later --retry poll may hold today's sitting (door-refusal is not a sitting)"
fi
# A run that dies LATE has already written its report -> stamp it a DRAFT. A run
# that dies BEFORE writing leaves a clean file that is nonetheless no longer
# current state -> stamp it STALE, but only once it is older than this organ's
# 24 h cadence (both branches in scripts/lib_seal.sh; the 08-30 FULL death is
# the scar for the second one).
# THE TAIL RECEIPT (D25): the PROGRESS_LOG.md row is the last item on the
# checklist, so its presence says the run finished its list before the clock
# killed it. Must precede the INCOMPLETE-row fallback below.
seal_output "$RC" docs/PROGRESS.md review say 25 "$RUN_START" \
  docs/PROGRESS_LOG.md "^\| $(date -u +%F) "
# A dead run still leaves a labelled hole in the trend (76th audit B4). A DEFERRED
# row does not count as one: a retry that held the sitting and died gets its own.
if [ "$RC" -ne 0 ] && ! grep "^| $(date -u +%F) " docs/PROGRESS_LOG.md 2>/dev/null | grep -qv 'DEFERRED'; then
  echo "| $(date -u +%F) | $MODE | — | — | — | — | INCOMPLETE — the ${MODE} run exited rc=${RC} before appending its own row; written by review.sh (76th audit B4) so the trend has a labelled hole instead of a silent gap. The exit code is in review.log; any sealed draft is bannered in docs/PROGRESS.md. |" >> docs/PROGRESS_LOG.md
  git add -- docs/PROGRESS_LOG.md 2>/dev/null
  git commit -q -m "review: rc=${RC} run recorded as an INCOMPLETE row in PROGRESS_LOG.md (76th audit B4)

Committed by review.sh, not by the organ's agent, because the agent died
before its own append. A trend file that only records the runs that finished
over-reports the desk's throughput." -- docs/PROGRESS_LOG.md 2>/dev/null \
    && say "wrote the INCOMPLETE trend row for $(date -u +%F)" \
    || say "WARNING: could not commit the INCOMPLETE trend row"
fi
# THE TREND ROW IS WRITTEN HERE WHEN THE DIRECTOR DID NOT WRITE IT. Two readers
# parse `| YYYY-MM-DD | DAILY-or-FULL |` rows in docs/PROGRESS_LOG.md — the
# auditor's liveness check (lib_liveness.sh) and the seal's tail receipt — and a
# completed sitting with no such row is stamped STALE that night as if the
# Director were dead. A duty two machines depend on is not left to a prompt.
if [ "$RC" -eq 0 ] && ! grep "^| $(date -u +%F) " docs/PROGRESS_LOG.md 2>/dev/null | grep -qvE 'DEFERRED|INCOMPLETE'; then
  DT=$(/data/venvs/jackthelearner/bin/python -c "
import json
from experiments.registry import LADDER
d=json.load(open('experiments/ledger.json'))['results']
p=sum(1 for v in d.values() if v['status']=='PASS'); t=len(LADDER)
print(f'{p}/{t} | {100*p/t:.1f}%')" 2>/dev/null || echo "— | —")
  echo "| $(date -u +%F) | $MODE | ${DT} | — | — | sitting completed; row written by review.sh because the Director did not append its own. |" >> docs/PROGRESS_LOG.md
  git add -- docs/PROGRESS_LOG.md 2>/dev/null
  git commit -q -m "review: trend row for $(date -u +%F) written by review.sh (the sitting completed without one)" -- docs/PROGRESS_LOG.md 2>/dev/null \
    && { git push -q origin HEAD 2>/dev/null; say "wrote the trend row for $(date -u +%F)"; } \
    || say "WARNING: could not commit the trend row"
fi
if [ "$RC" -eq 75 ]; then say "sweep end rc=75 — NONE (session refused or produced nothing)"
else say "sweep end rc=${RC} — $(grep -c STRENGTHEN docs/PROGRESS.md 2>/dev/null) strengthen lines"; fi
exit 0
