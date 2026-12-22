#!/bin/bash
# FIELD WATCH — weekly scout of the research frontier. Nominates, never adopts.
# Owner directive 2026-08-09: the system must "be part of everything" — outside
# models enter as bakeoff arms, and this is the process that finds them.
#
# Runs Mondays 05:37 — after Sunday's Kaggle reset, so fresh nominations land
# just as the week's GPU budget does. No lock against the builder: read-only
# on everything except its own two output files.
#
# Install:  37 5 * * 1  /home/opc/jackthelearner/scripts/field_watch.sh
# Read:     docs/FIELD_WATCH.md
# Stop:     touch /home/opc/jackthelearner/.fieldwatch-paused
set -uo pipefail
REPO=/home/opc/jackthelearner
. "$REPO/scripts/models.env"   # models AND which claude program — before any gate reads the meter
LOG=/data/jack-logs/field_watch.log
PAUSE="$REPO/.fieldwatch-paused"
say() { echo "$(date -Iseconds) $*" >> "$LOG"; }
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
usage_gate say field-watch || exit 0
cd "$REPO" || exit 0
# Turn budget derived from the clock at the Review's rate (3 turns/min over a
# 30m timeout), not hard-coded. Seven max-turns deaths across the three organs,
# every one with time left on the clock — see scripts/review.sh.
MAXTURNS=90
. "$REPO/scripts/lib_card.sh"   # THE CARD: the philosophy, prepended to every launch
card_readable || say "WARNING: THE CARD could not be read from GOAL.md — launching with the built-in fallback"
MODEL="${JACK_FIELDWATCH_MODEL:-$MANAGER_MODEL}"
# A manager whose model is at its OWN weekly limit sits on the fallback instead of
# dying every day until the reset. Before 2026-11-11 the desks ran on opus, which
# has no separate meter, so this could not bite; on fable it can — week:Fable hit
# 100% in several measured weeks. Pre-flight here, and after the run any limit
# (credits, session, weekly model) retries once on the fallback.
model_gate "$MODEL" say || { say "manager model ${MODEL} is at its own weekly floor — sitting on ${MANAGER_FALLBACK}"; MODEL="$MANAGER_FALLBACK"; }
say "sweep start — model ${MODEL}, cli ${CLAUDE_CLI}"
# The seal's sweep bound (74th audit B1): only dirty files whose mtime is at or
# after this moment are this run's own acts. Captured before the agent starts.
RUN_START=$(date +%s)
PAGES_BEFORE=$(cat docs/FIELD_WATCH.md docs/FIELD_WATCH_LOG.md 2>/dev/null | cksum)
mark_log
usage_ledger field-watch start "$MODEL"    # D15 (d): attribution; model passed, not env-read (76th B1)
# THE SCOUT IS THE ONE ORGAN THAT READS THE OPEN WEB, so it is the one organ that
# does NOT run with --dangerously-skip-permissions. This box's user has
# passwordless sudo and is in the docker group, and paying customers live here:
# one instruction injected into a fetched page must not be one shell command away
# from restarting their containers or reading another project's keys. So the
# scout gets no shell at all (--disallowedTools Bash removes the tool) and may
# write exactly two files; everything else it may only read. Probed on
# 2026-11-11 with this exact flag set: web search and fetch work, the two files
# are writable, a third file is refused, a shell command cannot be attempted.
# It cannot commit either — the launcher commits its two files below.
run_scout() {   # $1 = model
  mark_log
  nice -n 19 env TMPDIR=/data/tmp XDG_CACHE_HOME=/data/caches/xdg timeout 30m \
    claude -p "$(philosophy_card; cat "$REPO/scripts/field_watch_prompt.md")" \
      --model "$1" --max-turns "$MAXTURNS" \
      --disallowedTools Bash \
      --allowedTools Read Grep Glob WebSearch WebFetch "Edit(docs/FIELD_WATCH.md)" "Edit(docs/FIELD_WATCH_LOG.md)" \
      < /dev/null >> "$LOG" 2>&1
}
run_scout "$MODEL"
RC=$?
if [ "$RC" -ne 0 ] && limit_hit && [ "$MODEL" != "$MANAGER_FALLBACK" ]; then   # only a FAILED run can have been limited
  say "LIMITED on ${MODEL} (credits, session or weekly model limit) — retrying on ${MANAGER_FALLBACK}"
  MODEL="$MANAGER_FALLBACK"
  run_scout "$MODEL"
  RC=$?
fi
# rc=0 with neither page changed is a refused session, not a sweep (S43; 12-17).
[ "$RC" -eq 0 ] && [ "$(cat docs/FIELD_WATCH.md docs/FIELD_WATCH_LOG.md 2>/dev/null | cksum)" = "$PAGES_BEFORE" ] && RC=75
if [ "$RC" -eq 0 ] && [ -n "$(git status --porcelain -- docs/FIELD_WATCH.md docs/FIELD_WATCH_LOG.md 2>/dev/null)" ]; then
  git add -- docs/FIELD_WATCH.md docs/FIELD_WATCH_LOG.md 2>/dev/null
  git commit -q -m "field watch: sweep of $(date -u +%F) ($(grep -c NOMINAT docs/FIELD_WATCH.md 2>/dev/null || echo 0) nomination lines, $(wc -c <docs/FIELD_WATCH.md) B$([ "$(wc -c <docs/FIELD_WATCH.md)" -gt 12288 ] && echo ' OVER 12 KB CAP'))

Committed by field_watch.sh: the scout has no shell (it reads the open web)." \
    -- docs/FIELD_WATCH.md docs/FIELD_WATCH_LOG.md 2>/dev/null \
    && { git push -q origin HEAD 2>/dev/null; say "committed and pushed the sweep"; } \
    || say "WARNING: could not commit the sweep — left dirty for the Director"
fi
usage_ledger field-watch end "$MODEL"      # D15 (d): after any retry, one line whatever RC says
# Same seal as the overseer and the review: a late death leaves a written report
# that nothing marks as a draft, and a death before writing leaves a page that
# still claims to be current (scripts/lib_seal.sh). 169 h = this organ's weekly
# cadence plus an hour; below that the last report is still the current one.
seal_output "$RC" docs/FIELD_WATCH.md field-watch say 169 "$RUN_START"
if [ "$RC" -eq 75 ]; then say "sweep end rc=75 — NONE (session refused or produced nothing)"
else say "sweep end rc=${RC} — $(grep -c NOMINAT docs/FIELD_WATCH.md 2>/dev/null) nomination lines"; fi
exit 0
