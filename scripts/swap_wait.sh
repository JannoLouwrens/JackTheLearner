#!/bin/bash
# swap_wait.sh PIN UNIT...   JACK J64: fly the swap test's kernels (prereg/keep_swap.md) one after the other, each on the next free one of the five
#   Kaggle-CPU seats. UNIT = timing (the page may be a DRAFT) or a replay's seed 1461..1470 (FROZEN only; `keep_swap_job` refuses otherwise).
#   When all ten replays are home it reads ONCE. Two or three of these may run side by side on different replays.
#   Launch from a clean worktree at the pushed PIN: JACK_REPO=WT JACK_WATCHER=cpu JACK_DETACHED_EST_S=0 scripts/launch_detached.sh /data/jack-logs/forge/r4/swap/wait_UNIT.log scripts/swap_wait.sh PIN UNIT...
#   Counts and locks as turned_wait.sh does. Ends in READ ONCE | HOME | STOP. SWAP_DRY=1: say what it would do now and stop.
set -u
cd "$(dirname "$0")/.." || exit 2
PIN=${1:?pin}; shift; [ $# -ge 1 ] || { echo "STOP: no unit named"; exit 2; }
PY=(nice -n 19 "${SWAP_PY:-/data/venvs/jack-std/bin/python}"); O=${SWAP_OUT:-/data/jack-logs/forge/r4/swap}; mkdir -p "$O"
LOCK=${JACK_SEAT_LOCK:-/tmp/jack-seat-queue-v2.lock}; SEATS=${JACK_SEATS:-5}; J=experiments.forge.keep_swap_job
[ "$(git rev-parse HEAD)" = "$PIN" ] || { echo "STOP: not at the pin"; exit 1; }
busy() { echo $(( $(pgrep -fc 'experiments\.cpu_budget wrap detached:.* -m experiments\.(j24_launch|forge\.r1_run) chain' || true)
         + $(pgrep -fc '^[^ ]*python[^ ]* -m experiments\.(watermaze_launch kernel|lab_lookback submit|stage2_venue_lives submit|lab_turned_learn submit|forge\.keep_swap_job submit) ' || true) )); }
end=$(( $(date +%s) + 8*86400 ))
for U in "$@"; do
  [ -s "$O/swap_$U.json" ] && { echo "$U is home already"; continue; }
  was=
  while :; do
    n=$(busy); [ "$n" = "$was" ] || echo "$(date -u +%FT%TZ) $U: $n of $SEATS seats taken"; was=$n
    [ -n "${SWAP_DRY:-}" ] && { [ "$n" -lt "$SEATS" ] && echo "DRY: would submit" || echo "DRY: would wait"; exit 0; }
    if [ "$n" -lt "$SEATS" ]; then
      exec 8>"$LOCK"
      if flock -n 8 && [ "$(busy)" -lt "$SEATS" ]; then
        echo "$(date -u +%FT%TZ) $U: a seat is free: submitting"
        JACK_WATCHER=cpu JACK_NO_FAILOVER=1 "${PY[@]}" -m $J submit "$U" "$PIN" > "$O/submit_$U.try.log" 2>&1 8>&- & kid=$!
        sleep "${SWAP_HOLD_S:-15}"; exec 8>&-
        wait $kid; rc=$?; tail -n 5 "$O/submit_$U.try.log"
        [ $rc = 0 ] && break
        grep -q 'successfully pushed' "$O/submit_$U.try.log" && { echo "STOP: $U was pushed and did not come home; ask Kaggle before any relaunch"; exit 1; }
        grep -q '^REFUSED' "$O/submit_$U.try.log" && { echo "STOP: $U refused"; exit 1; }
        echo "$(date -u +%FT%TZ) $U: no kernel was taken; trying again"
      else exec 8>&-; fi
    fi
    [ "$(date +%s)" -lt "$end" ] || { echo "STOP: eight days and no seat"; exit 1; }
    sleep "${SWAP_POLL_S:-120}"
  done
done
for s in $(seq 1461 1470); do [ -s "$O/swap_$s.json" ] || { echo "$(date -u +%FT%TZ) HOME: $*"; exit 0; }; done
exec 9>"$O/read.lock"; flock 9; [ -s "$O/read.txt" ] && { echo "HOME: $*; read already"; exit 0; }
"${PY[@]}" -m $J read > "$O/read.tmp" 2>&1 || { cat "$O/read.tmp"; echo "STOP: the reader refused"; exit 1; }
mv "$O/read.tmp" "$O/read.txt"; echo "$(date -u +%FT%TZ) READ ONCE"; cat "$O/read.txt"
