#!/bin/bash
# lives_wait.sh PIN   JACK J70: after the look-back cell and W50's four units have their seats (ruling 275's rank), take the next free one
#   of the five Kaggle-CPU seats, fly the lives gate's one kernel (about 4 h) and read it ONCE.
#   Launch from a clean worktree at the pushed PIN:  JACK_REPO=WT JACK_WATCHER=cpu JACK_DETACHED_EST_S=0 scripts/launch_detached.sh /data/jack-logs/j70/wait.log scripts/lives_wait.sh PIN
#   `seat_queue.sh` counts its kernel and shares its lock while a seat is taken, so the two never seat six. Ends in READ ONCE | STOP.
#   LIVES_DRY=1: say what it would do now and stop.
set -u
cd "$(dirname "$0")/.." || exit 2
PIN=${1:?pin}; PY=(nice -n 19 "${LIVES_PY:-/data/venvs/jack-std/bin/python}"); O=${LIVES_OUT:-/data/jack-logs/j70}; mkdir -p "$O"
Q=${JACK_SEAT_QUEUE:-/data/jack-logs/seat_queue.txt}; LAB=${LIVES_LAB:-/data/jack-logs/lab_lookback/judge.log}; LOCK=${JACK_SEAT_LOCK:-/tmp/jack-seat-queue-v2.lock}
SEATS=${JACK_SEATS:-5}; POLL=${LIVES_POLL_S:-120}
[ "$(git rev-parse HEAD)" = "$PIN" ] || { echo "STOP: not at the pin"; exit 1; }
busy() {   # as seat_queue.sh counts: a T4 chain (t4_fly.sh, no wrap of its own) holds no CPU seat
  echo $(( $(pgrep -fc 'experiments\.cpu_budget wrap detached:.* -m experiments\.(j24_launch|forge\.r1_run) chain' || true)
         + $(pgrep -fc '^[^ ]*python[^ ]* -m experiments\.(watermaze_launch kernel|lab_lookback submit|stage2_venue_lives submit) ' || true) )); }
before_us() {   # who still goes first; empty = nobody
  grep -qE 'submitting$|^STOP|READ ONCE' "$LAB" 2>/dev/null || echo "the look-back cell"
  grep -v '^\s*#' "$Q" | awk -F'|' '$4=="r4w"{print $1}' | while read -r l; do [ -s "$l" ] || echo "$(basename "$l")"; done
}
end=$(( $(date +%s) + 7*86400 )); was=
while :; do
  first=$(before_us | tr '\n' ' '); n=$(busy)
  now="before us: ${first:-nobody}; $n of $SEATS seats taken"
  [ "$now" = "$was" ] || echo "$(date -u +%FT%TZ) $now"; was=$now
  [ -n "${LIVES_DRY:-}" ] && { [ -z "$first" ] && [ "$n" -lt "$SEATS" ] && echo "DRY: would submit" || echo "DRY: would wait"; exit 0; }
  if [ -z "$first" ] && [ "$n" -lt "$SEATS" ]; then
    exec 8>"$LOCK"
    if flock -n 8 && [ "$(busy)" -lt "$SEATS" ]; then
      echo "$(date -u +%FT%TZ) a seat is free: submitting"
      JACK_WATCHER=cpu JACK_NO_FAILOVER=1 "${PY[@]}" -m experiments.stage2_venue_lives submit "$PIN" > "$O/submit.try.log" 2>&1 8>&- & kid=$!
      sleep "${LIVES_HOLD_S:-15}"; exec 8>&-                       # by now the submit is in `busy`: the queue may look again
      wait $kid; rc=$?; tail -n 5 "$O/submit.try.log"
      [ $rc = 0 ] && break
      grep -q 'successfully pushed' "$O/submit.try.log" && { echo "STOP: a kernel was pushed and did not come home; ask Kaggle before any relaunch"; exit 1; }
      grep -q '^REFUSED' "$O/submit.try.log" && { echo "STOP: refused"; exit 1; }
      echo "$(date -u +%FT%TZ) no kernel was taken; trying again"
    else exec 8>&-; fi
  fi
  [ "$(date +%s)" -lt "$end" ] || { echo "STOP: seven days and no seat"; exit 1; }
  sleep "$POLL"
done
"${PY[@]}" -m experiments.stage2_venue_lives read > "$O/read.txt" || { cat "$O/read.txt"; echo "STOP: the reader refused"; exit 1; }
echo "$(date -u +%FT%TZ) READ ONCE"; cat "$O/read.txt"
