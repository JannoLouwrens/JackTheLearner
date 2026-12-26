#!/bin/bash
# lab_wait.sh PIN [WT]   LAB: take the next free one of the five Kaggle-CPU seats, fly the lookback judge's one kernel (< 1 h of work) and read it ONCE.
#   WT = the clean worktree at the pushed PIN whose code flies (default: this script's own tree), so a corrected waiter can fly an old pin (ruling 281):
#   JACK_REPO=WT JACK_WATCHER=cpu JACK_DETACHED_EST_S=0 scripts/launch_detached.sh /data/jack-logs/lab_lookback/judge.log MAIN/scripts/lab_wait.sh PIN WT
#   Counts and locks as lives_wait.sh does. Ends in READ ONCE | STOP. LAB_DRY=1: say what it would do now and stop.
set -u
cd "${2:-$(dirname "$0")/..}" || exit 2
PIN=${1:?pin}; PY=(nice -n 19 "${LAB_PY:-/data/venvs/jack-std/bin/python}"); O=${LAB_OUT:-/data/jack-logs/lab_lookback/judge}; mkdir -p "$O"
LOCK=${JACK_SEAT_LOCK:-/tmp/jack-seat-queue-v2.lock}; SEATS=${JACK_SEATS:-5}
[ "$(git rev-parse HEAD)" = "$PIN" ] || { echo "STOP: not at the pin"; exit 1; }
busy() {   # as seat_queue.sh counts: a T4 chain (t4_fly.sh, no wrap of its own) holds no CPU seat
  echo $(( $(pgrep -fc 'experiments\.cpu_budget wrap detached:.* -m experiments\.(j24_launch|forge\.r1_run) chain' || true)
         + $(pgrep -fc '^[^ ]*python[^ ]* -m experiments\.(watermaze_launch kernel|lab_lookback submit|stage2_venue_lives submit|lab_turned_learn submit) ' || true) )); }
end=$(( $(date +%s) + 7*86400 )); was=
while :; do
  n=$(busy); now="$n of $SEATS seats taken"
  [ "$now" = "$was" ] || echo "$(date -u +%FT%TZ) $now"; was=$now
  [ -n "${LAB_DRY:-}" ] && { [ "$n" -lt "$SEATS" ] && echo "DRY: would submit" || echo "DRY: would wait"; exit 0; }
  if [ "$n" -lt "$SEATS" ]; then
    exec 8>"$LOCK"
    if flock -n 8 && [ "$(busy)" -lt "$SEATS" ]; then
      echo "$(date -u +%FT%TZ) a seat is free: submitting"         # J70's waiter greps this line's end
      JACK_WATCHER=cpu JACK_NO_FAILOVER=1 "${PY[@]}" -m experiments.lab_lookback submit "$PIN" > "$O/submit.try.log" 2>&1 8>&- & kid=$!
      sleep "${LAB_HOLD_S:-15}"; exec 8>&-                       # by now the submit is in `busy`: the queue may look again
      wait $kid; rc=$?; tail -n 5 "$O/submit.try.log"
      [ $rc = 0 ] && break
      grep -q 'successfully pushed' "$O/submit.try.log" && { echo "STOP: a kernel was pushed and did not come home; ask Kaggle before any relaunch"; exit 1; }
      grep -qE '^REFUSED|Refused' "$O/submit.try.log" && { echo "STOP: refused"; exit 1; }
      echo "$(date -u +%FT%TZ) no kernel was taken; trying again"
    else exec 8>&-; fi
  fi
  [ "$(date +%s)" -lt "$end" ] || { echo "STOP: seven days and no seat"; exit 1; }
  sleep "${LAB_POLL_S:-120}"
done
"${PY[@]}" -m experiments.lab_lookback read > "$O/read.txt" || { cat "$O/read.txt"; echo "STOP: the reader refused"; exit 1; }
echo "$(date -u +%FT%TZ) READ ONCE"; cat "$O/read.txt"
