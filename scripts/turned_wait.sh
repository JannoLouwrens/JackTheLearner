#!/bin/bash
# turned_wait.sh PIN UNIT   LAB: when J70's kernel has its seat (the look-back cell goes before J70), take the next free one of the five
#   Kaggle-CPU seats for unit 1, 2 or both (one after the other) of prereg/lab_turned.md; when both units are home, read ONCE. Ends in READ ONCE | HOME, the other reads | STOP.
#   Launch from a clean worktree at the pushed PIN: JACK_REPO=WT JACK_WATCHER=cpu JACK_DETACHED_EST_S=0 scripts/launch_detached.sh /data/jack-logs/lab_turned/learn/wait.log scripts/turned_wait.sh PIN both
#   Counts and locks as lives_wait.sh does. TURNED_DRY=1: say what it would do now and stop.
set -u
cd "$(dirname "$0")/.." || exit 2
PIN=${1:?pin}; U=${2:?unit}
[ "$U" = both ] && { bash scripts/turned_wait.sh "$PIN" 1 && exec bash scripts/turned_wait.sh "$PIN" 2; echo "STOP: unit 1 did not come home; unit 2 not flown"; exit 1; }
PY=(nice -n 19 "${TURNED_PY:-/data/venvs/jack-std/bin/python}"); O=${TURNED_OUT:-/data/jack-logs/lab_turned/learn}; mkdir -p "$O"
J70=${TURNED_J70:-/data/jack-logs/j70/wait.log}; LOCK=${JACK_SEAT_LOCK:-/tmp/jack-seat-queue-v2.lock}; SEATS=${JACK_SEATS:-5}
[ "$(git rev-parse HEAD)" = "$PIN" ] || { echo "STOP: not at the pin"; exit 1; }
busy() { echo $(( $(pgrep -fc 'experiments\.cpu_budget wrap detached:.* -m experiments\.(j24_launch|forge\.r1_run) chain' || true)
         + $(pgrep -fc '^[^ ]*python[^ ]* -m experiments\.(watermaze_launch kernel|lab_lookback submit|stage2_venue_lives submit|lab_turned_learn submit) ' || true) )); }
end=$(( $(date +%s) + 8*86400 )); was=
while :; do
  first=J70; grep -qE 'submitting$|^STOP|READ ONCE' "$J70" 2>/dev/null && first=nobody; n=$(busy)
  now="before us: $first; $n of $SEATS seats taken"; [ "$now" = "$was" ] || echo "$(date -u +%FT%TZ) $now"; was=$now
  [ $first = nobody ] && [ "$n" -lt "$SEATS" ] && go=1 || go=
  [ -n "${TURNED_DRY:-}" ] && { [ -n "$go" ] && echo "DRY: would submit" || echo "DRY: would wait"; exit 0; }
  if [ -n "$go" ]; then
    exec 8>"$LOCK"
    if flock -n 8 && [ "$(busy)" -lt "$SEATS" ]; then
      echo "$(date -u +%FT%TZ) a seat is free: submitting"
      JACK_WATCHER=cpu JACK_NO_FAILOVER=1 "${PY[@]}" -m experiments.lab_turned_learn submit "$U" "$PIN" > "$O/submit_$U.try.log" 2>&1 8>&- & kid=$!
      sleep "${TURNED_HOLD_S:-15}"; exec 8>&-
      wait $kid; rc=$?; tail -n 5 "$O/submit_$U.try.log"
      [ $rc = 0 ] && break
      grep -q 'successfully pushed' "$O/submit_$U.try.log" && { echo "STOP: a kernel was pushed and did not come home; ask Kaggle before any relaunch"; exit 1; }
      grep -qE '^REFUSED|Refused' "$O/submit_$U.try.log" && { echo "STOP: refused"; exit 1; }
      echo "$(date -u +%FT%TZ) no kernel was taken; trying again"
    else exec 8>&-; fi
  fi
  [ "$(date +%s)" -lt "$end" ] || { echo "STOP: eight days and no seat"; exit 1; }
  sleep "${TURNED_POLL_S:-120}"
done
[ -s "$O/lab_turned_1.json" ] && [ -s "$O/lab_turned_2.json" ] || { echo "HOME, the other reads"; exit 0; }
exec 9>"$O/read.lock"; flock 9; [ -s "$O/read.txt" ] && { echo "HOME, the other reads"; exit 0; }
"${PY[@]}" -m experiments.lab_turned_learn read > "$O/read.tmp" 2>&1 || { cat "$O/read.tmp"; echo "STOP: the reader refused"; exit 1; }
mv "$O/read.tmp" "$O/read.txt"; echo "$(date -u +%FT%TZ) READ ONCE"; cat "$O/read.txt"
