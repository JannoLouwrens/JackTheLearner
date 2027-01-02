#!/bin/bash
# plate_wait.sh PAGE PIN UNIT...   JACK J71: fly the eaten-plate page's kernels (experiments/forge/plate_job.py) one after the other, each on the next free one
#   of the five Kaggle-CPU seats. PAGE = three | four | hold (J73) | predicts (J74) | ways (J75) | again (J71 on the new learner) | few (fewer senses from birth) | sign (J76) | predicts2 (J77) | eyes (own_eye.md) | ways2 (two_ways_seat.md) | nowipe (J78, forge/r7_nowipe.py, units 1..11; 4 and later wait until 1-3 are home); UNIT = timing or 1..20 (again, few, predicts2, ways2: 1..17, ruling 317; sign, eyes: 1..12). plate_job itself refuses a page that is not FROZEN (timing: not GRANTED) at the pin.
#   When all its units are home it reads ONCE. Several may run side by side.
#   Launch from a clean worktree at the pushed PIN: JACK_REPO=WT JACK_WATCHER=cpu JACK_DETACHED_EST_S=0 scripts/launch_detached.sh /data/jack-logs/j71/PAGE/wait_N.log bash -c 'for u in 1 2 3; do scripts/plate_wait.sh PAGE PIN $u; done'
#   One unit a call: given several units, one lost kernel is a STOP that grounds all the later ones.
#   Counts and locks as swap_wait.sh does. Ends in READ ONCE | HOME | STOP. PLATE_DRY=1: say what it would do now and stop.
set -u
cd "$(dirname "$0")/.." || exit 2
PAGE=${1:?page}; PIN=${2:?pin}; shift 2; [ $# -ge 1 ] || { echo "STOP: no unit named"; exit 2; }
case "$PAGE" in three|four|hold|predicts|ways|again|few|sign|predicts2|eyes|ways2|nowipe) ;; *) echo "STOP: no page $PAGE"; exit 2;; esac
LAST=20; case "$PAGE" in again|few|predicts2|ways2) LAST=17;; sign|eyes) LAST=12;; nowipe) LAST=11;; esac   # plate_job.units; tests/test_plate_job.py holds the two together
PY=(nice -n 19 "${PLATE_PY:-/data/venvs/jack-std/bin/python}"); O=${PLATE_OUT:-/data/jack-logs/j71}/$PAGE; mkdir -p "$O"
LOCK=${JACK_SEAT_LOCK:-/tmp/jack-seat-queue-v2.lock}; SEATS=${JACK_SEATS:-5}
MOD=experiments.forge.plate_job; [ "$PAGE" = nowipe ] && MOD=experiments.forge.r7_nowipe
# Page nowipe: its first three kernels can close the round, so no later unit asks for a seat before they are home (the door then says fly or REFUSED).
early() { [ "$PAGE" = nowipe ] && [[ "$U" =~ ^[0-9]+$ ]] && [ "$U" -gt 3 ] && ! { [ -s "$O/plate_1.json" ] && [ -s "$O/plate_2.json" ] && [ -s "$O/plate_3.json" ]; }; }
[ "$(git rev-parse HEAD)" = "$PIN" ] || { echo "STOP: not at the pin"; exit 1; }
busy() { echo $(( $(pgrep -fc 'experiments\.cpu_budget wrap detached:.* -m experiments\.(j24_launch|forge\.r1_run) chain' || true)
         + $(pgrep -fc '^[^ ]*python[^ ]* -m experiments\.(watermaze_launch kernel|lab_lookback submit|stage2_venue_lives submit|lab_turned_learn submit|forge\.keep_swap_job submit|e41m_twin fly|j24_launch timing) ' || true) )); }
# The first unit home that is not whole (no cells, or one with an error or rc not 0). The reader refuses such a page, so nothing more of it is flown: J73 lost 79 kernel-hours, 20 kernels failing alike (01-01).
broken() { python3 -I -c '
import json, sys
for p in sys.argv[1:]:
    try: c = json.load(open(p)).get("cells") or {}
    except (OSError, ValueError): continue   # gone, or being written this moment
    if not c or any(v.get("error") or v.get("rc") != 0 for v in c.values()): print(p); break' "$O"/plate_[0-9]*.json; }
end=$(( $(date +%s) + 12*86400 ))
for U in "$@"; do
  [ -s "$O/plate_$U.json" ] && { echo "$U is home already"; continue; }
  was=
  while :; do
    b=$(broken); [ -z "$b" ] || { echo "STOP: $b came home not whole; move it away to fly this page again"; exit 1; }
    if early; then
      [ -n "${PLATE_DRY:-}" ] && { echo "DRY: would wait for units 1-3"; exit 0; }
      [ "$(date +%s)" -lt "$end" ] || { echo "STOP: twelve days and units 1-3 are not home"; exit 1; }
      sleep "${PLATE_POLL_S:-120}"; continue
    fi
    n=$(busy); [ "$n" = "$was" ] || echo "$(date -u +%FT%TZ) $U: $n of $SEATS seats taken"; was=$n
    [ -n "${PLATE_DRY:-}" ] && { [ "$n" -lt "$SEATS" ] && echo "DRY: would submit" || echo "DRY: would wait"; exit 0; }
    if [ "$n" -lt "$SEATS" ]; then
      exec 8>"$LOCK"
      if flock -n 8 && [ "$(busy)" -lt "$SEATS" ]; then
        echo "$(date -u +%FT%TZ) $U: a seat is free: submitting"
        JACK_WATCHER=cpu JACK_NO_FAILOVER=1 "${PY[@]}" -m experiments.lab_turned_learn submit "pl-$PAGE-$U" "$PIN" > "$O/submit_$U.try.log" 2>&1 8>&- & kid=$!
        sleep "${PLATE_HOLD_S:-15}"; exec 8>&-
        wait $kid; rc=$?; tail -n 5 "$O/submit_$U.try.log"
        [ $rc = 0 ] && break
        grep -q 'successfully pushed' "$O/submit_$U.try.log" && { echo "STOP: $U was pushed and did not come home; ask Kaggle before any relaunch"; exit 1; }
        grep -q '^REFUSED' "$O/submit_$U.try.log" && { echo "STOP: $U refused"; exit 1; }
        echo "$(date -u +%FT%TZ) $U: no kernel was taken; trying again"
      else exec 8>&-; fi
    fi
    [ "$(date +%s)" -lt "$end" ] || { echo "STOP: twelve days and no seat"; exit 1; }
    sleep "${PLATE_POLL_S:-120}"
  done
done
[ "$*" = timing ] && { echo "$(date -u +%FT%TZ) HOME: timing"; "${PY[@]}" -m $MOD timing "$PAGE"; exit; }
for u in $(seq 1 $LAST); do [ -s "$O/plate_$u.json" ] || { echo "$(date -u +%FT%TZ) HOME: $*"; exit 0; }; done
exec 9>"$O/read.lock"; flock 9; [ -s "$O/read.txt" ] && { echo "HOME: $*; read already"; exit 0; }
"${PY[@]}" -m $MOD read "$PAGE" > "$O/read.tmp" 2>&1 || { cat "$O/read.tmp"; echo "STOP: the reader refused"; exit 1; }
mv "$O/read.tmp" "$O/read.txt"; echo "$(date -u +%FT%TZ) READ ONCE"; cat "$O/read.txt"
