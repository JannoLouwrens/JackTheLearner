#!/bin/bash
# turned_wait.sh PIN UNIT   LAB: when J70's kernel has its seat (the look-back cell goes before J70), take the next free one of the five
#   Kaggle-CPU seats for unit 1, 2 or both (one after the other) of prereg/lab_turned.md; when both units are home, read ONCE. Ends in READ ONCE | HOME, the other reads | STOP.
#   Launch from a clean worktree at the pushed PIN: JACK_REPO=WT JACK_WATCHER=cpu JACK_DETACHED_EST_S=0 scripts/launch_detached.sh /data/jack-logs/lab_turned/learn/wait.log scripts/turned_wait.sh PIN both
#   UNIT r5a | r5b: units 1 3 5 | 2 4 6 of forge round 5's arm T (prereg/r5_turned.md, FROZEN only), one after the other; the later of the two reads ONCE when
#   the seat's rerun is home too (P6's page is read by its own waiter). Logs in /data/jack-logs/forge/r5/turned/.
#   UNIT rb: units 1, 2 of prereg/lab_ringborn.md, one after the other, then the read; they ask for a seat only after round 5's six units are home and the swap test is read.
#   Counts and locks as lives_wait.sh does. TURNED_DRY=1: say what it would do now and stop.
set -u
cd "$(dirname "$0")/.." || exit 2
PIN=${1:?pin}; U=${2:?unit}
[ "$U" = both ] && { bash scripts/turned_wait.sh "$PIN" 1 && exec bash scripts/turned_wait.sh "$PIN" 2; echo "STOP: unit 1 did not come home; unit 2 not flown"; exit 1; }
R5=/data/jack-logs/forge/r5/turned
case "$U" in r5a|r5b)
  [ "$U" = r5a ] && L="1 3 5" || L="2 4 6"
  for n in $L; do TURNED_OUT="${TURNED_OUT:-$R5}" bash scripts/turned_wait.sh "$PIN" r5-$n || { echo "STOP: unit $n did not come home; the later ones not flown"; exit 1; }; done
  cd_o=${TURNED_OUT:-$R5}; for n in 1 2 3 4 5 6; do [ -s "$cd_o/r5_turned_$n.json" ] || { echo "HOME, the other reads"; exit 0; }; done
  exec 9>"$cd_o/read.lock"; flock 9; [ -s "$cd_o/read.txt" ] && { echo "HOME, read already"; exit 0; }
  end=$(( $(date +%s) + 21*86400 ))
  until nice -n 19 "${TURNED_PY:-/data/venvs/jack-std/bin/python}" -m experiments.forge.r5_turned read > "$cd_o/read.tmp" 2>&1; do
    grep -q 'the seat is home on' "$cd_o/read.tmp" && [ "$(date +%s)" -lt "$end" ] || { cat "$cd_o/read.tmp"; echo "STOP: the reader refused"; exit 1; }
    sleep "${TURNED_POLL_S:-1800}"
  done
  mv "$cd_o/read.tmp" "$cd_o/read.txt"; echo "$(date -u +%FT%TZ) READ ONCE"; cat "$cd_o/read.txt"; exit 0;;
esac
RB=/data/jack-logs/lab_ringborn
if [ "$U" = rb ]; then
  for n in 1 2; do TURNED_OUT="${TURNED_OUT:-$RB}" bash scripts/turned_wait.sh "$PIN" rb-$n || { echo "STOP: unit $n did not come home; no read"; exit 1; }; done
  o=${TURNED_OUT:-$RB}; [ -s "$o/read.txt" ] && { echo "HOME, read already"; exit 0; }
  nice -n 19 "${TURNED_PY:-/data/venvs/jack-std/bin/python}" -m experiments.lab_ringborn read > "$o/read.tmp" 2>&1 || { cat "$o/read.tmp"; echo "STOP: the reader refused"; exit 1; }
  mv "$o/read.tmp" "$o/read.txt"; echo "$(date -u +%FT%TZ) READ ONCE"; cat "$o/read.txt"; exit 0
fi
PY=(nice -n 19 "${TURNED_PY:-/data/venvs/jack-std/bin/python}"); O=${TURNED_OUT:-/data/jack-logs/lab_turned/learn}; mkdir -p "$O"
J70=${TURNED_J70:-/data/jack-logs/j70/wait.log}; LOCK=${JACK_SEAT_LOCK:-/tmp/jack-seat-queue-v2.lock}; SEATS=${JACK_SEATS:-5}
[ "$(git rev-parse HEAD)" = "$PIN" ] || { echo "STOP: not at the pin"; exit 1; }
busy() { echo $(( $(pgrep -fc 'experiments\.cpu_budget wrap detached:.* -m experiments\.(j24_launch|forge\.r1_run) chain' || true)
         + $(pgrep -fc '^[^ ]*python[^ ]* -m experiments\.(watermaze_launch kernel|lab_lookback submit|stage2_venue_lives submit|lab_turned_learn submit) ' || true) )); }
end=$(( $(date +%s) + 8*86400 )); was=
while :; do
  first=J70; grep -qE 'submitting$|^STOP|READ ONCE' "$J70" 2>/dev/null && first=nobody; n=$(busy)
  case "$U" in rb-*) first=nobody; [ -s "${TURNED_SWAP:-/data/jack-logs/forge/r4/swap/read.txt}" ] || first="the swap test"
    for k in 1 2 3 4 5 6; do [ -s "${TURNED_R5:-$R5}/r5_turned_$k.json" ] || first="round 5"; done;; esac
  now="before us: $first; $n of $SEATS seats taken"; [ "$now" = "$was" ] || echo "$(date -u +%FT%TZ) $now"; was=$now
  [ "$first" = nobody ] && [ "$n" -lt "$SEATS" ] && go=1 || go=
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
case "$U" in r5-*|rb-*) echo "HOME $U"; exit 0;; esac
[ -s "$O/lab_turned_1.json" ] && [ -s "$O/lab_turned_2.json" ] || { echo "HOME, the other reads"; exit 0; }
exec 9>"$O/read.lock"; flock 9; [ -s "$O/read.txt" ] && { echo "HOME, the other reads"; exit 0; }
"${PY[@]}" -m experiments.lab_turned_learn read > "$O/read.tmp" 2>&1 || { cat "$O/read.tmp"; echo "STOP: the reader refused"; exit 1; }
mv "$O/read.tmp" "$O/read.txt"; echo "$(date -u +%FT%TZ) READ ONCE"; cat "$O/read.txt"
