#!/bin/bash
# e41m_wait.sh PIN   JACK J61: the two kernels `prereg/e4_d_1m.md` owes before its ten units, each on the next free one of the five Kaggle-CPU
#   seats, one after the other: (1) the two-pin check (`e41m_twin fly`), (2) the timing cell (`j24_launch timing --variant e41m`).
#   It queues nothing: the ten units go into seat_queue.txt by hand once (1) says SAME and (2) prices them at 280 kernel-h or less (ruling 276).
#   Launch from a clean worktree at the pushed PIN: JACK_REPO=WT JACK_WATCHER=cpu JACK_DETACHED_EST_S=0 scripts/launch_detached.sh /data/jack-logs/e4/1m/wait.log scripts/e41m_wait.sh PIN
#   Counts and locks as swap_wait.sh does. Ends in BOTH HOME | STOP. E41M_DRY=1: say what it would do now and stop.
set -u
cd "$(dirname "$0")/.." || exit 2
PIN=${1:?pin}; PY=(nice -n 19 "${E41M_PY:-/data/venvs/jack-std/bin/python}"); O=${E41M_OUT:-/data/jack-logs/e4/1m}; mkdir -p "$O"
LOCK=${JACK_SEAT_LOCK:-/tmp/jack-seat-queue-v2.lock}; SEATS=${JACK_SEATS:-5}
[ "$(git rev-parse HEAD)" = "$PIN" ] || { echo "STOP: not at the pin"; exit 1; }
busy() { echo $(( $(pgrep -fc 'experiments\.cpu_budget wrap detached:.* -m experiments\.(j24_launch|forge\.r1_run) chain' || true)
         + $(pgrep -fc '^[^ ]*python[^ ]* -m experiments\.(watermaze_launch kernel|lab_lookback submit|stage2_venue_lives submit|lab_turned_learn submit|forge\.keep_swap_job submit|e41m_twin fly|j24_launch timing) ' || true) )); }
end=$(( $(date +%s) + 8*86400 ))
for U in two_pins timing_kernel; do
  [ -s "$O/$U.json" ] && { echo "$U is home already"; continue; }
  [ $U = two_pins ] && job=(experiments.e41m_twin fly "$PIN") || job=(experiments.j24_launch timing --variant e41m --pin "$PIN")
  was=
  while :; do
    n=$(busy); [ "$n" = "$was" ] || echo "$(date -u +%FT%TZ) $U: $n of $SEATS seats taken"; was=$n
    [ -n "${E41M_DRY:-}" ] && { [ "$n" -lt "$SEATS" ] && echo "DRY: would submit ${job[*]}" || echo "DRY: would wait"; exit 0; }
    if [ "$n" -lt "$SEATS" ]; then
      exec 8>"$LOCK"
      if flock -n 8 && [ "$(busy)" -lt "$SEATS" ]; then
        echo "$(date -u +%FT%TZ) $U: a seat is free: submitting"
        JACK_WATCHER=cpu JACK_NO_FAILOVER=1 "${PY[@]}" -m "${job[@]}" > "$O/$U.try.log" 2>&1 8>&- & kid=$!
        sleep "${E41M_HOLD_S:-15}"; exec 8>&-
        wait $kid; rc=$?; tail -n 5 "$O/$U.try.log"
        [ $rc = 0 ] && [ -s "$O/$U.json" ] && break
        grep -q 'successfully pushed' "$O/$U.try.log" && { echo "STOP: $U was pushed and brought no result home; ask Kaggle before any relaunch"; exit 1; }
        grep -qE '^REFUSED|Refused' "$O/$U.try.log" && { echo "STOP: $U refused"; exit 1; }
        echo "$(date -u +%FT%TZ) $U: no kernel was taken; trying again"
      else exec 8>&-; fi
    fi
    [ "$(date +%s)" -lt "$end" ] || { echo "STOP: eight days and no seat"; exit 1; }
    sleep "${E41M_POLL_S:-120}"
  done
  # two pins that part are a STOP by the page's rule: the timing would price a flight that may not happen
  [ $U = two_pins ] && ! grep -q '"says": "SAME"' "$O/two_pins.json" && { echo "STOP: the two pins are not the SAME program"; exit 1; }
done
echo "$(date -u +%FT%TZ) BOTH HOME"
