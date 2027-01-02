#!/bin/bash
# go_when_timed.sh PAGE UNITS CUT PIN   JACK J76, model-free: when a page's granted timing kernel is home, launch the page by again_go.sh, with nobody awake.
#   It judges nothing. The page must read FROZEN at PIN, and again_go.sh and every submit ask `plate_job may`: a cell not whole, or a price over the order's limits, launches nothing.
#   Waits for the waiter of the timing unit to END (its log is PAGE/wait_timing.log), since the worktree moves to PIN. A launch the box refused is tried again, 300 times 120 s apart.
#   Launch: JACK_WATCHER=cpu JACK_DETACHED_EST_S=0 scripts/launch_detached.sh /data/jack-logs/j71/PAGE/go.log scripts/go_when_timed.sh PAGE UNITS CUT PIN      Ends in FLYING | STOP.
set -u
cd "$(dirname "$0")/.." || exit 2
PAGE=${1:?page}; N=${2:?units}; CUT=${3:?cut}; PIN=${4:?pin}
O=${PLATE_OUT:-/data/jack-logs/j71}/$PAGE; GO=${GO_SCRIPT:-scripts/again_go.sh}; LAUNCH=${GO_LAUNCH:-scripts/launch_detached.sh}; NAP=${GO_RETRY_S:-120}
say() { echo "$(date -u +%FT%TZ) $*"; }
say "waiting for the timing of page $PAGE"
end=$(( $(date +%s) + 3*86400 ))
while pgrep -f "plate_wait\.sh $PAGE [0-9a-f]{40} timing" > /dev/null; do [ "$(date +%s)" -lt "$end" ] || { say "STOP: three days and no timing"; exit 1; }; sleep "$NAP"; done
sleep "${GO_SETTLE_S:-20}"                       # its wrapper and seat_next.sh end just after it
grep -q 'HOME: timing' "$O/wait_timing.log" || { say "STOP: the timing waiter ended without HOME"; exit 1; }
# a refused launch leaves an empty log, which again_go.sh would take for a line that flew
unflown() { [ ! -e "$O/wait_$1.log" ] || { [ ! -s "$O/wait_$1.log" ] && rm "$O/wait_$1.log"; }; }
for try in $(seq "${GO_TRIES:-300}"); do
  # a fresh waiter owns its own bill: it must not inherit this one's wrapper
  out=$(env -u JACK_CPU_WRAPPED -u JACK_DETACHED_LANE -u JACK_REPO GO_PAGE="$PAGE" GO_UNITS="$N" GO_CUT="$CUT" "$GO" "$PIN" 2>&1); rc=$?; echo "$out"
  [ $rc = 0 ] && { say "FLYING: page $PAGE"; exit 0; }
  case "$out" in
    *"line 1 was not launched"*) unflown 1 || { say "STOP: line 1 started and died; see wait_1.log"; exit 1; } ;;
    *"launch this by hand: "*)
      B=${out##*launch this by hand: }
      for try2 in $(seq "${GO_TRIES:-300}"); do
        unflown 2 || { say "STOP: line 2 started and died; see wait_2.log; line 1 flies"; exit 1; }
        sleep "$NAP"
        env -u JACK_CPU_WRAPPED -u JACK_DETACHED_LANE JACK_REPO="${AGAIN_WT:-/data/wt/jack-$PAGE}" JACK_WATCHER=cpu JACK_DETACHED_EST_S=0 NEXT_LOCK_S=43200 "$LAUNCH" "$O/wait_2.log" bash -c "$B" && { say "FLYING: page $PAGE"; exit 0; }
      done
      say "STOP: line 2 could not be launched; line 1 flies"; exit 1 ;;
    *) say "STOP: again_go.sh refused"; exit 1 ;;
  esac
  sleep "$NAP"
done
say "STOP: line 1 could not be launched"; exit 1
