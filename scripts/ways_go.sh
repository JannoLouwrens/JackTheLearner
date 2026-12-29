#!/bin/bash
# ways_go.sh PIN   JACK J75 step (5), model-free, so that the usage stop cannot cost the page J74's three days: timing kernel -> price gate -> page ways flies before page predicts.
#   1. plate_wait.sh ways PIN timing.  2. `plate_job may ways`: every timed cell whole, <= 9 h a kernel, <= 150 kernel-h; anything else is a STOP for a worker, nothing touched.
#   3. J74's two waiters are ended by pid, only if BOTH still wait for J73 (nothing of J74 has flown); else STOP, nothing touched.
#   4. two waiters behind J73's: page ways' ten units each, then page predicts' ten. A refused launch is tried again.
#   Launch: JACK_REPO=WT JACK_WATCHER=cpu JACK_DETACHED_EST_S=0 scripts/launch_detached.sh /data/jack-logs/j71/ways/go.log scripts/ways_go.sh PIN      Ends in FLYING | STOP.
set -u
cd "$(dirname "$0")/.." || exit 2
PIN=${1:?pin}; PY=(nice -n 19 "${PLATE_PY:-/data/venvs/jack-std/bin/python}"); O=${PLATE_OUT:-/data/jack-logs/j71}
OLD=(${WAYS_OLD:-2708892 2709139}); FRONT=(${WAYS_FRONT:-2222277 2222693}); UNITS=("1 2 3 4 5 6 7 8 9 10" "11 12 13 14 15 16 17 18 19 20")
PRED=${WAYS_PRED:-/data/wt/jack-predicts}; PRED_PIN=22b4102436dc2315985aa1558ad61d28b77ec27b; LAUNCH=${WAYS_LAUNCH:-scripts/launch_detached.sh}
say() { echo "$(date -u +%FT%TZ) $*"; }
scripts/plate_wait.sh ways "$PIN" timing || { say "STOP: the timing kernel did not come home whole"; exit 1; }
"${PY[@]}" -m experiments.forge.plate_job may ways || { say "STOP: the price gate refused; J74's waiters are untouched"; exit 1; }
for i in 0 1; do
  tr '\0' ' ' < "/proc/${OLD[i]}/cmdline" 2>/dev/null | grep -q 'plate_wait.sh predicts' && [ "$(tail -n 1 "$O/predicts/wait_$((i+1)).log")" = "waiting for J73 waiter ${FRONT[i]}" ] ||
    { say "STOP: J74's waiter ${OLD[i]} is gone or no longer waits for J73; J75 goes behind J74, by a worker"; exit 1; }
done
for p in "${OLD[@]}"; do
  tree=$p; for _ in 1 2 3; do tree=$(echo $tree $(pgrep -P "$(echo $tree | tr ' ' ',')") | tr ' ' '\n' | sort -un | tr '\n' ' '); done
  kill "$p"                                    # TERM, never -9: the wrapper passes it on
  for _ in $(seq 20); do kill -0 "$p" 2>/dev/null || break; sleep 1; done
  for q in $tree; do tr '\0' ' ' < "/proc/$q/cmdline" 2>/dev/null | grep -q -e 'plate_wait.sh predicts' -e "tail --pid=" && kill "$q"; done
  sleep 1
  for q in $tree; do tr '\0' ' ' < "/proc/$q/cmdline" 2>/dev/null | grep -q 'plate_wait.sh predicts' && { say "STOP: J74's loop $q will not end; nothing launched"; exit 1; }; done
  say "J74's waiter $p ended"
done
for i in 0 1; do
  n=$((i+1)); w=${FRONT[i]}
  cmd="echo waiting for J73 waiter $w; tail --pid=$w -f /dev/null; for u in ${UNITS[i]}; do scripts/plate_wait.sh ways $PIN \$u; done; for u in ${UNITS[i]}; do $PRED/scripts/plate_wait.sh predicts $PRED_PIN \$u; done"
  for try in $(seq "${WAYS_TRIES:-300}"); do
    # a fresh waiter owns its own bill: it must not inherit this one's wrapper
    env -u JACK_CPU_WRAPPED -u JACK_DETACHED_LANE JACK_REPO="$PWD" JACK_WATCHER=cpu JACK_DETACHED_EST_S=0 "$LAUNCH" "$O/ways/wait_$n.log" bash -c "$cmd" && break
    pgrep -f "tail --pid=$w -f /dev/null; for u in ${UNITS[i]}; do scripts/plate_wait.sh ways" >/dev/null && break
    [ "$try" = "${WAYS_TRIES:-300}" ] && { say "STOP: waiter $n could not be launched"; exit 1; }
    sleep "${WAYS_RETRY_S:-120}"
  done
done
say "FLYING: page ways waits behind J73, page predicts behind it"
