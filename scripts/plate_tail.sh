#!/bin/bash
# plate_tail.sh WT PAGE PIN UNIT...   fly a page's units from the far end while older waiters, which cannot be told, fly the same page from the front.
#   WT = the clean worktree at PIN whose scripts/plate_wait.sh flies the page. Call it with units in falling order.
#   An older waiter skips only a unit that is HOME, so it would fly one of ours twice if it reached it in the air. Hence: a unit somebody started is skipped, and a unit
#   whose three neighbours below are not all unstarted is left to the front (the front then needs three flights to reach what we start; ours lands in one).
set -u
WT=${1:?worktree}; PAGE=${2:?page}; PIN=${3:?pin}; shift 3
O=${PLATE_OUT:-/data/jack-logs/j71}/$PAGE
for u in "$@"; do
  [ -e "$O/submit_$u.try.log" ] || [ -s "$O/plate_$u.json" ] && { echo "$u is started already"; continue; }
  near=; for d in 1 2 3; do [ -e "$O/submit_$((u-d)).try.log" ] && near=$((u-d)); done
  [ -n "$near" ] && { echo "$u is left to the front, which has started $near"; continue; }
  (cd "$WT" && ${TAIL_WAIT:-scripts/plate_wait.sh} "$PAGE" "$PIN" "$u")
done
