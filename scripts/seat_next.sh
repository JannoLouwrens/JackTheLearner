#!/bin/bash
# seat_next.sh WT PAGE PIN UNIT   fly ONE unit of a page on the very next Kaggle-CPU seat that frees, ahead of the waiter lines.
#   Why: a line of plate_wait.sh submits its next unit in the same second its last one comes home, so a lone waiter that looks every 120 s never sees a free
#   seat while five lines fly (J71's timing cell, 01-02: granted "the next free seat", it would have waited until a line ended, about two days).
#   How: every waiter takes JACK_SEAT_LOCK before it submits. This holds that lock until our unit is pushed (or its waiter ends, or 12 h pass), so the lines
#   look again 120 s later and go on as before. Our own waiter uses a lock of its own. WT = the clean worktree at PIN. Only for a unit a ruling put first.
#   Two first units, one behind the other: the second with NEXT_LOCK_S=43200, or it gives up after ten minutes while the first still waits for its seat.
#   Launch: JACK_REPO=WT JACK_WATCHER=cpu JACK_DETACHED_EST_S=0 scripts/launch_detached.sh LOG /home/opc/jackthelearner/scripts/seat_next.sh WT PAGE PIN UNIT
set -u
WT=${1:?worktree}; PAGE=${2:?page}; PIN=${3:?pin}; U=${4:?unit}
O=${PLATE_OUT:-/data/jack-logs/j71}/$PAGE; mkdir -p "$O"
LOCK=${JACK_SEAT_LOCK:-/tmp/jack-seat-queue-v2.lock}; TRY=$O/submit_$U.try.log
[ -e "$TRY" ] || [ -s "$O/plate_$U.json" ] && { echo "STOP: $U was started already"; exit 1; }
cd "$WT" || exit 2
exec 7>"$LOCK"; flock -w "${NEXT_LOCK_S:-600}" 7 || { echo "STOP: somebody kept the seat lock for ${NEXT_LOCK_S:-600} s"; exit 1; }
echo "$(date -u +%FT%TZ) $U: first in line; the other waiters hold still until it is pushed"
JACK_SEAT_LOCK=$O/own_$U.lock scripts/plate_wait.sh "$PAGE" "$PIN" "$U" 7>&- & kid=$!
end=$(( $(date +%s) + ${NEXT_MAX_S:-43200} ))
while kill -0 $kid 2>/dev/null && ! grep -qs 'successfully pushed' "$TRY" && [ "$(date +%s)" -lt "$end" ]; do sleep "${NEXT_POLL_S:-10}" 7>&-; done
exec 7>&-
echo "$(date -u +%FT%TZ) $U: the line goes on"
wait $kid
