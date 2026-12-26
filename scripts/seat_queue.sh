#!/bin/bash
# seat_queue.sh — seat the next queued Kaggle-CPU chain whenever a seat is free.
#
# It counts live chains instead of naming their PIDs, so no freed seat goes unwatched (12-16).
#
# Queue: $JACK_SEAT_QUEUE (default /data/jack-logs/seat_queue.txt), rank order,
# one unit a line, the gap-filler's table:   OUT|WT|PIN|VARIANT|SEED
# (`j24_launch chain --variant VARIANT --seeds SEED --pin PIN` from worktree WT,
# log OUT). '#' lines are comments. A unit is taken when OUT exists non-empty
# (seated by this script, a hand launch or an old waiter — no double seat);
# delete or comment a row to withdraw it. The JACK lane owns the queue.
#
# Called by ladder_loop.sh (every slot, :07) and gap_fill.sh (:22/:37); one
# seat per call. It refuses — and says why in its log — when
#   * SEATS (5) are in use: chains alive (`cpu_budget wrap … j24_launch|r1_run chain`)
#     plus the water-maze chain's kernels, the LAB's, J70's, J61's two checks and the swap test's (one process, one Kaggle session each);
#   * a chain log written in the last 12 h has no live chain and does not end
#     on an anchored "CHAIN DONE " line: Kaggle may still hold its session;
#   * the unit's worktree is dirty or off its pin (a missing one is created
#     `--detach` at the pin, the clean-wt rule J52 asks for).
#   --dry: print the decision, launch nothing.
set -u
MAIN=/home/opc/jackthelearner
Q="${JACK_SEAT_QUEUE:-/data/jack-logs/seat_queue.txt}"
LOGS="${JACK_SEAT_LOGS:-/data/jack-logs}"
SEATS="${JACK_SEATS:-5}"
LAUNCH="${JACK_SEAT_LAUNCH:-$MAIN/scripts/launch_detached.sh}"   # tests stub it
DRY=; [ "${1:-}" = "--dry" ] && DRY=1
say() { echo "$(date -u +%FT%TZ) $*"; }
# The lock fd must NOT reach the chain we launch (9>&- below): a chain that inherited it held
# the lock for its whole ~14 h life, so 12-17..12-21 this seated ONE unit at a time (4 seats idle).
# Lock renamed 12-21 so a chain still holding the old fd cannot block us.
exec 9>"${JACK_SEAT_LOCK:-/tmp/jack-seat-queue-v2.lock}"; flock -n 9 || exit 0   # tests use their own lock
[ -f "$MAIN/.paused" ] && { say "PAUSED"; exit 0; }
[ -s "$Q" ] || exit 0

wraps=$(pgrep -af 'experiments\.cpu_budget wrap detached:.* -m experiments\.(j24_launch|forge\.r1_run) chain' || true)
maze=$(pgrep -fc '^[^ ]*python[^ ]* -m experiments\.(watermaze_launch kernel|lab_lookback submit|stage2_venue_lives submit|lab_turned_learn submit|forge\.keep_swap_job submit|e41m_twin fly|j24_launch timing) ' || true)
alive=$(( $(printf '%s' "$wraps" | grep -c .) + maze ))
[ "$alive" -lt "$SEATS" ] || exit 0          # full: the quiet, common case
for l in $(find "$LOGS" -name 'chain_*.log' -size +0 -mmin -720 2>/dev/null); do
  tail -n1 "$l" | grep -q '^CHAIN DONE ' && continue
  printf '%s\n' "$wraps" | grep -qF "detached:$(basename "$l") " && continue
  say "UNSURE: $l has no live chain and no CHAIN DONE — its Kaggle session may be held; not seating"; exit 0
done

row=$(grep -v '^\s*#' "$Q" | grep '|' | while IFS='|' read -r OUT WT PIN VAR SEED; do
  [ -s "$OUT" ] || { echo "$OUT|$WT|$PIN|$VAR|$SEED"; break; }; done)
[ -n "$row" ] || { say "seat free ($alive/$SEATS alive) but the queue is spent"; exit 0; }
IFS='|' read -r OUT WT PIN VAR SEED <<< "$row"
if [ ! -d "$WT" ]; then
  [ -n "$DRY" ] && { say "DRY: would create wt $WT @$PIN and seat $VAR u$SEED -> $OUT ($alive/$SEATS alive)"; exit 0; }
  git -C "$MAIN" worktree add -q --detach "$WT" "$PIN" || { say "REFUSED: cannot create wt $WT @$PIN"; exit 0; }
fi
[ -z "$(git -C "$WT" status --porcelain)" ] || { say "REFUSED: wt $WT dirty ($VAR u$SEED)"; exit 0; }
[ "$(git -C "$WT" rev-parse HEAD)" = "$(git -C "$WT" rev-parse "$PIN^{commit}" 2>/dev/null)" ] \
  || { say "REFUSED: wt $WT not at pin $PIN ($VAR u$SEED)"; exit 0; }
[ -n "$DRY" ] && { say "DRY: would seat $VAR u$SEED -> $OUT ($alive/$SEATS alive)"; exit 0; }
JACK_REPO="$WT" JACK_WATCHER=cpu JACK_NO_FAILOVER=1 "$LAUNCH" "$OUT" \
  nice -n 19 /data/venvs/jack-std/bin/python -m experiments.j24_launch chain --variant "$VAR" --seeds "$SEED" --pin "$PIN" 9>&-
rc=$?   # non-zero: 3 = refused before launch (OUT empty); 1 = the chain died in 15 s (OUT written)
[ $rc = 0 ] && { say "seated $VAR u$SEED ($alive/$SEATS were alive): launch_detached rc=0 -> $OUT"; exit 0; }
# A chain that died before Kaggle took a kernel ("Maximum batch CPU session count", 12-21 17:37: r3s 1-2
# sat 2 h with 3 seats free) holds no session: move its log aside so the row really stays queued.
[ -s "$OUT" ] && ! grep -q 'successfully pushed' "$OUT" && mv -f "$OUT" "$OUT.refused"
say "NOT seated $VAR u$SEED: launch_detached rc=$rc -> $OUT$([ -s "$OUT" ] && echo ' (a kernel was pushed: row held)' || echo ' (row stays queued)')"
