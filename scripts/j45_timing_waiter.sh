#!/usr/bin/env bash
# J45 (ruling 188): seat B-mem's < 1 kernel-h timing kernel the moment a
# Kaggle CPU seat frees — r2's chains (J43) end tonight, and the usage stop
# may leave no agent here to do it ("no session-held timer, no 'next slot will'").
#
# Gate (anchored, never a phrase anywhere in a log): a line that STARTS with
# `CHAIN DONE ` in chain_r2_7-8.log or chain_r2_9-10.log. Seat rank (ORDERS,
# ruling 85): (0) any kernel < 1 h — this one — so it takes the first free seat.
# Once: refuses if the timing output already exists or the O_EXCL marker exists.
# Launches from a CLEAN worktree at a PUSHED pin, JACK_WATCHER=cpu; the push and
# its watching are j24_launch timing's own (this waiter adds no retry loop).
#
#   scripts/j45_timing_waiter.sh [--check]     # --check: print the gate, launch nothing
set -u
CHAINS=${J45_CHAINS:-/data/jack-logs/forge/r2/chains}
LOGS=("$CHAINS/chain_r2_7-8.log" "$CHAINS/chain_r2_9-10.log")
WT=/data/wt/jack-bmemt
PIN=bc57196ade099c06c758cb742bb0f607a54bb508
OUT=/data/jack-logs/j31/memtime/timing_kernel.json
MARK=/data/jack-logs/j31/memtime/j45_waiter.launched
PYSTD=/data/venvs/jack-std/bin/python
POLL=${J45_POLL:-300}
HOURS=${J45_HOURS:-48}

ts() { date -u +%Y-%m-%dT%H:%M:%SZ; }
gate() { grep -l '^CHAIN DONE ' "${LOGS[@]}" 2>/dev/null | head -1; }

if [ "${1:-}" = "--check" ]; then
  echo "$(ts) J45_WAITER CHECK gate=[$(gate)] out_exists=$([ -e "$OUT" ] && echo y || echo n) mark=$([ -e "$MARK" ] && echo y || echo n) wt_head=$(git -C "$WT" rev-parse HEAD 2>/dev/null) wt_dirty=$(git -C "$WT" status --porcelain 2>/dev/null | wc -l)"
  exit 0
fi

[ -e "$OUT" ] && { echo "$(ts) J45_WAITER REFUSE: $OUT exists (already timed)"; exit 3; }
end=$(( $(date +%s) + HOURS * 3600 ))
while :; do
  done_log=$(gate)
  [ -n "$done_log" ] && break
  [ "$(date +%s)" -ge "$end" ] && { echo "$(ts) J45_WAITER TIMEOUT after ${HOURS}h, nothing launched"; exit 4; }
  echo "$(ts) J45_WAITER WAIT: no line starting 'CHAIN DONE ' in chain_r2_7-8 / 9-10"
  sleep "$POLL"
done
echo "$(ts) J45_WAITER GATE: $done_log has CHAIN DONE"
[ "$(git -C "$WT" rev-parse HEAD)" = "$PIN" ] || { echo "$(ts) J45_WAITER REFUSE: worktree not at pin"; exit 5; }
[ -z "$(git -C "$WT" status --porcelain)" ] || { echo "$(ts) J45_WAITER REFUSE: worktree dirty"; exit 5; }
( set -o noclobber; echo "$(ts) $$" > "$MARK" ) 2>/dev/null || { echo "$(ts) J45_WAITER REFUSE: $MARK exists (second launch)"; exit 3; }
echo "$(ts) J45_WAITER LAUNCH timing --variant stage2mem --pin $PIN from $WT"
cd "$WT" && JACK_REPO="$WT" JACK_WATCHER=cpu exec nice -n 19 "$PYSTD" -m experiments.j24_launch timing --variant stage2mem --pin "$PIN"
