#!/bin/bash
# e4b_advance.sh PIN   J61, E4 part (b), unattended: time it (one kernel), price it, queue its six units, read it once.
#   JACK_WATCHER=cpu JACK_DETACHED_EST_S=0 scripts/launch_detached.sh /data/jack-logs/e4/b/advance.log scripts/e4b_advance.sh PIN
# Start again after a stop: every step looks at what is already on disk. The rule is the page's (STATUS-B, ruling 261).
# E4B_DIR, E4B_QUEUE, E4B_TIME, E4B_READ, E4B_ALIVE, E4B_POLL_S exist for scripts/test_e4b_advance.sh.
set -u
PIN=${1:?full pushed sha}; MAIN=/home/opc/jackthelearner; PY=/data/venvs/jack-std/bin/python
D=${E4B_DIR:-/data/jack-logs/e4/b}; Q=${E4B_QUEUE:-/data/jack-logs/seat_queue.txt}; POLL=${E4B_POLL_S:-300}
WT=/data/wt/jack-e4bt; end=$(( $(date +%s) + ${E4B_HOURS:-150}*3600 ))
cd "$MAIN" || exit 2
say() { echo "$(date -u +%FT%TZ) $*"; }
alive() { [ -z "${E4B_ALIVE:-}" ] || { echo "$E4B_ALIVE"; return; }
  echo $(( $(pgrep -fc 'experiments\.cpu_budget wrap detached:.* -m experiments\.(j24_launch|forge\.r1_run) chain') + $(pgrep -fc '^[^ ]*python[^ ]* -m experiments\.watermaze_launch kernel ') )); }
time_it() { [ -z "${E4B_TIME:-}" ] || { $E4B_TIME; return; }
  [ -d "$WT" ] || git worktree add -q --detach "$WT" "$PIN" || return 1
  [ "$(git -C "$WT" rev-parse HEAD)" = "$PIN" ] || { say "wt $WT is not at $PIN"; return 1; }
  (cd "$WT" && JACK_NO_FAILOVER=1 PYTHONPATH="$WT" nice -n 19 $PY -m experiments.j24_launch timing --variant e4b --pin "$PIN"); }
tries=0
until [ -s "$D/timing_kernel.json" ]; do
  [ "$(date +%s)" -lt "$end" ] || { say "STOP: never timed"; exit 1; }
  if [ "$(alive)" -lt 5 ]; then
    say "a Kaggle seat is free: timing kernel"; time_it > "$D/timing.try.log" 2>&1; rc=$?
    [ -s "$D/timing_kernel.json" ] && break
    if grep -q 'successfully pushed' "$D/timing.try.log"; then say "STOP: the timing kernel was pushed and brought no file (rc $rc); look at Kaggle, see $D/timing.try.log"; exit 1; fi
    tries=$((tries+1)); say "timing not taken (rc $rc, try $tries): $(tail -n1 "$D/timing.try.log" | cut -c1-200)"
    [ $tries -lt 20 ] || { say "STOP: refused 20 times"; exit 1; }
  fi
  sleep "$POLL"
done
price=$(python3 - "$D/timing_kernel.json" <<'P'
import json, sys
r = json.load(open(sys.argv[1]))["decisions_per_s"]
assert len(r) == 3 and all(r.values()), r
print(round(6 * 300_000 / min(r.values()) / 3600, 1))
P
) || { say "STOP: the timing file does not hold three speeds"; exit 1; }
if ! python3 -c "import sys; sys.exit(0 if $price <= 70 else 1)"; then say "STOP: $price kernel-h is over 70; nothing queued, a sitting is asked (ruling 261)"; exit 1; fi
if ! grep -q '|e4b|' "$Q"; then
  for u in 1 2 3 4 5 6; do echo "/data/jack-logs/e4/b/chain_e4b_$u.log|/data/wt/jack-e4b$u|$PIN|e4b|$u"; done >> "$Q"
  say "priced at $price kernel-h: six units queued"
fi
say "waiting to read once"; last=
while :; do
  # the reader itself costs seconds of CPU and a waiter is killed past 300: count the unit files first
  if [ "$(ls "$D"/chains/e4b_s[1-6].json 2>/dev/null | wc -l)" -lt 6 ] && [ -z "${E4B_READ:-}" ]; then o="fewer than six units home"; rc=2
  elif [ -n "${E4B_READ:-}" ]; then o=$($E4B_READ 2>&1); rc=$?; else o=$(PYTHONPATH="$MAIN" nice -n 19 $PY -m experiments.e4b_read 2>&1); rc=$?; fi
  [ $rc != 0 ] || { echo "$o" | tee "$D/read.txt"; say "READ ONCE"; exit 0; }
  case $o in *"already read"*) say "already read"; exit 0 ;; esac
  [ "$o" = "$last" ] || { last=$o; say "not yet: $(echo "$o" | tail -n1 | cut -c1-300)"; }
  [ "$(date +%s)" -lt "$end" ] || { say "STOP: not all home"; exit 1; }
  sleep "$((POLL*3))"
done
