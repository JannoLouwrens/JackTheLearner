#!/bin/bash
# lab_wait.sh PIN   LAB: when one of the five Kaggle-CPU seats is free, fly the lookback judge's one kernel (< 1 h of work) and read it ONCE.
#   Launch from a clean worktree at the pushed PIN:  JACK_REPO=WT JACK_WATCHER=cpu scripts/launch_detached.sh /data/jack-logs/lab_lookback/judge.log scripts/lab_wait.sh PIN
#   `seat_queue.sh` counts its kernel, so the two never seat six. Ends in READ ONCE | STOP.
set -u
cd "$(dirname "$0")/.." || exit 2
PIN=${1:?pin}; PY="nice -n 19 /data/venvs/jack-std/bin/python"; O=/data/jack-logs/lab_lookback/judge; mkdir -p "$O"
[ "$(git rev-parse HEAD)" = "$PIN" ] || { echo "STOP: not at the pin"; exit 1; }
end=$(( $(date +%s) + 10*86400 ))
echo "waiting for a Kaggle CPU seat"
while :; do
  n=$(pgrep -fc '^[^ ]*python[^ ]* -m experiments\.(j24_launch|forge\.r1_run) chain' || true)
  m=$(pgrep -fc '^[^ ]*python[^ ]* -m experiments\.watermaze_launch kernel ' || true)
  [ $((n + m)) -lt 5 ] && break
  [ "$(date +%s)" -lt "$end" ] || { echo "STOP: ten days and no seat"; exit 1; }
  sleep "${LAB_POLL_S:-120}"
done
[ -n "${LAB_DRY:-}" ] && { echo "DRY: $n chains, $m maze: would submit"; exit 0; }
echo "$(date -u +%FT%TZ) a seat is free ($n chains): submitting"
$PY -m experiments.lab_lookback submit "$PIN" || { echo "STOP: the kernel did not come home; ask Kaggle before any relaunch"; exit 1; }
$PY -m experiments.lab_lookback read > "$O/read.txt" || { cat "$O/read.txt"; echo "STOP: the reader refused"; exit 1; }
echo "$(date -u +%FT%TZ) READ ONCE"; cat "$O/read.txt"
