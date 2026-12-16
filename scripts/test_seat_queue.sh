#!/usr/bin/env bash
# Planted test for seat_queue.sh: the first row whose log is empty/missing is seated
# (a taken row is skipped), nothing is seated when the seats are full (control),
# a chain log with no live chain and no CHAIN DONE blocks seating, and an off-pin
# worktree is refused. launch_detached is stubbed; the live chain count is real,
# so SEATS is set relative to it.
set -u
T=$(mktemp -d /data/tmp/sqtest.XXXX); trap 'git -C "$M" worktree remove --force "$T/wt" 2>/dev/null; rm -rf "$T"' EXIT
M=$(cd "$(dirname "$0")/.." && pwd); S="$M/scripts/seat_queue.sh"; fail=0
PIN=$(git -C "$M" rev-parse HEAD); git -C "$M" worktree add -q --detach "$T/wt" "$PIN"
mkdir "$T/logs"; printf '#!/bin/sh\necho "STUB $*" > "$1"\n' > "$T/stub"; chmod +x "$T/stub"
LIVE=$(pgrep -fc 'experiments\.cpu_budget wrap detached:.* -m experiments\.(j24_launch|forge\.r1_run) chain' || true)
echo "taken" > "$T/logs/u1.log"
printf '# comment\n%s\n%s\n' "$T/logs/u1.log|$T/wt|$PIN|r3|1" "$T/logs/u2.log|$T/wt|$PIN|r3|2" > "$T/q"
run() { JACK_SEAT_QUEUE=$T/q JACK_SEAT_LOGS=$T/logs JACK_SEAT_LAUNCH=$T/stub JACK_SEATS=$1 bash "$S"; }
run "$LIVE" >/dev/null
[ -e "$T/logs/u2.log" ] && { echo "FAIL control: seated with $LIVE/$LIVE seats full"; fail=1; }
echo "kaggle push x: rc=0" > "$T/logs/chain_dead.log"
out=$(run $((LIVE+1)))
echo "$out" | grep -q "UNSURE: $T/logs/chain_dead.log" && [ ! -e "$T/logs/u2.log" ] \
  || { echo "FAIL dead chain did not block: $out"; fail=1; }
echo 'CHAIN DONE {"1": "home"}' >> "$T/logs/chain_dead.log"
out=$(run $((LIVE+1)))
grep -q "^STUB $T/logs/u2.log nice -n 19 .* chain --variant r3 --seeds 2 --pin $PIN$" "$T/logs/u2.log" 2>/dev/null \
  && echo "$out" | grep -q "seated r3 u2" || { echo "FAIL seat: $out"; fail=1; }
grep -q "STUB" "$T/logs/u1.log" && { echo "FAIL taken row re-seated"; fail=1; }
out=$(run $((LIVE+1))); echo "$out" | grep -q "queue is spent" || { echo "FAIL spent: $out"; fail=1; }
echo "$T/logs/u3.log|$T/wt|$(git -C "$M" rev-parse HEAD~1)|r3|3" >> "$T/q"
out=$(run $((LIVE+1))); echo "$out" | grep -q "REFUSED: wt $T/wt not at pin" && [ ! -e "$T/logs/u3.log" ] \
  || { echo "FAIL off-pin: $out"; fail=1; }
for f in ladder_loop.sh gap_fill.sh; do grep -q 'seat_queue.sh' "$M/scripts/$f" || { echo "FAIL $f does not call seat_queue"; fail=1; }; done
[ $fail = 0 ] && echo PASS || echo FAIL; exit $fail
