#!/usr/bin/env bash
# Planted test for seat_queue.sh: the first row whose log is empty/missing is seated
# (a taken row is skipped), nothing is seated when the seats are full (control),
# a chain log with no live chain and no CHAIN DONE blocks seating, and an off-pin
# worktree is refused. launch_detached is stubbed by a launcher that leaves a live
# child (as setsid does): the NEXT call must still seat the next row — red if the
# child inherits the lock fd (12-17..12-21, mutant: drop `9>&-`). A launcher that
# refuses (rc 3, empty log) must log "NOT seated … rc=3" and the row is retried; one that dies
# in 15 s before Kaggle took a kernel (rc 1, log written) is moved aside and retried too.
# The live chain count is real, so SEATS is set relative to it. SQ_SCRIPT: mutants.
set -u
T=$(mktemp -d /data/tmp/sqtest.XXXX)
trap 'kill $(cat "$T/pids" 2>/dev/null) 2>/dev/null; git -C "$M" worktree remove --force "$T/wt" 2>/dev/null; rm -rf "$T"' EXIT
M=$(cd "$(dirname "$0")/.." && pwd); S="${SQ_SCRIPT:-$M/scripts/seat_queue.sh}"; fail=0
PIN=$(git -C "$M" rev-parse HEAD); git -C "$M" worktree add -q --detach "$T/wt" "$PIN"
mkdir "$T/logs"; printf '#!/bin/sh\necho "STUB $*" > "$1"\nsleep 120 >/dev/null 2>&1 </dev/null &\necho $! >> %s/pids\n' "$T" > "$T/stub"
printf '#!/bin/sh\n: > "$1"; echo "REFUSED by the CPU day budget" >&2; exit 3\n' > "$T/refuse"; chmod +x "$T/stub" "$T/refuse"
LIVE=$(pgrep -fc 'experiments\.cpu_budget wrap detached:.* -m experiments\.(j24_launch|forge\.r1_run) chain|^[^ ]*python[^ ]* -m experiments\.(watermaze_launch kernel|lab_lookback submit|stage2_venue_lives submit|lab_turned_learn submit|forge\.keep_swap_job submit|e41m_twin fly|j24_launch timing) ' || true)
echo "taken" > "$T/logs/u1.log"
printf '# comment\n%s\n%s\n%s\n' "$T/logs/u1.log|$T/wt|$PIN|r3|1" "$T/logs/u2.log|$T/wt|$PIN|r3|2" "$T/logs/u4.log|$T/wt|$PIN|r3|4" > "$T/q"
run() { JACK_SEAT_LOCK=$T/lock JACK_SEAT_QUEUE=$T/q JACK_SEAT_LOGS=$T/logs JACK_SEAT_LAUNCH=${L:-$T/stub} JACK_SEATS=$1 bash "$S" 2>&1; }
run "$LIVE" >/dev/null
[ -e "$T/logs/u2.log" ] && { echo "FAIL control: seated with $LIVE/$LIVE seats full"; fail=1; }
(exec -a "python -m experiments.watermaze_launch kernel --planted" sleep 120) >/dev/null 2>&1 & MZ=$!; sleep 1   # a maze kernel holds a seat too
run $((LIVE+1)) >/dev/null; kill $MZ; wait $MZ 2>/dev/null
[ -e "$T/logs/u2.log" ] && { echo "FAIL maze kernel not counted: seated over a full Kaggle"; fail=1; }
echo "kaggle push x: rc=0" > "$T/logs/chain_dead.log"
out=$(run $((LIVE+1)))
echo "$out" | grep -q "UNSURE: $T/logs/chain_dead.log" && [ ! -e "$T/logs/u2.log" ] \
  || { echo "FAIL dead chain did not block: $out"; fail=1; }
echo 'CHAIN DONE {"1": "home"}' >> "$T/logs/chain_dead.log"
out=$(run $((LIVE+1)))
grep -q "^STUB $T/logs/u2.log nice -n 19 .* chain --variant r3 --seeds 2 --pin $PIN$" "$T/logs/u2.log" 2>/dev/null \
  && echo "$out" | grep -q "seated r3 u2" || { echo "FAIL seat: $out"; fail=1; }
grep -q "STUB" "$T/logs/u1.log" && { echo "FAIL taken row re-seated"; fail=1; }
out=$(run $((LIVE+2)))   # u2's child is still alive and must not hold the lock
[ -s "$T/logs/u2.log" ] && [ -s "$T/logs/u4.log" ] && echo "$out" | grep -q "seated r3 u4" \
  || { echo "FAIL second seat while the first chain lives (lock fd leaked?): '$out'"; fail=1; }
echo "$T/logs/u5.log|$T/wt|$PIN|r3|5" >> "$T/q"
out=$(L=$T/refuse run $((LIVE+3)))
echo "$out" | grep -q "NOT seated r3 u5: launch_detached rc=3" && ! echo "$out" | grep -q "Z seated" \
  && [ ! -s "$T/logs/u5.log" ] || { echo "FAIL refused launch: '$out'"; fail=1; }
out=$(run $((LIVE+3))); echo "$out" | grep -q "seated r3 u5" && [ -s "$T/logs/u5.log" ] \
  || { echo "FAIL refused row not retried: '$out'"; fail=1; }
printf '#!/bin/sh\necho "Kernel push error: Maximum batch CPU session count of 5 reached." > "$1"; exit 1\n' > "$T/die"
printf '#!/bin/sh\necho "Kernel version 1 successfully pushed." > "$1"; exit 1\n' > "$T/die_pushed"; chmod +x "$T/die" "$T/die_pushed"
echo "$T/logs/u6.log|$T/wt|$PIN|r3|6" >> "$T/q"   # died in 15 s, no kernel: log aside, row retried
out=$(L=$T/die run $((LIVE+4))); echo "$out" | grep -q "NOT seated r3 u6: .*rc=1 .*row stays queued" \
  && [ ! -e "$T/logs/u6.log" ] && [ -s "$T/logs/u6.log.refused" ] || { echo "FAIL died-unpushed row stranded: '$out'"; fail=1; }
out=$(L=$T/die_pushed run $((LIVE+4))); echo "$out" | grep -q "row held" && [ -s "$T/logs/u6.log" ] \
  || { echo "FAIL pushed-then-died row not held: '$out'"; fail=1; }   # control: Kaggle may hold that session
out=$(run $((LIVE+1))); echo "$out" | grep -q "queue is spent" || { echo "FAIL spent: $out"; fail=1; }
echo "$T/logs/u3.log|$T/wt|$(git -C "$M" rev-parse HEAD~1)|r3|3" >> "$T/q"
out=$(run $((LIVE+1))); echo "$out" | grep -q "REFUSED: wt $T/wt not at pin" && [ ! -e "$T/logs/u3.log" ] \
  || { echo "FAIL off-pin: $out"; fail=1; }
for f in ladder_loop.sh gap_fill.sh; do grep -q 'seat_queue.sh' "$M/scripts/$f" || { echo "FAIL $f does not call seat_queue"; fail=1; }; done
[ $fail = 0 ] && echo PASS || echo FAIL; exit $fail
