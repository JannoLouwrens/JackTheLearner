#!/usr/bin/env bash
# Planted test for lives_wait.sh: it lets the look-back cell and every W50 unit go first, waits while the seats are full, tries again when Kaggle
# took no kernel, stops when a pushed kernel is lost, reads once when it comes home. The python is a stub; the live seat count is real.
set -u
M=$(cd "$(dirname "$0")/.." && pwd); T=$(mktemp -d /data/tmp/lwtest.XXXX); trap 'rm -rf "$T"' EXIT; fail=0; PIN=$(git -C "$M" rev-parse HEAD)
cat > "$T/py" <<'P'
#!/bin/bash
echo "$3" >> "$T/calls"
[ "$3" = read ] && { echo '{"says": "PASS"}'; exit 0; }
case $(sed -n "$(grep -c submit "$T/calls")p" "$T/plan") in
  full) echo "Maximum batch CPU session count of 5 reached."; exit 1;; lost) echo "Kernel version 1 successfully pushed."; exit 1;; *) echo HOME; exit 0;; esac
P
chmod +x "$T/py"; export T
run() { : > "$T/calls"; printf '%s\n' $1 > "$T/plan"; shift; env LIVES_PY="$T/py" LIVES_OUT="$T/o" LIVES_LAB="$T/lab" JACK_SEAT_QUEUE="$T/q" JACK_SEAT_LOCK="$T/lock" LIVES_POLL_S=0 LIVES_HOLD_S=0 "$@" timeout 20 bash "$M/scripts/lives_wait.sh" "$PIN" 2>&1; }
ok() { [[ "$2" == *"$3"* ]] || { echo "FAIL $1: $2"; fail=1; }; }
echo "# x|x|x|r4w|9
$T/a|w|p|r4w|1
$T/b|w|p|r4w|2
$T/c|w|p|r4r|1" > "$T/q"
echo "waiting for a Kaggle CPU seat" > "$T/lab"; echo x > "$T/a"; echo x > "$T/b"
ok "look-back first" "$(run home JACK_SEATS=99 LIVES_DRY=1)" "would wait"
echo "2026 a seat is free (3 chains): submitting" > "$T/lab"; rm "$T/b"
ok "W50 first" "$(run home JACK_SEATS=99 LIVES_DRY=1)" "before us: b ;"
echo x > "$T/b"
ok "its turn, the rerun does not hold it" "$(run home JACK_SEATS=99 LIVES_DRY=1)" "would submit"
n0=$(run home JACK_SEATS=99 LIVES_DRY=1 | grep -o '[0-9]* of 99'); (exec -a "python -m experiments.j24_launch chain --variant l7r" sleep 20) >/dev/null 2>&1 & t4=$!
(exec -a "python -m experiments.lab_lookback submit x" sleep 20) >/dev/null 2>&1 & lab=$!; sleep 1
[ "$(run home JACK_SEATS=99 LIVES_DRY=1 | grep -o '[0-9]* of 99')" = "$(( ${n0%% *} + 1 )) of 99" ] || { echo "FAIL count: a T4 chain holds no CPU seat, the LAB's kernel does"; fail=1; }
kill $t4 $lab
ok "full" "$(run home JACK_SEATS=0 LIVES_DRY=1)" "would wait"
ok "full twice, then home" "$(run "full full home" JACK_SEATS=99)" "READ ONCE"; [ "$(tr '\n' ' ' < "$T/calls")" = "submit submit submit read " ] || { echo "FAIL calls: $(cat "$T/calls")"; fail=1; }
ok "lost" "$(run "lost home" JACK_SEATS=99)" "STOP: a kernel was pushed"; [ "$(cat "$T/calls")" = submit ] || { echo "FAIL a lost kernel was flown again"; fail=1; }
[ $fail = 0 ] && echo PASS || echo FAIL; exit $fail
