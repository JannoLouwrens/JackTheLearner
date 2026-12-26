#!/usr/bin/env bash
# Planted test for lab_wait.sh: a T4 chain holds no CPU seat but a wrapped CPU chain does, it runs in the worktree it is given (and stops off the pin),
# tries again when Kaggle took no kernel, never flies a lost kernel twice, reads once. The python is a stub; the live seat count is real.
set -u
M=$(cd "$(dirname "$0")/.." && pwd); T=$(mktemp -d /data/tmp/labwtest.XXXX); fail=0; S=${LW_SCRIPT:-$M/scripts/lab_wait.sh}
trap 'git -C "$M" worktree remove --force "$T/wt" 2>/dev/null; rm -rf "$T"' EXIT
PIN=$(git -C "$M" rev-parse HEAD~1); git -C "$M" worktree add -q --detach "$T/wt" "$PIN"
cat > "$T/py" <<'P'
#!/bin/bash
echo "$3" >> "$T/calls"; pwd > "$T/cwd"
[ "$3" = read ] && { echo '{"says": "ALIVE"}'; exit 0; }
case $(sed -n "$(grep -c submit "$T/calls")p" "$T/plan") in
  full) echo "Maximum batch CPU session count of 5 reached."; exit 1;; lost) echo "Kernel version 1 successfully pushed."; exit 1;; *) echo HOME; exit 0;; esac
P
chmod +x "$T/py"; export T
run() { : > "$T/calls"; printf '%s\n' $1 > "$T/plan"; shift; env LAB_PY="$T/py" LAB_OUT="$T/o" JACK_SEAT_LOCK="$T/lock" LAB_POLL_S=0 LAB_HOLD_S=0 "$@" timeout 20 bash "$S" "$PIN" "$T/wt" 2>&1; }
ok() { [[ "$2" == *"$3"* ]] || { echo "FAIL $1: $2"; fail=1; }; }
cnt() { run home JACK_SEATS=99 LAB_DRY=1 | grep -o '[0-9]* of 99'; }
n0=$(cnt); n0=${n0%% *}
(exec -a "python -m experiments.j24_launch chain --variant l7r" sleep 20) >/dev/null 2>&1 & t4=$!; sleep 1
[ "$(cnt)" = "$n0 of 99" ] || { echo "FAIL count: a T4 chain was given a CPU seat"; fail=1; }
ok "one seat free beside a T4 chain" "$(run home JACK_SEATS=$((n0+1)) LAB_DRY=1)" "would submit"
(exec -a "python -m experiments.cpu_budget wrap detached:x.log python -m experiments.j24_launch chain --variant r4w" sleep 20) >/dev/null 2>&1 & cpu=$!; sleep 1
[ "$(cnt)" = "$((n0+1)) of 99" ] || { echo "FAIL count: a CPU chain holds a seat"; fail=1; }
kill $t4 $cpu
ok "full" "$(run home JACK_SEATS=0 LAB_DRY=1)" "would wait"
out=$(run "full full home" JACK_SEATS=99); ok "full twice, then home" "$out" "READ ONCE"
[ "$(tr '\n' ' ' < "$T/calls")" = "submit submit submit read " ] || { echo "FAIL calls: $(cat "$T/calls")"; fail=1; }
echo "$out" | grep -qE 'submitting$' || { echo "FAIL J70's waiter would not see the submit"; fail=1; }
[ "$(cat "$T/cwd")" = "$T/wt" ] || { echo "FAIL ran in $(cat "$T/cwd"), not the worktree"; fail=1; }
ok "lost" "$(run "lost home" JACK_SEATS=99)" "STOP: a kernel was pushed"; [ "$(cat "$T/calls")" = submit ] || { echo "FAIL a lost kernel was flown again"; fail=1; }
PIN=$(git -C "$M" rev-parse HEAD); ok "off the pin" "$(run home JACK_SEATS=99)" "STOP: not at the pin"; [ -s "$T/calls" ] && { echo "FAIL flew off the pin"; fail=1; }
[ $fail = 0 ] && echo PASS || echo FAIL; exit $fail
