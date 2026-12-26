#!/usr/bin/env bash
# Planted test for turned_wait.sh: J70 first; full seats wait; a refused push is tried again; a lost kernel stops; one unit home does not read, two read once.
set -u
M=$(cd "$(dirname "$0")/.." && pwd); T=$(mktemp -d /data/tmp/twtest.XXXX); trap 'rm -rf "$T"' EXIT; fail=0; PIN=$(git -C "$M" rev-parse HEAD)
cat > "$T/py" <<'P'
#!/bin/bash
echo "$3" >> "$T/calls"
[ "$3" = read ] && { echo '{"says": "THIN"}'; exit 0; }
case $(sed -n "$(grep -c submit "$T/calls")p" "$T/plan") in
  full) echo "Maximum batch CPU session count of 5 reached."; exit 1;; lost) echo "Kernel version 1 successfully pushed."; exit 1;; *) echo x > "$T/o/lab_turned_$4.json"; echo HOME; exit 0;; esac
P
chmod +x "$T/py"; export T
run() { : > "$T/calls"; printf '%s\n' $1 > "$T/plan"; shift; u=$1; shift; env TURNED_PY="$T/py" TURNED_OUT="$T/o" TURNED_J70="$T/j70" JACK_SEAT_LOCK="$T/lock" TURNED_POLL_S=0 TURNED_HOLD_S=0 "$@" timeout 20 bash "$M/scripts/turned_wait.sh" "$PIN" $u 2>&1; }
ok() { [[ "$2" == *"$3"* ]] || { echo "FAIL $1: $2"; fail=1; }; }
echo "2026 before us: the look-back cell; 5 of 5 seats taken" > "$T/j70"
ok "J70 first" "$(run home 1 JACK_SEATS=99 TURNED_DRY=1)" "would wait"
echo "2026 a seat is free: submitting" > "$T/j70"
ok "its turn" "$(run home 1 JACK_SEATS=99 TURNED_DRY=1)" "would submit"
ok "full" "$(run home 1 JACK_SEATS=0 TURNED_DRY=1)" "would wait"
n0=$(run home 1 JACK_SEATS=99 TURNED_DRY=1 | grep -o '[0-9]* of 99')
(exec -a "python -m experiments.lab_turned_learn submit 2 x" sleep 20) >/dev/null 2>&1 & k=$!; sleep 1
[ "$(run home 1 JACK_SEATS=99 TURNED_DRY=1 | grep -o '[0-9]* of 99')" = "$(( ${n0%% *} + 1 )) of 99" ] || { echo "FAIL count"; fail=1; }; kill $k
ok "lost" "$(run "lost home" 1 JACK_SEATS=99)" "STOP: a kernel was pushed"
ok "one home" "$(run "full home" 1 JACK_SEATS=99)" "the other reads"; grep -q read "$T/calls" && { echo "FAIL read with one unit"; fail=1; }
ok "both home" "$(run home 2 JACK_SEATS=99)" "READ ONCE"; [ "$(grep -c read "$T/calls")" = 1 ] || { echo "FAIL reads"; fail=1; }
rm -f "$T"/o/*; ok "both in turn" "$(run "home home" both JACK_SEATS=99)" "READ ONCE"; [ "$(tr '\n' ' ' < "$T/calls")" = "submit submit read " ] || { echo "FAIL both: $(cat "$T/calls")"; fail=1; }
rm -f "$T"/o/*; ok "both, first lost" "$(run "lost home" both JACK_SEATS=99)" "unit 2 not flown"
[ $fail = 0 ] && echo PASS || echo FAIL; exit $fail
