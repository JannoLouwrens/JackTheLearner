#!/usr/bin/env bash
# Planted test for swap_wait.sh: full seats wait; a refused push is tried again; a lost kernel or a refusal stops; nothing is read before all ten are home, then once.
set -u
M=$(cd "$(dirname "$0")/.." && pwd); T=$(mktemp -d /data/tmp/swtest.XXXX); trap 'rm -rf "$T"' EXIT; fail=0; PIN=$(git -C "$M" rev-parse HEAD); mkdir "$T/o"
cat > "$T/py" <<'P'
#!/bin/bash
echo "$3" >> "$T/calls"
[ "$3" = read ] && { echo 'ROWS: costs him'; exit 0; }
case $(sed -n "$(grep -c submit "$T/calls")p" "$T/plan") in
  full) echo "Maximum batch CPU session count of 5 reached."; exit 1;; lost) echo "Kernel version 1 successfully pushed."; exit 1;;
  no) echo "REFUSED: not FROZEN"; exit 1;; *) echo x > "$T/o/swap_$4.json"; echo HOME; exit 0;; esac
P
chmod +x "$T/py"; export T
run() { : > "$T/calls"; printf '%s\n' $1 > "$T/plan"; shift; u=$1; shift; env SWAP_PY="$T/py" SWAP_OUT="$T/o" JACK_SEAT_LOCK="$T/lock" SWAP_POLL_S=0 SWAP_HOLD_S=0 "$@" timeout 20 bash "$M/scripts/swap_wait.sh" "$PIN" $u 2>&1; }
ok() { [[ "$2" == *"$3"* ]] || { echo "FAIL $1: $2"; fail=1; }; }
ok "free" "$(run home timing JACK_SEATS=99 SWAP_DRY=1)" "would submit"
ok "full" "$(run home timing JACK_SEATS=0 SWAP_DRY=1)" "would wait"
n0=$(run home timing JACK_SEATS=99 SWAP_DRY=1 | grep -o '[0-9]* of 99')
(exec -a "python -m experiments.forge.keep_swap_job submit 1461 x" sleep 20) >/dev/null 2>&1 & k=$!; sleep 1
[ "$(run home timing JACK_SEATS=99 SWAP_DRY=1 | grep -o '[0-9]* of 99')" = "$(( ${n0%% *} + 1 )) of 99" ] || { echo "FAIL count"; fail=1; }; kill $k
ok "lost" "$(run "lost home" 1461 JACK_SEATS=99)" "STOP: 1461 was pushed"
ok "refused" "$(run "no home" 1461 JACK_SEATS=99)" "STOP: 1461 refused"
ok "tried again" "$(run "full home" timing JACK_SEATS=99)" "HOME: timing"; [ "$(grep -c submit "$T/calls")" = 2 ] || { echo "FAIL tries"; fail=1; }
ok "nine home" "$(run home "1461 1462 1463 1464 1465 1466 1467 1468 1469" JACK_SEATS=99)" "HOME:"; grep -q read "$T/calls" && { echo "FAIL read with nine"; fail=1; }
ok "all home" "$(run home "1469 1470" JACK_SEATS=99)" "READ ONCE"; [ "$(tr '\n' ' ' < "$T/calls")" = "submit read " ] || { echo "FAIL calls: $(cat "$T/calls")"; fail=1; }
ok "once" "$(run home 1470 JACK_SEATS=99)" "read already"
[ $fail = 0 ] && echo PASS || echo FAIL; exit $fail
