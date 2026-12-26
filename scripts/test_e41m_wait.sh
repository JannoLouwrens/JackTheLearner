#!/usr/bin/env bash
# Planted test for e41m_wait.sh: full seats wait; a refused push is tried again; a lost kernel, a refusal or two pins that differ stop; the check goes before the timing.
set -u
M=$(cd "$(dirname "$0")/.." && pwd); T=$(mktemp -d /data/tmp/e41mtest.XXXX); trap 'rm -rf "$T"' EXIT; fail=0; PIN=$(git -C "$M" rev-parse HEAD)
cat > "$T/py" <<'P'
#!/bin/bash
echo "$2" >> "$T/calls"
f=timing_kernel; [ "$2" = experiments.e41m_twin ] && f=two_pins
case $(sed -n "$(grep -c . "$T/calls")p" "$T/plan") in
  full) echo "Maximum batch CPU session count of 5 reached."; exit 1;; lost) echo "Kernel version 1 successfully pushed."; exit 1;;
  no) echo "REFUSED: void"; exit 1;; differ) echo '{"verdict": {"says": "DIFFERENT"}}' > "$T/o/$f.json"; exit 0;;
  *) echo '{"verdict": {"says": "SAME"}}' > "$T/o/$f.json"; exit 0;; esac
P
chmod +x "$T/py"; export T
run() { rm -rf "$T/o"; mkdir "$T/o"; : > "$T/calls"; printf '%s\n' $1 > "$T/plan"; shift; env E41M_PY="$T/py" E41M_OUT="$T/o" JACK_SEAT_LOCK="$T/lock" E41M_POLL_S=0 E41M_HOLD_S=0 "$@" timeout 20 bash "$M/scripts/e41m_wait.sh" "$PIN" 2>&1; }
ok() { [[ "$2" == *"$3"* ]] || { echo "FAIL $1: $2"; fail=1; }; }
calls() { [ "$(tr '\n' ' ' < "$T/calls")" = "$2" ] || { echo "FAIL $1 calls: $(cat "$T/calls")"; fail=1; }; }
W=experiments.e41m_twin; K=experiments.j24_launch
ok "free" "$(run x JACK_SEATS=99 E41M_DRY=1)" "would submit $W fly $PIN"
ok "full" "$(run x JACK_SEATS=0 E41M_DRY=1)" "would wait"
count() { run x JACK_SEATS=99 E41M_DRY=1 | grep -o '[0-9]* of 99' | cut -d' ' -f1; }
n0=$(count)
(exec -a "python -m $W fly x" sleep 20) >/dev/null 2>&1 & a=$!; (exec -a "python -m $K timing --variant e41m" sleep 20) >/dev/null 2>&1 & b=$!; sleep 1
[ "$(count)" = $(( n0 + 2 )) ] || { echo "FAIL count"; fail=1; }; kill $a $b
ok "both" "$(run "same same" JACK_SEATS=99)" "BOTH HOME"; calls both "$W $K "
ok "tried again" "$(run "full same full same" JACK_SEATS=99)" "BOTH HOME"; calls again "$W $W $K $K "
ok "lost" "$(run "lost same" JACK_SEATS=99)" "STOP: two_pins was pushed"; calls lost "$W "
ok "refused" "$(run "no same" JACK_SEATS=99)" "STOP: two_pins refused"; calls refused "$W "
ok "differ" "$(run "differ same" JACK_SEATS=99)" "STOP: the two pins are not"; calls differ "$W "
[ $fail = 0 ] && echo PASS || echo FAIL; exit $fail
