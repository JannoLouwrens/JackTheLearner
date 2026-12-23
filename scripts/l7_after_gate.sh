#!/bin/bash
# l7_after_gate.sh PIN   J68: when J67's gate has been read and names V7, start L7 on the laptop at PIN and wait for it; else say why not.
#   JACK_WATCHER=laptop scripts/launch_detached.sh /data/jack-logs/j68/l7/waiter.log scripts/l7_after_gate.sh PIN
# It reads the gate's own once-only record, never a log. L7_GATE and L7_START exist for scripts/test_l7_after_gate.sh.
set -u
PIN=${1:?full pushed sha}; D=${L7_OUT:-/data/jack-logs/j68/l7}; G=${L7_GATE:-/data/jack-logs/j67/gate}
cd "$(dirname "$0")/.." && mkdir -p "$D" || exit 2
end=$(( $(date +%s) + ${L7_HOURS:-20}*3600 ))
echo "waiting for J67's gate read in $G"
until [ -s "$G/read.txt" ]; do
  if grep -qE '^(STOP|REFUSED)' "$G/waiter.log" 2>/dev/null; then echo "STOP: the gate's waiter ended without a read; L7 not started"; exit 1; fi
  [ "$(date +%s)" -lt "$end" ] || { echo "STOP: no gate read in time; L7 not started"; exit 1; }
  sleep "${LAPTOP_POLL_S:-120}"
done
v=$(python3 -c 'import json,sys; r=json.load(open(sys.argv[1])); print("PASS" if r["venues"]==["V7"] and r["gate_broken"] is False else "NO")' "$G/read.json") || v=UNREADABLE
[ "$v" = PASS ] || { echo "GATE $v: L7 does not fly (ruling 260)"; exit 1; }
echo "$(date -u +%FT%TZ) the gate names V7: starting L7 at $PIN"
if [ -n "${L7_START:-}" ]; then exec $L7_START; fi
for i in 1 2 3 4 5; do
  scp -q -o BatchMode=yes scripts/laptop_brain_b.sh asus:jack/laptop_brain_b.sh && ssh -n -o BatchMode=yes asus "~/bin/laprun j68-l7 -- bash \$HOME/jack/laptop_brain_b.sh $PIN l7" && break
  [ $i -lt 5 ] || { echo "STOP: L7 could not be started on the laptop"; exit 1; }
  sleep 300
done
exec scripts/laptop_wait.sh j68-l7 jack/runs/J68/l7/l7.json "$D" 40 -- env PYTHONPATH="$PWD" /data/venvs/jack-std/bin/python -m experiments.l7 read "$D"
