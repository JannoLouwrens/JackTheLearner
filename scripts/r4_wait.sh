#!/bin/bash
# r4_wait.sh   J64: when all 17 units of forge round 4 are home and every cell ran whole, read rung S ONCE; a cell that died or was cut
#   is a STOP (ruling 197's one relaunch comes first), never a silent zero.
#   JACK_WATCHER=cpu scripts/launch_detached.sh /data/jack-logs/forge/r4/waiter.log scripts/r4_wait.sh
# Ends in READ ONCE | STOP. R4_CHAINS / R4_READ exist for the planted check.
set -u
cd "$(dirname "$0")/.." || exit 2
C=${R4_CHAINS:-/data/jack-logs/forge/r4/chains}; end=$(( $(date +%s) + 28*86400 ))
echo "waiting for 17 units in $C"
until [ "$(ls "$C"/r4_s*.json 2>/dev/null | wc -l)" -ge 17 ]; do
  [ "$(date +%s)" -lt "$end" ] || { echo "STOP: 28 days and not home"; exit 1; }
  sleep "${R4_POLL_S:-1800}"
done
python3 - "$C" <<'P' || { echo "STOP: not whole; relaunch once (ruling 197), then start this again"; exit 1; }
import glob, json, sys
bad = [n for f in glob.glob(sys.argv[1] + "/r4_s*.json") for n, r in json.load(open(f))["cells"].items()
       if r.get("rc") != 0 or r.get("error") or r.get("cut") or r.get("decisions") != 500000]
print("not whole:", bad) if bad else None
sys.exit(bool(bad))
P
${R4_READ:-env PYTHONPATH=. nice -n 19 /data/venvs/jack-std/bin/python -m experiments.forge.r4_read} > /data/jack-logs/forge/r4/read.txt || { cat /data/jack-logs/forge/r4/read.txt; echo "STOP: the reader refused"; exit 1; }
echo "$(date -u +%FT%TZ) READ ONCE"; cat /data/jack-logs/forge/r4/read.txt
