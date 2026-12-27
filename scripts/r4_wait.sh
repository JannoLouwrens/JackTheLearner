#!/bin/bash
# r4_wait.sh   J64: when all 17 units of forge round 4 are home and every cell ran whole, read rung S ONCE; a cell that died or was cut
#   is a STOP (ruling 197's one relaunch comes first), never a silent zero.
#   JACK_WATCHER=cpu scripts/launch_detached.sh /data/jack-logs/forge/r4/waiter.log scripts/r4_wait.sh
#   r4_wait.sh rerun   the same for the rerun's 14 units (P6 and B+K1 on 1481-1500), read by `r4_read rerun`; log rerun/waiter.log.
#   r4_wait.sh w50     the same for W50's 4 units (prereg/r4w_forget_or_mix.md), read by `r4w_read`; log w50/waiter.log.
#   r4_wait.sh e41m    the same for the ten 1M units of J61 (prereg/e4_d_1m.md), read by `e41m_read`; log /data/jack-logs/e4/1m/reader.log.
#   r4_wait.sh l7m     the same for J72's 4 units (prereg/l7_machine.md), read by `l7_machine read`; log /data/jack-logs/j72/reader.log.
# Ends in READ ONCE | STOP. R4_LOG / R4_CHAINS / R4_READ exist for the planted check.
set -u
cd "$(dirname "$0")/.." || exit 2
L=/data/jack-logs/forge/r4 N=17 G=r4_s D=500000; M="experiments.forge.r4_read ${1:-}"
case "${1:-}" in rerun) L=$L/rerun N=14 G=r4r_s;; w50) L=$L/w50 N=4 G=r4w_s M=experiments.forge.r4w_read;;
  e41m) L=/data/jack-logs/e4/1m N=10 G=e41m_s D=1000000 M=experiments.e41m_read;;
  l7m) L=/data/jack-logs/j72 N=4 G=l7m_s D=300000 M="experiments.l7_machine read";; esac
L=${R4_LOG:-$L}
C=${R4_CHAINS:-$L/chains}; end=$(( $(date +%s) + 28*86400 ))
echo "waiting for $N units in $C"
until [ "$(ls "$C"/$G*.json 2>/dev/null | wc -l)" -ge $N ]; do
  [ "$(date +%s)" -lt "$end" ] || { echo "STOP: 28 days and not home"; exit 1; }
  sleep "${R4_POLL_S:-1800}"
done
python3 - "$C/$G*.json" $D <<'P' || { echo "STOP: not whole; relaunch once (ruling 197), then start this again"; exit 1; }
import glob, json, sys
bad = [n for f in glob.glob(sys.argv[1]) for n, r in json.load(open(f))["cells"].items()
       if r.get("rc") != 0 or r.get("error") or r.get("cut") or r.get("decisions") != int(sys.argv[2])]
print("not whole:", bad) if bad else None
sys.exit(bool(bad))
P
${R4_READ:-env PYTHONPATH=. nice -n 19 /data/venvs/jack-std/bin/python -m $M} > $L/read.txt || { cat $L/read.txt; echo "STOP: the reader refused"; exit 1; }
echo "$(date -u +%FT%TZ) READ ONCE"; cat $L/read.txt
