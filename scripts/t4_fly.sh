#!/bin/bash
# t4_fly.sh VARIANT PIN MAX_H RESERVE   fly a j24_launch variant on Kaggle's T4s, unattended, then read it once.
#   scripts/launch_detached.sh LOG scripts/t4_fly.sh l7r PIN 16 e4r
# PIN: a pushed sha whose page is FROZEN, or `stamped`: wait for the pushed main whose page's STATUS line says FROZEN, fly that. MAX_H: over this priced total nothing flies. RESERVE: T4-h to leave for others, or the
# variant whose units not yet home must still fit (read again at every poll).
# The variant's T4 timing file must be home. Start again after a stop: units already home are skipped. T4_* are for the test.
set -u
V=${1:?variant}; PIN=${2:?full pushed sha}; MAX=${3:?max T4-h}; RES=${4:?hours, or a variant, to leave for others}
MAIN=/home/opc/jackthelearner; PY=/data/venvs/jack-std/bin/python; WT=${T4_WT:-/data/wt/jack-t4-$V}; POLL=${T4_POLL_S:-600}
cd "$MAIN" || exit 2
say() { echo "$(date -u +%FT%TZ) $*"; }
stop() { say "STOP: $*"; exit 1; }
left() { ${T4_QUOTA:-/data/venvs/kaggle/bin/kaggle quota} 2>/dev/null | awk '$1=="GPU"{sub("h","",$3); print $3}'; }
status() { ${T4_STATUS:-git show "$1:$2"} 2>/dev/null | grep -m1 '^\*\*STATUS:' | grep -q '^\*\*STATUS: FROZEN'; }
if [ "$PIN" = stamped ]; then
  if [ -d "$WT" ]; then PIN=$(git -C "$WT" rev-parse HEAD); else   # started again: the pin its first unit flew on
    page=$(nice -n 19 $PY -c "from experiments.j24_launch import VARIANTS as v; print(v['$V']['prereg'])") || stop "no variant $V"
    n=0; until PIN=$(git rev-parse origin/main) && status "$PIN" "$page"; do
      n=$((n+1)); [ $n -le "${T4_STAMP_TRIES:-900}" ] || stop "$page was not stamped"; [ $n = 1 ] && say "waiting for $page to be stamped FROZEN"; sleep "$POLL"; done
    say "stamped at $PIN"; fi; fi
if [ -z "${T4_FLY:-}" ]; then
  [ -d "$WT" ] || git worktree add -q --detach "$WT" "$PIN" || stop "no worktree"
  [ "$(git -C "$WT" rev-parse HEAD)" = "$PIN" ] || stop "$WT is not at $PIN"
else WT=$MAIN; fi
# page, folder, hours still to fly: all from the variant's own table at the pin
plan() { (cd "$WT" && PYTHONPATH="$WT" nice -n 19 $PY - "$1" "${2:-}" <<'P'
import json, sys
from pathlib import Path
from experiments import j24_launch as jl
jl.set_variant(sys.argv[1])
assert jl.VENUE == "kaggle-gpu", "this variant's race venue is not the T4"
base = Path(sys.argv[2]) if sys.argv[2] else jl.OUT.parent
rates = json.load(open(base / jl.GPU_TIMING_FILE.name))["decisions_per_s"]
units = [len(jl.cells(u)) for u in jl.SEEDS]
assert all(rates.values()) and len(rates) == max(units), f"timed {rates}, a kernel holds {max(units)} cells"
left = [u for u in jl.SEEDS if not (base / "chains" / jl.raw_file(u).name).exists()]
h = jl.RUN_T / min(rates.values()) / 3600 + 0.1
print(jl.PREREG, base, len(left), round(h * len(units), 1), round(h * len(left), 1))
P
); }
res() { case $RES in [0-9]*) echo "$RES";; *) plan "$RES" "${T4_RES_DIR:-}" | awk '{print $5}';; esac; }
plan=$(plan "$V" "${T4_DIR:-}") || stop "no plan: is the T4 timing home, with a kernel's full load?"
read -r PAGE D LEFT PRICE TODO <<< "$plan"
[ -n "${T4_FLY:-}" ] || status "$PIN" "$PAGE" || stop "$PAGE is not FROZEN at $PIN"
python3 -c "import sys; sys.exit($PRICE > $MAX)" || stop "$PRICE T4-h is over $MAX; nothing flown"
if [ "$LEFT" -gt 0 ]; then
  n=0; until q=$(left); R=$(res); [ -n "$q" ] && [ -n "$R" ] && python3 -c "import sys; sys.exit($q < $TODO + $R + 0.5)"; do
    n=$((n+1)); [ $n -le "${T4_TRIES:-36}" ] || stop "${q:-unreadable} GPU-h left, $TODO + ${R:-unreadable} + 0.5 needed"; sleep "$POLL"; done
  say "$q GPU-h left; $LEFT units to fly at $TODO T4-h, $R kept for others"
  if [ -n "${T4_FLY:-}" ]; then $T4_FLY; else
    (cd "$WT" && JACK_NO_FAILOVER=1 PYTHONPATH="$WT" nice -n 19 $PY -m experiments.j24_launch chain --variant "$V" --pin "$PIN"); fi
fi
o=$(${T4_READ:-env PYTHONPATH=$MAIN nice -n 19 $PY -m "experiments.${V}_read"} 2>&1) || stop "not read: $(echo "$o" | tail -n1 | cut -c1-300)"
echo "$o" | tee "$D/read.txt"; say "READ ONCE"
