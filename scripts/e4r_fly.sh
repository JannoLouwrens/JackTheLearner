#!/bin/bash
# e4r_fly.sh PIN   J61's repeat of E4-D, unattended: wait for GPU quota, time one kernel, price it, fly five seeds in a row, read once.
#   scripts/launch_detached.sh /data/jack-logs/e4/r/fly.log scripts/e4r_fly.sh PIN      (PIN: a pushed sha whose page is FROZEN)
# Start again after a stop: every step looks at what is on disk. E4R_* exist for scripts/test_e4r_fly.sh.
set -u
PIN=${1:?full pushed sha}; MAIN=/home/opc/jackthelearner; PY=/data/venvs/jack-std/bin/python
D=${E4R_DIR:-/data/jack-logs/e4/r}; WT=/data/wt/jack-e4r; MAX=${E4R_MAX_H:-24}; POLL=${E4R_POLL_S:-600}
cd "$MAIN" || exit 2; mkdir -p "$D"
say() { echo "$(date -u +%FT%TZ) $*"; }
left() { ${E4R_QUOTA:-/data/venvs/kaggle/bin/kaggle quota} 2>/dev/null | awk '$1=="GPU"{sub("h","",$3); print $3}'; }
need() { local n=0 q; until q=$(left); [ -n "$q" ] && python3 -c "import sys; sys.exit(0 if $q >= $1 + 0.5 else 1)"; do
    n=$((n+1)); [ $n -le "${E4R_TRIES:-48}" ] || { say "STOP: ${q:-unreadable} GPU-h left, $1 + 0.5 needed"; exit 1; }; sleep "$POLL"; done; say "$q GPU-h left, $1 needed"; }
fly() { [ -z "${E4R_FLY:-}" ] || { $E4R_FLY "$@"; return; }
  (cd "$WT" && JACK_NO_FAILOVER=1 PYTHONPATH="$WT" nice -n 19 $PY -m experiments.j24_launch "$@" --variant e4r --pin "$PIN"); }
git show "$PIN:docs/research/prereg/e4_d_repeat.md" 2>/dev/null | grep -m1 '^\*\*STATUS:' | grep -q '^\*\*STATUS: FROZEN' || [ -n "${E4R_FLY:-}" ] || { say "STOP: the page is not FROZEN at $PIN"; exit 1; }
if [ -z "${E4R_FLY:-}" ]; then
  [ -d "$WT" ] || git worktree add -q --detach "$WT" "$PIN" || { say "STOP: no worktree"; exit 1; }
  [ "$(git -C "$WT" rev-parse HEAD)" = "$PIN" ] || { say "STOP: $WT is not at $PIN"; exit 1; }
fi
if [ ! -s "$D/timing_kernel_gpu.json" ]; then
  need 1; fly timing --venue kaggle-gpu
  [ -s "$D/timing_kernel_gpu.json" ] || { say "STOP: no timing file; look at Kaggle before trying again"; exit 1; }
fi
price=$(python3 - "$D/timing_kernel_gpu.json" <<'P'
import json, sys
r = json.load(open(sys.argv[1]))["decisions_per_s"]
assert len(r) == 4 and all(r.values()), r
print(round(5 * (300_000 / min(r.values()) / 3600 + 0.1), 1))
P
) || { say "STOP: the timing file does not hold four speeds"; exit 1; }
python3 -c "import sys; sys.exit(0 if $price <= $MAX else 1)" || { say "STOP: $price T4-h is over $MAX; nothing flown, a sitting is asked"; exit 1; }
home=$(ls "$D"/chains/e4r_s[1-5].json 2>/dev/null | wc -l)
if [ "$home" -lt 5 ]; then
  need "$(python3 -c "print(round($price * (5 - $home) / 5, 1))")"; say "priced at $price T4-h for five seeds; $home home; flying"
  fly chain; fi
o=$(${E4R_READ:-env PYTHONPATH=$MAIN nice -n 19 $PY -m experiments.e4r_read} 2>&1) || { say "STOP: not read: $(echo "$o" | tail -n1 | cut -c1-300)"; exit 1; }
echo "$o" | tee "$D/read.txt"; say "READ ONCE"
