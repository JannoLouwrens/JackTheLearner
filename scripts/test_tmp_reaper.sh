#!/usr/bin/env bash
# Planted test for tmp_reaper.sh (S33): fresh EMPTY dir -> kept (scar 3),
# 3-day-old empty dir -> reaped, old dir holding one fresh file -> kept,
# old dir holding a fresh empty subdir -> kept. Dry run deletes nothing.
# Control: REAPER=<old copy> must FAIL on fresh_empty.
set -u
T=$(mktemp -d /data/tmp/reapertest.XXXX); trap 'rm -rf "$T"' EXIT
R=$T/root; mkdir -p "$R/fresh_empty" "$R/old_empty" "$R/old_freshfile" "$R/old_freshsub/sub"
touch -d '3 days ago' "$R/old_empty"
touch "$R/old_freshfile/f"; touch -d '3 days ago' "$R/old_freshfile"
touch -d '3 days ago' "$R/old_freshsub"
S=${REAPER:-$(dirname "$0")/tmp_reaper.sh}; fail=0
run() { REAPER_ROOTS=$R REAPER_LOG=$T/log bash "$S" "$@"; }
out=$(run --dry-run)
[ "$out" = "would reap $R/old_empty/" ] || { echo "FAIL dry list: $out"; fail=1; }
[ "$(ls "$R" | wc -l)" = 4 ] || { echo "FAIL dry run deleted"; fail=1; }
run
[ "$(ls "$R" | tr '\n' ' ')" = "fresh_empty old_freshfile old_freshsub " ] \
  || { echo "FAIL left: $(ls "$R" | tr '\n' ' ')"; fail=1; }
# reap_gpu_tmp.py shares the predicate: an old job folder whose only fresh
# entry is an empty subdir must be KEPT ("touched"), a wholly old one reaped.
G=$T/gpu; mkdir -p "$G/a/new" "$G/b"; echo x > "$G/a/job.py"; echo x > "$G/b/job.py"
touch -d '3 days ago' "$G/a/job.py" "$G/a" "$G/b/job.py" "$G/b"
gout=$(cd "$(dirname "$0")" && python3 -c "import sys, reap_gpu_tmp as r; from pathlib import Path
r.ROOTS=[Path('$G/a'), Path('$G/b')]; r.main(False)")
echo "$gout" | grep -q "^KEEP  $G/a .*touched" || { echo "FAIL gpu: fresh subdir not kept"; fail=1; }
echo "$gout" | grep -q "^REAP  $G/b " || { echo "FAIL gpu: old folder not reaped"; fail=1; }
[ $fail = 0 ] && echo PASS || echo FAIL; exit $fail
