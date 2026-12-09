#!/bin/bash
# Keep root from filling with dead scratch — WITHOUT touching live sessions.
#
# Scar 1 (why it exists): / reached 3.6 GB against the loop's 3 GB floor, ~0.6 GB
# from the builder silently refusing to run overnight. Cause: 9.6 GB of finished
# research-agent scratch (ASR model downloads, checkpoints) on the small disk.
#
# Scar 2 (why it looks like this): v1 selected session dirs by the DIRECTORY's
# own mtime and reaped the scratchpad of a LIVE session — the directory was
# created Aug 1, so an 8-day-old mtime hid a session that was actively running.
# A directory's mtime says when its entries last changed, NOT when its contents
# were last touched. Now: recurse for the newest file inside, and refuse to
# touch any session whose id appears in a running process. Two independent
# liveness checks, because one was demonstrably not enough.
#
# Scar 3 (2026-12-09): signal 2 looked only at FILES, so a fresh mkdtemp dir
# with nothing written yet had "no file inside the window" and was reaped —
# it killed LF.03's re-buy at 12:13Z. Now ANY entry counts, the dir itself
# included, by mtime. `--dry-run` prints what the next pass takes.
set -uo pipefail
DRY=0; [ "${1:-}" = --dry-run ] && DRY=1
LOG=${REAPER_LOG:-/data/jack-logs/tmp_reaper.log}
ROOTS=${REAPER_ROOTS:-"/tmp/claude-1000/-home-opc-jackthelearner /data/tmp"}
IDLE_DAYS=2
# bfs (this box's find) rejects relative -newermt strings; hand it an absolute one.
IDLE_TS=$(date -Iseconds -d "${IDLE_DAYS} days ago")
before=$(df -BG --output=avail / | tail -1 | tr -dc '0-9')
killed=0

# Liveness signal 1: session ids named by a RUNNING CLAUDE PROCESS. Scoped to
# claude processes on purpose — scanning every process's argv also matches the
# grep/ls/rm that merely MENTIONS an id, which spares dead scratch forever and
# makes the reaper a no-op. (Caught by the control on 2026-08-09: the test's own
# command line kept its fixture alive.)
live_ids=$(ps -eo comm=,args= 2>/dev/null | awk '$1 ~ /claude/' \
  | grep -oE '[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}' | sort -u)

# ONLY JACK'S OWN SCRATCH (2026-11-11). This loop used to walk every project's
# session directories under /tmp/claude-1000/*/ — the owner's interactive
# sessions, other projects' agents, the CLI's bundled-skills cache — and delete
# any tree idle for two days whose session id was not on a live command line.
# With the usage stop at 95% and pacing off, every project on this account now
# idles for days at the end of a heavy week, which made other people's live
# scratchpads eligible weekly. Jack's organs run from the repo (their session
# directories are under -home-opc-jackthelearner) with TMPDIR=/data/tmp.
for r in $ROOTS; do for d in "$r"/*/; do
  [ -d "$d" ] || continue
  [ "$d" = /data/tmp/gpu/ ] && continue  # reap_gpu_tmp.py's: it keeps outputs with no copy
  id=$(basename "$d")
  # 1. never touch a session named by a running claude process
  if printf '%s\n' "$live_ids" | grep -qx "$id" 2>/dev/null; then continue; fi
  # 2. never touch a tree holding ANY entry (file, subdir, or the dir itself)
  #    modified inside the idle window (mtime only: ctime cannot be planted
  #    old, so a test of it could never fail). Recurses on purpose: a dir's
  #    OWN mtime can be days stale while a session writes one level down (scar
  #    2); and a brand-new empty dir has only its own times to go on (scar 3).
  if find "$d" -newermt "$IDLE_TS" -print -quit 2>/dev/null | grep -q .; then
    continue
  fi
  if [ $DRY = 1 ]; then echo "would reap $d"; continue; fi
  rm -rf "$d" 2>/dev/null && killed=$((killed+1))
done; done
[ $DRY = 1 ] && exit 0

# gpu.py job dirs and loose /tmp files: no liveness concern, plain age.
# gpu.py's job directories: python mkdtemp shapes directly under /data. Reap one
# only if it carries gpu.py's own signature files (or is empty) — the name alone
# also matches any other project's temp directory on this volume.
for d in /data/tmp????????/; do
  [ -d "$d" ] || continue
  [ -n "$(find "$d" -maxdepth 0 -mtime +2 2>/dev/null)" ] || continue
  if [ -f "$d/job.py" ] || [ -f "$d/kernel-metadata.json" ] || [ -z "$(ls -A "$d" 2>/dev/null)" ]; then
    rm -rf "$d" 2>/dev/null
  fi
done
find /tmp -maxdepth 1 -type f -mtime +3 \( -name "*.log" -o -name "*.json" \) -delete 2>/dev/null

after=$(df -BG --output=avail / | tail -1 | tr -dc '0-9')
echo "$(date -Iseconds) reaped ${killed} idle scratch dirs: / ${before}G -> ${after}G free" >> "$LOG"
