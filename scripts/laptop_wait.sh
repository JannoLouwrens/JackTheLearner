#!/bin/bash
# laptop_wait.sh JOB REMOTE DIR HOURS -- READER...   wait for a laptop job (~/bin/laprun JOB), copy REMOTE home, read it ONCE.
#   REMOTE is relative to the laptop's home (jack/runs/J63/v7_gate/x.json); READER runs in the repo, {} = the copy in DIR.
#   laptop_run.sh starts it for you. By hand, while the job runs, from MAIN:  scripts/launch_detached.sh DIR/waiter.log scripts/laptop_wait.sh ...
# Ends in one of: READ ONCE (DIR/read.txt) | already read | REFUSED (the reader failed) | STOP (never read; a person looks).
# It gates on the job's exit code, never on the file: some jobs write cells as they go. An exit code that is
# already there at the first look may be an older run's, so it is a STOP unless LAPTOP_ENDED_OK=1.
# HOURS count the job's own time awake when it reports it (jobs/JOB.awake, by laptop_job.sh), a week of the clock at most; else the clock.
set -u
[ $# -ge 6 ] && [ "$5" = -- ] || { sed -n 2,4p "$0"; exit 2; }
JOB=$1 REMOTE=$2 D=$3 HOURS=$4; shift 5
[[ $JOB =~ ^[A-Za-z0-9_-]+$ ]] || { echo "bad job name"; exit 2; }
cd "$(dirname "$0")/.." && mkdir -p "$D" || exit 2
exec 9> "$D/.wait.lock"; flock -n 9 || { echo "STOP: another waiter holds $D"; exit 1; }
[ ! -e "$D/read.txt" ] || { echo "already read"; exit 0; }
echo "waiting for laptop job $JOB, at most $HOURS h"
COPY=$D/$(basename "$REMOTE"); first=1 gone=0 aw='' t0=$(date +%s)
late() { awk -v a="$aw" -v w=$(( $(date +%s) - t0 )) -v h="$HOURS" 'BEGIN { exit !(a == "" ? w >= h*3600 : a+0 >= h+0 || w >= 604800) }'; }
# The unit is asked BEFORE the exit code: the job writes its code before its unit ends.
ASK="export XDG_RUNTIME_DIR=/run/user/\$(id -u); a=0; for u in jack-$JOB jack-gpu-$JOB; do systemctl --user is-active -q \$u && a=1; done
if [ \$a = 1 ]; then echo running \$(cat jack/jobs/$JOB.awake 2>/dev/null); elif [ -s jack/jobs/$JOB.rc ]; then echo rc=\$(cat jack/jobs/$JOB.rc); else echo gone; fi"
while ! late; do
  s=$(timeout 60 ssh -n -o BatchMode=yes asus "$ASK" 2>/dev/null) || s=offline
  [[ $s != "running "* ]] || { aw=${s#running }; s=running; }
  case $s in
    rc=0)
      [ $first = 0 ] || [ "${LAPTOP_ENDED_OK:-}" = 1 ] || { echo "STOP: $JOB had already ended at the first look; if that is this run, LAPTOP_ENDED_OK=1"; exit 1; }
      if timeout 600 scp -q -o BatchMode=yes "asus:$REMOTE" "$COPY.part" 9>&-; then
        mv "$COPY.part" "$COPY"
        PYTHONPATH=$PWD nice -n 19 "${@//\{\}/$COPY}" > "$D/read.tmp" 9>&- || { echo "REFUSED by the reader (rc $?); its words are in $D/read.tmp"; exit 1; }
        mv "$D/read.tmp" "$D/read.txt"; echo "$(date -u +%FT%TZ) READ ONCE"; cat "$D/read.txt"; exit 0
      fi
      echo "$(date -u +%FT%TZ) $JOB ended rc=0 but $REMOTE did not copy; trying again" ;;
    rc=*) echo "STOP: $JOB failed ($s); nothing read"; exit 1 ;;
    gone) gone=$((gone+1)); [ $gone -lt 3 ] || { echo "STOP: $JOB is not running and left no exit code (never started, or the laptop restarted)"; exit 1; } ;;
    running) first=0 gone=0 ;;
  esac                                          # offline: say nothing, ask again
  sleep "${LAPTOP_POLL_S:-120}"
done
echo "STOP: $HOURS h and not home (last look: $s, awake ${aw:-not told} h)"; exit 1
