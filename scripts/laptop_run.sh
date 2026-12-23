#!/bin/bash
# laptop_run.sh ORDER/RUN ENV HOURS PAGE FILE CMD [READER...]    one laptop job, from a pushed commit to its one read at home.
#   scripts/laptop_run.sh J67/walls w0cpu 6 docs/research/prereg/stage2_venue_walls.md j67_walls.json \
#     'python tests/test_j67_walls.py; python -m experiments.j67_walls run $RUN 2' /data/venvs/jack-std/bin/python -m experiments.j67_walls read {}
# ENV: w0cpu | brainb | world (GPU), see laptop_job.sh. HOURS: the most it may run AWAKE (frozen for tradelab or asleep is not counted).
# PAGE: the prereg that must say `**STATUS: FROZEN` at the pin (PAGE:STATUS-B for another stamp); `-` = a test or timing, no read of him.
# FILE: what the job writes in $RUN and what comes home; READER ({} = that copy) runs once, default `cat {}`. PIN=sha, default HEAD.
# First write D/ABOUT.json (the owner reads it), D = /data/jack-logs/order/run. The ending is in D/waiter.log, the read in D/read.txt.
# Receipts: gpu_submissions.jsonl, backend "laptop", like Kaggle's. The same command again attaches to a job still running at that pin,
# else starts it again. A refusal is named and starts nothing. Test: scripts/test_laptop_run.sh
main() {
set -u
TEND=; [ "${1:-}" != --tend ] || { TEND=1; shift; }
[ $# -ge 6 ] || { sed -n 2,10p "$0"; exit 2; }
ARGS=("$@"); RUN=$1 ENV=$2 HOURS=$3 PAGE=$4 FILE=$5 CMD=$6; shift 6; [ $# -gt 0 ] || set -- cat '{}'
no() { echo "REFUSED: $*"; exit 2; }
[[ $RUN =~ ^[A-Za-z0-9_]+/[A-Za-z0-9_]+$ && $HOURS =~ ^[0-9]+$ && $FILE =~ ^[A-Za-z0-9_./-]+$ ]] || no "bad ORDER/RUN, HOURS or FILE"
[[ $ENV =~ ^(w0cpu|brainb|world)$ ]] || no "no environment $ENV"
JOB=$(tr 'A-Z/' 'a-z\-' <<< "$RUN"); D=${LAPTOP_LOGS:-/data/jack-logs}/$(tr A-Z a-z <<< "$RUN")
cd "$(dirname "$0")/.." || exit 2
far() { timeout 90 ssh -n -o BatchMode=yes asus "$@"; }
if [ -z "$TEND" ]; then
  PIN=$(git rev-parse --verify -q "${PIN:-HEAD}^{commit}") || no "no such commit"
  export PIN
  git fetch -q origin && git merge-base --is-ancestor "$PIN" origin/main || no "$PIN is not pushed"
  if [ "$PAGE" != - ]; then
    S=STATUS; [[ $PAGE != *:* ]] || S=${PAGE#*:}
    git show "$PIN:${PAGE%%:*}" 2>/dev/null | grep "^\*\*$S: FROZEN" >/dev/null || no "${PAGE%%:*} does not say **$S: FROZEN at $PIN"
  fi
  [ ! -e "$D/read.txt" ] || no "already read: $D/read.txt"
  [ -s "$D/ABOUT.json" ] || no "no $D/ABOUT.json (title, why, how, pass, next; the owner reads it)"
  far true 2>/dev/null || no "the laptop cannot be reached; nothing was started"
  export JACK_WATCHER=laptop JACK_DETACHED_EST_S=0
  ${LAPTOP_DETACH:-scripts/launch_detached.sh} "$D/waiter.log" scripts/laptop_run.sh --tend "${ARGS[@]}" || exit 1
  for _ in 1 2 3 4 5 6 7 8 9; do grep -E '^(STARTED|ATTACHED|STOP)' "$D/waiter.log" && break; sleep 10; done
  ! grep -q '^STOP' "$D/waiter.log" && grep -qE '^(STARTED|ATTACHED)' "$D/waiter.log"; exit
fi
ATT="$(date +%s%3N)-$$-laptop" T0=$(date +%s); export ATT T0
receipt() { python3 - "$@" <<'P'
import datetime, json, os, sys, time
phase, job, pin, hours, page, cmd, rc, awake, ended = sys.argv[1:]
num = lambda x, f: f(x) if x.replace(".", "", 1).isdigit() else None         # unknown is not zero
r = {"attempt_id": os.environ["ATT"], "backend": "laptop", "phase": phase, "job_id": "laptop/" + job, "spec": "", "ts": time.time()}
if phase == "attempt":
    r.update(head=pin[:8], pin=pin, iso=datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S"), pid=os.getppid(),
             est_hours=float(hours), page=page, cmd=cmd)
else:
    r.update(ok=ended == "0", rc=num(rc, int), awake_h=num(awake, float), duration_s=round(time.time() - int(os.environ["T0"])),
             charge_seconds=0, message="home and read once" if ended == "0" else "see the waiter's log")
with open(os.environ.get("LAPTOP_RECEIPTS", "experiments/gpu_submissions.jsonl"), "a") as h:
    h.write(json.dumps(r, sort_keys=True) + "\n")
P
}
G=; [ "$ENV" != world ] || G=--gpu
on=$(far "export XDG_RUNTIME_DIR=/run/user/\$(id -u); for u in jack-$JOB jack-gpu-$JOB; do systemctl --user is-active -q \$u && echo on \$(cat jack/runs/$RUN/PIN); done; true") ||
  { echo "STOP: the laptop cannot be reached; nothing was started"; exit 1; }
[ -z "$on" ] || [ "$on" = "on $PIN" ] || { echo "STOP: $JOB is running at another pin ($on)"; exit 1; }
if [ -z "$on" ]; then     # its own copy of the job script: bash reads a script as it goes, so a flying one is never overwritten
  far "mkdir -p jack/runs/$RUN jack/tmp; rm -f jack/jobs/$JOB.awake jack/tmp/job_$JOB.sh" &&
    timeout 90 scp -q -o BatchMode=yes "$D/ABOUT.json" "asus:jack/runs/$RUN/ABOUT.json" &&
    timeout 90 scp -q -o BatchMode=yes scripts/laptop_job.sh "asus:jack/tmp/job_$JOB.sh" || { echo "STOP: could not send the job; nothing was started"; exit 1; }
fi
receipt attempt "$JOB" "$PIN" "$HOURS" "$PAGE" "$CMD" - - -
if [ -n "$on" ]; then echo "ATTACHED to $JOB, already running at $PIN"
else
  far "~/bin/laprun $JOB $G -- $(printf '%q ' bash "tmp/job_$JOB.sh" "$JOB" "$PIN" "$ENV" "$RUN" "$CMD")" ||
    { receipt result "$JOB" "$PIN" "$HOURS" "$PAGE" "$CMD" - - 1; echo "STOP: laprun did not start $JOB, or the line fell; look before trying again"; exit 1; }
fi
LAPTOP_ENDED_OK=1 scripts/laptop_wait.sh "$JOB" "jack/runs/$RUN/$FILE" "$D" "$HOURS" -- "$@"; ended=$?
read -r rc awake <<< "$(far "echo \$(cat jack/jobs/$JOB.rc || echo -) \$(cat jack/jobs/$JOB.awake || echo -)" 2>/dev/null || echo - -)"
receipt result "$JOB" "$PIN" "$HOURS" "$PAGE" "$CMD" "${rc:--}" "${awake:--}" "$ended"
echo "RECEIPT $JOB rc=${rc:--} awake=${awake:--} h"; exit $ended
}
main "$@"
