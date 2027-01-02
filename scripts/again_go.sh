#!/bin/bash
# again_go.sh PIN   JACK J71: fly page `again` (own_mark_again.md, 17 units, rulings 315 and 317) in two lines beside J74: units 1-9 and 10-17.
#   PIN = a pushed commit at which the page reads FROZEN and is priced; anything else is a STOP and nothing is launched. It moves the worktree to the pin itself.
#   Each line's first unit goes by seat_next.sh, the second line's behind the first's, or neither gets a seat while five older lines fly. Once only: a line that has a log is a STOP.
#   AGAIN_DRY=1: every check, then the two commands, launched by nobody.      Ends in FLYING | DRY | STOP.
set -u
MAIN=/home/opc/jackthelearner; WT=${AGAIN_WT:-/data/wt/jack-again}; O=${PLATE_OUT:-/data/jack-logs/j71}/again; PIN=${1:?pin}
PY=(nice -n 19 /data/venvs/jack-std/bin/python)
stop() { echo "STOP: $*"; exit 1; }
[ ${#PIN} = 40 ] || stop "the pin must be the full 40-hex commit"
for n in 1 2; do [ ! -e "$O/wait_$n.log" ] || stop "line $n was launched already ($O/wait_$n.log)"; done
git -C "$MAIN" fetch -q origin && git -C "$MAIN" merge-base --is-ancestor "$PIN" origin/main || stop "$PIN is not pushed"
[ -z "$(git -C "$WT" status --porcelain)" ] || stop "$WT is not clean"
! pgrep -f "(plate_wait|seat_next)\.sh.* again [0-9a-f]{40}" > /dev/null || stop "a waiter of page again still lives"
[ "$(git -C "$WT" rev-parse HEAD)" = "$PIN" ] || git -C "$WT" checkout -q --detach "$PIN" || stop "cannot move $WT to the pin"
(cd "$WT" && "${PY[@]}" -c "from experiments.forge import plate_job as J; J.body('again', 17, '$PIN'); print(J.may('again')); assert len(J.units('again')) == 17") || stop "the page does not fly at this pin"
S=$MAIN/scripts/seat_next.sh; export JACK_REPO=$WT JACK_WATCHER=cpu JACK_DETACHED_EST_S=0 NEXT_LOCK_S=43200
line() { echo "${3:-}$S $WT again $PIN $1; for u in $2; do scripts/plate_wait.sh again $PIN \$u; done"; }
A=$(line 1 "2 3 4 5 6 7 8 9"); B=$(line 10 "11 12 13 14 15 16 17" "echo waiting for line 1 to push; ")
[ -z "${AGAIN_DRY:-}" ] || { echo "$A"; echo "$B"; echo "DRY: nothing launched"; exit 0; }
"$MAIN/scripts/launch_detached.sh" "$O/wait_1.log" bash -c "$A" || stop "line 1 was not launched; move $O/wait_1.log away and try again"
"$MAIN/scripts/launch_detached.sh" "$O/wait_2.log" bash -c "$B" || stop "line 2 was not launched; line 1 flies: launch this by hand: $B"
echo "FLYING: page again, two lines at ${PIN:0:10}"
