#!/bin/bash
# again_go.sh PIN   JACK J71, J76: fly a page of plate_job in two lines, each on its own seat.
#   As it stands: page `again` (own_mark_again.md, 17 units, rulings 315 and 317), units 1-9 and 10-17.    GO_PAGE=sign GO_UNITS=12 GO_CUT=6: page `sign` (J76), 1-6 and 7-12.
#   GO_PAGE=nowipe GO_UNITS=11 GO_CUT=3: page `nowipe` (J78, its own module r7_nowipe), 1-3 and 4-11; line 2 is a plain line, for it waits for 1-3 to come home and must not hold the seat lock meanwhile.
#   PIN = a pushed commit at which the page reads FROZEN and is priced; anything else is a STOP and nothing is launched. It moves the worktree (/data/wt/jack-PAGE) to the pin itself.
#   Each line's first unit goes by seat_next.sh, the second line's behind the first's, or neither gets a seat while five older lines fly. Once only: a line that has a log is a STOP.
#   AGAIN_DRY=1: every check, then the two commands, launched by nobody.      Ends in FLYING | DRY | STOP.
set -u
PAGE=${GO_PAGE:-again}; N=${GO_UNITS:-17}; CUT=${GO_CUT:-9}
MAIN=/home/opc/jackthelearner; WT=${AGAIN_WT:-/data/wt/jack-$PAGE}; O=${PLATE_OUT:-/data/jack-logs/j71}/$PAGE; PIN=${1:?pin}
PY=(nice -n 19 /data/venvs/jack-std/bin/python)
stop() { echo "STOP: $*"; exit 1; }
[ ${#PIN} = 40 ] || stop "the pin must be the full 40-hex commit"
for n in 1 2; do [ ! -e "$O/wait_$n.log" ] || stop "line $n was launched already ($O/wait_$n.log)"; done
git -C "$MAIN" fetch -q origin && git -C "$MAIN" merge-base --is-ancestor "$PIN" origin/main || stop "$PIN is not pushed"
git -C "$WT" rev-parse HEAD > /dev/null || stop "no worktree $WT"
[ -z "$(git -C "$WT" status --porcelain)" ] || stop "$WT is not clean"
! pgrep -f "(plate_wait|seat_next)\.sh.* $PAGE [0-9a-f]{40}" > /dev/null || stop "a waiter of page $PAGE still lives"
[ "$(git -C "$WT" rev-parse HEAD)" = "$PIN" ] || git -C "$WT" checkout -q --detach "$PIN" || stop "cannot move $WT to the pin"
ASK="from experiments.forge import plate_job as J; J.body('$PAGE', $N, '$PIN'); print(J.may('$PAGE')); assert len(J.units('$PAGE')) == $N"
[ "$PAGE" = nowipe ] && ASK="from experiments.forge import r7_nowipe as J; J.body($N, '$PIN'); print(J.may()); assert len(J.UNITS) == $N and J.FIRST_UNITS[-1] == $CUT"
(cd "$WT" && "${PY[@]}" -c "$ASK") || stop "the page does not fly at this pin"
S=$MAIN/scripts/seat_next.sh; export JACK_REPO=$WT JACK_WATCHER=cpu JACK_DETACHED_EST_S=0 NEXT_LOCK_S=43200
line() { echo "${3:-}$S $WT $PAGE $PIN $1; for u in $2; do scripts/plate_wait.sh $PAGE $PIN \$u; done"; }
A=$(line 1 "$(seq -s ' ' 2 "$CUT")"); B=$(line $((CUT + 1)) "$(seq -s ' ' $((CUT + 2)) "$N")" "echo waiting for line 1 to push; ")
[ "$PAGE" = nowipe ] && B="for u in $(seq -s ' ' $((CUT + 1)) "$N"); do scripts/plate_wait.sh $PAGE $PIN \$u; done"
[ -z "${AGAIN_DRY:-}" ] || { echo "$A"; echo "$B"; echo "DRY: nothing launched"; exit 0; }
"$MAIN/scripts/launch_detached.sh" "$O/wait_1.log" bash -c "$A" || stop "line 1 was not launched; move $O/wait_1.log away and try again"
"$MAIN/scripts/launch_detached.sh" "$O/wait_2.log" bash -c "$B" || stop "line 2 was not launched; line 1 flies: launch this by hand: $B"
echo "FLYING: page $PAGE, two lines at ${PIN:0:10}"
