#!/bin/bash
# go_when_timed.sh with a planted again_go.sh and launcher. Nothing real is launched.      bash tests/test_go_when_timed.sh
set -u
cd "$(dirname "$0")/.." || exit 2
PIN=$(printf 'a%.0s' {1..40}); bad=0
run() { # NAME WANT_RC WANT_WORD TIMING_LOG GO_BODY [LAUNCH_BODY]
  D=$(mktemp -d -p "${TMPDIR:-/data/tmp}"); mkdir "$D/tpage"; printf '%s\n' "$4" > "$D/tpage/wait_timing.log"
  printf '#!/bin/bash\nD=%s\n%s\n' "$D" "$5" > "$D/go"; printf '#!/bin/bash\nD=%s\n%s\n' "$D" "${6:-exit 9}" > "$D/launch"; chmod +x "$D/go" "$D/launch"
  out=$(PLATE_OUT=$D GO_SCRIPT=$D/go GO_LAUNCH=$D/launch GO_RETRY_S=0 GO_SETTLE_S=0 GO_TRIES=3 JACK_CPU_WRAPPED=mine scripts/go_when_timed.sh tpage 12 6 "$PIN" 2>&1); rc=$?
  if [ $rc = "$2" ] && grep -q "$3" <<< "$out"; then echo "ok   $1"; else echo "FAIL $1: rc $rc: $out"; bad=1; fi; }
H='HOME: timing'
run "home: flies, with the page, units, cut, pin and a clean bill" 0 'FLYING: page tpage' "$H" '[ "$GO_PAGE $GO_UNITS $GO_CUT $1 ${JACK_CPU_WRAPPED-none}" = "tpage 12 6 '"$PIN"' none" ] || { echo "STOP: wrong call"; exit 1; }'
run "timing lost: nothing is called" 1 'without HOME' 'STOP: timing was pushed' 'touch $D/called'; [ ! -e "$D/called" ] || { echo "FAIL it was called"; bad=1; }
run "too dear: one try, no launch" 1 'again_go.sh refused' "$H" 'echo x >> $D/n; echo "STOP: the page does not fly at this pin"; exit 1'; [ "$(wc -l < "$D/n")" = 1 ] || { echo "FAIL tried again"; bad=1; }
run "box full for line 1: tried again, flies" 0 FLYING "$H" '[ -e $D/tpage/wait_1.log ] && { echo "STOP: line 1 was launched already"; exit 1; }; [ -e $D/once ] && exit 0; touch $D/once $D/tpage/wait_1.log; echo "STOP: line 1 was not launched; move it"; exit 1'
run "line 1 started and died: no second try" 1 'started and died' "$H" 'echo LAUNCH > $D/tpage/wait_1.log; echo "STOP: line 1 was not launched; move it"; exit 1'
run "box full for line 2: the same command, again" 0 FLYING "$H" 'touch $D/tpage/wait_2.log; echo "STOP: line 2 was not launched; line 1 flies: launch this by hand: echo hi; for u in 8; do x \$u; done"; exit 1' \
  '[ -e $D/once ] || { touch $D/once $1; exit 3; }; [ "$2 $3 $4" = "bash -c echo hi; for u in 8; do x \$u; done" ]'
run "the box stays full: STOP" 1 'line 1 could not' "$H" 'touch $D/tpage/wait_1.log; echo "STOP: line 1 was not launched"; exit 1'
# it waits while the timing waiter lives
D=$(mktemp -d -p "${TMPDIR:-/data/tmp}"); mkdir "$D/tpage"; printf '#!/bin/bash\nexit 0\n' > "$D/go"; chmod +x "$D/go"
bash -c "sleep 4; echo '$H' > $D/tpage/wait_timing.log; : scripts/plate_wait.sh tpage $PIN timing" & sleep 1
out=$(PLATE_OUT=$D GO_SCRIPT=$D/go GO_RETRY_S=1 GO_SETTLE_S=0 scripts/go_when_timed.sh tpage 12 6 "$PIN" 2>&1) && grep -q FLYING <<< "$out" && echo "ok   it waits for a living timing waiter" || { echo "FAIL waits: $out"; bad=1; }
exit $bad
