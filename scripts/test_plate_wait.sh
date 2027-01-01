#!/usr/bin/env bash
# Planted test for plate_wait.sh's guard: a unit home with a dead cell stops the page before the next push; whole units, and a file half written, do not.
set -u
M=$(cd "$(dirname "$0")/.." && pwd); T=$(mktemp -d /data/tmp/pwtest.XXXX); trap 'rm -rf "$T"' EXIT; fail=0; PIN=$(git -C "$M" rev-parse HEAD); mkdir -p "$T/o/hold"
printf '#!/bin/bash\necho "$*" >> "%s/calls"\necho "REFUSED: the stub"\nexit 1\n' "$T" > "$T/py"; chmod +x "$T/py"
run() { : > "$T/calls"; env PLATE_PY="$T/py" PLATE_OUT="$T/o" JACK_SEAT_LOCK="$T/lock" JACK_SEATS=99 PLATE_POLL_S=0 PLATE_HOLD_S=0 timeout 20 bash "${PW_SCRIPT:-$M/scripts/plate_wait.sh}" hold "$PIN" 9 2>&1; }
ok() { [[ "$2" == *"$3"* ]] && [ "$(wc -l < "$T/calls")" = "$4" ] || { echo "FAIL $1: $2 ($(wc -l < "$T/calls") calls)"; fail=1; }; }
one() { echo "$2" > "$T/o/hold/plate_$1.json"; }
r=$(run); ok "nothing home" "$r" "9 refused" 1
one 1 '{"cells": {"H|1": {"rc": 0}, "B|1": {"rc": 0}}}'; one timing '{"cells": {"B|1": {"rc": 1}}}'; r=$(run); ok "whole" "$r" "9 refused" 1
one 3 '{"cells": {"H|'; r=$(run); ok "half written" "$r" "9 refused" 1
one 2 '{"cells": {"H|2": {"rc": 0}, "B|2": {"rc": 1, "error": "x"}}}'; r=$(run); ok "a dead cell" "$r" "plate_2.json came home not whole" 0
one 2 '{"cells": {}}'; r=$(run); ok "no cells" "$r" "plate_2.json came home not whole" 0
[ $fail = 0 ] && echo PASS || echo FAIL; exit $fail
