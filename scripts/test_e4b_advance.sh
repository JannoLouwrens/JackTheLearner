#!/bin/bash
# scripts/e4b_advance.sh on planted timings: queues six rows only at a price of 70 kernel-h or less, once, and never retries a pushed kernel.
set -u; cd "$(dirname "$0")/.."; T=$(mktemp -d); trap 'rm -rf "$T"' EXIT; bad=0
go() { # name, slowest rate ('' = no file), try-log text, reader, wanted, rows wanted
  d=$T/$1; mkdir -p "$d"; q=$d/q; touch "$q"
  if [ -n "$2" ]; then echo "{\"decisions_per_s\": {\"D\": 20, \"G\": 19, \"A\": $2}}" > "$d/timing_kernel.json"; fi
  o=$(E4B_DIR=$d E4B_QUEUE=$q E4B_ALIVE=${7:-1} E4B_HOURS=${8:-1} E4B_POLL_S=0 E4B_TIME="echo $3" E4B_READ="$4" scripts/e4b_advance.sh sha 2>&1)
  n=$(grep -c '|sha|e4b|' "$q")
  case $o in *"$5"*) [ "$n" = "$6" ] && echo "ok $1" || { echo "BAD $1: $n rows"; bad=1; } ;; *) echo "BAD $1: $o"; bad=1 ;; esac
}
go cheap 17.2 x "echo VERDICT" "READ ONCE" 6
go cheap 17.2 x "echo VERDICT" "READ ONCE" 6          # again on the same queue: still six rows
go dear 7.0 x "echo VERDICT" "over 70" 0
go broken 0 x "echo VERDICT" "does not hold three speeds" 0
go refused '' "Maximum batch CPU session count" "echo V" "refused 20 times" 0
go pushed '' "Kernel version 1 successfully pushed." "echo V" "brought no file" 0
go full '' x "echo V" "never timed" 0 5 0
exit $bad
