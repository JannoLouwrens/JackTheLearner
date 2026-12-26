#!/bin/bash
# Planted checks of t4_fly.sh on the e4r variant's table (5 units of 4 cells): no Kaggle, no learner.
set -u
cd "$(dirname "$0")/.."; T=$(mktemp -d /data/tmp/t4fly.XXXX); trap 'rm -rf "$T"' EXIT; bad=0
printf '#!/bin/bash\necho flown >> "$T4_DIR/calls"\n' > "$T/fly"; chmod +x "$T/fly"
t() { local name=$1 quota=$2 cells=$3 home=$4 reader=$5 want=$6 calls=$7 pin=${8:-x}; mkdir -p "$T/$name/chains"
  for u in $(seq 1 "$home"); do echo > "$T/$name/chains/e4r_s$u.json"; done
  [ "$cells" = none ] || echo "{\"decisions_per_s\": {$cells}}" > "$T/$name/timing_kernel_gpu.json"
  o=$(T4_DIR="$T/$name" T4_FLY="$T/fly" T4_QUOTA="echo GPU 0h ${quota}h 30h" T4_READ="$reader" T4_TRIES=1 T4_POLL_S=0 T4_STAMP_TRIES=2 T4_STATUS="${9:+cat $T/$9}" bash scripts/t4_fly.sh e4r $pin 20 "${RES:-5}" 2>&1)
  got=$(cat "$T/$name/calls" 2>/dev/null)
  if echo "$o" | tail -n1 | grep -q "$want" && [ "$got" = "$calls" ]; then echo "ok $name"; else echo "BAD $name: [$got] $o"; bad=1; fi; }
four='"a": 40, "b": 40, "c": 40, "d": 25'                       # 5 x (3.33 + 0.1) = 17.2 h
t whole 30 "$four" 0 "echo yes" "READ ONCE" flown
t others_need_it 20 "$four" 0 "echo yes" "17.2 + 5 + 0.5 needed" ""
t rest_fits 10 "$four" 4 "echo yes" "READ ONCE" flown
mkdir -p "$T/other/chains"; echo "{\"decisions_per_s\": {$four}}" > "$T/other/timing_kernel_gpu.json"; export T4_RES_DIR="$T/other"
RES=e4r t other_job_waits 30 "$four" 0 "echo yes" "17.2 + 17.2 + 0.5 needed" ""
for u in 1 2 3 4 5; do echo > "$T/other/chains/e4r_s$u.json"; done
RES=e4r t other_job_home 18 "$four" 0 "echo yes" "READ ONCE" flown
RES=nosuch t other_unreadable 30 "$four" 0 "echo yes" "unreadable + 0.5" ""
t all_home 0 "$four" 5 "echo yes" "READ ONCE" ""
t too_dear 30 '"a": 40, "b": 40, "c": 40, "d": 10' 0 "echo yes" "is over 20" ""
t untimed 30 none 0 "echo yes" "no plan" ""
t timed_half_a_kernel 30 '"a": 40, "b": 40' 0 "echo yes" "no plan" ""
t reader_refuses 30 "$four" 0 false "not read" flown
echo '**STATUS: FROZEN 2026** ok' > "$T/yes"; printf '**STATUS: DRAFT**\nit flies once **STATUS: FROZEN**\n**STATUS: FROZEN later**\n' > "$T/no"
t stamped 30 "$four" 0 "echo yes" "READ ONCE" flown stamped yes
t not_stamped 30 "$four" 0 "echo yes" "was not stamped" "" stamped no
# the real door, at a pin whose page was a DRAFT (never HEAD: once the page is stamped this line would fly it), in a worktree of its own
T4_WT="$T/wt" bash scripts/t4_fly.sh l7r 0d247559367ca0729a7d214ec62426f0531b23f0 20 0 2>&1 | grep -q "STOP: .* is not FROZEN at" && echo "ok draft" || { echo "BAD draft"; bad=1; }
[ -d "$T/wt" ] && git worktree remove --force "$T/wt"
[ $bad = 0 ] && echo "ALL PASS"; exit $bad
