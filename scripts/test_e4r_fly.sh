#!/bin/bash
# Planted checks of e4r_fly.sh: no Kaggle, no learner.
set -u
cd "$(dirname "$0")/.."; T=$(mktemp -d /data/tmp/e4rfly.XXXX); trap 'rm -rf "$T"' EXIT; bad=0
cat > "$T/fly" <<'S'
#!/bin/bash
echo "$1" >> "$E4R_DIR/calls"; mkdir -p "$E4R_DIR/chains"
[ "$1" = timing ] && echo "{\"decisions_per_s\": {\"a\": 40, \"b\": 40, \"c\": 40, \"d\": $SPEED}}" > "$E4R_DIR/timing_kernel_gpu.json"
[ "$1" = chain ] && for u in 1 2 3 4 5; do echo > "$E4R_DIR/chains/e4r_s$u.json"; done; true
S
chmod +x "$T/fly"
t() { local name=$1 quota=$2 speed=$3 read=$4 want=$5 calls=$6; mkdir -p "$T/$name"
  o=$(E4R_DIR="$T/$name" E4R_FLY="$T/fly" E4R_QUOTA="echo GPU 0h ${quota}h 30h" SPEED=$speed E4R_READ="$read" E4R_TRIES=1 E4R_POLL_S=0 bash scripts/e4r_fly.sh x 2>&1)
  got=$(tr '\n' ' ' < "$T/$name/calls" 2>/dev/null)
  if echo "$o" | tail -n1 | grep -q "$want" && [ "$got" = "$calls" ]; then echo "ok $name"; else echo "BAD $name: [$got] $o"; bad=1; fi; }
t whole 30 25 "echo yes" "READ ONCE" "timing chain "
t no_quota 0.8 25 "echo yes" "STOP: 0.8 GPU-h left" ""
t too_slow 30 10 "echo yes" "is over 24" "timing "
t short_after_timing 12 25 "echo yes" "STOP: 12 GPU-h left" "timing "
t reader_refuses 30 25 "false" "STOP: not read" "timing chain "
E4R_DIR="$T/draft" bash scripts/e4r_fly.sh "$(git rev-parse HEAD)" 2>&1 | grep -q "STOP: the page is not FROZEN" && echo "ok draft" || { echo "BAD draft"; bad=1; }
[ $bad = 0 ] && echo "ALL PASS"; exit $bad
