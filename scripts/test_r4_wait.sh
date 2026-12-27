#!/usr/bin/env bash
# Planted test for r4_wait.sh: ten whole 1M units are read; ten that stopped at 500k are not; nine are waited for; round 4's own 17 units still read at 500k.
set -u
M=$(cd "$(dirname "$0")/.." && pwd); fail=0
go() { # name units prefix decisions mode wanted
  local d; d=$(mktemp -d /data/tmp/r4wt.XXXX)
  for i in $(seq 1 "$2"); do echo "{\"cells\":{\"a_$i\":{\"rc\":0,\"decisions\":$4}}}" > "$d/$3$i.json"; done
  out=$(R4_LOG=$d R4_CHAINS=$d R4_READ="echo readit" timeout 4 bash "$M/scripts/r4_wait.sh" $5 2>&1)
  [[ "$out" == *"$6"* ]] || { echo "FAIL $1: $out"; fail=1; }
  [ "$1" != nine ] || [[ "$out" != *READ* ]] || { echo "FAIL nine was read"; fail=1; }
  rm -r "${d:?}"
}
go whole 10 e41m_s 1000000 e41m "READ ONCE"
go half 10 e41m_s 500000 e41m "STOP: not whole"
go nine 9 e41m_s 1000000 e41m "waiting for 10"
go l7m 4 l7m_s 300000 l7m "READ ONCE"
go l7half 4 l7m_s 150000 l7m "STOP: not whole"
go r4 17 r4_s 500000 "" "READ ONCE"
[ $fail = 0 ] && echo PASS || echo FAIL; exit $fail
