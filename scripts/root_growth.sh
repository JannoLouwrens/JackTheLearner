#!/bin/bash
# S40: name WHICH directories on / grew, so a low-disk refusal says its cause.
#   root_growth.sh snap    — record `du` of the dirs we may read (every slot that runs)
#   root_growth.sh report  — one line: dirs grown >= 10 MB since that record (no write)
# `/` is shared with other tenants: this only READS. Cache lives on /data.
set -uo pipefail
CACHE=${ROOT_DU_CACHE:-/data/jack-logs/root_du.tsv}
DIRS=${ROOT_DU_DIRS:-"/home/opc/* /home/opc/.[!.]* /tmp /var/tmp"}
now=$(nice -n 19 ionice -c3 timeout 120 du -xs --block-size=1M $DIRS 2>/dev/null)
case "${1:-report}" in
  snap) printf '%s\n' "$now" > "$CACHE.new" && mv "$CACHE.new" "$CACHE" ;;
  report)
    [ -s "$CACHE" ] || { echo "grew: no previous du"; exit 0; }
    since=$(date -u -d "@$(stat -c %Y "$CACHE")" +%m-%dT%H:%MZ)
    grew=$(printf '%s\n' "$now" | awk -F'\t' 'NR==FNR{p[$2]=$1; next}
      {d=$1-p[$2]; if (d>=10) printf "%d\t%s +%d MB (now %d)\n", d, $2, d, $1}' "$CACHE" - \
      | sort -rn | head -5 | cut -f2 | paste -sd, | sed 's/,/, /g')
    echo "grew since ${since}: ${grew:-nothing >= 10 MB of ours to read — look at /var, /usr, docker}" ;;
esac
