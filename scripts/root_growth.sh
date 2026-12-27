#!/bin/bash
# S40/S50: name WHICH directories on / grew in the last 24 h, so a low-disk refusal says its cause.
#   root_growth.sh snap    — record `du` of the dirs we may read (every slot that runs)
#   root_growth.sh report  — one line: dirs grown >= 10 MB since the record nearest 24 h old (no write)
# `/` is shared with other tenants: this only READS. Records (<cache>.<epoch>.tsv) live on /data.
set -uo pipefail
C=${ROOT_DU_CACHE:-/data/jack-logs/root_du.tsv}; C=${C%.tsv}
DIRS=${ROOT_DU_DIRS:-"/home/opc/* /home/opc/.[!.]* /tmp /var/tmp"}
now=$(nice -n 19 ionice -c3 timeout 120 du -xs --block-size=1M $DIRS 2>/dev/null)
T=$(date +%s); base=
for f in "$C".[0-9]*.tsv; do      # oldest first; the base is the youngest record >= 24 h old, else the oldest
  e=${f%.tsv}; e=${e##*.}; [ -s "$f" ] || continue
  if [ -n "$base" ] && [ $((T-e)) -lt 86400 ]; then break; fi
  [ "${1:-report}" = snap ] && [ -n "$base" ] && rm -f "$base"   # older than the base: nothing needs it
  base=$f; since=$(date -u -d "@$e" +%m-%dT%H:%MZ)
done
case "${1:-report}" in
  snap) [ -n "$now" ] && printf '%s\n' "$now" > "$C.new" && mv "$C.new" "$C.$T.tsv" ;;
  report)
    [ -n "$base" ] || { echo "grew: no previous du"; exit 0; }
    grew=$(printf '%s\n' "$now" | awk -F'\t' 'NR==FNR{p[$2]=$1; next}
      {d=$1-p[$2]; if (d>=10) printf "%d\t%s +%d MB (now %d)\n", d, $2, d, $1}' "$base" - \
      | sort -rn | head -5 | cut -f2 | paste -sd, | sed 's/,/, /g')
    echo "grew since ${since}: ${grew:-nothing >= 10 MB of ours to read — look at /var, /usr, docker}" ;;
esac
