#!/bin/bash
# laptop_after.sh on planted jobs: CMD goes only after A has ended and B, if it started, has ended too.
set -u; cd "$(dirname "$0")"; T=$(mktemp -d); trap 'rm -rf "$T"' EXIT; bad=0
printf '#!/bin/bash\n[ -e "%s/$1.on" ]\n' "$T" > "$T/active"; chmod +x "$T/active"
go() { AFTER_POLL_S=0.2 AFTER_JOBS=$T AFTER_ACTIVE=$T/active timeout 20 bash laptop_after.sh a b "$1" -- touch "$T/went" >/dev/null; }
say() { if [ "$2" = "$3" ]; then echo "ok $1"; else echo "BAD $1"; bad=1; fi; }
went() { [ -e "$T/went" ] && echo yes || echo no; }
touch "$T/jack-a.on"; echo 0 > "$T/a.rc"; go 1 & sleep 1; say "A still runs (an old rc is there)" "$(went)" no
touch "$T/jack-b.on"; rm "$T/jack-a.on"; sleep 1; say "B runs" "$(went)" no
rm "$T/jack-b.on"; wait; say "both over" "$(went)" yes
rm "$T/went"; go 0; say "B never starts" "$(went)" yes
rm "$T/went"; go 1 & sleep 1; say "B may still start" "$(went)" no; touch "$T/jack-b.on"; sleep 1; rm "$T/jack-b.on"; wait; say "B came late" "$(went)" yes
exit $bad
