#!/usr/bin/env bash
# Round 82 (2026-12-08): STRATA_PARK_OVERSIZE_SPILL (build-q4opt/strata.spill).
# Suite `oversize`: a 43.6k-token chat, a side request, the chat's next turn. --conversation-cache-mib 512 makes the
# chat's ~726 MiB snapshot over budget (as a 150-240k chat is over the ~2.5-4.6 GiB auto budget in real use).
#   o-old   strata.topk (the launcher's binary), cap 512: expect "skip parking" and a full re-read of the chat
#   o-new   strata.spill + STRATA_PARK_OVERSIZE_SPILL=1, cap 512: expect the snapshot back from the SSD tier
#   o-ram   strata.spill, auto budget: the chat parks in RAM (reference for the turn's first-token logprobs)
# Then the decode suite on strata.spill with the switch on (no cap) as a smoke check. VISION=0 throughout.
set -u
here=$(cd "$(dirname "$0")" && pwd)
while [ -e "$here/runs/BENCH.lock" ] || pgrep -f "[n]inja|[c]make --build" > /dev/null || pgrep -x strata.topk > /dev/null; do sleep 15; done
touch "$here/runs/BENCH.lock"; trap 'rm -f "$here/runs/BENCH.lock"' EXIT
export VISION=0 VRAM_GUARD_MIB=300
B=$here/../build-q4opt
arm() { local n=$1 s=$2; shift 2; env "$@" "$here/launch-check.sh" "$n" "$s"; }
arm o-old "oversize" EXE=$B/strata.topk EXTRA="--conversation-cache-mib 512"
arm o-new "oversize" EXE=$B/strata.spill STRATA_PARK_OVERSIZE_SPILL=1 EXTRA="--conversation-cache-mib 512"
arm o-ram "oversize" EXE=$B/strata.spill
arm o-dec "smoke decode" EXE=$B/strata.spill STRATA_PARK_OVERSIZE_SPILL=1
for t in o-old o-new o-ram; do
    echo "== $t"; grep -h -E "skip parking|exceeds the RAM budget|spilled|back from the SSD|took .* back|parked|restored" "$here/runs/$t/engine.log" | cut -c1-220
done
printf "o-new vs o-ram first-token: "; python3 "$here/klsrv.py" --cmp "$here/runs/o-ram/oversize.json" "$here/runs/o-new/oversize.json"
