#!/usr/bin/env bash
# Run one cold arm through the user's launcher, or measure the drive with 'ssd'.
# E.g. bash rx9060/batch71.sh c71-a1 cold43
#      STRATA_COLD_AHEAD=1 bash rx9060/batch71.sh c75-b1 "cold43 cold16"
set -eu
here=$(cd "$(dirname "$0")" && pwd)
lock=$here/runs/BENCH.lock
mkdir -p "$here/runs"
idle() { ! pgrep -a strata && ! ss -H -ltn '( sport = :8080 or sport = :8098 )' | grep -q .; }
idle && (set -C; echo "cold71 $$" > "$lock") || { echo "engine, port or bench lock busy" >&2; exit 75; }
trap 'rm -f -- "$lock"' EXIT
trap 'exit 130' INT
trap 'exit 143' TERM HUP
idle || exit 75
m=$HOME/Documents/Strata/models/qwen4-35b-a3b
trunk=$m/trunk40-GSQABL-IQ3_XXS.gguf
pack=$HOME/Documents/Strata/packs/qwen4-35b-a3b-gsqabl-iq3_xxs
if [[ $1 == ssd ]]; then
    dd if="$trunk" of=/dev/null iflag=direct bs=16M count=768
    exit
fi
name=$1 suites=$2
shift 2
out=$here/runs/$name
mkdir "$out"
fincore -b -o RES,SIZE,FILE "$trunk" "$pack/dense.bin" > "$out/cache-before.txt"
python3 - "$trunk" "$pack" "$m/mtp-rt-gsq-native" "$m/mmproj-BF16.gguf" "$m/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf" <<'PY'
import os, sys
from pathlib import Path
for arg in map(Path, sys.argv[1:]):
    for p in arg.rglob("*") if arg.is_dir() else [arg]:
        if p.is_file():
            with p.open("rb") as f:
                os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
PY
fincore -b -o RES,SIZE,FILE "$trunk" "$pack/dense.bin" > "$out/cache-dropped.txt"
awk '/MemAvailable|SwapFree/' /proc/meminfo > "$out/host-before.txt"
export PORT=8098 EXE=${EXE:-$here/../build-q4opt/strata.cold} VISION=1 WARM=0 RESERVE=${RESERVE:-2600}
export STRATA_PREFILL_TIMING=1 STRATA_COLD_CHUNKS=1 STRATA_TRACE=1 STRATA_IO_PREFETCH=0
export STRATA_DUMP_FIRST_LOGITS=$out/logits DEEP=110000 VRAM_GUARD_MIB=300
export READY_POLL_S=0.1
export EXTRA="--conversation-spill-dir $out/spill $*" SBENCH_EXCLUSIVE=1
idle || exit 75
"$here/launch-check.sh" "$name" "$suites"
[[ ! -e "$out/TRIP" && -s "$out/requests.jsonl" ]]
[[ -z $(ss -H -ltn 'sport = :8098') ]]
