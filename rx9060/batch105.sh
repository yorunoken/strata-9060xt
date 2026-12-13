#!/usr/bin/env bash
# Round 105 (2026-12-10 morning): STRATA_WAVE_PAD=1 (one idle block more in the hc up and the generic matrix-vector launches:
# on gfx1200 some grid shapes read far below the card's rate, e.g. a cold 2.2 MB read over 256 / 512 blocks of 4 waves 13.3 /
# 17.4 us vs 8.9 / 8.3 with one block more). Outputs the same bit for bit (the extra blocks load and write nothing; the hc up
# checked byte for byte in gr_hc13_bench, T 1-4). Binary build-q4opt/strata.pad (rx9060.9 = strata.nc4 + the switch), the
# launcher's defaults otherwise (STRATA_ATTN_NC=4). A B A B: A WAVE_PAD=0, B WAVE_PAD=1; kldec + storyn (6 x 400 at 27k).
set -u
here=$(cd "$(dirname "$0")" && pwd)
M=$HOME/Documents/Strata/models/qwen4-35b-a3b
G="net.minecraft|minecraft/|org.prismlauncher.EntryPoint|steam_app|steamapps/common|SteamLaunch|DyingLight"
while [ -e "$here/runs/BENCH.lock" ] || pgrep -f -i "$G" > /dev/null; do sleep 20; done
touch "$here/runs/BENCH.lock"; trap 'rm -f "$here/runs/BENCH.lock"' EXIT
export VISION=1 VRAM_GUARD_MIB=300 STRATA_DECODE_TIMING=1 STORY_N=6 STORY_MAX=400 EXE=$here/../build-q4opt/strata.pad
arm() { local n=$1; shift; while pgrep -f -i "$G" > /dev/null; do sleep 30; done; cat "$M/trunk40-GSQ-IQ3_XXS.gguf" > /dev/null; env "$@" "$here/launch-check.sh" "$n" "kldec storyn" > "$here/runs/$n.out" 2>&1; }
for r in 1 2; do
    arm wp-off$r STRATA_WAVE_PAD=0
    arm wp-on$r STRATA_WAVE_PAD=1
done
k() { find "$here/runs/$1" -name kldec.json | head -1; }
for p in "off1 off2" "on1 on2" "off1 on1" "off2 on2"; do
    set -- $p; echo "== kldec $1 vs $2"; python3 "$here/kldec.py" --cmp "$(k wp-$1)" "$(k wp-$2)"
done
python3 "$here/g1sum.py" "$here/runs" wp off on
python3 - "$here/runs" <<'PY'
import re, sys
R = re.compile(r"decode timing: (\d+) windows, avg T ([\d.]+), ([\d.]+) tokens/window, ([\d.]+) ms/window = .*?verify ([\d.]+) .*?draft ([\d.]+)")
for arm in ("off1", "on1", "off2", "on2"):
    L = [m for m in (R.search(l) for l in open(f"{sys.argv[1]}/wp-{arm}/engine.log") if "decode timing" in l) if m][-6:]
    w = sum(int(m.group(1)) for m in L); f = lambda i: sum(int(m.group(1)) * float(m.group(i)) for m in L) / w
    print(f"{arm:5} stories: {w} windows  tok/win {f(3):.3f}  ms/win {f(4):.2f}  verify {f(5):.2f}  draft {f(6):.2f}")
PY
