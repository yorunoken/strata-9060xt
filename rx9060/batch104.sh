#!/usr/bin/env bash
# Round 104 (2026-12-10 morning): which clocks the card holds during decode. The hc bench (Codex's gr_hc13_bench) reads the
# up matrix at ~170 GB/s whether its weights are cold or warm in the cache; the card idles at memory clock 772 MHz (top
# 1258) and fabric clock 1448 MHz (top 2400). Launcher defaults (strata.nc4), storyn with 2 stories at 27k, with
# clksample.sh reading pp_dpm_* every ~20 ms (read only; nothing is set).
set -u
here=$(cd "$(dirname "$0")" && pwd)
M=$HOME/Documents/Strata/models/qwen4-35b-a3b
G="net.minecraft|minecraft/|org.prismlauncher.EntryPoint|steam_app|steamapps/common|SteamLaunch|DyingLight"
while [ -e "$here/runs/BENCH.lock" ] || pgrep -f -i "$G" > /dev/null; do sleep 20; done
touch "$here/runs/BENCH.lock"; trap 'rm -f "$here/runs/BENCH.lock"; kill $smp 2>/dev/null' EXIT
mkdir -p "$here/runs/clk-dec"
"$here/clksample.sh" "$here/runs/clk-dec.samples" & smp=$!
export VISION=1 VRAM_GUARD_MIB=300 STRATA_DECODE_TIMING=1 STORY_N=2 STORY_MAX=400
rmdir "$here/runs/clk-dec"
"$here/launch-check.sh" clk-dec storyn
kill $smp
python3 - "$here/runs/clk-dec.samples" <<'PY'
import sys, collections
rows = [l.split() for l in open(sys.argv[1]) if len(l.split()) == 5]
busy = [r for r in rows if r[1].isdigit() and int(r[1]) >= 50]
print(f"{len(rows)} samples, {len(busy)} with the GPU >= 50% busy")
for i, name in ((2, "shader clock"), (3, "memory clock"), (4, "fabric clock")):
    c = collections.Counter(r[i] for r in busy)
    print(name + ":", ", ".join(f"{k} {100*v/len(busy):.0f}%" for k, v in c.most_common(6)))
PY
