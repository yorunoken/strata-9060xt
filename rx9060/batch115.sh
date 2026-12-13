#!/usr/bin/env bash
# Round 115 (2026-12-10 afternoon): A = the launcher now (EXE strata.pad4, rx9060.12), B = strata.pad6 (rx9060.14: STRATA_WAVE_PAD
# also pads the drafter hc up, the drafter's 512-thread MoE gate-up, every BF16 mmvf window size and the one-token BF16 kernel;
# batch 114's trace kept these and dropped the 256-thread MoE and attention pads).
# Both with the launcher's switches (PRE75=1, STRATA_ATTN_NC=4, STRATA_WAVE_PAD=1).
# A B A B through the launcher: think (chat as the user runs it: thinking on, ~1500-token replies, REPS=2), storyn (27k,
# 6 x 400), kldec. STRATA_DECODE_TIMING for ms a window.
set -u
here=$(cd "$(dirname "$0")" && pwd)
M=$HOME/Documents/Strata/models/qwen4-35b-a3b
G="net.minecraft|minecraft/|org.prismlauncher.EntryPoint|steam_app|steamapps/common|SteamLaunch|DyingLight"
while [ -e "$here/runs/BENCH.lock" ] || pgrep -f -i "$G" > /dev/null; do sleep 20; done
touch "$here/runs/BENCH.lock"; trap 'rm -f "$here/runs/BENCH.lock"' EXIT
export VISION=1 VRAM_GUARD_MIB=300 STRATA_DECODE_TIMING=1 STORY_N=6 STORY_MAX=400 REPS=2
arm() { local n=$1; shift; while pgrep -f -i "$G" > /dev/null; do sleep 30; done; cat "$M/trunk40-GSQ-IQ3_XXS.gguf" > /dev/null; env "$@" "$here/launch-check.sh" "$n" "think storyn kldec" > "$here/runs/$n.out" 2>&1; }
for r in 1 2; do
    arm p5-before$r EXE="$here/../build-q4opt/strata.pad4"
    arm p5-after$r EXE="$here/../build-q4opt/strata.pad6"
done
k() { find "$here/runs/$1" -name kldec.json | head -1; }
for p in "before1 before2" "after1 after2" "before1 after1" "before2 after2"; do
    set -- $p; echo "== kldec $1 vs $2"; python3 "$here/kldec.py" --cmp "$(k p5-$1)" "$(k p5-$2)"
done
python3 "$here/g1sum.py" "$here/runs" p5 before after
python3 - "$here/runs" <<'PY'
import re, sys
R = re.compile(r"decode timing: (\d+) windows, avg T ([\d.]+), ([\d.]+) tokens/window, ([\d.]+) ms/window = .*?verify ([\d.]+) .*?draft ([\d.]+)")
for arm in ("before1", "after1", "before2", "after2"):
    L = [m for m in (R.search(l) for l in open(f"{sys.argv[1]}/p5-{arm}/engine.log") if "decode timing" in l) if m]
    for name, part in (("think", L[:-19]), ("stories", L[-18:-12])):   # think replies, story prefix, 6 stories, 12 kldec
        w = sum(int(m.group(1)) for m in part)
        if not w: continue
        f = lambda i: sum(int(m.group(1)) * float(m.group(i)) for m in part) / w
        print(f"{arm:8} {name:7}: {len(part):2} requests {w:5} windows  tok/win {f(3):.3f}  ms/win {f(4):.2f}  verify {f(5):.2f}  draft {f(6):.2f}")
PY
