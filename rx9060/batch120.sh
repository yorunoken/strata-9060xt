#!/usr/bin/env bash
# Round 120 (2026-12-10 evening): EXE strata.rx16 (kForkRev rx9060.16) with its two new opt-in switches, one binary for all arms:
#   off  = the launcher's switches only (the default path: as strata.rx15)
#   v13  = + STRATA_GR_V13=1 (the hc up with early loads and transposed sums: bitwise, batch 118)
#   fold = + STRATA_GR_V13=1 STRATA_GDN_FOLD=1 (the decode commit's GDN recurrence run by the next window: bitwise, batch 119)
# off v13 fold, then fold v13 off, through the launcher: think (chat as the user runs it, REPS=2), storyn (27k, 6 x 400), kldec.
set -u
here=$(cd "$(dirname "$0")" && pwd)
M=$HOME/Documents/Strata/models/qwen4-35b-a3b
G="net.minecraft|minecraft/|org.prismlauncher.EntryPoint|steam_app|steamapps/common|SteamLaunch|DyingLight"
while [ -e "$here/runs/BENCH.lock" ] || pgrep -f -i "$G" > /dev/null; do sleep 20; done
touch "$here/runs/BENCH.lock"; trap 'rm -f "$here/runs/BENCH.lock"' EXIT
export VISION=1 VRAM_GUARD_MIB=300 STRATA_DECODE_TIMING=1 STORY_N=6 STORY_MAX=400 REPS=2
EXE="$here/../build-q4opt/strata.rx16"
arm() { local n=$1; shift; while pgrep -f -i "$G" > /dev/null; do sleep 30; done; cat "$M/trunk40-GSQ-IQ3_XXS.gguf" > /dev/null; env EXE="$EXE" "$@" "$here/launch-check.sh" "$n" "think storyn kldec" > "$here/runs/$n.out" 2>&1; }
arm q0-off1
arm q0-v131 STRATA_GR_V13=1
arm q0-fold1 STRATA_GR_V13=1 STRATA_GDN_FOLD=1
arm q0-fold2 STRATA_GR_V13=1 STRATA_GDN_FOLD=1
arm q0-v132 STRATA_GR_V13=1
arm q0-off2
k() { find "$here/runs/$1" -name kldec.json | head -1; }
for p in "off1 off2" "off1 v131" "off2 v132" "off1 fold1" "off2 fold2"; do
    set -- $p; echo "== kldec $1 vs $2"; python3 "$here/kldec.py" --cmp "$(k q0-$1)" "$(k q0-$2)"
done
grep -h 'STRATA_GR_V13\|STRATA_GDN_FOLD' "$here"/runs/q0-*/engine.log | sort | uniq -c
python3 "$here/g1sum.py" "$here/runs" q0 off v13 fold
python3 - "$here/runs" <<'PY'
import re, sys
R = re.compile(r"decode timing: (\d+) windows, avg T ([\d.]+), ([\d.]+) tokens/window, ([\d.]+) ms/window = .*?verify ([\d.]+) .*?draft ([\d.]+)")
for arm in ("off1", "v131", "fold1", "fold2", "v132", "off2"):
    L = [m for m in (R.search(l) for l in open(f"{sys.argv[1]}/q0-{arm}/engine.log") if "decode timing" in l) if m]
    for name, part in (("think", L[:-19]), ("stories", L[-18:-12])):   # think replies, story prefix, 6 stories, 12 kldec
        w = sum(int(m.group(1)) for m in part)
        if not w: continue
        f = lambda i: sum(int(m.group(1)) * float(m.group(i)) for m in part) / w
        print(f"{arm:6} {name:7}: {len(part):2} requests {w:5} windows  tok/win {f(3):.3f}  ms/win {f(4):.2f}  verify {f(5):.2f}  draft {f(6):.2f}")
PY
