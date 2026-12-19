#!/usr/bin/env bash
# Round 128 (2026-12-12; user: "Yes, try it"): incoai's long-context fine-tune of the RadixArk DFlash2 drafter (2026-12-08, rev
# c5a9152) against RadixArk's and the MTP launcher, on long chats. Arms mtp / radix / inco, A B C C B A; DFlash2 at conf 0.35
# with DF2_RESERVE_MIB=100 (batch 127); Swift IQ3_XXS, pictures on. At 27k and 105k tokens: storyn (4 x 500) and codeq (4 x 900),
# thinking on, the server's sampling. ~18 min of GPU. SMOKE=NAME: one inco arm at 105k, two stories (VRAM check).
set -u
here=$(cd "$(dirname "$0")" && pwd)
M=$HOME/Documents/Strata/models/qwen4-35b-a3b
G="net.minecraft|minecraft/|org.prismlauncher.EntryPoint|steam_app|steamapps/common|SteamLaunch|DyingLight"
if [ -e "$here/runs/BENCH.lock" ] || pgrep -f -i "$G" > /dev/null || pgrep -x 'strata.*' > /dev/null; then echo "GPU busy (a game, an engine or another batch): not started"; exit 1; fi
touch "$here/runs/BENCH.lock"; rm -f "$here/runs/b128-GAME"
( while sleep 5; do   # a game starts: end our own arm at once
    pgrep -f -i "$G" > /dev/null || continue
    touch "$here/runs/b128-GAME"
    for p in $(pgrep -f -- "$here/runs/b128-"); do
      g=$(ps -o pgid= -p "$p" | tr -d ' '); [ -n "$g" ] && kill -TERM -- -"$g" 2>/dev/null
    done
  done ) &
wd=$!
trap 'kill $wd 2>/dev/null; rm -f "$here/runs/BENCH.lock"' EXIT
export EXTRA=--swift VISION=1 VRAM_GUARD_MIB=300 STRATA_DECODE_TIMING=1 STORY_N=4 STORY_MAX=500
R="DRAFTER=dflash2 DF2_CONF=0.35 DF2_RESERVE_MIB=100"
I="$R DF2_PACK=$HOME/Documents/Strata/packs/qwen4-35b-a3b-dflash2-incoai/dflash2-q8.pack"
arm() {   # NAME SUITES ENV...: one engine per depth, so each depth starts from a fresh expert cache
  local n=$1 s=$2 c; shift 2
  for c in ${DEPTHS:-27000 105000}; do
    [ -e "$here/runs/b128-GAME" ] && { echo "$n skipped: a game started"; return; }
    cat "$M/trunk40-SWIFT-IQ3_XXS.gguf" > /dev/null
    echo "== $(date +%T) b128-$n-$c"
    env STORY_CTX=$c "$@" "$here/launch-check.sh" "b128-$n-$c" "$s" > "$here/runs/b128-$n-$c.out" 2>&1 || echo "b128-$n-$c failed: $(tail -3 "$here/runs/b128-$n-$c.out")"
  done
}
if [ -n "${SMOKE:-}" ]; then DEPTHS=105000 STORY_N=2 arm "$SMOKE" "storyn vision" $I; cat "$here/runs/b128-$SMOKE-105000.out"; exit; fi
S="storyn codeq"
arm mtp1 "$S" X=1; arm radix1 "$S" $R; arm inco1 "$S" $I
arm inco2 "$S" $I; arm radix2 "$S" $R; arm mtp2 "$S" X=1
python3 - "$here/runs" <<'PY'
import json, os, re, sys
R = sys.argv[1]
T = re.compile(r"decode timing: (\d+) windows, avg T ([\d.]+), ([\d.]+) tokens/window, ([\d.]+) ms/window.*? draft ([\d.]+)")
print("pooled decode t/s (round 1 | round 2); engine: tokens a window, ms a window, draft ms (windows >= 50, both rounds)")
for c in ("27000", "105000"):
    for a in ("mtp", "radix", "inco"):
        cells, w = [], []
        for k in ("story", "codeq"):
            v = []
            for r in "12":
                f = f"{R}/b128-{a}{r}-{c}/requests.jsonl"
                q = [x for x in map(json.loads, open(f)) if x["suite"] == k and x["name"] != "prefix" and "gen_ms" in x] if os.path.exists(f) else []
                v.append(1000 * sum(x["gen"] for x in q) / sum(x["gen_ms"] for x in q) if q else 0)
            cells.append(f"{k} {v[0]:6.1f} | {v[1]:6.1f}")
        for r in "12":
            f = f"{R}/b128-{a}{r}-{c}/engine.log"
            w += [tuple(map(float, m.groups())) for m in T.finditer(open(f, errors="replace").read()) if float(m.group(1)) >= 50] if os.path.exists(f) else []
        n = sum(x[0] for x in w) or 1
        print(f"{c:>6} {a:6} {cells[0]}   {cells[1]}   {sum(x[0]*x[2] for x in w)/n:5.2f} tok/win {sum(x[0]*x[3] for x in w)/n:6.2f} ms draft {sum(x[0]*x[4] for x in w)/n:5.2f}")
PY
echo "== $(date +%T) done"
