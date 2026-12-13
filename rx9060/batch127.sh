#!/usr/bin/env bash
# Round 127 (2026-12-12; user: "try it anyways to see what happens"): Betelgeuse's 195 t/s copy prompt on this card, the MTP
# launcher against DFlash2. Their drafter is the RadixArk one of batch 94 (all 22 norm tensors identical), stored as MXFP4, so
# DF2_PACK is our Q8_0 pack of it. Arms: mtp, d0 (windows always 8 wide, as their --spec-draft-p-min 0), d35 (batch 94's
# best), order A B C C B A, ISTA IQ3_XXS as theirs. Suites: betel (raw copy prompt + their two short chats), think
# (3 x 1500 tokens, default sampling), edit (whole files, 1000 tokens). ~15 min of GPU. SMOKE=NAME: one short d0 arm.
# FAIR=1: only d35r (d35 with DF2_RESERVE_MIB=100: the launcher's 700 left ~800 MiB of VRAM unused, ~800 slots fewer than
# the MTP) around a third mtp arm.
# The raw prompts need POST /completion, which the server keeps for hy4-flash: a copy under runs/ with that check lifted.
set -u
here=$(cd "$(dirname "$0")" && pwd)
M=$HOME/Documents/Strata/models/qwen4-35b-a3b
G="net.minecraft|minecraft/|org.prismlauncher.EntryPoint|steam_app|steamapps/common|SteamLaunch|DyingLight"
if [ -e "$here/runs/BENCH.lock" ] || pgrep -f -i "$G" > /dev/null || pgrep -x 'strata.*' > /dev/null; then echo "GPU busy (a game, an engine or another batch): not started"; exit 1; fi
touch "$here/runs/BENCH.lock"
( while sleep 5; do   # a game starts: end our own arm at once
    pgrep -f -i "$G" > /dev/null || continue
    touch "$here/runs/b127-GAME"
    for p in $(pgrep -f -- "$here/runs/b127-"); do
      g=$(ps -o pgid= -p "$p" | tr -d ' '); [ -n "$g" ] && kill -TERM -- -"$g" 2>/dev/null
    done
  done ) &
wd=$!
trap 'kill $wd 2>/dev/null; rm -f "$here/runs/BENCH.lock"' EXIT
rm -f "$here/runs/b127-GAME"
src=$HOME/.local/share/strata-rx9060/control-0.1.75.0; ctl=$here/runs/b127-ctrl
rm -rf "$ctl"; mkdir -p "$ctl"; for f in "$src"/*; do [ "$(basename "$f")" = serve ] || ln -s "$f" "$ctl/"; done; cp -r "$src/serve" "$ctl/"
python3 - "$ctl/serve/server.py" <<'PY'
import sys
p = sys.argv[1]; s = open(p).read()
for a, b in (('if svc.model_arch != "hy4-flash":', 'if False:'),
             ('if not getattr(engine, "info", {}).get("hy4_flash_raw_completion"):', 'if False:'),
             ('sampling = {"temperature": 0, "seed": seed, "_hy4_flash_raw": (reuse, ignore)}', 'sampling = {"temperature": 0, "seed": seed}')):
    assert s.count(a) == 1, a
    s = s.replace(a, b)
open(p, "w").write(s)
PY
export CTRL=$ctl EXTRA=--ista VISION=0 VRAM_GUARD_MIB=300 STRATA_DECODE_TIMING=1 REPS=1 EDIT_MAX=1000
arm() {
  local n=$1 s=$2; shift 2
  [ -e "$here/runs/b127-GAME" ] && { echo "$n skipped: a game started"; return; }
  cat "$M/trunk40-GSQ-IQ3_XXS.gguf" > /dev/null
  echo "== $(date +%T) b127-$n"
  env "$@" "$here/launch-check.sh" "b127-$n" "$s" > "$here/runs/b127-$n.out" 2>&1 || echo "b127-$n failed: $(tail -3 "$here/runs/b127-$n.out")"
}
if [ -n "${SMOKE:-}" ]; then arm "$SMOKE" betel DRAFTER=dflash2 DF2_CONF=0; cat "$here/runs/b127-$SMOKE.out"; exit; fi
S="betel think edit"
if [ -n "${FAIR:-}" ]; then
arm d35r1 "$S" DRAFTER=dflash2 DF2_CONF=0.35 DF2_RESERVE_MIB=100
arm mtp3 "$S" X=1
arm d35r2 "$S" DRAFTER=dflash2 DF2_CONF=0.35 DF2_RESERVE_MIB=100
else
arm mtp1 "$S" X=1
arm d01 "$S" DRAFTER=dflash2 DF2_CONF=0
arm d351 "$S" DRAFTER=dflash2 DF2_CONF=0.35
arm d352 "$S" DRAFTER=dflash2 DF2_CONF=0.35
arm d02 "$S" DRAFTER=dflash2 DF2_CONF=0
arm mtp2 "$S" X=1
fi
python3 - "$here/runs" <<'PY'
import json, os, statistics as st, sys
R = sys.argv[1]; K = ("copy", "rust", "mandela", "think", "edit")
print("decode t/s, median over requests (round 1 | 2 | 3)")
print(f"{'arm':5s} " + " ".join(f"{k:>24s}" for k in K))
for a in ("mtp", "d0", "d35", "d35r"):
    row = []
    for k in K:
        c = []
        for r in "123":
            f = os.path.join(R, f"b127-{a}{r}", "requests.jsonl")
            rq = [json.loads(l) for l in open(f)] if os.path.exists(f) else []
            v = [q["decode_tps"] for q in rq if "decode_tps" in q and q["name"] != "warmup" and (q["suite"] == k or q["name"].split("#")[0] == k)]
            c.append(f"{st.median(v):6.1f}" if v else "     -")
        row.append(" | ".join(c))
    print(f"{a:5s} " + " ".join(f"{x:>24s}" for x in row))
PY
echo "== $(date +%T) done"
