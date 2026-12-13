#!/usr/bin/env bash
# Round 126 (2026-12-11 night): speed for the publish (replaces batch 124, stopped after its first arm: 15 GB in swap after
# batch 123's 17 engine starts, and stock's requests paused 0.3-3 s for the driver, against 0-0.3 s in batch 83).
# Four arms, A B C D D C B A, each on a fresh engine after the memory settles: stock v0.2.29 (stock-qwen4.sh), stock with
# HSA_USERPTR_FOR_PAGED_MEM=0 (upstream's documented workaround, AMD_HIP.md; the launcher sets it), the launcher as
# `qwen4` runs it, and the launcher with STRATA_PF_FUSED_IQD=0. Suites: cold 4k / 16k / 30k, decode (3 x 320 tokens,
# thinking off), think (3 x 1,500 tokens, thinking on, default sampling); REPS=1. Waits for batch 125 (AFTER=PID).
set -u
here=$(cd "$(dirname "$0")" && pwd)
while [ -n "${AFTER:-}" ] && kill -0 "$AFTER" 2>/dev/null; do sleep 15; done
G="net.minecraft|minecraft/|org.prismlauncher.EntryPoint|steam_app|steamapps/common|SteamLaunch|DyingLight"
while [ -e "$here/runs/BENCH.lock" ] || pgrep -f -i "$G" > /dev/null || pgrep -x 'strata.*' > /dev/null; do sleep 20; done
touch "$here/runs/BENCH.lock"
( while sleep 5; do
    pgrep -f -i "$G" > /dev/null || continue
    for p in $(pgrep -f -- "$here/runs/s126-"); do
      g=$(ps -o pgid= -p "$p" | tr -d ' '); [ -n "$g" ] && kill -TERM -- -"$g" 2>/dev/null && echo "$(date +%T) game: stopped group $g" >> "$here/runs/s126-watchdog.log"
    done
  done ) &
wd=$!
trap 'kill $wd 2>/dev/null; rm -f "$here/runs/BENCH.lock"' EXIT
vm() { awk -v k="$1" '$1 == k {print $2}' /proc/vmstat; }
settle() {   # up to 1 min: until 15 s pass with < 2,000 pages migrated and < 2,000 pages swapped in (with 12+ GB in
  # swap the desktop keeps paging in, so 4 min did not settle it on the first try; the mirrored order balances the drift)
  local m0 s0
  for _ in 1 2 3 4; do
    m0=$(vm pgmigrate_success); s0=$(vm pswpin); sleep 15
    [ $(( $(vm pgmigrate_success) - m0 )) -lt 2000 ] && [ $(( $(vm pswpin) - s0 )) -lt 2000 ] && break
  done
  echo "$(date +%T) last 15 s: $(( $(vm pgmigrate_success) - m0 )) pages migrated, $(( $(vm pswpin) - s0 )) swapped in"
}
export VISION=0 VRAM_GUARD_MIB=300 REPS=1
S="cold decode think"
arm() {
  local n=$1; shift
  while pgrep -f -i "$G" > /dev/null; do sleep 30; done
  settle
  echo "== $(date +%T) s126-$n  (swap used $(free -m | awk '/^Swap/ {print $3}') MiB, available $(free -m | awk '/^Mem/ {print $7}') MiB)"
  env "$@" "$here/launch-check.sh" "s126-$n" "$S" > "$here/runs/s126-$n.out" 2>&1 || echo "s126-$n failed: $(tail -2 "$here/runs/s126-$n.out")"
}
arm stock1 LAUNCHER="$here/stock-qwen4.sh"
arm stocku1 LAUNCHER="$here/stock-qwen4.sh" HSA_USERPTR_FOR_PAGED_MEM=0
arm ours1 X=1
arm noiqd1 STRATA_PF_FUSED_IQD=0
arm noiqd2 STRATA_PF_FUSED_IQD=0
arm ours2 X=1
arm stocku2 LAUNCHER="$here/stock-qwen4.sh" HSA_USERPTR_FOR_PAGED_MEM=0
arm stock2 LAUNCHER="$here/stock-qwen4.sh"
python3 - "$here/runs" <<'PY'
import json, os, statistics as st, sys
R = sys.argv[1]
print(f"{'arm':10s} {'cold 4k':>8s} {'16k':>6s} {'30k':>6s} | {'decode':>6s} {'prose':>6s} {'code':>6s} {'chat':>6s} | {'think':>6s} | {'paused s':>8s} {'migrated':>9s}")
for a in ("stock1", "stock2", "stocku1", "stocku2", "ours1", "ours2", "noiqd1", "noiqd2"):
    f = os.path.join(R, f"s126-{a}", "requests.jsonl")
    if not os.path.exists(f):
        print(a, "no requests"); continue
    rq = [json.loads(l) for l in open(f)]
    cold = {r["name"]: r.get("prefill_tps", 0) for r in rq if r["suite"] == "cold"}
    dec = {r["name"].split("#")[0]: r.get("decode_tps", 0) for r in rq if r["suite"] == "decode" and "#" in r["name"]}
    th = [r.get("decode_tps", 0) for r in rq if r["suite"] == "think" and "#" in r["name"]]
    ps = sum((r.get("pause_ms") or 0) for r in rq) / 1000
    mg = sum((r.get("pgmigrate_success") or 0) for r in rq)
    dm = st.mean(dec.values()) if dec else 0
    print(f"{a:10s} {cold.get('4096', 0):8.0f} {cold.get('16384', 0):6.0f} {cold.get('30000', 0):6.0f} | {dm:6.1f} "
          f"{dec.get('prose', 0):6.1f} {dec.get('code', 0):6.1f} {dec.get('chat', 0):6.1f} | {st.mean(th) if th else 0:6.1f} | {ps:8.1f} {mg:9d}")
PY
[ -s "$here/runs/s126-watchdog.log" ] && cat "$here/runs/s126-watchdog.log"
echo "== $(date +%T) done"
