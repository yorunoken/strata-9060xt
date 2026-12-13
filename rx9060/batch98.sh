#!/usr/bin/env bash
# Round 98 (2026-12-10): the DFlash2 draft round's stages on this card (STRATA_DF2_PROFILE=1: an event after each stage, no graph) on the
# Qwen4 parity case, 200 rounds; then the same with STRATA_DF2_HEAD_IL=0 and with STRATA_DF2_FORK=1 (graph timing printed by the tool).
set -u
here=$(cd "$(dirname "$0")" && pwd)
while [ -e "$here/runs/BENCH.lock" ] || pgrep -f "batch9[567].sh" > /dev/null; do sleep 20; done
while pgrep -f -i "net.minecraft|minecraft/|org.prismlauncher.EntryPoint|steam_app|DyingLight" > /dev/null; do sleep 30; done   # the user's games come first
touch "$here/runs/BENCH.lock"; trap 'rm -f "$here/runs/BENCH.lock"' EXIT
P=$HOME/Documents/Strata/packs/qwen4-35b-a3b-dflash2/dflash2-q8.pack
C=$here/runs/df2-case/q4case.bin
X=$here/../build-q4opt/dflash2_parity
mkdir -p "$here/runs/df2-stages"
STRATA_DF2_PROFILE=1 "$X" "$P" "$C" 200 > "$here/runs/df2-stages/profile.txt" 2>&1
"$X" "$P" "$C" 200 > "$here/runs/df2-stages/graph.txt" 2>&1
STRATA_DF2_FORK=1 "$X" "$P" "$C" 200 > "$here/runs/df2-stages/fork.txt" 2>&1
for s in head attn mlp qkvo ctx; do STRATA_DF2_SKIP=$s "$X" "$P" "$C" 200 > "$here/runs/df2-stages/skip-$s.txt" 2>&1; done
grep -h -i "profile\|ms a round\|round" "$here/runs/df2-stages/"*.txt | cut -c1-600
