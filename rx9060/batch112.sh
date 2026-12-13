#!/usr/bin/env bash
# Round 112 (2026-12-10 ~10:20): read-rate microbench by grid shape, 2 MiB cold (32 copies, past the Infinity Cache).
# Build: /opt/rocm/bin/hipcc --offload-arch=gfx1200 -O3 -o runs/gridread gridread.hip   (GR_SHAPES="BxT,...")
set -u
L=/home/yorunoken/Applications/AI/strata-rx9060/rx9060/runs/BENCH.lock
G="net.minecraft|minecraft/|org.prismlauncher.EntryPoint|steam_app|steamapps/common|SteamLaunch|DyingLight"
pgrep -f -i "$G" > /dev/null && { echo "a game is running"; exit 3; }
[ -e "$L" ] && { echo "bench lock held"; exit 4; }
pgrep -x 'strata(\..+)?' > /dev/null && { echo "an engine is running"; exit 5; }
touch "$L"; trap 'rm -f "$L"' EXIT
GR_COPIES=32 GR_BYTES=2097152 GR_SHAPES="32x512,33x512,64x256,65x256,128x128,129x128,32x1024,33x1024,64x512,96x512,128x512" timeout 120 "$(dirname "$0")/runs/gridread"
