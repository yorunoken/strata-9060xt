#!/usr/bin/env bash
# Round 113 (2026-12-10 ~13:00): which grid shapes stall? batch 112's microbench (gridread) on more shapes: 1,024 / 2,048 /
# 3,072 / 4,096 / 6,144 waves in 4-, 8-, 16- and 32-wave blocks, and the padded shapes the next pads would launch
# (2,056, 2,064, 1,152, 2,176, 2,304 waves). Two sizes: 2 MiB x 32 copies and 16 MiB x 4 copies (both past the 32 MB cache).
set -u
L=/home/yorunoken/Applications/AI/strata-rx9060/rx9060/runs/BENCH.lock
G="net.minecraft|minecraft/|org.prismlauncher.EntryPoint|steam_app|steamapps/common|SteamLaunch|DyingLight"
pgrep -f -i "$G" > /dev/null && { echo "a game is running"; exit 3; }
[ -e "$L" ] && { echo "bench lock held"; exit 4; }
pgrep -x 'strata(\..+)?' > /dev/null && { echo "an engine is running"; exit 5; }
touch "$L"; trap 'rm -f "$L"' EXIT
S="128x256,256x128,64x512,256x256,512x128,64x1024,128x512,129x512,257x256,144x256,272x256,144x512,192x512,384x256,256x512,512x256,768x256,96x512"
for cfg in "32 2097152" "4 16777216"; do
  set -- $cfg
  GR_COPIES=$1 GR_BYTES=$2 GR_SHAPES="$S" timeout 120 "$(dirname "$0")/runs/gridread"
done
