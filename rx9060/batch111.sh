#!/usr/bin/env bash
# Round 111 (2026-12-10 morning): smoke of the launcher's new defaults (EXE strata.pad4, STRATA_WAVE_PAD=1), no overrides:
# launch-check "smoke", and the engine process's binary and attention switches read from /proc while it serves.
set -u
here=$(cd "$(dirname "$0")" && pwd)
G="net.minecraft|minecraft/|org.prismlauncher.EntryPoint|steam_app|steamapps/common|SteamLaunch|DyingLight"
while [ -e "$here/runs/BENCH.lock" ] || pgrep -f -i "$G" > /dev/null; do sleep 20; done
touch "$here/runs/BENCH.lock"; trap 'rm -f "$here/runs/BENCH.lock"' EXIT
export VISION=1 VRAM_GUARD_MIB=300
( for _ in $(seq 150); do
    p=$(pgrep -f 'build-q4opt/strata\.pad4' | head -1)
    if [ -n "$p" ]; then echo "engine $p exe $(readlink "/proc/$p/exe")"; tr '\0' '\n' < "/proc/$p/environ" | grep -E '^STRATA_(ATTN_NC|ATTN_PRE75|WAVE_PAD)='; break; fi
    sleep 2; done ) > "$here/runs/smoke-pad4.env" 2>&1 &
"$here/launch-check.sh" smoke-pad4 smoke
e=$?
wait
cat "$here/runs/smoke-pad4.env"
exit $e
