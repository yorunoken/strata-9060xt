#!/usr/bin/env bash
# exit 0 when a game runs (its pid and name on stdout).  The names live here only: a command line that spells them out matches
# itself (2026-12-12: a heredoc did, and the watchdog stopped a benchmark for a game that was not there)
for p in $(pgrep -f -i 'net.minecraft|minecraft/|org.prismlauncher.EntryPoint|steam_app|steamapps/common|SteamLaunch|DyingLight'); do
  c=$(cat /proc/$p/comm 2>/dev/null) || continue
  case $c in bash|sh|zsh|fish|pgrep|grep|rg|sed|python3|codex|claude|node) continue;; esac
  echo "$p $c"; exit 0
done
exit 1
