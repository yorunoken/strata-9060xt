#!/usr/bin/env bash
# A/B through the launcher, serialized, with the game watchdog of batch128.sh (2026-12-12, the rx9060-fast work).
# usage: ab.sh TAG 'ARM|SUITES|ENV...' ['ARM|SUITES|ENV...' ...]   one fresh engine per arm, in the order given; runs/TAG-ARM
# ENV is word-split NAME=VALUE pairs. Never stops anything it did not start: it refuses while another engine or a game runs.
set -u
here=$(cd "$(dirname "$0")" && pwd)
M=$HOME/Documents/Strata/models/qwen4-35b-a3b
tag=$1; shift
[ -e "$here/runs/GPU-HOLD" ] && { echo "GPU on hold (runs/GPU-HOLD): not started"; exit 75; }
if "$here/game.sh" || pgrep -x 'strata\..*|strata-host' > /dev/null; then echo "GPU busy (a game, an engine or another batch): not started"; exit 1; fi
for _ in $(seq 1 600); do ( set -C; echo "$$ ab.sh $tag" > "$here/runs/BENCH.lock" ) 2>/dev/null && break; sleep 2; done
grep -q "^$$ " "$here/runs/BENCH.lock" || { echo "the GPU lock stayed taken: not started"; exit 1; }
rm -f "$here/runs/$tag-GAME"
( while sleep 5; do
    "$here/game.sh" > "$here/runs/$tag-game.tmp" || continue
    mv "$here/runs/$tag-game.tmp" "$here/runs/$tag-GAME"
    for p in $(pgrep -f -- "$here/runs/$tag-"); do
      g=$(ps -o pgid= -p "$p" | tr -d ' '); [ -n "$g" ] && kill -TERM -- -"$g" 2>/dev/null
    done
  done ) &
wd=$!
trap 'kill $wd 2>/dev/null; rm -f "$here/runs/BENCH.lock"' EXIT
export VISION=${VISION:-1} VRAM_GUARD_MIB=${VRAM_GUARD_MIB:-300} STRATA_DECODE_TIMING=${STRATA_DECODE_TIMING:-1}
for spec in "$@"; do
  IFS='|' read -r arm suites envs <<< "$spec"
  [ -e "$here/runs/$tag-GAME" ] && { echo "$arm skipped: a game started"; continue; }
  cat "$M/trunk40-SWIFT-IQ3_XXS.gguf" > /dev/null
  echo "== $(date +%T) $tag-$arm: $suites $envs"
  env $envs "$here/launch-check.sh" "$tag-$arm" "$suites" > "$here/runs/$tag-$arm.out" 2>&1 || echo "$tag-$arm failed: $(tail -3 "$here/runs/$tag-$arm.out")"
  grep -E '^(peak|min)' "$here/runs/$tag-$arm.out" | tr '\n' ' '; echo
  python3 "$here/winsum.py" "$here/runs/$tag-$arm"
done
echo "== $(date +%T) done"
