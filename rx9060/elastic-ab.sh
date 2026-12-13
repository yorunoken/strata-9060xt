#!/usr/bin/env bash
# strata.rx29 (launcher) against strata.rx30c with --vram-elastic: A B B A, the same reserve, waits for a running codex exec first
cd "$(dirname "$0")/.."; while pgrep -f 'codex exec' >/dev/null; do sleep 5; done; sleep 5
export RESERVE=2850 VISION=0 REPS=2 SBENCH_EXCLUSIVE=1; n=0
for a in old el el old; do n=$((n+1))
  if [ $a = el ]; then export EXE=$PWD/build-q4opt/strata.rx30c EXTRA=--vram-elastic; else export EXE=$PWD/build-q4opt/strata.rx29 EXTRA=; fi
  REPS=2 rx9060/launch-check.sh elab-$n-$a "decode" ; REPS=1 rx9060/launch-check.sh elab-$n-$a-long "story cold43 turns"
  grep -a -o 'CUDA0 expert cache[^;]*\|[0-9]* expert slots[^;]*' rx9060/runs/elab-$n-$a/engine.log | head -1
done
