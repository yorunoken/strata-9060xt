#!/usr/bin/env bash
# The GPU batches written while the GPU was busy (2026-12-09), one after the other: hostreg_probe, 87 (STRATA_PROMPT_AHEAD under memory
# pressure, ~15 min, a 6 GB RAM hog per arm) then 88 (--lookup-chain-min, ~25 min). Needs qwen4 stopped and the GPU free.
# Output: runs/batch87.out, runs/batch88.out.
set -u
here=$(cd "$(dirname "$0")" && pwd)
if pgrep -x 'strata\..+' > /dev/null; then
  echo "a strata engine is running (qwen4?): stop it first"; pgrep -a -x 'strata\..+' | cut -c1-120; exit 1
fi
# hostreg_probe (one second): can the K/V host copy be pinned in pieces? (pin-as-it-grows; NOTES.md)
{ echo "== launcher env (HSA_USERPTR_FOR_PAGED_MEM=0)"; HSA_USERPTR_FOR_PAGED_MEM=0 "$here/hostreg_probe";
  echo "== ROCm default"; "$here/hostreg_probe"; } > "$here/runs/hostreg.out" 2>&1; echo "hostreg probe done: runs/hostreg.out"
"$here/batch87.sh" > "$here/runs/batch87.out" 2>&1; echo "batch 87 done (exit $?)"
"$here/batch88.sh" > "$here/runs/batch88.out" 2>&1; echo "batch 88 done (exit $?)"
