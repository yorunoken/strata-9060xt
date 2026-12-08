#!/usr/bin/env bash
# One teacher-forced logits dump: klrun.sh EXE OUT.bin [extra engine args]   (env: STRATA_* switches; PREFILL, default 4096)
# The eval text's first 4096 tokens (runs/eval4096.tok), every 16th position, one GPU job at a time.
set -eu
here=$(cd "$(dirname "$0")" && pwd)
exe=$1; out=$2; shift 2
M=$HOME/Documents/Strata/models/qwen4-35b-a3b
PACK=$HOME/Documents/Strata/packs/qwen4-35b-a3b-ud-iq3_s
cd "$HOME/.local/share/strata/components/control/0.1.75.0"
"$exe" --pack "$PACK" --native "$M/trunk40-UD-IQ3_S.gguf" --native-dense-gguf "$M/trunk40-UD-IQ3_S.gguf" \
  --ple-gguf "$M/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf" --expert-profile "$M/expert-profile-40x256.bin" \
  --expert-cache auto --kv int8 --max-context 8192 --ple-io direct --vram-reserve-mib 2560 --mmap-experts \
  --prefill "${PREFILL:-4096}" --tokens-file "$here/runs/eval4096.tok" --spec 2 --max-new 1 --dump-logits "$out" --logits-stride 16 "$@" \
  > "${out%.bin}.log" 2>&1
grep -a -E 'prompt kernels|prefill:|tok/s' "${out%.bin}.log" | grep -v -E '^\s*$' | tail -4 | cut -c1-220
