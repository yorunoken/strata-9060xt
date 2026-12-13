#!/usr/bin/env bash
# Round 34: confirm --mtp-window 8192 + STRATA_VERIFY_QDEDUP=1 (batch 33 winners, one draft-side and one verify-side)
# against controls: story suite at 25-28k depth, the short-context decode suite, and kldec (greedy, top-20 logprobs) for
# the output check (base vs base2 = the floor). A B A B.
cd "$(dirname "$0")"
M=$HOME/Documents/Strata/models/qwen4-35b-a3b
export REPS=1 VRAM_GUARD_MIB=512 RESERVE=${RESERVE:-2871} PROFILE=$M/expert-profile-trace.bin EXE=$PWD/../build-q4opt/strata.r22
export TRUNK=$M/trunk40-GSQ-IQ3_XXS.gguf PACK=$HOME/Documents/Strata/packs/qwen4-35b-a3b-gsq-iq3_xxs MTPDIR=$M/mtp-rt-gsq-native
export STRATA_VERIFY_DEVICE_HITS=1 STRATA_MMVQ_ROWS1_MAX=2048 STRATA_LFUSE=1 STRATA_ATTN_LANECELL=0 STRATA_FORCE_AVX2=1
export STRATA_HCD_EXACT=1 STRATA_HC_UPMIX=1 STRATA_DECODE_TIMING=1
B="--pcie-frac 0 --mtp-q4 all --adapt-every 2 --adapt-swaps 48 --spec 3 --spec-min-p 0.25"
for k in 1 2; do
  ./arm.sh n-base$k "story decode kldec" $B
  STRATA_VERIFY_QDEDUP=1 ./arm.sh n-combo$k "story decode kldec" $B --mtp-window 8192
done
python3 winsum.py runs/n-base1 runs/n-combo1 runs/n-base2 runs/n-combo2
for r in n-base1 n-combo1 n-base2 n-combo2; do
  printf '%-9s decode suite: ' $r; python3 -c "
import json
d=[json.loads(l) for l in open('runs/$r/requests.jsonl') if json.loads(l)['suite']=='decode' and '#' in json.loads(l)['name']]
print(' '.join(f\"{x['name']} {x['decode_tps']}\" for x in d), ' mean', round(sum(x['decode_tps'] for x in d)/len(d),1))"
done
printf 'floor base1 vs base2:   '; python3 kldec.py --cmp runs/n-base1/kldec.json runs/n-base2/kldec.json | tail -1
printf 'combo1 vs base1:        '; python3 kldec.py --cmp runs/n-base1/kldec.json runs/n-combo1/kldec.json | tail -1
printf 'combo2 vs base2:        '; python3 kldec.py --cmp runs/n-base2/kldec.json runs/n-combo2/kldec.json | tail -1
printf 'combo1 vs combo2:       '; python3 kldec.py --cmp runs/n-combo1/kldec.json runs/n-combo2/kldec.json | tail -1
