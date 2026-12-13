#!/usr/bin/env bash
# Round 90 (2026-12-10): short prompt reads, the shape of the user's agent turns (sbench suite `turns`: a 60k chat, then
# tool results of 24-2000 tokens, 3 rounds). Real use the night before (275 requests): pieces <= 64 tokens read through
# 3-wide windows at ~5.3 ms a token, longer ones batched at ~420 ms + 0.55 ms a token. All arms on strata.pwin (rx9060.5 =
# strata.grow + STRATA_PROMPT_WINDOW_T, off by default):
#   base  launcher defaults
#   st6   STRATA_STAGER_THREADS=6 (the prompt stager's page-cache -> pinned copy threads; 3 by default on this CPU)
#   w8    STRATA_PROMPT_WINDOW_T=8 + --short-read 128 (pieces up to 128 tokens through 8-wide windows)
# A B C A B C, then one STRATA_TRACE=1 arm on the defaults for the phase split (lent / refilled slots, windows vs batched).
# Same chat in every arm (TURNS_TAG), so the arms' first-token logprobs compare (turns.json).
set -u
here=$(cd "$(dirname "$0")" && pwd)
M=$HOME/Documents/Strata/models/qwen4-35b-a3b
while [ -e "$here/runs/BENCH.lock" ] || pgrep -x cmake > /dev/null || pgrep -x ninja > /dev/null; do sleep 20; done
touch "$here/runs/BENCH.lock"; trap 'rm -f "$here/runs/BENCH.lock"' EXIT
export VISION=1 EXE=$here/../build-q4opt/strata.pwin VRAM_GUARD_MIB=300 TURNS_TAG=b90-turns REPS=3
arm() { local n=$1 s=$2; shift 2; cat "$M/trunk40-GSQ-IQ3_XXS.gguf" > /dev/null; env "$@" "$here/launch-check.sh" "$n" "$s"; }
for r in 1 2; do
  arm pt-base$r turns
  arm pt-st6$r turns STRATA_STAGER_THREADS=6
  arm pt-w8$r turns STRATA_PROMPT_WINDOW_T=8 "EXTRA=--short-read 128"
done
arm pt-trace turns STRATA_TRACE=1
python3 - "$here/runs" <<'EOF'
import json, statistics as st, sys, collections
runs = sys.argv[1]
arms = ["pt-base1", "pt-st61", "pt-w81", "pt-base2", "pt-st62", "pt-w82", "pt-trace"]
tab = collections.defaultdict(dict)
for a in arms:
    try:
        rows = [json.loads(l) for l in open(f"{runs}/{a}/requests.jsonl")]
    except FileNotFoundError:
        continue
    by = collections.defaultdict(list)
    for r in rows:
        if r["name"].startswith("t") and "prompt_ms" in r:
            by[int(r["name"][1:].split("#")[0])].append(r["prompt_ms"])
    for n, v in by.items():
        tab[n][a] = st.median(v)
    pre = [r for r in rows if r["name"] == "prefix"]
    if pre and "prompt_ms" in pre[0]:
        tab["prefix"][a] = pre[0]["prompt_ms"]
print("median prompt ms per tool-result size (3 rounds)")
print("size     " + " ".join(f"{a:>9}" for a in arms))
for n in sorted((k for k in tab if k != "prefix")) + ["prefix"]:
    print(f"{str(n):8} " + " ".join(f"{tab[n].get(a, float('nan')):9.0f}" for a in arms))
EOF
echo "== trace: windows vs batched reads, loans and refills"
grep -E "strata trace: (read [0-9]+ tokens|lent|refilled)" "$here/runs/pt-trace/engine.log" | sed 's/^.*strata trace: //' | head -80
echo "== first-token logprobs: base floor, then each switch against base (same round)"
for p in "pt-base1 pt-base2" "pt-base1 pt-st61" "pt-base2 pt-st62" "pt-base1 pt-w81" "pt-base2 pt-w82"; do
  set -- $p; echo -n "$1 vs $2: "; python3 "$here/klsrv.py" --cmp "$here/runs/$1/turns.json" "$here/runs/$2/turns.json"
done
