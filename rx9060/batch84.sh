#!/usr/bin/env bash
# Round 84 (2026-12-08): upstream v0.2.29's STRATA_RDNA23 bundle sets these defaults on RX 7900 XT / 6700 XT (all in our tree,
# off on HIP, called bitwise-exact upstream, never measured here). Screen on the launcher (strata.fix), one arm each, base at
# both ends; suites decode, cold 4k/16k/30k, deep (103.6k + needles). VISION=0.
set -u
here=$(cd "$(dirname "$0")" && pwd)
while [ -e "$here/runs/BENCH.lock" ] || pgrep -f "[n]inja|[c]make --build" > /dev/null; do sleep 15; done
touch "$here/runs/BENCH.lock"; trap 'rm -f "$here/runs/BENCH.lock"' EXIT
export VISION=0 VRAM_GUARD_MIB=300
S="decode cold deep"
arm() { local n=$1; shift; echo "## $n $*"; env "$@" "$here/launch-check.sh" "$n" "$S"; }
arm b84-base
arm b84-ple STRATA_PLE_COMPACT=1 STRATA_PLE_COPY_STREAM=1
arm b84-i8d STRATA_I8_DEFER=1
arm b84-vasync STRATA_VERIFY_ASYNC_LAUNCH=1
arm b84-onetok STRATA_ONE_TOKEN_COMMIT=1
arm b84-routed STRATA_PREFILL_ROUTED_STREAM=1
arm b84-ovres STRATA_ADAPT_OVERLAP=1 STRATA_ADAPT_OVERLAP_RESIDENT=1
arm b84-base2
