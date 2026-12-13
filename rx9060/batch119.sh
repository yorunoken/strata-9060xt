#!/bin/sh
# batch 119: GDN window step, batched commit and STRATA_GDN_FOLD (rx9060/gdnbench.cpp): fold parity, then times a T
set -e
cd "$(dirname "$0")/.."
if pgrep -f -i '[n]et.minecraft|[m]inecraft/|[o]rg.prismlauncher.EntryPoint|[s]team_app|[s]teamapps/common|[S]teamLaunch|[D]yingLight' >/dev/null; then echo "a game runs: stop"; exit 1; fi
[ -e rx9060/runs/BENCH.lock ] && { echo "BENCH.lock held"; exit 1; }
touch rx9060/runs/BENCH.lock; trap 'rm -f rx9060/runs/BENCH.lock' EXIT
if ! [ build-q4test/gdnbench -nt rx9060/gdnbench.cpp ] || ! [ build-q4test/gdnbench -nt build-q4test/libstrata_kernels.a ]; then
  rm -f build-q4test/gdnbench
  nice -n 19 /opt/rocm/llvm/bin/clang++ -x hip --offload-arch=gfx1200 --hip-link -std=c++20 -O3 -Ibuild-q4test/strata_geometry \
    -Iengine/include -Iengine/include/strata/hip_compat -include cuda_runtime.h rx9060/gdnbench.cpp -x none build-q4test/libstrata_kernels.a \
    build-q4test/libstrata_core.a -L/opt/rocm/lib -lhipblas -o build-q4test/gdnbench 2>&1 | grep -E ' error' || true
fi
[ -x build-q4test/gdnbench ] || { echo "gdnbench did not build"; exit 1; }
build-q4test/gdnbench --parity
STRATA_QFUSE=1 build-q4test/gdnbench --parity >/dev/null && echo "(and with STRATA_QFUSE=1 in the environment)"
for r in 1 2; do for tk in "1 1" "2 1" "2 2" "3 2" "3 3" "4 2" "4 4"; do
  echo "== round $r T/keep $tk"; build-q4test/gdnbench $tk
done; done
