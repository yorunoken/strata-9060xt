#!/bin/sh
# Builds and runs the fast worktree's engine/bench/rx9060/NAME.cpp against build-fast's static libraries. usage: mall.sh NAME [args]
set -e
F=${FAST:-/home/yorunoken/Applications/AI/strata-rx9060-fast}; n=$1; shift
L=${LIBS:-$F/build-q4opt}
if ! [ "$L/$n" -nt "$F/engine/bench/rx9060/$n.cpp" ] || ! [ "$L/$n" -nt "$L/libstrata_kernels.a" ]; then
  nice -n 19 /opt/rocm/llvm/bin/clang++ -x hip --offload-arch=gfx1200 --hip-link -std=c++20 -O3 -DSTRATA_Q4_OPT=1 -I$L/strata_geometry \
    -I$F/engine/include -I$F/engine/include/strata/hip_compat -I$F/engine/src/kernels/cuda -include cuda_runtime.h $F/engine/bench/rx9060/$n.cpp -x none $L/libstrata_kernels.a \
    $L/libstrata_core.a -L/opt/rocm/lib -lhipblas -o $L/$n 2>&1 | grep -E 'error|undefined' || true
fi
[ "${BUILD_ONLY:-0}" = 1 ] && exit 0
if [ -e /home/yorunoken/Applications/AI/strata-rx9060/rx9060/runs/BENCH.lock ]; then echo "BENCH.lock held"; exit 1; fi
exec "$L/$n" "$@"
