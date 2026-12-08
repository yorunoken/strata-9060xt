#!/bin/sh
# EXE= wrapper: the engine under rocprofv3's kernel trace (PROF_DIR, REAL_EXE from the environment).
exec /opt/rocm/bin/rocprofv3 --kernel-trace --stats --output-format csv -d "$PROF_DIR" -o "%pid%" -- "$REAL_EXE" "$@"
