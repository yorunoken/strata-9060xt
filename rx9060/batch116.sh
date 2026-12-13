#!/usr/bin/env bash
# Batch 116 (2026-12-10, bug hunt fixes, strata.rx15 = kForkRev rx9060.15):
#   fail:  STRATA_TEST_VERIFY_FAIL=12 - a launched window's PLE read fails (bug 1); the engine must end by itself, at once
#   pin:   STRATA_TEST_RESTORE_PIN_FAIL=1, suite swap (A, B, A again) - the restore's K/V pin is refused (bug 3); the prompt is
#          read from the start, the answer is right, the engine stays up
#   plain: suites swap smoke, no hook - the normal path: A's restore, and the smoke reply
set -u
here=$(cd "$(dirname "$0")" && pwd)
G="net.minecraft|minecraft/|org.prismlauncher.EntryPoint|steam_app|steamapps/common|SteamLaunch|DyingLight"
while [ -e "$here/runs/BENCH.lock" ] || pgrep -f -i "$G" > /dev/null; do sleep 20; done
touch "$here/runs/BENCH.lock"; trap 'rm -f "$here/runs/BENCH.lock"' EXIT
export EXE=$here/../build-q4opt/strata.rx15
now_ms() { echo $(( $(date +%s%N) / 1000000 )); }

echo "== fail (bug 1)"
STRATA_TEST_VERIFY_FAIL=12 "$here/launch-check.sh" b116-fail "smoke" > "$here/runs/b116-fail.log" 2>&1 &
lc=$!
t_err=0; pid=""
while kill -0 "$lc" 2>/dev/null; do
    if [ "$t_err" = 0 ] && grep -q 'window ended in an error after its launch' "$here/runs/b116-fail/engine.log" 2>/dev/null; then
        t_err=$(now_ms); pid=$(pgrep -f '[b]uild-q4opt/strata.rx15 --serve' | head -1)
        echo "release line seen, engine pid ${pid:-already gone}"
    fi
    if [ "$t_err" != 0 ]; then
        if [ -z "$pid" ] || ! kill -0 "$pid" 2>/dev/null; then echo "engine gone $(( $(now_ms) - t_err )) ms after the release line"; break; fi
        if [ $(( $(now_ms) - t_err )) -gt 60000 ]; then echo "engine STILL THERE 60 s after the release line: a hang"; break; fi
    fi
    sleep 0.2
done
wait "$lc"; echo "launch-check rc=$?"
grep -h 'could not be read (test\|window ended in an error\|GPU waits were released' "$here/runs/b116-fail/engine.log" | head -4
tail -4 "$here/runs/b116-fail.log"

echo "== pin (bug 3)"
STRATA_TEST_RESTORE_PIN_FAIL=1 "$here/launch-check.sh" b116-pin "swap" > "$here/runs/b116-pin.log" 2>&1; echo "launch-check rc=$?"
grep -h 'no RAM to pin the K/V\|restored [0-9]* tokens\|^ERR' "$here/runs/b116-pin/engine.log" | head -4
grep -h 'swap \|answers\|HTTP' "$here/runs/b116-pin.log" | head -6

echo "== plain (no hook)"
"$here/launch-check.sh" b116-plain "swap smoke" > "$here/runs/b116-plain.log" 2>&1; echo "launch-check rc=$?"
grep -h 'no RAM to pin the K/V\|restored [0-9]* tokens\|^ERR' "$here/runs/b116-plain/engine.log" | head -4
grep -h 'swap \|smoke \|answer' "$here/runs/b116-plain.log" | head -8
echo "engines left: $(pgrep -fc '[b]uild-q4opt/strata')"
