#!/usr/bin/env bash
# Sample the GPU's clocks every ~20 ms until killed: time, busy %, shader clock (current), memory clock (current level),
# fabric clock (current). usage: clksample.sh OUT
d=/sys/class/drm/card1/device
while :; do
    s=$(awk '/\*/{print $2}' $d/pp_dpm_sclk); m=$(awk '/\*/{print $2}' $d/pp_dpm_mclk); f=$(awk '/\*/{print $2}' $d/pp_dpm_fclk)
    echo "$(date +%s.%N | cut -c1-14) $(cat $d/gpu_busy_percent) $s $m $f"
    sleep 0.02
done > "$1"
