#!/bin/zsh
# NOTES.md amendment 12: shape of the Metal prefill curve at small batches. Runs after E9 (accuracy).
cd "$(dirname "$0")/../.."   # repository root
PY=.venv/bin/python
MBIN=../llama.cpp/build-prune-metal/bin
MDESC="cmake -DCMAKE_BUILD_TYPE=Release -DGGML_METAL=ON (Metal, -ngl 99), fork 82f2ccb5c, Apple M5 MacBook Air"
until [ -f scratch/logs/E9_DONE ]; do sleep 30; done
pkill -f "build-prune-metal/bin/llama-server" 2>/dev/null
echo "p13 idle start $(date) $(pmset -g batt | head -1)"
sleep 600
if ! pmset -g batt | head -1 | grep -q "AC Power"; then
  echo "not on AC power, nothing run $(date)"; touch scratch/logs/P13_DONE; exit 1
fi
NS=$($PY -c "import random; x=[4,6,8,9,10,12,16,24,32,48,64,75,96,112,120,128,129,136,144,161,176,208,240,256,257,272,320,384,385,448,512,513]; random.Random(20261116).shuffle(x); print(','.join(map(str,x)))")
KS=$($PY -c "import random; x=['0.014','0.016','0.03','0.05','0.15','0.2','0.22','0.225','0.25','0.3','0.45']; random.Random(20261116).shuffle(x); print(','.join(x))")
echo "C1 start $(date) $(pmset -g batt | head -1) load $(sysctl -n vm.loadavg) swap $(sysctl -n vm.swapusage) order $NS"
caffeinate -i $PY scripts/bench_prefill_scaling.py --bench-bin $MBIN/llama-bench --llama-repo ../llama.cpp --n-prompt $NS --n-batch 2048 --delay-s 10 --n-gpu-layers 99 --tag p13_fine_m5metal --platform-tag apple-m5-air-metal --build-desc "$MDESC" >> scratch/logs/p13_fine_m5metal.log 2>&1
echo "C1 exit $? $(date) $(pmset -g batt | head -1)"
echo "C2 start $(date) load $(sysctl -n vm.loadavg) swap $(sysctl -n vm.swapusage) order $KS"
caffeinate -i $PY scripts/sweep_prune.py --bin $MBIN/llama-mtmd-cli --llama-repo ../llama.cpp --ratios $KS --cooldown-s 10 --tag-prefix p13_metal --platform-tag apple-m5-air-metal --build-desc "$MDESC" --extra-arg=-ngl --extra-arg=99 >> scratch/logs/p13_metal.log 2>&1
echo "C2 exit $? $(date) $(pmset -g batt | head -1)"
touch scratch/logs/P13_DONE
