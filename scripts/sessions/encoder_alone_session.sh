#!/bin/zsh
# NOTES.md amendment 14: the vision encoder timed alone (no LLM decode queued), Metal and CPU control.
cd "$(dirname "$0")/../.."   # repository root
PY=.venv/bin/python
MDESC="cmake -DCMAKE_BUILD_TYPE=Release -DGGML_METAL=ON (Metal, -ngl 99), fork 82f2ccb5c, Apple M5 MacBook Air"
CDESC="cmake -DCMAKE_BUILD_TYPE=Release -DGGML_METAL=OFF (CPU + Accelerate/BLAS), fork 82f2ccb5c, Apple M5 MacBook Air"
echo "p16 idle start $(date) $(pmset -g batt | head -1)"
sleep 300
if ! pmset -g batt | head -1 | grep -q "AC Power"; then echo "not on AC power, nothing run"; touch scratch/logs/P16_DONE; exit 1; fi
echo "metal start $(date) load $(sysctl -n vm.loadavg) swap $(sysctl -n vm.swapusage)"
caffeinate -i $PY scripts/bench_encoder_alone.py --processes 5 --lib-dir ../llama.cpp/build-prune-metal/bin --ratios 1.0,0.75,0.5,0.25,0.1,0.05,0.45,0.3,0.225,0.22,0.2,0.15,0.03,0.016,0.014 --tag p16_encoder_alone_m5metal --platform-tag apple-m5-air-metal --build-desc "$MDESC" >> scratch/logs/p16_encoder_alone.log 2>&1
echo "metal exit $? $(date) $(pmset -g batt | head -1)"
echo "cpu start $(date) load $(sysctl -n vm.loadavg)"
caffeinate -i $PY scripts/bench_encoder_alone.py --processes 5 --lib-dir ../llama.cpp/build-prune/bin --ratios 1.0,0.75,0.5,0.25,0.1,0.05 --tag p16_encoder_alone_m5cpu --platform-tag apple-m5-air-cpu --build-desc "$CDESC" >> scratch/logs/p16_encoder_alone.log 2>&1
echo "cpu exit $? $(date) $(pmset -g batt | head -1)"
touch scratch/logs/P16_DONE
