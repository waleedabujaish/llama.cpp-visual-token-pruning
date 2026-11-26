#!/bin/zsh
# NOTES.md amendment 13: context size (key-value cache allocation) and the first decode call.
cd "$(dirname "$0")/../.."   # repository root
PY=.venv/bin/python
CDESC="cmake -DCMAKE_BUILD_TYPE=Release -DGGML_METAL=OFF (CPU + Accelerate/BLAS), fork 82f2ccb5c, Apple M5 MacBook Air"
until [ -f scratch/logs/P13_DONE ]; do sleep 20; done
echo "p14 idle start $(date) $(pmset -g batt | head -1)"
sleep 300
if ! pmset -g batt | head -1 | grep -q "AC Power"; then
  echo "not on AC power, nothing run $(date)"; touch scratch/logs/P14_DONE; exit 1
fi
TS=$(date +%Y%m%d-%H%M%S)
VM=results/${TS}_p14_vm_stat_1s.txt
echo "# vm_stat 1 with an epoch timestamp per line; started $(date +%Y-%m-%dT%H:%M:%S)" > $VM
( vm_stat 1 | perl -MTime::HiRes=time -ne 'BEGIN{$|=1} printf "%.3f %s", time, $_' >> $VM ) &
SAMPLER=$!
cell() {  # $1 tag prefix, rest: extra args
  local prefix=$1; shift
  echo "cell $prefix start $(date) load $(sysctl -n vm.loadavg) swap $(sysctl -n vm.swapusage)"
  caffeinate -i $PY scripts/sweep_prune.py --bin ../llama.cpp/build-prune/bin/llama-mtmd-cli --llama-repo ../llama.cpp --ratios 0.05 --cooldown-s 10 --tag-prefix $prefix --platform-tag apple-m5-air-cpu --build-desc "$CDESC" "$@" >> scratch/logs/p14_ctx.log 2>&1
  echo "cell $prefix exit $? $(date) $(pmset -g batt | head -1)"
}
cell p14_ctxdefault_m5cpu_Q4_K_M
cell p14_ctx1024_m5cpu_Q4_K_M --extra-arg=-c --extra-arg=1024
cell p14_ctx2048_m5cpu_Q4_K_M --extra-arg=-c --extra-arg=2048
cell p14r2_ctx2048_m5cpu_Q4_K_M --extra-arg=-c --extra-arg=2048
cell p14r2_ctx1024_m5cpu_Q4_K_M --extra-arg=-c --extra-arg=1024
cell p14r2_ctxdefault_m5cpu_Q4_K_M
pkill -f "vm_stat 1" 2>/dev/null
kill $SAMPLER 2>/dev/null
touch scratch/logs/P14_DONE
echo "p14 done $(date)"
