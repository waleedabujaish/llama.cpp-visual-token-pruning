#!/bin/zsh
# After the accuracy chain: timing session (NOTES.md amendments 11 and 10c), then E9 (TextVQA without OCR tokens).
cd "$(dirname "$0")/../.."   # repository root
PY=.venv/bin/python
MBIN=../llama.cpp/build-prune-metal/bin
MDESC="cmake -DCMAKE_BUILD_TYPE=Release -DGGML_METAL=ON (Metal, -ngl 99), fork 82f2ccb5c, Apple M5 MacBook Air"
until [ -f scratch/logs/ACCURACY_DONE ]; do sleep 30; done
pkill -f "build-prune-metal/bin/llama-server" 2>/dev/null
echo "timing session start $(date) $(pmset -g batt | head -1)"
caffeinate -i $PY scripts/replication_session.py >> scratch/logs/replication_session.out 2>&1
echo "timing session exit $? $(date) $(pmset -g batt | head -1)"
touch scratch/logs/P11_DONE
echo "E9 start $(date)"
caffeinate -i $PY scripts/phase1/textvqa_keep_sweep.py --data scratch/textvqa1000 --no-ocr --ratios 1.0,0.05,0.25,0.1 --tag-prefix p12_textvqa1000_noocr_m5metal --bin $MBIN/llama-mtmd-cli --server-bin $MBIN/llama-server --llama-repo ../llama.cpp --platform-tag apple-m5-air-metal --build-desc "$MDESC" --extra-arg=-ngl --extra-arg=99 >> scratch/logs/p12_textvqa1000_noocr_m5metal.log 2>&1
echo "E9 exit $? $(date)"
touch scratch/logs/E9_DONE
