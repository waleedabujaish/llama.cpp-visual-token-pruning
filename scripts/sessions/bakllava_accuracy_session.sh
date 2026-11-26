#!/bin/zsh
# E6 accuracy: BakLLaVA-1 on TextVQA (first 1000 validation samples, OCR tokens), [CLS] selection at
# keep 1.0, 0.25, 0.1, 0.05, M5 Metal, new build. Same harness and vicuna template as for LLaVA-1.5.
# Design: NOTES.md, "Amendment 18". Runs only if the E6 feasibility gate passed, after session P18.
cd "$(dirname "$0")/../.."
PY=.venv/bin/python
BIN=../llama.cpp/build-vtp2-metal/bin
DESC="cmake -DCMAKE_BUILD_TYPE=Release -DGGML_METAL=ON (Metal, -ngl 99), fork f5ec5cad1, Apple M5 MacBook Air"
mkdir -p scratch/logs
echo "E6 accuracy start $(date)"
caffeinate -i $PY scripts/phase1/textvqa_keep_sweep.py --data scratch/textvqa1000 --ratios 1.0,0.05,0.25,0.1 \
  --model models/bakllava/ggml-model-q4_k.gguf --mmproj models/bakllava/mmproj-model-f16.gguf \
  --tag-prefix p22_textvqa1000_bakllava_m5metal --bin $BIN/llama-mtmd-cli --server-bin $BIN/llama-server \
  --llama-repo ../llama.cpp --platform-tag apple-m5-air-metal --build-desc "$DESC" --extra-arg=-ngl --extra-arg=99 \
  >> scratch/logs/p22_textvqa1000_bakllava.log 2>&1
echo "E6 accuracy exit $? $(date)"
touch scratch/logs/E6_ACC_DONE
