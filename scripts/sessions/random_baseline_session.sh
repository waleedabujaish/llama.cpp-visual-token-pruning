#!/bin/zsh
# E1: random-selection baseline on the M5 Metal build (accuracy; not timing-sensitive, but run after
# the timing sessions so that it does not overlap them). Design: NOTES.md, "Amendment 17".
# Seeds 1, 2, 3 fixed in advance. Same harness, data and request order as the [CLS] runs
# (p7_textvqa1000_m5metal, p7_pope_m5metal, p12_textvqa1000_noocr_m5metal); the unpruned arms are
# reused from those runs (Amendment 15, gate B, checks that the new build reproduces them).
cd "$(dirname "$0")/../.."
PY=.venv/bin/python
BIN=../llama.cpp/build-vtp2-metal/bin
DESC="cmake -DCMAKE_BUILD_TYPE=Release -DGGML_METAL=ON (Metal, -ngl 99), fork f5ec5cad1, Apple M5 MacBook Air"
COMMON=(--bin $BIN/llama-mtmd-cli --server-bin $BIN/llama-server --llama-repo ../llama.cpp --platform-tag apple-m5-air-metal --build-desc "$DESC" --extra-arg=-ngl --extra-arg=99 --visual-prune-method random)
mkdir -p scratch/logs
for S in 1 2 3; do
  echo "E1 TextVQA seed $S start $(date)"
  caffeinate -i $PY scripts/phase1/textvqa_keep_sweep.py --data scratch/textvqa1000 --ratios 0.05,0.25,0.1 --random-seed $S --tag-prefix p19_textvqa1000_random_s${S}_m5metal "${COMMON[@]}" >> scratch/logs/p19_textvqa1000_random_s${S}.log 2>&1
  echo "E1 TextVQA seed $S exit $? $(date)"
  echo "E1 POPE seed $S start $(date)"
  caffeinate -i $PY scripts/phase1/pope_keep_sweep.py --data scratch/pope3043 --ratios 0.05,0.25,0.1 --random-seed $S --tag-prefix p19_pope_random_s${S}_m5metal "${COMMON[@]}" >> scratch/logs/p19_pope_random_s${S}.log 2>&1
  echo "E1 POPE seed $S exit $? $(date)"
done
echo "E1 TextVQA no-OCR seed 1 start $(date)"
caffeinate -i $PY scripts/phase1/textvqa_keep_sweep.py --data scratch/textvqa1000 --no-ocr --ratios 0.05,0.25,0.1 --random-seed 1 --tag-prefix p19_textvqa1000_noocr_random_s1_m5metal "${COMMON[@]}" >> scratch/logs/p19_textvqa1000_noocr_random_s1.log 2>&1
echo "E1 no-OCR exit $? $(date)"
touch scratch/logs/E1_DONE
echo "E1 done $(date)"
