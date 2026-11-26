#!/bin/bash
# Gate for the second fork build (branch vtp-baselines-sync): does it reproduce the build that made
# the existing data, and is the random-selection baseline deterministic? Design: NOTES.md,
# "Amendment 15". Not a timing run (single processes, no cooldown); tags p17gate_*.
set -u
cd "$(dirname "$0")/../.."
PY=.venv/bin/python
L=../llama.cpp
OLD_CPU=$L/build-prune/bin; OLD_MTL=$L/build-prune-metal/bin
NEW_CPU=$L/build-vtp2-cpu/bin; NEW_MTL=$L/build-vtp2-metal/bin
DESC_OLD="fork 82f2ccb5c (build that made the existing data)"
DESC_NEW="fork branch vtp-baselines-sync (adds random selection and VTP_SYNC_BEFORE_ENCODE)"
GPU="--extra-arg=-ngl --extra-arg=99"
one() {  # tag bin platform desc keep method [extra...]
  local tag=$1 bin=$2 plat=$3 desc=$4 keep=$5 method=$6; shift 6
  $PY scripts/bench_baseline.py --bin "$bin/llama-mtmd-cli" --llama-repo $L --runs 1 --warmup 0 \
    --tag "$tag" --platform-tag "$plat" --build-desc "$desc" \
    --extra-arg=--visual-keep --extra-arg=$keep --extra-arg=--visual-prune-method --extra-arg=$method "$@"
}
# A. command-line tool, one process per cell: old vs new build must give the same generated text
for keep in 1.0 0.1; do
  one p17gate_cli_old_cpu_keep$keep $OLD_CPU apple-m5-air-cpu "$DESC_OLD" $keep cls
  one p17gate_cli_new_cpu_keep$keep $NEW_CPU apple-m5-air-cpu "$DESC_NEW" $keep cls
  one p17gate_cli_old_metal_keep$keep $OLD_MTL apple-m5-air-metal "$DESC_OLD" $keep cls $GPU
  one p17gate_cli_new_metal_keep$keep $NEW_MTL apple-m5-air-metal "$DESC_NEW" $keep cls $GPU
  VTP_SYNC_BEFORE_ENCODE=1 one p17gate_cli_new_metal_sync_keep$keep $NEW_MTL apple-m5-air-metal "$DESC_NEW, VTP_SYNC_BEFORE_ENCODE=1" $keep cls $GPU
done
# B. server path, [CLS] at keep 0.1 and unpruned on the first 50 TextVQA samples (compare with p7_*)
$PY scripts/phase1/textvqa_keep_sweep.py --data scratch/textvqa1000 --limit 50 --ratios 1.0,0.1 \
  --tag-prefix p17gate_textvqa50_cls_newbin --bin $NEW_MTL/llama-mtmd-cli --server-bin $NEW_MTL/llama-server \
  --llama-repo $L --platform-tag apple-m5-air-metal --build-desc "$DESC_NEW" $GPU
# C. random selection: same seed twice must agree, another seed must differ
for t in s1a:1 s1b:1 s2:2; do
  $PY scripts/phase1/textvqa_keep_sweep.py --data scratch/textvqa1000 --limit 20 --ratios 0.1 \
    --visual-prune-method random --random-seed ${t#*:} \
    --tag-prefix p17gate_textvqa20_random_${t%%:*} --bin $NEW_MTL/llama-mtmd-cli --server-bin $NEW_MTL/llama-server \
    --llama-repo $L --platform-tag apple-m5-air-metal --build-desc "$DESC_NEW" $GPU
done
echo "GATE_DONE $(date)"
