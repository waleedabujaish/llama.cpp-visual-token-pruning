# The `--visual-keep` implementation, as built

Written 2026-11-15 from `patches/visual-token-pruning.patch` (the code that
was measured), to replace references to an earlier design note that was
never published. Everything below can be checked against the patch; line
references are to the patched tree at fork commit `82f2ccb5c`.

## What it does

For CLIP-family vision towers behind an MLP projector (LLaVA-1.5 and
relatives), it ranks the image patches by how much attention the class
token ([CLS]) pays to each of them, keeps the top K, and passes only those
K patch embeddings, in their original spatial order, to the projector and
then to the language model. This is the FasterVLM criterion. K is
`max(1, round(n_patches * keep))`, so for LLaVA-1.5's 576 patches:
keep 0.75 → 432, 0.5 → 288, 0.25 → 144, 0.1 → 58, 0.05 → 29.

## Interface

- `--visual-keep N`, with N in (0, 1]. Default 1.0 = off. Values outside the
  range are rejected at argument parsing (`common/arg.cpp`).
- `--visual-prune-method {none,cls}`. Default `none`.
- Both are also fields of `mtmd_context_params` (`tools/mtmd/mtmd.h`), and
  are wired through `llama-mtmd-cli`, `llama-server` and `mtmd-debug`. In the
  server they are start-up parameters, not per-request ones.

Pruning is active only when all four hold (`tools/mtmd/models/llava.cpp`):
`visual_keep < 1.0`, method is `cls`, the model has a class-embedding
tensor, and the projector type is `PROJECTOR_TYPE_MLP`. If any is false the
graph is built exactly as without the patch. That is what makes the keep=1.0
bitwise no-op gate (Gate 1) a testable property.

## Where the scores come from

The encoder's own attention runs through llama.cpp's fused attention path,
which never produces the attention-probability matrix, so there is nothing
to read the [CLS] row from. The patch adds a small separate branch at one
layer only:

- **Layer.** The last layer the graph builds (`il == max_feature_layer - 1`).
  With both correctness fixes applied the graph builds 23 of CLIP ViT-L's 24
  layers, so this is the layer whose output is the feature the projector
  consumes (`vision_feature_layer = -2`). It corresponds to
  `attentions[-2]` in the HuggingFace reference.
- **Inputs.** The query and key tensors that layer already computed for its
  main attention (`Qcur`, `Kcur`). No extra projection.
- **Computation.** Take the [CLS] query (row 0), multiply by all keys for
  every head, apply softmax over all 577 positions (scaled by
  `1/sqrt(d_head)`), drop the [CLS]-to-[CLS] entry after the softmax, and
  average over heads. The result is one score per patch (576 values).
  Dropping the self entry after the softmax, not before, keeps each head's
  probabilities on the same scale as the reference before averaging.
- **Cost.** One 577 × 64 dot-product per head, 16 heads: about 0.6 million
  multiply-adds, against an encoder that does this for all 577 queries in
  each of 23 layers.

Row 0 is the [CLS] row only once the [CLS]-ordering defect is fixed
(`patches/fix-a-cls-order.patch`). On an unfixed tree the branch would score
with the wrong row.

## Selection and gather

Inside the same graph: `ggml_argsort_top_k` picks the K best patch indices;
a second argsort puts them back in ascending patch order; two `ggml_get_rows`
calls gather those rows from the encoder output (skipping the [CLS] row).
The unpruned path's `patches` input tensor is not created when pruning is
active, and the code that fills it at encode time
(`clip_image_batch_encode`, `tools/mtmd/clip.cpp`) is skipped under the same
four-part condition. `clip_n_output_tokens` computes the same K so the
caller allocates the right number of image tokens. These three places must
agree; a mismatch aborts on the existing token-count sanity check.

## What it does not do

- It does not shorten the encoder: all 576 patches go through all layers.
  Only the language model sees fewer tokens.
- It does not support encoders without a class token (SigLIP-based models):
  the condition above is false for them and nothing is pruned. Header scans
  on record: `results/20261115-121844_gguf_tensor_scan_llava15_mmproj.json`
  (has `v.class_embd`) and
  `results/20261115-121848_gguf_tensor_scan_glm_edge_v_2b_mmproj.json` (has
  none).
- It does not merge tokens, and it has no other selection rule (no random
  or uniform baseline).
- For tiled models (LLaVA-1.6), each tile is an independent encode, so K is
  applied per tile. This path was not measured in the study.

## How it was checked

- Gate 1 (keep=1.0 is a bitwise no-op): `scripts/phase1/gate1_bitwise_archive.py`;
  results `*_gate1_bitwise_*.json`.
- Gate 2 (kept indices against an independent Python reference):
  `scripts/phase1/gate2_kept_index_parity.py`,
  `scripts/phase1/gate2_epsilon_optimal.py`; results `*_p2_gate2_*.json`.
  The kept set is recovered indirectly (nearest-neighbour matching of pruned
  output rows to the keep=1.0 output), because llama.cpp's tensor-dump debug
  path truncates large tensors.
