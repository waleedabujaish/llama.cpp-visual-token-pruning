# Methodology notes

Running record of measurement decisions. Source material for the write-up's
methodology section.

> **Files this log mentions that are not in the repository** (note added
> 2026-11-15). `vtp-cpu-plan-v2.md` was the author's private working plan
> during the July 2026 runs. It was never committed here. Its public
> successor is `PLAN.md`, first committed on 2026-07-20, which is after
> every July measurement. So where this log says a prediction was
> "pre-registered" in that plan, the wording of the prediction can be read
> in `PLAN.md` and in this log, but no public, timestamped record shows it
> was written before the runs. `analysis/g2-hook-design-fixed-graph.md`
> (the design note for the scoring branch) is likewise unpublished; the
> implementation itself is `patches/visual-token-pruning.patch`, described
> in `analysis/pruning-implementation.md`. Mentions below are marked
> "[private, see top]".

> **Internal assessments this log mentions** (note added 2026-12-02). The
> "referee reports", "referee rounds" and "claims audits" mentioned below,
> kept under `paper/reports/` in the author's working tree, are
> pre-submission assessments written by an AI assistant at the author's
> request. They are not journal peer reviews, and they are not in this
> repository.

> **Commit hashes and dates** (note added 2026-12-02). For this release the
> commits made after v1.0.1 were reconstructed so that the raw records
> contain no local account names (`SANITIZATION.md`). The commit hashes
> this log cites for November 2026 are those of the reconstructed commits.
> Their dates are copied from the original commits, which the author keeps
> privately. The reconstructed dates are therefore not independent
> evidence of when an entry was written, and nothing in this log was
> registered with a third party.

## Model artifacts (pinned 2026-07-17)

| File | Source | SHA256 |
|---|---|---|
| `models/llava-v1.5-7b-Q4_K_M.gguf` | HF `second-state/Llava-v1.5-7B-GGUF` | `2687b20ac8b7a23f6c70296d5b1e7f908fef2ce4769ecdebd1bb9503528a75bf` |
| `models/llava-v1.5-7b-mmproj-model-f16.gguf` | HF `second-state/Llava-v1.5-7B-GGUF` | `50da4e5b0a011615f77686f9b02613571e65d23083c225e107c08c3b1775d9b1` |

**Substitution note.** The originally planned `mys/ggml_llava-v1.5-7b`
(ggml-model-q4_k.gguf + mmproj-model-f16.gguf) fails to load at the pinned
llama.cpp commit: its 2023-era mmproj lacks the `clip.projector_type` GGUF key,
and the current loader rejects it (`clip_init: ... unknown projector type`,
`tools/mtmd/clip.cpp:1153`). The second-state repack is the same LLaVA-1.5-7B
weights and is the artifact llama.cpp's own vision test suite uses
(`tools/mtmd/tests.sh:95`, `second-state/Llava-v1.5-7B-GGUF:Q2_K`). Main model
quant used here: Q4_K_M; mmproj: F16.

## Test image

- `assets/coco_val2017_000000039769.jpg` — COCO val2017 image 39769
  (source: `http://images.cocodataset.org/val2017/000000039769.jpg`),
  640×480 JPEG, SHA256
  `dea9e7ef97386345f7cff32f9055da4982da5471c48d575146c796ab4563b04e`.
- At LLaVA-1.5's fixed 336×336 input this always yields 576 image tokens, so
  encoder/prefill timing is content-independent; the image mainly serves
  determinism/sanity checks (temp-0 output must describe two cats on a couch).

## llama.cpp build (pinned)

- Commit `e8f19cc0ad70a243c8012bf17b4be601abfc8ea2`, clean tree (tree state
  not recorded in the G0 result JSON — explicit provenance fields were only
  added to later runs).
- `cmake -DCMAKE_BUILD_TYPE=Release -DGGML_METAL=OFF`; target `llama-mtmd-cli`.
- Resulting backends: CPU (`-mcpu=native+dotprod+i8mm+nosve+sme`) +
  BLAS via Apple Accelerate. No Metal, no GPU.
- Hardware: Apple M4 Pro (8 P-cores + 4 E-cores), 24 GB, macOS 15.2
  (Darwin 24.2.0).

## Frozen run configuration (applies to EVERY benchmark cell, incl. pruned runs)

```
-n 32  --temp 0  --seed 42  -t 8  -tb 8  -b 2048  -ub 1024
--perf  --chat-template vicuna  -v
```

Frozen 2026-07-17 after the G0 baseline. Any change to these flags between
cells invalidates cross-cell comparison; if a change ever becomes unavoidable,
all affected cells get re-run under the new config.

Rationale per flag:

- **`-ub 1024` (physical ubatch).** The 576-token image-embedding batch is
  decoded with causal attention disabled (`mtmd_helper_decode_image_chunk`,
  `tools/mtmd/mtmd-helper.cpp:290-291`), and the code notes n_ubatch must be
  able to hold the whole image (`mtmd-helper.cpp:293` TODO). The default
  `-ub 512` would split the 576-token non-causal batch across two ubatches.
  1024 is the smallest power of two that holds 576 with headroom. This also
  matters for pruned runs later: keep-ratios up to 100% keep the image batch
  in a single ubatch, so batching behavior is identical across all cells.
- **`-t 8 -tb 8` = P-cores only, deliberate.** The M4 Pro has 8 performance +
  4 efficiency cores; spilling onto E-cores adds scheduler-dependent variance.
  An E-core/all-core ablation is a possible later addition; not part of the
  main matrix.
- **`--temp 0 --seed 42`.** Determinism; G0 verified bit-identical output
  across all 6 timed runs. Seed recorded for completeness (unused at temp 0).
- **`--chat-template vicuna`.** The GGUF embeds no chat template; the CLI
  errors and explicitly instructs vicuna for LLaVA-1.5.
- **`-b 2048`** llama.cpp default logical batch, stated explicitly to pin it.
- **`-n 32`.** Enough decoded tokens for a stable decode-tok/s sanity metric
  without inflating run time.
- **`-v`.** Required: the per-stage timing lines (image-decode, llama_perf)
  do not print at default verbosity at this commit. Verbose logging sits
  outside the internally-timed windows (timers wrap only the compute calls).
- **`--perf`.** Enables libllama perf counters.

## Timing sources and definitions

All timings are llama.cpp's own internal measurements, parsed from the run log
(exact format strings at the pinned commit):

- Vision encoder + projector: `mtmd batch encoding done in <N> ms`
  (`tools/mtmd/mtmd-cli.cpp:338`).
- LLM prefill over image embeddings: `image decoded (batch i/n) in <N> ms`
  (`tools/mtmd/mtmd-helper.cpp:324`).
- `llama_perf_context_print` lines (`src/llama-context.cpp:4103-4108`):
  `prompt eval time` counts every `llama_decode` with >1 tokens — text batches
  AND the image-embedding batch (`src/llama-context.cpp:709-719`) — so
  **TTFT_llm := prompt eval time**. `eval time` = single-token decodes.
- **TTFT_vlm := encode_ms + prompt_eval_ms** (excludes model load and image
  preprocessing; tokenize/preprocess not separately instrumented in Phase 0).
- Known caveat: the first `llama_decode` of a process carries one-time
  initialization; it lands in `prompt eval time` (in the pre-image text
  chunk). This makes the "text share" of prefill look larger than
  steady-state and the *refined* Amdahl ceiling pessimistic. Quantify by
  amortizing over a persistent process if it starts to matter.

## Phase 1 (offline Python) — provenance

- venv: torch 2.13.0 (MPS), transformers 5.14.1, datasets 5.0.0, numpy 2.5.1,
  safetensors 0.8.0, pillow 12.3.0.
- HF reference model: `llava-hf/llava-1.5-7b-hf`, snapshot
  `b234b804b114d9e37bb655e11cbbb5f5e971b7a9` (fp16 safetensors, computed in
  fp32 for the bug-verification reference).
- llama.cpp embeddings dumped via ctypes against the pinned build's dylibs
  (`scripts/phase1/dump_llamacpp_embd.py`); layouts transcribed from headers
  at commit e8f19cc0 and validated at runtime against
  `mtmd_context_params_default()`; dump cross-validated against the CLI's
  `MTMD_DEBUG_EMBEDDINGS` output (token-0 values identical to 6 decimals;
  checked in-session, comparison output not archived).
- Bug-verification input: `assets/phase1/cat_336.png` (336×336 PNG, lossless,
  resize no-op on both pipelines; sha256
  `e42c7ea7c89d69541a7ab27ebdcf75272790529be5e59c759150a17021e561c0`).
- Expected numerical floor: F16 mmproj + FA fp16 K/V casts + ggml quick-gelu
  LUT vs fp32 reference keeps even the true-matching variant at ~0.998-0.999
  mean cosine, not 1.0. Verdicts use an absolute threshold (0.99) + margin.
- TextVQA sim: `lmms-lab/textvqa` validation, first 200 samples in streaming
  order (196 carried a "Reference OCR token" line, matching the official
  LLaVA-1.5 eval format); vicuna_v1 prompt; greedy, max 16 new tokens;
  fp16 on MPS (text=sdpa, vision=eager); soft VQA accuracy (leave-one-out,
  VQAv2-style normalization — simplified on some punctuation edge cases,
  applied identically to predictions and ground truth). n=200 gives roughly
  ±3.5pp standard error per cell; cross-ratio comparisons are paired on the
  same samples.
- Pruning semantics in all Phase 1 code = FasterVLM: scores =
  `attentions[-2][:, :, 0, 1:].mean(heads)`, features = `hidden_states[-2][:, 1:]`,
  top-K via boolean mask (original spatial order preserved).

## Pre-posting verification pass (2026-07-17)

- Upstream drift: `upstream/master` fetched 2026-07-17 ==
  `e8f19cc0ad70a243c8012bf17b4be601abfc8ea2`, identical to our pin; 0 commits
  since. Every citation in the bug one-pagers re-verified verbatim and
  permalinked in `analysis/code-drift-check.md`. Claim provenance classified
  in `analysis/claims-ledger.md`; fix plan in
  `analysis/fix-verification-protocol.md`.
- LLaVA-1.6 artifacts (empirical scope check): HF
  `cjpais/llava-1.6-mistral-7b-gguf` (the repo llama.cpp's own tests.sh:96
  uses) — `llava-v1.6-mistral-7b-Q4_K_M.gguf` sha256
  `4bd1bc95c4db74f8140ee520e76d1f83e063d3fde9c3723eaa4a4776785a7aa6`,
  `llava-v1.6-mistral-7b-mmproj-f16.gguf` sha256
  `00205ee8a0d7a381900cd031e43105f86aa0d8c07bf329851e85c71a26632d16`.
  Test input: `assets/phase1/uniform672.png` (uniform RGB 128, 672×672 —
  chosen so all 5 llava-uhd tiles are pixel-identical) sha256
  `d5f10997d701506834bfca6df9af773c5e26b12cbbb7e7809640ea90fc1b9b87`.
  Reference weights read directly from the mmproj GGUF (F16→F32) by
  `scripts/phase1/llava16_check.py` — no HF llava-1.6 checkpoint involved.
  mtmd emits one image chunk per tile for llava-uhd (5×576 tokens);
  `dump_llamacpp_embd.py` now concatenates all image chunks.
  Result: `results/20260717-082218_p1_llava16_check.json`.

## Fix verification session (2026-07-17, results tagged p2_*)

- Builds under test (fork ~/Desktop/vtp/llama.cpp, all branched from
  e8f19cc0, same cmake flags as the pin): fix-A `mtmd-fix-llava-cls-order`
  @ ab81d8fc1 (one-line concat swap), fix-B `mtmd-fix-llava-layer-count`
  @ f104a5d38 (il_last = n_layer, +1 branch deleted), combined
  `local-test-both` @ 5b9058635 (local-only octopus merge, never pushed).
  Separate build dirs (build-fixA/fixB/both); pinned build/ kept as the
  unfixed baseline binary.
- Variant flips exactly as predicted (results/*_p2_fixverify_*.json):
  fix-A → layerbug 0.9956; fix-B → clsbug 0.9986; combined → correct
  0.9965; all margins ~0.049. Combined 1.6 per-tile: correct 0.99997 on
  5/5 tiles, CLS-row cosine vs projected CLS drops 0.999998 → 0.1894.
- Timing: raw deltas vs the cold G0 baseline are thermally inflated (all
  configs' prefill drifted +6-10%); against a same-session warm master
  control (p2_bench_master_warm): fix-A encoder −1.8% (noise), fix-B +5.9%,
  combined +5.3% (predicted ~+4.5%), decode flat within ±3.5%.
- End-task (paired fixed-vs-unfixed, same 200 samples, same Q4_K_M + F16
  files, p2_textvqa_*): fixed 54.95 vs unfixed 56.35, diff −1.40pp,
  bootstrap 95% CI [−4.65, +1.70], 8/9/183 wins/losses/ties — statistically
  zero; the OCR-assisted benchmark barely reacts to feature quality in
  either direction (direction-consistent with the earlier unfixed-vs-HF
  null, itself additionally confounded with Q4_K_M quantization and image
  preprocessing). PR case rests
  on representation-level correctness; a no-OCR or grounding-task rerun is
  the designated follow-up if an end-task number is wanted.
- Fix-B non-regression, proven empirically (p2_fixB_nonregression_glm_edge):
  GLM-Edge-V-2B (THUDM/glm-edge-v-2b-gguf Q4_K_M + F16 mmproj, SigLIP,
  full block_count + former il_last+=1 path) encoder output is
  BIT-IDENTICAL (np.array_equal over 578×2048) between unfixed master and
  build-fixB — the (N−1)+1 = N arithmetic holds in practice.
- Smoke tests (p2_smoke_tests_combined_build): the tests.sh vision
  invocations for second-state/Llava-v1.5-7B-GGUF:Q2_K and
  cjpais/llava-1.6-mistral-7b-gguf:Q3_K_M replicated verbatim against
  build-both — both PASS ("new york" criterion; raw logs in
  results/raw/20260717_p2_smoke/). tests.sh itself was not executed because
  it rebuilds build/ from the current checkout, which would have replaced
  the pinned unfixed baseline binary.

## Phase 1 verification addendum (stock-transformers check + end-task run)

- Reference validation: the hand-rolled fp32 reference (`hf_reference.py`
  "correct" variant) matches stock
  `LlavaForConditionalGeneration.get_image_features()` (config defaults
  `vision_feature_layer=-2`, `strategy=default`, fp32 vision path, identical
  pixel construction) at mean per-token cosine 0.9999999999 (min 0.99999996).
  Stock transformers vs llama.cpp output: 0.5010 mean cosine. The
  representation-level bug claim therefore rests on stock transformers code.
  Result: `results/20260717-062557_p1_stock_validation.json`.
- End-task run: the same 200-sample TextVQA slice through `llama-mtmd-cli`
  (pinned build/commit, frozen inference flags). Prompt parity with the HF
  baseline via a custom jinja chat template
  (`scripts/phase1/vicuna_v1_llava.jinja`, passed inline via
  `--jinja --chat-template`; this replaces `--chat-template vicuna` for
  accuracy runs only — builtin vicuna inserts different whitespace than the
  LLaVA vicuna_v1 format; inference flags unchanged). Scoring code identical
  (imports `textvqa_sim.vqa_accuracy`). Result: llama.cpp 56.35 vs HF-fp16
  58.50, paired diff -2.15pp, bootstrap 95% CI [-7.0, +2.75] — direction
  consistent with the bugs but NOT statistically resolvable at n=200, and
  confounded with Q4_K_M quantization. 165/200 exact ties; 196/200 prompts
  carry the OCR reference line, which makes this benchmark configuration
  weakly vision-sensitive. Result:
  `results/20260717-063925_p1_textvqa_llamacpp.json` (+ `.preds.jsonl`).
- Eval-set pin: `assets/phase1/textvqa200_manifest.jsonl` records the exact
  200 questions/answers/OCR tokens (first 200 of lmms-lab/textvqa validation
  in streaming order); images re-derivable from the dataset by index.

## Run protocol

- Per cell: 1 warm-up run (discarded) + ≥5 timed runs (G0 used 6);
  mean ± std reported, all raw values and logs kept under `results/`.
- Results JSON records: exact argv, prompt, config, environment (commit,
  build, CPU, OS), file SHA256s, per-run parses, aggregates, determinism
  check, and model provenance (repo + substitution reason).
- Observed in G0: prompt-eval drifted +5.5% monotonically across 6
  back-to-back runs (thermal). If drift persists in longer sweeps, add a
  fixed inter-run cooldown to the protocol and note it here.
- **Drift persisted and got worse (2026-07-17 Phase 2 session): resolved by
  a 30s inter-run cooldown.** See "Phase 2 re-baseline" below. `bench_baseline.py`
  now takes `--cooldown-s`; use it for every cell in the upcoming keep-ratio
  sweep (many more back-to-back invocations than G0 had).
- **Design requirement for the keep-ratio sweep script (not yet written):**
  with `--cooldown-s 30` and 6 keep-ratios x >=6 runs each x ~8s/run, the
  sweep is a multi-hour unattended job (6 cells x (1 warmup + 6 runs) x
  (8s run + 30s cooldown) is already ~25 min for one model/platform cell,
  and the full matrix (section 3 of the plan) is several platforms x
  metrics x ratios). It must be resumable: write each cell's result JSON
  to `results/` immediately on completion (not buffered until the whole
  sweep finishes), and on restart, scan `results/` for a cell already done
  under the current frozen config and skip it rather than re-running.
  `bench_baseline.py` already writes one JSON per invocation, so the sweep
  driver is the thing that needs the "skip if already done" check, not the
  underlying benchmark script.

## Phase 2 re-baseline (2026-07-17/18, fixed build)

All future pruning comparisons use this section's numbers, not G0's. G0 is
kept only as the historical "before the bugs were fixed" reference.

### Provenance bug found and fixed

`bench_baseline.py` and `scripts/phase1/textvqa_llamacpp.py` stamped result
JSON with `git rev-parse HEAD` on the llama.cpp checkout (or, in
`textvqa_llamacpp.py`, a hardcoded string) as "the commit under test." This
silently goes wrong once the checkout moves to a different branch than the
one a given `build*/bin/llama-mtmd-cli` was compiled from — which happened
between the 2026-07-17 16:31 fix-verification session and this one (repo
sat on `mtmd-fix-llava-layer-count` while `build-both/` was still the
`local-test-both` binary). Confirmed empirically: `git rev-parse HEAD` at
session start returned `f104a5d38...` (fixB branch) while `build-both/bin/
llama-mtmd-cli --version` self-reports `5b9058635` (local-test-both) — the
old code would have mis-stamped every result from this session.

Fixed by `scripts/llama_provenance.py` (shared by both scripts):
`resolve_build_provenance(bin, repo)` parses the *binary's own*
`--version` output (authoritative — it's baked in at compile time, printed
to stderr) and resolves the short hash to full via read-only
`git rev-parse <hash>^{commit}`. The repo's checked-out HEAD is also
recorded as a secondary field (`repo_head_commit`,
`repo_head_matches_binary`) so a future mismatch is visible in the JSON
instead of silently wrong. Verified against all four build dirs
(`build`, `build-fixA`, `build-fixB`, `build-both`) — each binary
self-reports exactly the commit its directory name implies (the
build/build-both halves are on record in result JSONs; the fixA/fixB
checks were in-session only, not archived).

Not retroactively fixed: `results/20260717-163502_p2_textvqa_llamacpp_fixed.json`
and siblings from the earlier session carry the old hardcoded
`"commit": "base e8f19cc0..."` (wrong; `build_note` on the same object
correctly says `local-test-both`). Left as-is rather than editing a
published result file after the fact; noted here for anyone reading that
file directly.

### Thermal drift: worse than G0, root-caused, fixed

First two re-baseline attempts (`results/20260717-234532_g2_baseline_fixed.json`,
`results/20260717-235252_g2_baseline_fixed_clean.json`, both build-both,
no cooldown) showed the discarded warmup invocation near G0's numbers
(5392/5421ms prompt-eval) with every timed run already elevated (run1
6192/5623ms, runs 2-6 spanning ~6076-7186ms), and the `uptime` 1-min
load average climbing steeply within each ~90s / 7-invocation block
(2.27 -> 7.72 and 2.36 -> 6.57). A same-session unfixed control
(`results/20260717-234854_g2_baseline_unfixed_control.json`) run
immediately after showed the identical pattern (prompt-eval 6090-7465ms
across its six runs, load 3.48 -> 7.52), ruling out "it's something
about the fixed build" — this is sustained `-t 8` thermal throttling on
the M4 Pro, worse today than during either G0 or the 16:31 session (both
of which had natural gaps between blocks from interactive command entry;
today's back-to-back automated blocks gave the CPU no recovery time).

Fix: added `--cooldown-s` to `bench_baseline.py` (sleep between every
invocation, including after warmup). A 30s cooldown eliminated the drift
almost entirely — see the `_cooled` results below: on the cooled fixed
block, std dropped from ~67-90ms (encode) and ~310-590ms (prompt-eval)
to ~1ms and ~12ms respectively (the cooled unfixed control carries one
isolated outlier run, discussed below). Adopt `--cooldown-s 30` (or
longer) for the keep-ratio sweep, which will run far more back-to-back
cells than this baseline did.

The two uncooled attempts and the uncooled unfixed control remain in
`results/` as honest raw data (nothing fabricated, real executed runs) but
are superseded by the cooled runs below and are not the reported numbers.

### Official numbers (cooled, n=6 each, 30s cooldown)

Fixed build (`build-both`, `local-test-both` @ `5b9058635`):
`results/20260717-235645_g2_baseline_fixed_cooled.json`
- encoder: 709.67 +/- 1.03 ms
- TTFT_llm (prompt eval): 5268.20 +/- 12.50 ms
- TTFT_vlm: 5977.87 +/- 11.81 ms
- encoder fraction of TTFT_vlm: 11.87%
- Amdahl ceiling, simple (1/encoder_fraction): 8.42x
- Amdahl ceiling, refined (keep->0, image-token share of prefill only): 3.76x
- determinism: identical output across all 6 timed runs

Unfixed build (`build`, pinned `e8f19cc0`, same-session control):
`results/20260718-000051_g2_baseline_unfixed_cooled.json`
- encoder: 710.33 +/- 71.88 ms (one outlier run, see below)
- TTFT_llm: 5421.20 +/- 384.44 ms (same outlier)
- One of 6 runs (run3) spiked to encode=857ms/prompt_eval=6204ms with no
  precedent in the surrounding runs (immediate neighbors back at baseline) —
  read as a single transient background blip, not a recurrence of the
  block-level thermal drift above (that pattern is monotonic-ish and
  sustained; this is one isolated sample). Kept in the reported mean/std
  (no data removed); sensitivity check below excludes it explicitly and is
  labeled as such.

Side-by-side vs G0 (`results/20260717-011050_g0_baseline.json`, different
session, cross-session comparison — see caveat):
| metric | G0 (old, unfixed) | G2 fixed (cooled) |
|---|---|---|
| encoder | 692.83 +/- 11.48 ms | 709.67 +/- 1.03 ms |
| TTFT_llm | 5432.82 +/- 117.37 ms | 5268.20 +/- 12.50 ms |
| TTFT_vlm | 6125.66 +/- 119.49 ms | 5977.87 +/- 11.81 ms |
| encoder fraction | 11.31% | 11.87% |
| Amdahl simple | 8.84x | 8.42x |
| Amdahl refined | 3.88x | 3.76x |

Caveat on the cross-session comparison: G0 and G2 were measured on
different occasions (different pre-run thermal/frequency-scaling state);
TTFT_llm is not expected to depend on which build ran it (see paired
comparison below) and its ~3% difference here (5432ms vs 5268ms) is
cross-session variance, not a fix effect. Do not read "TTFT_vlm went down"
as "the fixes made things faster" — it is (small real encoder increase)
minus (larger unrelated cross-session prefill variance).

### Same-session paired fix-cost estimate (the number that isolates the fix)

Isolating what fix-B (running the previously-dropped 23rd vision layer)
actually costs requires same-session pairing, not cross-session comparison
(lesson from the thermal section above — also true for non-thermal
session-to-session variance). Three independent same-session measurements,
increasing rigor:

1. 2026-07-17 16:31 session (`p2_bench_both` vs `p2_bench_master_warm`,
   both warm, no cooldown needed — this session had natural gaps between
   blocks): encoder +5.26%, TTFT_llm +1.98%.
2. 2026-07-18 00:00 session, cooled, raw (includes the run3 outlier above):
   encoder -0.09%, TTFT_llm -2.82% — swamped by the single outlier in the
   6-sample unfixed block; not a usable estimate at n=6 with one bad draw.
3. Same session, outlier excluded as a sensitivity check (n=5 unfixed vs
   n=6 fixed): encoder +4.21%, TTFT_llm +0.07%.

Triangulated: fix-B costs roughly +4-6% encoder time (+4.2%, +5.3%, +5.9%
across the three usable same-session pairings: cooled outlier-excluded,
combined-build warm, fix-B-alone warm; one extra ViT layer of compute),
and TTFT_llm shows no change separable from session variance (+0.1%,
+2.0%, +1.8% across the same pairings — physically ~0 expected: the LLM
prefill consumes whatever embeddings the encoder
produced; how many vision layers computed them is invisible to it). The
correctness fixes are a real but small encoder-side cost, not a prefill
cost.

### TextVQA n=200, fixed build

Not re-run: `results/20260717-163502_p2_textvqa_llamacpp_fixed.json`
already is this measurement (same 200-sample pinned manifest, `build-both`
@ `local-test-both`, n_scored=200, n_failed=0) from the 2026-07-17 16:35
fix-verification session. Re-running would reproduce it exactly (temp=0,
seed=42, same binary/model/data all deterministic; G0 and this session's
`_cooled` runs both independently confirmed bit-identical output across
repeated runs) so it was not repeated. Numbers, already in NOTES.md's fix
verification section above and reconfirmed here:
- llama.cpp fixed: 54.95% (n=200)
- llama.cpp unfixed (stale — the number Task 1 was asked to replace): 56.35%
- paired diff (fixed - unfixed, same 200 samples): -1.40pp, bootstrap 95%
  CI [-4.65, +1.70], 8 wins / 9 losses / 183 ties for llama.cpp fixed
  — statistically null in both directions
  (`results/20260717-171500_p2_textvqa_paired_fixed_vs_unfixed.json`).
- The correctness fixes measurably change representation-level output
  (0.9965 mean cosine vs HF reference, see fix-verification section above)
  but this particular end-task benchmark is too OCR-line-dominated to
  register it; unchanged conclusion from the fix-verification session.

## Pruning acceptance gates (2026-07-18)

Implementation: fork branch `visual-token-pruning` @ `82f2ccb5c`
(`local-test-both` + `--visual-keep`/`--visual-prune-method`). Design doc:
`analysis/g2-hook-design-fixed-graph.md` [private, see top]; public
description of the code as built: `analysis/pruning-implementation.md`.

### Task 0: build contamination and rebuild

The implementation session iteratively recompiled into `build-both/` and
`build/` (`cmake --build`, no reconfigure) while testing the pruning
branch. `build-info.cpp` only regenerates at cmake *configure* time
(`cmake/build-info.cmake`, included at `CMakeLists.txt:124`), so both
binaries kept reporting a stale `--version` (`5b9058635`) while their
`clip.cpp.o`/`llava.cpp.o` object files (confirmed newer than each
directory's `CMakeCache.txt`) actually contained the pruning branch's
code — confirmed directly by `--help | grep visual-keep` returning
matches on both. **This is a real hole in `llama_provenance.py`'s
"trust the binary's --version" design**: that assumption holds for a
binary from a fresh configure+build, not for one patched via incremental
`cmake --build` without reconfigure. `build-fixA`/`build-fixB` were
untouched (correct versions). `build/` (the pinned unfixed baseline) is
contaminated the same way; not rebuilt (nothing downstream needs it —
the committed G2 baseline in `results/` was measured 2026-07-17 ~23:45,
before the 2026-07-18 02:20 pruning commit, so those JSONs are unaffected;
they just can't be re-diffed against the binaries that produced them).

Rebuilt clean: `local-test-both` checked out into a separate git worktree
(`../llama.cpp-worktree-pristine`, `git worktree add`, does not disturb
the fork's main checkout) and fresh-configured+built into
`build-both-pristine/`; `build-prune/` fresh-configured+built from the
main checkout's `visual-token-pruning` HEAD. Both verified two ways
(version string is advisory only, per the above): `--version` matches the
expected commit, **and** `--help | grep visual-keep` is empty for the
pristine build-both and non-empty for build-prune.

### Gate 0.5 (added): determinism floor

Before trusting `np.array_equal` as the Gate 1 operator, confirmed the
CPU vision encode is deterministic run-to-run at `-t 8`: encoded
`cat_336.png` twice on pristine build-both, `np.array_equal` = True, max
abs diff = 0.0. `np.array_equal` is a sound bit-identity test here.
(The original 2026-07-18 dumps were not archived — a gap found in the
2026-07-20 audit; the check was re-run and archived the same day with an
identical bitwise PASS: `results/20260720-214857_gate1_bitwise_cpu.json`,
dumps under `results/raw/20260720-214857_gate1_bitwise_cpu/`.)

### Gate 1: keep=1.0 bit-identity — PASS

`scripts/phase1/dump_llamacpp_embd.py` needed a second ctypes struct
(`mtmd_context_params_pruned`) for the branch's larger
`mtmd_context_params` (two new fields inserted between
`image_max_tokens` and `cb_eval`) — the pre-pruning struct layout would
silently misalign every field from `cb_eval` onward if pointed at
`build-prune`'s dylib. Added `--pruned-abi`/`--visual-keep`/
`--visual-prune-method` flags, selected via the new struct when set.

- Bitwise: pristine build-both vs build-prune `--visual-keep 1.0` (both
  `--visual-prune-method none` and `cls` — the gate only requires
  `visual_keep < 1.0`, so both should no-op): `np.array_equal` = True,
  max abs diff = 0.0, in both cases.
  (The original 2026-07-18 dumps were not archived — a gap found in the
  2026-07-20 audit; the check was re-run and archived the same day via
  `scripts/phase1/gate1_bitwise_archive.py`, again PASS bitwise in both
  cases plus the Gate 0.5 determinism pair:
  `results/20260720-214857_gate1_bitwise_cpu.json`, npy dumps under
  `results/raw/20260720-214857_gate1_bitwise_cpu/`.)
- Timing (cooled, n=5, `--cooldown-s 30`): pristine build-both encode
  721.4±7.7ms / prompt_eval 5306.3±15.7ms; build-prune@keep=1.0 encode
  711.0±1.6ms / prompt_eval 5351.9±25.0ms. Delta -1.44% encode, +0.86%
  prefill — within noise, no systematic direction. Identical generated
  text at temp=0 on both.
  (`results/20260718-024601_gate1_timing_build_both_pristine.json`,
  `results/20260718-024934_gate1_timing_build_prune_keep1.json`.)

### Layer alignment (verified against real config/GGUF values, not asserted)

HF `llava-hf/llava-1.5-7b-hf` vision config: `num_hidden_layers=24`,
`vision_feature_layer=-2` (read directly from the cached snapshot's
`config.json`). GGUF `clip.vision.block_count=23` (parsed directly from
the mmproj file's metadata bytes: type u32, value 0x17=23) — the
conversion script already dropped HF's 24th layer, so GGUF block index
== HF layer index (0-indexed) for blocks 0..22.

HF `hidden_states` is a 25-tuple (index 0 = embeddings, index i =
output after 0-indexed layer i-1); `hidden_states[-2]` = index 23 =
output of HF layer 22. HF `attentions` is a 24-tuple (index i = probs
from 0-indexed layer i); `attentions[-2]` = index 22 = probs from HF
layer 22. Both `[-2]` indices land on **HF layer 22** for different
reasons (the extra embeddings entry in `hidden_states`, not a shared
offset convention) — this is exactly `prune_viz.py`'s own
`cls_scores()`/`hf_reference.py`'s `Ref.tower(..., probs_layer=22)`.

C++ post-fix-B: `max_feature_layer = hparams.n_layer = 23`, loop
`il = 0..22`, last built = `il=22` = `v.blk.22` = HF layer 22 (block
index == HF layer index, established above). **Matches.** Pre-fix-B it
was `il=21` = HF layer 21 — off by one, matching G1's original finding.

### Gate 2: kept-index parity — not literal exact match; root cause characterized, not a pruning-code bug

`MTMD_DEBUG_GRAPH`'s tensor dump (`common/debug.cpp`) truncates every
tensor to 6 elements per dimension (hardcoded `n=3` at the one call
site) — it cannot recover a 576-element score vector or a >6-element
kept set. `scripts/phase1/gate2_kept_index_parity.py` recovers the C++
kept set a different way instead: dump the projector output at
`--visual-keep 1.0` (576 rows, spatial order) and at the ratio under
test (K rows), then nearest-neighbor-match each pruned row back to its
source row (the MLP projector is token-independent, so a kept row's
value is bit-for-bit the same computation as its keep=1.0 counterpart).
Match quality confirmed unambiguous throughout: nearest-match distance
was 9-53% of the ambiguity margin (second-nearest minus nearest, as
`gate2_kept_index_parity.py` defines it) in every one of 15 cells (never
close to ambiguous).

Python reference: `hf_reference.Ref.tower(cls_first=True, n_layers=23,
probs_layer=22)` — exactly `prune_viz.py`'s already-validated
`cls_scores()`, matching the layer-alignment derivation above.

5 images (`assets/phase1/gate2/`, all pre-resized/cropped to exactly
336x336 for pixel-identical C++/Python input: the COCO cats image, three
TextVQA images resized, one native-resolution TextVQA crop) x keep in
{0.5, 0.25, 0.1} = 15 cells. 2/15 cells exact match
(`gate2_cat@0.25`, `gate2_textvqa_002@0.1`). 78 total mismatched patches
across the other 13 cells, out of 2450 total kept-slots evaluated
(sum of K x 5 images) — 3.2% mismatch rate.

Investigated, not just counted. Every mismatch was cross-checked against
a keep=1.0 comparison (Python's full unpruned projector output vs C++'s
`--visual-keep 1.0` output, all 576 tokens, zero pruning logic involved)
to separate "this patch's *encoder representation* already diverges
between the two implementations" from "the pruning-specific code (scoring
branch / top-K / gather) is doing something wrong":

- **37/78 (47%) tie-like**: score gap at the K/K+1 cutoff < 5e-5 (score
  std for a typical image is ~5e-3, so this is two orders of magnitude
  below typical spacing) and the disputed patch's embedding already
  agrees closely (cosine >=0.98) at keep=1.0. Ordinary boundary noise —
  many candidates are near-tied right at the cutoff rank.
- **30/78 (38%) pre-existing encoder divergence**: the disputed patch
  already had cosine <0.98 (many far lower — as low as 0.055-0.90)
  between C++ and Python **at keep=1.0**, i.e. before any pruning code
  runs at all. This is the *same* phenomenon Phase 1 already documented
  (the "Expected numerical floor" note in this file's Phase 1 provenance
  section: F16 mmproj + FA fp16 K/V casts + ggml quick-gelu LUT vs fp32
  reference keeps even the true-matching variant at ~0.998-0.999 mean
  cosine, not 1.0 — previously misattributed here to `hf_reference.py`'s
  docstring) — a mean cosine in that range is
  exactly what a small number of very-low-cosine outlier tokens averaged
  with hundreds of near-perfect ones produces. Confirmed this isn't a
  pruning-branch artifact: Gate 1 already proved build-prune@keep=1.0 is
  bitwise identical to pristine build-both, so this keep=1.0 comparison
  *is* a statement about the fixed graph itself, independent of the
  pruning branch.
- **11/78 (14%) not cleanly classified**: high embedding cosine at
  keep=1.0 (0.988-0.9996, ruling out the "already-diverged token" bucket)
  but a score gap larger than the tie threshold. Plausible read: the raw
  attention-probability score is a narrower, per-head-then-averaged
  quantity and may be more sensitive to small cross-implementation
  numerical noise than the fully-aggregated final embedding — but this
  wasn't verified directly (no C++-side raw score extraction was
  available; see limitation below), so it's reported as unexplained
  rather than asserted.

**Criterion amended (ruling, 2026-07-18):** literal exact-set-match
implicitly assumes identical numerics across two stacks that demonstrably
differ (F16 mmproj + quick-gelu LUT in ggml vs fp32 in the Python
reference), a gap documented since Phase 1, not something introduced by
this gate. The criterion that actually matters is "no divergence
attributable to the pruning code" — which the cross-check above
(tie-like / pre-existing-encoder-divergence / unclassified buckets)
supports, but stops short of proving quantitatively. Closed with one more
check, computed from already-existing data (no new llama.cpp binary
invocations — `scripts/phase1/gate2_epsilon_optimal.py` re-derives
Python scores fresh, deterministic, and reads the mismatch list straight
out of the Gate 2 results JSON):

**Epsilon-optimality of C++'s picks.** For every `cpp_only` mismatch (a
patch C++ kept that the Python reference did not), computed
`gap = python_cutoff_score - python_score_of_cpp_pick`, normalized by
the image's own score std. A small gap means C++'s "wrong" pick is a
near-tied alternative under the reference's own scoring, not a bad one.

- All 39 gaps non-negative (sanity check: C++'s picks are, correctly,
  always at or below the Python cutoff when scored by the reference).
- Overall: max 0.590 std, median 0.008 std, mean 0.045 std.
- Known-diverged-token bucket (n=14): max 0.590, median 0.022 std —
  the one large outlier lives here, on the already-explained bucket.
- **Other bucket (n=25, the one that could reopen the gate): max 0.250
  std, median 0.004 std.** No entry anywhere near 1 std, let alone
  large. C++'s picks are epsilon-optimal under the reference scoring
  even outside the already-explained divergent-token bucket.
  (`results/20260718-043401_p2_gate2_epsilon_optimal.json`.)

**Gate 2: PASS-AMENDED.** Literal exact-set-match does not hold (13/15
cells have at least one mismatch), but every mismatch traces to
cutoff-boundary score noise or the pre-existing (pruning-independent)
encoder-level numerical floor on record since Phase 1, and the
epsilon-optimality check confirms even the unclassified 14% are
near-tied picks, not meaningfully wrong ones. No pattern anywhere
implicates the pruning code (no fixed offset, no consistent direction,
no image-independent recurrence). Scoring branch, top-K, and gather are
correct; the residual mismatch is entirely inherited, not introduced.

**Deferred (future work, not blocking):** direct extraction of the C++
scoring branch's raw `cls_scores` values (a ctypes `ggml_tensor` struct
binding to intercept `cb_eval`) would let the 14% unclassified bucket be
attributed with certainty instead of by inference from embedding cosine.
Not needed to close Gate 2 given the epsilon-optimality result above;
worth building if a future change to the scoring branch needs finer-grained
debugging than row-matching + keep=1.0 cross-checks can provide.

Full data: `results/20260718-025754_p2_gate2_kept_index_parity.json`,
`results/20260718-043401_p2_gate2_epsilon_optimal.json`
(+ raw dumps under `results/raw/20260718-025754_p2_gate2_kept_index_parity/`).

## Keep-ratio sweep (2026-07-18)

`scripts/sweep_prune.py` (resumable driver) x `scripts/bench_baseline.py`
(now with `/usr/bin/time -l`-based peak RSS/footprint and KV-buffer-size
capture). build-prune, LLaVA-1.5-7B, keep in {1.0, 0.75, 0.5, 0.25, 0.1,
0.05}, n=5 + warmup, `--cooldown-s 30`, otherwise the frozen G2 config.
All 6 cells clean on the first pass, tight variance throughout except the
keep=1.0 cell (see below). Full table, curves, and methodology notes:
`results/p2_sweep_report.html` (also published as an artifact this
session). Raw per-cell JSONs: `results/*_p2_sweep_keep*.json`. Analysis:
`scripts/sweep_analysis.py` -> `results/p2_sweep_analysis.json`.

**Headline:** TTFT_llm speedup 1.0x -> 5.25x (keep=1.0 -> 0.05), realizing
88-100% of the theoretical ceiling (H1: linear-in-token-count prefill
scaling) at every ratio in this main {1.0..0.05} range (the later
sub-0.05 extension cells realize 73-80% — see the H2 sections below).
TTFT_vlm falls monotonically throughout
the tested range - no break-even where pruning overhead exceeds savings
was observed (H2 candidate not located within {1.0..0.05}; if a
break-even exists it's below keep=0.05, not reached here). Encoder share
of TTFT_vlm triples, 12.1% -> 39.1%, because encoder time is nearly flat
(742.8ms -> 660.4ms, all 576 patches cross all 23 ViT layers regardless
of keep ratio - pruning only shrinks the post-encoder token count) while
prefill collapses around it (5407ms -> 1030ms).

**Qualitative degradation, unprompted finding:** generated text (temp=0,
same image, same prompt) is byte-identical across keep in {1.0, 0.75,
0.5, 0.25} ("two cats lying on a pink couch..."). At keep=0.1 it drifts
(leads with "a couch", drops "sleeping peacefully" - same cats, softer
phrasing). At keep=0.05 (29 image tokens) the model hallucinates: "a
couch with two remote controls" in place of the two cats. Single image,
not a systematic eval, but a real failure mode surfaced by the sweep
itself, worth carrying into the eventual accuracy work rather than only
reporting speedup.

**Prune-overhead isolation** (methodology per this session's ruling: fit
`encode_ms = A + B*K` over the pruned cells only, keep<1.0, since
keep=1.0 runs a structurally different code path with the branch gated
off entirely - extrapolate to K=576, subtract the *measured* keep=1.0
encode_ms; the difference isolates the scoring/top-K/gather branch's
cost since the two quantities differ only by its presence):

- Fit (K=29..432, n=5): A=657.44ms, B=0.0806ms/token, R²=0.9918,
  max|residual|=1.84ms - an excellent linear fit within its own range.
- Fitted encode_ms at K=576: 703.84ms. Measured keep=1.0: 742.80ms.
  Point-estimate overhead: **-38.96ms** (fit predicts *less* time than
  what the genuinely-unpruned path measured).
- **Not reported as a real negative-cost effect - it isn't distinguishable
  from noise.** The keep=1.0 cell's own run-to-run std is 32ms, roughly
  the same magnitude as the estimate itself, and is visibly higher than
  every pruned cell's std (1-6ms): raw encode_ms across its 5 runs was
  730/709/722/775/778ms, drifting upward within the cell despite the 30s
  cooldown (load average rose 2.0->3.7 over the course of just this one
  cell). Most likely explanation: mild residual thermal noise specific to
  this cell (first in the sweep), not a genuine effect. Also worth
  flagging: K=576 is 144 tokens beyond the fit's own max (432), so this
  is an extrapolation, not an interpolation - a tight in-range fit doesn't
  guarantee accuracy 33% past its domain.
- **Honest reading:** the scoring+selection branch's added cost is small
  enough to be lost in single-cell measurement noise at this precision -
  not proven to be ~0ms, but bounded to a small fraction of encode_ms
  (which itself is ~660-740ms) either way. A cleaner isolation would need
  either a much larger n on the keep=1.0 cell specifically, or the
  deferred ctypes raw-op-timing tool (Gate 2's future-work item) applied
  to time the scoring branch's ops directly rather than inferring their
  cost from a fit residual.

**Two more findings from the same sweep data, not called out in the
original summary** (sourced from `results/p2_sweep_report.html`'s embedded
`DATA` / `results/p2_sweep_analysis.json` - no new runs, both re-verified
directly from the committed JSON before writing this):

- **Decode speed improves with pruning.** `decode_tok_per_s_mean` rises
  41.21 -> 50.03 tok/s (+21.4%) from keep=1.0 to keep=0.05, monotonically
  across every intermediate ratio (44.02 / 45.38 / 47.90 / 49.65 at keep
  0.75/0.5/0.25/0.1). Mechanism: decode attends the full KV cache at every
  step, and fewer image tokens occupying that cache means less per-step
  attention work - a genuine secondary benefit of pruning, distinct from
  and additional to the TTFT story above. Not something the sweep was
  designed to measure; it fell out of `decode_tok_per_s`, which was
  already being captured for sanity.
- **Peak memory does NOT scale with kept tokens - refutes the
  plan's prediction.** `peak_footprint_mib_mean` moves only 6659.2 ->
  6525.5 MiB (-2.0%) despite K dropping 576 -> 29 (-95%). Root cause,
  visible in the same rows: `kv_buffer_mib` is a **constant 2048.0 MiB
  across all six cells** - `llama_kv_cache: CPU KV buffer size` is
  allocated by context-length capacity at context init
  (`-c`/default n_ctx), not by actual tokens used, so pruning the image
  tokens fed into that cache doesn't shrink its allocation. The ~2% peak
  footprint drop that does happen is presumably compute-buffer/activation
  memory scaling with the smaller prefill batch, not KV. This directly
  contradicts `vtp-cpu-plan-v2.md` [private, see top]'s prediction that KV/prefix memory
  would scale ~linearly with kept tokens as "a clean, unsurprising win" -
  per the plan's own falsifiability rule, reported as refuted, not
  glossed over. (Note: I could not locate that exact prediction in the
  current `vtp-cpu-plan-v2.md` [private, see top] - see that file's own update for the
  discrepancy.) The prediction's origin could not be pinned down
  (2026-07-20 audit): it is not in the current plan text, the plan files
  were never git-tracked, and `git log -S` finds no committed version
  containing the quoted phrase - most likely an earlier local draft or a
  planning conversation not captured in the repo. Recorded with that
  uncertainty rather than asserting a source.

## Sweep extension for H2 (2026-07-18)

Extended the same sweep (same driver, same image/prompt, same frozen
config, n=5+warmup, `--cooldown-s 30`) to keep in {0.03, 0.02, 0.015,
0.01} (K = max(1, round(576*keep)) = 17/12/9/6 image tokens) to chase
down the H2 break-even the original {1.0..0.05} range didn't locate.
`scripts/sweep_prune.py`'s resumability worked as designed: all 6 prior
cells correctly skipped, only the 4 new ones ran. K values confirmed
exactly via `n_prompt_tokens` (34/29/26/23 = K+17 text tokens each,
matching the formula precisely). Full analysis:
`scripts/sweep_analysis.py` (extended with per-cell min/max and a
dual-fit comparison), `results/p2_sweep_analysis.json`,
`results/p2_sweep_report.html` (republished at the same artifact URL).

**H2 status: TTFT_vlm's mean stops decreasing and gets substantially
noisier below keep~0.05 - what causes that is not resolved.** Mean TTFT_vlm
minimum is at keep=0.05 (1690.5ms); every tested ratio below that is
higher: keep=0.03 -> 2566.0ms (+52%), keep=0.02 -> 2024.3ms (+20%),
keep=0.015 -> 2393.2ms (+42%), keep=0.01 -> 2068.2ms (+22%).

**Established:** thermal/background-load confounds are ruled out -
`load_avg_1_5_15_at_start/end` stayed flat (~1.9-2.8; final reading 2.77)
across all 4 new cells, no drift signature like the earlier keep=1.0
cell. Run-to-run variance genuinely explodes at this token scale:
encode_ms std jumps from ±1-6ms (every pruned cell, keep 0.75-0.05; the
keep=1.0 cell sat at ±32ms from its own load drift) to ±65-117ms;
prompt_eval std to ±261-503ms.

**Not established:** that the mean's rise reflects H2's actual mechanism
- pruning-branch overhead (scoring/top-K/gather) genuinely exceeding the
savings from fewer tokens - as opposed to OS-level measurement noise
simply becoming the dominant contributor once total runtime drops under
roughly 2s, inflating the *mean* via occasional slow outlier runs while
the *true* achievable time may still be flat or declining. Two pieces of
evidence favor the noise-dominance explanation over a clean algorithmic
floor: the curve is non-monotonic below keep=0.05 (keep=0.03 is higher
than keep=0.015 and keep=0.01 despite having *more* tokens, not fewer -
not what a smooth compute-overhead mechanism would produce), and the best
individual runs at keep=0.02 (1630ms) and keep=0.01 (1576ms) actually
undercut keep=0.05's mean (1690.5ms) entirely. A genuine algorithmic
break-even should show a comparatively tight, monotonic rise past the
turning point, the way the K>=29 decline itself was tight (±1-6ms encoder
std over the pruned K=29-432 cells); what's
observed instead - wide, non-monotonic, with the "good" tail overlapping
the pre-turnaround floor - is the signature of a noise-dominated regime,
not a resolved one. Did not run additional repeats to settle this (matches
the requested protocol, n=5); recording it as an open question rather than
picking the more dramatic reading.

**Prune-overhead fit collapses when extended - reported, not hidden.**
Refit `encode_ms = A + B*K` two ways: the original range (K=29-432,
keep 0.75-0.05) still gives A=657.44ms, B=0.0806ms/token, R²=0.9918,
max|residual|=1.84ms - unchanged, excellent. Extending to all pruned
cells (K=6-432, adding the four new points): A=738.81ms,
B=-0.1737ms/token, **R²=0.1502**, max|residual|=133.55ms - the fit
degrades badly once K<29 is included; the slope even flips sign. The
linear model that worked so well over the original range does not
extrapolate into the noisy tiny-K regime. Both fits are kept in
`results/p2_sweep_analysis.json` and shown side by side in the report
(blue = original range, orange = extended, with the four new points
marked in red) rather than silently replacing the good fit with the
degraded one. The scoring+selection-overhead point estimate from the
extended fit (-104ms at K=576) is not more reliable than the original
range's (-38.96ms) - if anything less, given R²=0.15.

**Qualitative degradation continues past keep=0.05, and gets stranger,
not better** (temp=0, same image/prompt, generated text saved every
cell): keep=0.03 elaborates the keep=0.05 hallucination ("a TV remote and
a video game remote" vs plain "two remote controls"); keep=0.02 produces
a hybrid ("two cats... each with a remote control in their paws");
keep=0.015 drops the cats again ("two remote controls... white in
color"); keep=0.01 (6 tokens) breaks completely - "The image consists of
two photographs... a black and white image of a man standing in a
field", content with no relation to the input image at all. Single
image, not a systematic eval, but a clear escalating pattern, not noise.

**Framing, explicit per the request:** H2's precondition - is there a
point where TTFT_vlm stops improving - is measured: yes, around
keep~0.05. H2's actual claim - that this happens *because* pruning
overhead exceeds savings - is not established; it's equally consistent
with measurement noise dominating once runs drop under ~2s, and the
non-monotonic pattern below the floor leans toward that reading, not
away from it. The practical conclusion holds regardless of which
explanation is correct: no ratio below keep~0.05 is worth using, both
because further gains are unproven (real or measurement artifact, either
way nothing usable is demonstrated below there) and because outputs are
already unreliable at keep=0.05 itself, before the ambiguous region even
starts.

## x86 CPU platform sweep (GitHub Actions, 2026-07-18)

Cross-platform replication of the original 6-cell keep-ratio sweep (keep
in {1.0, 0.75, 0.5, 0.25, 0.1, 0.05} - the sub-0.05 H2-chasing ratios were
deliberately excluded, per the earlier ruling that they're not worth
re-litigating), run via `.github/workflows/x86-cpu-sweep.yml` (manual
`workflow_dispatch`, workflow committed at `5823004`) on a GitHub Actions
Linux runner. Results committed back to the repo by the workflow itself
at `f211e51`.

### Platform and build

- Runner platform tag: `github-actions-x86-shared`. Intel(R) Xeon(R)
  Platinum 8573C, 4 vCPU, ~15.6 GiB RAM, Linux 6.17.0-1020-azure
  (`cpu_env_info()` added to `bench_baseline.py` for this run, reading
  `/proc/cpuinfo`/`nproc`/`/proc/meminfo` - the M4 runs used `sysctl`,
  which is macOS-only).
- Build: `cmake -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=OFF`, CPU-only,
  **no BLAS backend configured**. This is a real, deliberate config
  difference from the M4 build (which links Apple Accelerate), not just
  a CPU-architecture difference - keep it in mind when reading the
  absolute-number comparisons below.
- Provenance: `waleedabujaish/llama.cpp` checked out at branches
  `visual-token-pruning` and `local-test-both`. Workflow's "Verify pinned
  commits" step asserts `git rev-parse HEAD` equals the recorded SHA for
  both checkouts before building anything
  (`5b90586353cadd295e46c23118c1329cfdc86d3c` /
  `82f2ccb5cc4c12f610726c71a6f941c64e11daac`) - both matched. Binary
  `--version` cross-checked against `--help | grep visual-keep`
  presence/absence on both builds (pristine vs prune), per the two-signal
  discipline established after the Task 0 build-contamination incident
  above.
- **`local-test-both` had never been pushed to `origin`** (this file
  already says so, "Fix verification session" above: "local-only octopus
  merge, never pushed"). The first workflow run failed after 38s at the
  checkout step (per the GitHub Actions run history; not archived
  in-repo) for exactly this reason - the branch didn't exist on the
  remote for `actions/checkout` to resolve. Fixed by pushing the
  existing, already-validated local branch to `origin` - no code change,
  no new commit; same SHA that Gate 1/Gate 2 on M4 already validated.

### Gate 1 (keep=1.0 bit-identity): PASS

Run as an inline workflow step (pristine vs prune@keep=1.0,
`np.array_equal` on the projector output for `assets/phase1/cat_336.png`)
that `exit 1`s on any mismatch - a green "Run keep-ratio sweep" step is
itself proof this passed. Not persisted as a separate results JSON the
way the M4 Gate 1 was
(`results/20260718-024601_gate1_timing_build_both_pristine.json`); only
the workflow run log records it structurally on this platform.

### Sweep results (n=5 + warmup per cell, `--cooldown-s 0`)

| keep | K | encode_ms (mean±std) | ttft_llm_ms (mean±std) | speedup_ttft_llm | frac_ceiling_h1 | decode_tok/s |
|---|---|---|---|---|---|---|
| 1.00 | 576 | 2182.6 ± 2.1 | 13243.2 ± 63.4 | 1.00x | - | 4.31 |
| 0.75 | 432 | 2138.6 ± 5.9 | 10741.0 ± 89.0 | 1.23x | 77.8% | 4.38 |
| 0.50 | 288 | 2107.6 ± 5.5 | 7988.6 ± 18.8 | 1.66x | 81.7% | 4.46 |
| 0.25 | 144 | 2079.0 ± 5.0 | 5575.8 ± 16.7 | 2.38x | 79.5% | 4.64 |
| 0.10 | 58 | 2067.4 ± 13.4 | 3865.0 ± 23.2 | 3.43x | 81.1% | 4.71 |
| 0.05 | 29 | 2067.6 ± 20.6 | 3310.4 ± 28.6 | 4.00x | 81.3% | 4.70 |

`identical_output: true` (bit-identical generated text across the 5 timed
runs) on every cell. Full data:
`results/20260718-08{4124,4343,4545,4729,4858,5015}_p2_sweep_x86_keep*.json`,
`results/p2_sweep_x86_analysis.json`.

**Prune-overhead fit** (same methodology as the M4 sweep, `encode_ms = A
+ B*K` over the pruned cells): A=2057.59ms, B=0.1811ms/token, R²=0.9849,
max|residual|=4.76ms - a tight fit, same shape as M4's original-range fit.
Fitted encode_ms at K=576: 2161.91ms; measured keep=1.0: 2182.6ms; point
estimate of scoring+selection overhead: **-20.69ms**. Same sign as M4's
original-range estimate (-38.96ms) and, like that one, not distinguishable
from noise at this precision - the keep=1.0 cell's std (2.1ms) is small
here, but the estimate itself is still a small fraction of encode_ms
(~2070-2185ms) either way. Only one range is reported (no sub-0.05 cells
were run on this platform, so there's no "extended fit" to compare
against, unlike the M4 H2-extension section above).

**Decode speed**: 4.31 -> 4.70 tok/s (+9.1%) from keep=1.0 to keep=0.05,
monotonic except the last step (keep=0.05's 4.7042 sits fractionally
below keep=0.1's 4.7103 - within noise). Same direction as the M4 finding
(+21.4% there), smaller magnitude here. Plausible contributors to the
size difference - the 4-core x86 box vs M4's 8P+4E cores changing the
relative per-decode-step attention cost share, or the shared runner's
contention adding noise to the decode-speed measurement itself - are not
distinguished; reported as direction-consistent, not as a comparable
ratio.

**Fraction of theoretical ceiling (H1)**: 77.8-81.7% here across keep
0.75-0.05, vs 87.8-99.9% on M4 at the same ratios (99.9% is M4's
keep=0.75 cell, where the platform gap is widest). A real, meaningfully
sized gap - but this run sat on a heavily loaded shared GitHub Actions
runner (1-min `load_avg` 5.5-7.2 throughout: 5.53 at sweep start, peaking
at 7.20 after the first cell, 7.02 at the end - recorded in every result
JSON's `environment` block), while
the M4 runs were on a dedicated, otherwise-idle machine. Contention on a
shared runner could suppress the achieved fraction of ceiling below what
a dedicated x86 box would show, independent of anything about the x86
architecture itself. Not resolved which explains the gap; reported, not
asserted as an architecture effect.

**Memory**: `max_rss_mib`/`peak_footprint_mib` are `null` on every x86
cell - `/usr/bin/time -l` is macOS-only and `bench_baseline.py`'s
`use_mem_wrapper` auto-skips it on Linux by design. The M4 finding ("KV
buffer size is constant across keep ratios, peak memory does not scale
with kept tokens") is not independently checked on this platform.

### What this run establishes

Every headline finding from the M4 sweep replicates in *direction* on a
second, architecturally different CPU (x86 Xeon vs ARM M4 Pro, no BLAS
backend vs Apple Accelerate): TTFT_llm speedup grows monotonically with
pruning, decode speed improves with pruning, output determinism holds,
Gate 1 bit-identity holds. Absolute numbers are not directly comparable
to M4's - different core count, different BLAS configuration, a shared/
contended runner instead of a dedicated machine - so this is a
qualitative generalization check (the effect isn't an M4-only artifact),
not a second controlled quantitative data point for the same claim. A
controlled x86 comparison (dedicated hardware, matched BLAS backend)
remains a possible future addition if a precise cross-platform number is
ever needed.

## GPU platform sweep (Kaggle P100, 2026-07-18)

The GPU half of H1 - the actual comparison the plan has been waiting on
("CPU fraction-of-ceiling vs GPU's, where dispatch overhead should make
pruning capture less of its theoretical benefit"). Run via
`notebooks/kaggle_gpu_sweep.ipynb` on a Kaggle GPU P100 session, built
with `-DGGML_CUDA=ON`. Real, executed run - not the notebook I originally
handed off; the version that actually ran had three bugs fixed live by
running it (see the notebook's own commit history and
`notebooks/README.md`): the GPU-offload check was missing
`--chat-template vicuna` (the GGUF has no embedded template),
`sweep_prune.py`'s underlying `bench_baseline.py` was looking for the
model at a relative `models/` path that didn't match where this notebook
downloaded it (fixed via a symlink), and `--extra-arg -ngl` (space form)
crashes argparse when the value itself starts with a dash - confirmed by
reproducing it directly - fixed via `--extra-arg=-ngl`.

### Platform and build

- `platform_tag: kaggle-gpu-tesla-p100-pcie-16gb`. Tesla P100-PCIE-16GB,
  16384 MiB, driver 580.159.04, CUDA toolkit 12.8. Host: Intel Xeon
  (Kaggle CPU node), 4 cores.
- Build required the `-DGGML_CUDA_NO_VMM=ON` fallback (see
  `notebooks/kaggle_gpu_sweep.ipynb`'s section 6/6a for why: CMake's
  `FindCUDAToolkit` couldn't resolve `CUDA::cuda_driver` on this
  container image even after widening the driver-library search: this
  flag sidesteps the dependency entirely by disabling CUDA VMM pooling
  in ggml, verified against ggml's own CMakeLists.txt to be exactly what
  gates that link requirement). Recorded transparently in every result
  JSON's `environment.build` string, not silently mixed in.
  `bin_commit`: `82f2ccb5c` (visual-token-pruning, matches the pinned
  SHA).

### Gate 0.5 (GPU determinism floor) and Gate 1: both PASS, bitwise

Unlike the x86 CPU run, this platform's determinism wasn't assumed - the
notebook checks it first (`results/raw/kaggle_gpu_gate_checks/`,
`det_run1.npy`/`det_run2.npy`): **bitwise identical across 2 runs**
(`np.array_equal` = True, max abs diff = 0.0). This P100/build combination
turned out to be run-to-run bit-reproducible, so Gate 1 used the strict
`np.array_equal` criterion (not the cosine fallback the notebook has
ready for a GPU that isn't deterministic): pristine vs
prune@`--visual-keep 1.0` - **bitwise identical, max abs diff = 0.0**.
Both raw dumps in `results/raw/kaggle_gpu_gate_checks/`.

### Latency sweep - the actual H1 GPU-vs-CPU comparison

`n=5+warmup`, `--cooldown-s 5` (not CPU's 30s - see the notebook's
config-cell reasoning), same 6 ratios, `-ngl 999`.

| keep | K | encode_ms | ttft_llm_ms | speedup | frac_ceiling_h1 | decode_tok/s |
|---|---|---|---|---|---|---|
| 1.00 | 576 | 141.2 ± 5 | 1139.3 ± 5 | 1.00x | - | 42.89 |
| 0.75 | 432 | 148.2 ± 6 | 952.0 ± 15 | 1.20x | 67.7% | 43.32 |
| 0.50 | 288 | 146.0 ± 5 | 898.4 ± 5 | 1.27x | 43.5% | 43.32 |
| 0.25 | 144 | 145.2 ± 4 | 704.2 ± 7 | 1.62x | 52.4% | 43.81 |
| 0.10 | 58 | 144.8 ± 5 | 587.5 ± 7 | 1.94x | 55.4% | 43.80 |
| 0.05 | 29 | 144.2 ± 4 | 576.4 ± 5 | 1.98x | 53.6% | 43.83 |

`identical_output: true` on every cell. Full data:
`results/*_p2_sweep_kaggle_gpu_keep*.json`,
`results/p2_sweep_kaggle_gpu_analysis.json`.

**H1, answered.** Fraction of theoretical ceiling on GPU is 43.5-67.7%,
substantially below M4's 87.8-99.9% and x86's 77.8-81.7% at the same
ratios. This is exactly the pre-registered H1 prediction
(`vtp-cpu-plan-v2.md` [private, see top] §1: "dispatch overhead should make pruning capture
less of its theoretical benefit" on GPU) - confirmed, not just plausible.
Mechanism: absolute prefill time on this GPU is already very fast
(1139ms unpruned vs CPU's several seconds), so fixed per-call overhead
(kernel launch, memory allocation, the non-prunable parts of the
pipeline) is a much larger fraction of total time and caps how much of
the token-count reduction actually shows up as wall-clock speedup. The
`frac_ceil_h1` curve is also non-monotonic (67.7% -> 43.5% -> 52.4% ->
55.4% -> 53.6%) unlike CPU's smoother curves - std devs are tight
(5-15ms) so this doesn't look like measurement noise, but the cause
isn't investigated further here; flagged, not explained away.

**Prune-overhead fit**: A=143.98ms, B=0.00896ms/token, R²=0.945,
max|residual|=0.56ms - a tight fit. Fitted encode_ms at K=576: 149.14ms;
measured keep=1.0: 141.2ms; scoring+selection overhead: **+7.94ms**.
Unlike both CPU platforms (where the estimate was negative and not
separable from noise - on M4 comparable to the keep=1.0 cell's own ±32ms
std, on x86 a ~1% fraction of total encode time),
this is **positive and likely a real, resolvable signal**: residual std
here is 0.33ms, more than an order of magnitude smaller than the 7.94ms
estimate itself. Reading: GPU's much smaller absolute encode_ms
(~141-149ms vs M4's ~660-743ms and x86's ~2067-2183ms) makes the same
fixed-cost scoring/top-K/
gather branch a proportionally larger and more measurable fraction of
total time here, rather than the branch itself costing more in absolute
terms.

**Decode speed**: 42.89 -> 43.83 tok/s (+2.2%) from keep=1.0 to
keep=0.05, direction-consistent with both CPU platforms (M4: +21.4%,
x86: +9.1%) but much smaller. Same mechanism read as the ceiling-fraction
finding: GPU attention over the KV cache is already fast and parallel,
so fewer image tokens occupying it matters much less than it did on
CPU's more serially-bottlenecked decode path.

### Accuracy sweep - full 200-sample curve, all 6 ratios, paired significance test

`textvqa_keep_sweep.py` used **server mode successfully** (equivalence
probe passed, 6 `llama-server` loads instead of ~1200 CLI invocations) -
the first real confirmation this path works, not just the CPU-side
design. Zero failures across all 1200 (200 samples x 6 ratios) scored
predictions.

| keep | acc_mean | n |
|---|---|---|
| 1.00 | 54.4% | 200 |
| 0.75 | 54.4% | 200 |
| 0.50 | 55.6% | 200 |
| 0.25 | 54.4% | 200 |
| 0.10 | 52.7% | 200 |
| 0.05 | 51.7% | 200 |

Raw means alone are close relative to the metric's per-sample std
(~47-48%, expected for a near-binary soft-VQA score) - matching this
project's established discipline for TextVQA comparisons, not reading
raw means as significant on their own. Paired bootstrap (same 200
samples, same methodology as `textvqa_llamacpp.py`'s fixed-vs-unfixed
comparison, 10000 resamples, 95% CI), vs the keep=1.0 baseline:

| keep | mean diff vs keep=1.0 | 95% CI | wins | losses | ties |
|---|---|---|---|---|---|
| 0.75 | +0.00pp | [-3.00, +3.00]pp | 4 | 4 | 192 |
| 0.50 | +1.15pp | [-2.55, +4.85]pp | 9 | 6 | 185 |
| 0.25 | -0.10pp | [-4.15, +3.85]pp | 10 | 12 | 178 |
| 0.10 | -1.80pp | [-6.00, +2.35]pp | 9 | 16 | 175 |
| 0.05 | -2.70pp | [-7.65, +2.20]pp | 12 | 19 | 169 |

(Archived 2026-07-20:
`results/20260720-215027_p3_textvqa_kaggle_gpu_paired_bootstrap.json`,
written by `scripts/phase1/textvqa_paired_bootstrap.py`. The original
in-session computation was not saved - an audit-found gap; the archived
recomputation from the committed preds files reproduces this table
exactly at seed 42, numpy default_rng, 10000 resamples.)

**None of the six ratios show a statistically significant accuracy
difference from keep=1.0 at n=200** - every CI crosses zero, including
the most aggressive ratio (keep=0.05). The loss/win split does lean
toward degradation as keep decreases (4/4 tied at keep=0.75, drifting to
12W/19L at keep=0.05), directionally consistent with pruning cost, but
this is the same "directionally consistent, not statistically resolvable
at n=200" pattern already seen twice elsewhere in this project (fixed-
vs-unfixed: -1.40pp CI [-4.65,+1.70]; llama.cpp-vs-HF: -2.15pp CI
[-7.0,+2.75]) - reported as such, not overclaimed. This is the first
systematic (not single-image) accuracy-vs-keep-ratio measurement on the
C++ path, closing the PENDING item `vtp-cpu-plan-v2.md` [private, see top] §3/§4 flagged
after the M4 sweep's single-image hallucination finding raised its
priority.

**Qualitative check across platforms (corrected 2026-07-20 - the
original version of this paragraph claimed byte-identity at every ratio,
which the committed sweep JSONs contradict).** Same single-image test
(COCO cats) as the latency sweep. The keep=0.05 hallucination - "The
image features a couch with two remote controls placed on it" in place
of the two cats - IS byte-identical on all three platforms, so that
specific failure mode is a property of the pruning ratio, not of any one
backend's kernels. Full byte-identity across platforms, however, holds
ONLY at keep=0.05 (1 of 6 ratios): comparing `generated_text_first_run`
across the committed per-cell JSONs, GPU differs from both CPU platforms
at keep=1.0 (with no pruning code active at all), x86 differs at
keep=0.75/0.5/0.25, and GPU differs at keep=0.1 - same scene, different
phrasings. Cross-platform generation is backend-sensitive in general;
the parity section below quantifies that properly over 200 samples.

Full data: `results/*_p3_textvqa_kaggle_gpu_keep*_summary.json`,
`results/raw/p3_textvqa_kaggle_gpu_keep*.preds.jsonl`,
`results/20260720-215027_p3_textvqa_kaggle_gpu_paired_bootstrap.json`.

## CPU-vs-GPU accuracy parity spot-check (M4, 2026-07-19)

The single-image latency test showed the keep=0.05 hallucination
reproducing byte-identically across M4/x86/GPU (full text identity held
only at that ratio - see the corrected paragraph above), and that was
one image, one sample. This checks backend agreement systematically: a
local M4 run of `textvqa_keep_sweep.py` on the SAME
pinned 200-sample manifest and 6 ratios as the Kaggle GPU run (server
mode throughout - equivalence probe passed, consistent with Gate 0.5's
already-established CPU determinism), compared per-sample against the
already-committed GPU results via a new script,
`textvqa_cpu_gpu_parity.py`.

### Aggregate accuracy: close, mild GPU lean well inside noise

| keep | CPU acc | GPU acc | diff (GPU-CPU) |
|---|---|---|---|
| 1.00 | 54.4% | 54.4% | +0.00pp |
| 0.75 | 54.8% | 54.4% | -0.30pp |
| 0.50 | 54.9% | 55.6% | +0.65pp |
| 0.25 | 53.7% | 54.4% | +0.70pp |
| 0.10 | 51.5% | 52.7% | +1.20pp |
| 0.05 | 51.5% | 51.7% | +0.30pp |

Max difference 1.20pp, well inside the per-cell noise floor already
established for this manifest size (n=200, ~±3.5pp SE - see the GPU
sweep's own paired-bootstrap section above). GPU is nominally higher at
4 ratios, CPU at 1, tied at 1 (corrected 2026-07-20; previously
miscounted as 3/2/1) - a mild GPU-ward lean, with every difference well
inside the noise floor.

### Per-sample text agreement: high, and it's the real content that agrees

| keep | exact match | near match (normalized) | correctness-divergent |
|---|---|---|---|
| 1.00 | 98.5% | 98.5% | 0 |
| 0.75 | 96.0% | 96.0% | 5 |
| 0.50 | 95.5% | 95.5% | 3 |
| 0.25 | 94.5% | 94.5% | 5 |
| 0.10 | 95.0% | 95.0% | 4 |
| 0.05 | 91.5% | 91.5% | 5 |

**Near-match rate equals exact-match rate at every single ratio** - when
CPU and GPU text differs, normalization (the same `vqa_normalize` used
for scoring: lowercase, strip punctuation, number/contraction/article
normalization) never reconciles it. Every divergence is a real content
difference, not superficial formatting noise.

Match rate decreases as keep ratio drops - even at keep=1.0 (no pruning
code active at all) 3/200 samples differ between CPU and GPU, though
none of those 3 flip correctness. This matches the corrected
single-image finding above (cross-platform byte-identity held only at
keep=0.05, even for that one sample) - a small,
growing-with-pruning-aggressiveness
fraction of samples do diverge, consistent with floating-point/kernel
differences between backends becoming more consequential as fewer tokens
carry more relative weight in the generation.

**22 correctness-divergent samples total across 1200 comparisons (~1.8%)**
- every one inspected, not just counted (`results/20260719-002506_p3_textvqa_cpu_gpu_parity.json`
  has all 22 with both predictions and both raw scores). Direction split:
  9 CPU-right/GPU-wrong vs 13 GPU-right/CPU-wrong overall (per ratio 3v2 /
  1v2 / 2v3 / 1v3 / 2v3 for keep 0.75/0.5/0.25/0.1/0.05) - partial
  cancellation is *why* the aggregate scores stay close despite real
  per-sample divergence: the errors largely offset in the mean rather
  than one platform being systematically more accurate. Nature of the divergences: mostly
  plausible near-miss OCR-style errors on both sides ("3.99" vs "3.82",
  "648" vs "648-home", "2012" vs "2010", "Honey maid" vs "Hershey's") -
  not wild hallucinations, consistent with small numerical differences
  landing right at a decision boundary rather than either backend being
  qualitatively worse. One question (i=170, "what is the registration of
  this licence plate") flips which platform is "right" between keep=0.25
  and keep=0.10 - the same sample, sensitive to exact numerics at
  different ratios, not a stable per-platform bias.

**Bottom line: aggregate accuracy parity holds cleanly; per-sample
generation parity does not, but the divergence is small, only mildly
directional (9v13 split, every aggregate diff inside the noise floor),
and made of plausible near-misses, not qualitatively different failures.**
The GPU accuracy numbers in the section above are a fair characterization
of the pruning method's behavior, not an artifact of measuring on a
different backend than CPU.

Full data: `results/*_p3_textvqa_m4_cpu_keep*_summary.json`,
`results/20260720-215027_p3_textvqa_m4_cpu_paired_bootstrap.json`
(paired bootstrap vs keep=1.0 on the M4 preds, archived 2026-07-20 —
every CI crosses zero here too),
`results/raw/p3_textvqa_m4_cpu_keep*.preds.jsonl`,
`results/20260719-002506_p3_textvqa_cpu_gpu_parity.json`.

## H2 sub-0.05 GPU extension (Kaggle P100, 2026-07-19)

Same driver, same frozen config, `--cooldown-s 5`, keep in {0.03, 0.02,
0.015, 0.01} (K=17/12/9/6), run via `kaggle_gpu_sweep.ipynb` §13a,
reusing the main sweep's tag-prefix so `sweep_analysis.py` combined it
with the original 6 cells into one 10-point curve automatically.

**Resumability worked via git, not session state, and Gate 0.5/Gate 1
re-verified cleanly.** This was a *fresh* Kaggle session (empty
`/kaggle/working`), yet the original 6 latency + 6 accuracy cells were
correctly skipped rather than re-run - because the results from the
first session were already committed to the repo, and `sweep_prune.py`'s
resumability check found them in the freshly-cloned checkout itself, not
a leftover working directory. Verified byte-identical to what was
already committed before trusting the skip (an in-session check -
`sweep_prune.py`'s own skip logic is existence-only and no comparison
log was archived). Gate 0.5/Gate 1 have no such
skip logic (by design - they're meant to re-verify every run) and did
re-execute, producing `.npy` embeddings **bitwise identical** to the
first session's (compared in-session; the second session's dumps were
not separately archived, so disk holds one copy) - a cross-session
determinism observation that fell out of the resumability design rather
than being a dedicated, archived check.

**Pre-registered prediction (stated before running): a cleaner
break-even than CPU's noise-dominated pattern.** This did not hold in
its clean form.

| keep | K | ttft_vlm_ms (mean±std) | range |
|---|---|---|---|
| 0.050 | 29 | 720.6 ± 10 | (714-738) |
| 0.030 | 17 | 719.6 ± 13 | (710-743) |
| 0.020 | 12 | 728.6 ± 12 | (723-750) |
| 0.015 | 9 | 727.8 ± 12 | (720-747) |
| 0.010 | 6 | 572.5 ± 18 | (563-604) |

What actually happened: TTFT_vlm's mean stays close to flat from
keep=0.1 (732.3ms) through keep=0.015 (727.8ms) - only shallow drift
despite K_image_tokens dropping from 58 to 9 (`n_prompt_tokens` 75 to
26) over that range - then
**drops sharply at keep=0.01** to 572.5ms, lower than every other cell
including keep=0.05's 720.6ms. Traced to which component: `encode_ms`
stays flat throughout this whole range (144-154ms, consistent with the
established finding that encoder cost doesn't depend on keep ratio) -
the drop is entirely in `ttft_llm_ms` (prefill), which itself stays
essentially flat at ~573-576ms from keep=0.05 down through keep=0.015
despite total prompt tokens falling from 46 to 26, then drops to 427.1ms
at keep=0.01 (23 tokens). Looks like a possible discrete effect at very
small batch/token counts (e.g. a kernel-selection or batching threshold
in the CUDA backend) rather than a smooth function of token count -
plausible, not confirmed; not investigated further here.

**Extended-range fit is worse than CPU's, not better - the opposite of
what was predicted.** A=147.75ms, B=-0.0030ms/token, R²=**0.013**,
max|residual|=6.67ms. CPU's own extended-range fit (`NOTES.md`
"Sweep extension for H2") was R²=0.15 - degraded, but this GPU extension
degraded further. The reasoning behind the prediction (a real, tight,
resolvable overhead signal at K=29-432 should extrapolate cleanly) did
not hold once K dropped below 29; whatever's happening at very small K
is not simply "the same fixed cost as a larger fraction of a smaller
total."

**Not the same failure mode as CPU's noise-dominance, either.** CPU's
H2 extension showed run-to-run TTFT_vlm std ballooning to ±307-576ms
below keep=0.05 (encoder std ±1-6ms -> ±65-117ms) - a clear signature of
OS-scheduling noise becoming dominant. Here, TTFT_vlm std stays tight
throughout (±9-20ms) at every ratio,
including keep=0.01 - the *mean* moves in a way that isn't smooth, but
the individual measurements within each cell remain precise. This is a
third, distinct pattern from both the pre-registered break-even and
CPU's noise-dominance story - reported as its own honest finding, not
forced into either bucket. **H2's actual mechanism claim remains
unresolved on GPU too**, for a different reason than on CPU: not because
measurement noise swamps the signal, but because the signal itself
doesn't behave smoothly at the smallest token counts tested.

**Practical conclusion is unchanged regardless:** no ratio below
keep~0.05 is worth using - keep=0.05 already shows real output
degradation (both the qualitative single-image finding and the
statistical accuracy/POPE trends below), so whatever is happening in
this ambiguous sub-0.05 region on either platform doesn't change the
operating recommendation.

Full data: `results/20260719-*_p2_sweep_kaggle_gpu_keep{0.03,0.02,0.015,0.01}.json`,
`results/p2_sweep_kaggle_gpu_analysis.json` (now a 10-cell combined analysis).

## POPE object-hallucination sweep (Kaggle P100, 2026-07-19)

The grounding/hallucination task from the plan, finally run: 300
questions (100 each of POPE's `random`/`popular`/`adversarial`
categories - confirmed those are the real category strings), all 6
keep ratios, via `pope_keep_sweep.py` (server mode throughout, zero
failures across all 1800 scored predictions).

One caveat carried over from pin generation: the 300 questions cover
only **17 unique underlying images**, not the ~100 originally assumed -
"first N per category in streaming order" landed on a front-loaded
cluster rather than spreading out (see the pin-generation commit).
Functionally valid, deterministic, reproducible - just less visually
diverse than intended.

### Overall: accuracy degrades, and the mechanism is interpretable

| keep | accuracy | precision | recall | F1 | yes-ratio |
|---|---|---|---|---|---|
| 1.00 | 85.0% | 90.1% | 78.7% | 84.0% | 43.7% |
| 0.75 | 86.7% | 90.4% | 82.0% | 86.0% | 45.3% |
| 0.50 | 86.0% | 89.1% | 82.0% | 85.4% | 46.0% |
| 0.25 | 85.3% | 91.4% | 78.0% | 84.2% | 42.7% |
| 0.10 | 82.3% | 95.3% | 68.0% | 79.4% | 35.7% |
| 0.05 | 79.7% | 95.9% | 62.0% | 75.3% | 32.3% |

Accuracy is not strictly monotonic at the top (keep=0.75's 86.7% and
keep=0.5's 86.0% both exceed keep=1.0's 85.0% - the same "unpruned isn't
automatically the ceiling" pattern already seen on the TextVQA sweep,
plausibly n=300 sampling noise rather than a real "light pruning helps"
effect) but is cleanly monotonically decreasing from keep=0.75 downward:
86.7% -> 86.0% -> 85.3% -> 82.3% -> 79.7%.

**The degradation has a clear, interpretable direction, not just
generic noise.** As keep decreases: **precision rises** (90.1% ->
95.9%) while **recall falls sharply** (78.7% -> 62.0%), and yes-ratio
drops in lockstep (43.7% -> 32.3%). The model becomes systematically
*more conservative* under aggressive pruning - it says "yes" less often,
which suppresses false-positive hallucinations (the exact failure mode
POPE is designed to probe) at the direct cost of missing real objects
that are actually present (recall). This is a real, mechanistic finding
about *how* pruning degrades this model on this task, not just a report
that accuracy goes down.

### Per-category: adversarial is hardest at every single ratio

| keep | adversarial | popular | random |
|---|---|---|---|
| 1.00 | 81.0% | 87.0% | 87.0% |
| 0.75 | 82.0% | 88.0% | 90.0% |
| 0.50 | 82.0% | 87.0% | 89.0% |
| 0.25 | 82.0% | 87.0% | 87.0% |
| 0.10 | 80.0% | 84.0% | 83.0% |
| 0.05 | 77.0% | 81.0% | 81.0% |

Adversarial (probes whether the model hallucinates objects that are
statistically likely given the rest of the scene, not just any random
absent object) is the lowest-accuracy category at every one of the 6
ratios tested - confirms POPE's own premise that this category is
genuinely harder, and that this holds up under pruning too, not just in
the unpruned baseline.

Full data: `results/*_p4_pope_kaggle_gpu_keep*_summary.json`,
`results/raw/p4_pope_kaggle_gpu_keep*.preds.jsonl`.

## Corrections from the pre-submission audit (2026-07-20)

A full cross-check of every claim in this file and `vtp-cpu-plan-v2.md` [private, see top]
against the committed `results/` artifacts was run ahead of the write-up.
No measured value changed. Corrections were applied in place above (the
originals are in git history); the material ones:

- Cross-platform byte-identity of the single-image generation held only
  at keep=0.05, not "at every ratio" - GPU differed from both CPUs even
  at keep=1.0. The "Qualitative check across platforms" paragraph and the
  parity section's references to it were rewritten.
- The M4 fraction-of-ceiling range quoted in cross-platform comparisons
  was 87.8-93.4%; the correct range over keep 0.75-0.05 is 87.8-99.9%
  (the old range silently dropped keep=0.75's 99.9% cell).
- Parity direction counts corrected: GPU nominally higher at 4 ratios
  (not 3), and the 9-vs-13 correctness-divergence split is now stated.
- The GPU-section claim that both CPU overhead estimates were "smaller
  than the keep=1.0 cell's own std" was wrong on both platforms; the
  uncooled-baseline narrative had quoted warmup values as run1 values.
  Both rewritten from the per-run data.
- The sub-0.05 CPU-vs-GPU noise contrast now compares like metrics
  (TTFT_vlm std ±307-576ms vs ±9-20ms); the conclusion is unchanged.
- A quote previously attributed to `hf_reference.py`'s docstring is this
  file's own Phase 1 note; the memory-prediction provenance claim was
  softened to what the repo can actually support.
- Archiving gaps closed or recorded. Closed: the CPU Gate 0.5 / Gate 1
  bitwise checks were re-run and archived
  (`results/20260720-214857_gate1_bitwise_cpu.json` + npy dumps, PASS
  again), and the GPU-accuracy paired bootstrap is archived
  (`results/20260720-215027_p3_textvqa_kaggle_gpu_paired_bootstrap.json`,
  plus an M4 counterpart from the parity run's preds). Still recorded as
  in-session-only: the MTMD_DEBUG_EMBEDDINGS cross-check, the fixA/fixB
  provenance check, and the second-Kaggle-session comparisons.
- Minor rounding/labeling fixes: x86 decode +9.0% -> +9.1%; ±25.1 ->
  ±25.0; 0.9995 -> 0.9996; "second-nearest distance" -> ambiguity margin;
  x86 load numbers restated from the recorded fields; sub-0.05 load
  envelope 1.9-2.4 -> 1.9-2.8.

## Follow-up experiments, design fixed before running (2026-11-15)

Written on 2026-11-15 before any of the runs below started. No file
tagged `p5_*`, `p6_*` or `p7_*` existed in `results/` when this section
was written. This section was not committed separately before the runs,
so the ordering "design first, runs second" is the author's statement,
not something the git history proves.

### Why

The July study left three gaps a reader will ask about: the
quantization hypothesis (H3) was never tested; the accuracy samples are
small (TextVQA n=200; POPE 300 questions over only 17 images); and the
"GPU" side of H1 is one 2016 Tesla P100 on CUDA.

### Platform (new, not the M4 Pro of the July runs)

MacBook Air, Apple M5 (`Mac17,4`): 4 performance + 6 efficiency cores,
16 GB, macOS 26.6, fanless. Numbers from this machine are never pooled
with the M4 Pro numbers; every comparison below is within this machine.
Platform tags: `apple-m5-air-cpu` (CPU build, `-DGGML_METAL=OFF`, Apple
Accelerate) and `apple-m5-air-metal` (`-DGGML_METAL=ON`, `-ngl 99`).
Same llama.cpp lineage as July: fork commit `82f2ccb5c` (pruning) and
`5b9058635` (fixed, unpruned) for the bitwise gate.

Known weaknesses of this platform, accepted up front:
- Fanless, so sustained load can throttle. The frozen 30 s cooldown is
  kept; per-run values are archived so drift inside a cell is visible.
- The frozen flag set says `-t 8 -tb 8`. On the M4 Pro that meant
  "performance cores only". This machine has 4 performance cores, so
  `-t 8` spans 4 performance + 4 efficiency cores. The flags are kept
  literally identical (as they were on the 4-vCPU x86 runner) rather
  than re-tuned per machine.
- Power source (AC or battery) and low-power mode are recorded in every
  latency JSON (`environment.power`, added to `bench_baseline.py` today).

### Experiments and decision rules

**E1 - bitwise gate on this machine.** `gate1_bitwise_archive.py` on the
CPU builds and on the Metal builds (tags `gate1_bitwise_m5_cpu`,
`gate1_bitwise_m5_metal`). If the Metal encode is not bitwise
deterministic, Gate 1 on Metal is reported as "not applicable
(non-deterministic backend)" with the measured max abs difference, not
as a pass.

**E2 - H3, latency under quantization (CPU).** Keep sweep
{1.0, 0.75, 0.5, 0.25, 0.1, 0.05}, 1 warmup + 5 timed runs, 30 s
cooldown, frozen flags, for three language-model quantizations of the
same second-state repack: Q2_K, Q4_K_M (the July configuration), Q8_0.
The mmproj stays F16 (the only one distributed). Tags
`p5_h3_m5cpu_<quant>_keep<r>`.
Decision rule: H3 (latency part) "holds" if, at every pruned ratio, the
ceiling fraction of Q2_K and of Q8_0 is within 10 percentage points of
Q4_K_M's on this machine. Otherwise it is reported as "does not hold",
with the ratios where it fails.

**E3 - H3, accuracy under quantization.** TextVQA, the pinned 200
samples, keep {1.0, 0.25, 0.1, 0.05}, for Q2_K, Q4_K_M, Q8_0. Tags
`p5_h3_textvqa_<backend>_<quant>_keep<r>`. For each quantization q and
ratio r: delta_q(r) = acc_q(r) - acc_q(1.0), paired on the same samples;
interaction I_q(r) = delta_q(r) - delta_Q4KM(r); paired bootstrap, 10000
resamples, seed 42, 95% CI.
Decision rule: "no detectable interaction" if every CI for I_q(r)
contains 0. This is a statement about n=200 only: an interaction
smaller than several percentage points cannot be detected at this
sample size, and the write-up must say so.

**E4 - H1 on a second GPU backend (Metal), same machine as its CPU
comparison.** The same six-ratio latency sweep on `apple-m5-air-metal`
(Q4_K_M), tags `p6_metal_keep<r>`; the CPU side is E2's Q4_K_M sweep.
H1 predicts the Metal ceiling fraction is below the CPU ceiling fraction
at every pruned ratio. Reported whichever way it comes out. If Metal
realizes as much as the CPU does, the paper's CPU-vs-GPU claim must be
narrowed to the P100/CUDA backend.

**E5 - larger TextVQA sample.** First 1000 validation samples in
streaming order (`assets/phase1/textvqa1000_manifest.jsonl`; its first
200 rows are verified identical to the 200-sample pin), Q4_K_M, keep
{1.0, 0.25, 0.1, 0.05}, paired bootstrap against keep=1.0 as before.
Tags `p7_textvqa1000_<backend>_keep<r>`. No decision rule: this is an
estimate with a tighter interval. If the interval at any ratio excludes
zero, the paper's "no statistically detectable degradation" sentence is
replaced by the measured loss.

**E6 - POPE on more images.** New pin
`assets/phase1/pope900_imgbalanced_manifest.jsonl`: per category, the
first "yes" and first "no" question of each image in streaming order,
300 questions per category (150 images per category, exactly balanced
yes/no). Q4_K_M, keep {1.0, 0.25, 0.1, 0.05}. Tags
`p7_pope900_<backend>_keep<r>`. The July POPE-300 result (17 images) is
kept as is; the new run checks whether its precision-up/recall-down
pattern survives on a more diverse image set.

**Backend for the accuracy runs (E3, E5, E6).** Metal, because the CPU
of this machine would need many hours per cell. This is acceptable only
if E1 passes on Metal or, failing bitwise determinism, the July
CPU-vs-GPU parity finding (aggregate agreement, per-sample divergence of
a few percent) is restated as a caveat on these runs. If the Metal
build misbehaves, the accuracy runs fall back to the CPU build with a
reduced scope, recorded here.

**Order.** Accuracy runs may overlap other work on the machine
(deterministic, not timed). Latency sweeps (E2, E4) run only while
nothing else heavy is running; the load average is in every JSON.

**What is not being run.** A second CLS-based model, a modern CUDA GPU,
a dedicated x86 machine, mmproj quantization. They stay limitations
unless added in a later dated section.

**E7 - warm-process latency (added 2026-11-15, before any E7 run, after
reading the July server logs).** While preparing E2/E4 I recomputed the
July ceiling fractions from `image_decode_ms` and from the archived
accuracy-run server logs (`scripts/warm_server_timing_analysis.py`,
`results/20261115-11503*_warm_server_timing_*.json`). Finding: with
T(r) = F + c*N(r) the ceiling fraction equals 1 - F/T(1.0), and in the
cold-process sweep F is dominated by the first decode call of a fresh
process. In the warm server logs the CPU-vs-GPU gap is still there but
smaller. So the cold-process metric mixes two things: start-up cost
paid once per process, and overhead paid on every request.
E7 separates them on this machine: `scripts/bench_server_warm.py`
starts one llama-server per ratio, sends 1 discarded warm-up request
and 5 timed requests with `cache_prompt: false`, 30 s apart, same image
and prompt as the cold sweep, six ratios, on the CPU build and on the
Metal build (Q4_K_M). Tags `p6_warm_m5cpu_keep<r>`,
`p6_warm_m5metal_keep<r>`. Reported: warm prefill (prompt_ms minus the
encoder time logged for the same request), its speedup and ceiling
fraction, next to the cold numbers from E2/E4. No decision rule; the
paper reports both regimes and says which claims hold in which.

**Amendments to the follow-up design, 2026-11-15 12:50 (after the first
M5 CPU sweep and during the Metal sweep; before E7, before Q8_0/Q2_K).**

1. *Timer definition corrected.* An independent review of the July
   material found, and the source confirms
   (`src/llama-context.cpp`: `t_compute_start_us` is set by the first
   `decode()` and cleared only in `synchronize()`), that llama.cpp's
   "prompt eval time" in `llama-mtmd-cli` runs from the first text-chunk
   decode to the first logits fetch. The vision encoder runs inside that
   window. So the quantity this log and the July analysis files call
   `TTFT_llm` is encoder + LLM prefill, and `TTFT_vlm := encode_ms +
   prompt_eval_ms` counts the encoder twice. No measured value changes.
   From here on: **TTFT** = `prompt_eval_ms` (encoder + prefill, model
   load excluded); **LLM prefill** = `prompt_eval_ms - encode_ms`, per
   run. The July analysis files (`p2_sweep*_analysis.json`) are left as
   they are; `scripts/followup_analysis.py` recomputes both quantities
   from the per-cell JSONs for all platforms, July and November.
   Decision rule E2 (H3 latency, 10 pp) is evaluated on both
   definitions.
2. *Repeat of the M5 CPU Q4_K_M sweep.* The first one
   (`p5_h3_m5cpu_Q4_K_M`) ran while three review agents were working on
   the same machine (1-minute load 1.8-5.9 at cell start; within-cell
   std 1.5-7%). A repeat under quieter conditions is queued after the
   other latency work: tags `p5_h3_m5cpu_Q4_K_M_rep2_keep<r>`. Both are
   kept and reported.
3. *E8 - prefill versus prompt length with llama-bench.* The latency
   effect of pruning does not depend on which tokens are kept, only on
   how many. `scripts/bench_prefill_scaling.py` runs `llama-bench -p
   593,449,305,161,75,46 -n 0 -r 5` (the six prompt lengths of the keep
   sweep; warm, one process, text tokens, no encoder) on the CPU and
   Metal builds. Tags `p8_scaling_m5cpu`, `p8_scaling_m5metal`. Reported
   as a check on the keep-sweep prefill numbers, with its differences
   (text tokens, no image path) stated.
4. *Thread-count sensitivity.* The frozen `-t 8` oversubscribes this
   machine's 4 performance cores (as it did the 4-vCPU x86 runner in
   July, which the July write-up did not state). Three extra CPU cells
   at `-t 4`, keep {1.0, 0.25, 0.05}: tags `p5_m5cpu_t4_keep<r>`.
5. *POPE-900 manifest.* The same review points out that POPE repeats
   its positive questions across the three categories. The pinned
   `pope900_imgbalanced_manifest.jsonl` will be checked for duplicate
   (image, question) pairs before E6 runs; if duplicates are material
   the manifest is replaced by one of unique pairs, and both the check
   and the replacement are recorded here.

**E6 replaced before running (2026-11-15 12:58).** Check from amendment
5: `pope900_imgbalanced_manifest.jsonl` had 900 rows but only 528
unique (image, question) pairs (150 unique positives, each repeated in
all three categories). It was deleted without being run. Replacement:
`assets/phase1/pope3043_unique_manifest.jsonl`, made by
`pope_pin_manifest.py --unique-per-image`: all 500 images of the POPE
test split; per image its distinct positive questions (1,543 in total)
and one negative from each category (1,500); every (image, question)
pair appears once; rows grouped by image. Tags
`p7_pope_<backend>_keep<r>`, ratios in the order 1.0, 0.05, 0.25, 0.1
(0.1 is dropped if time runs out, and that would be recorded here).
Analysis: overall accuracy / precision / recall / yes-rate with a
bootstrap over images; false-positive rate per negative category.
The July POPE-300 result has 174 unique pairs on 17 images; it is kept
and re-analysed with the same image-level bootstrap.

**Amendment 6, 2026-11-15 13:30 (after the Q8_0 sweep, during the Q2_K
sweep).** The Q8_0 fresh-process sweep on the M5 CPU has a large and
noisy fixed cost (one cell with std above 1 s; the 7.2 GB file on a
16 GB machine). To see whether quantization changes prefill scaling
itself, or only the start-up cost of a fresh process, `llama-bench`
(E8) is also run for Q8_0 and Q2_K on the CPU build: tags
`p8_scaling_m5cpu_Q8_0`, `p8_scaling_m5cpu_Q2_K`. The pre-set 10 pp
rule (E2) is still evaluated on the fresh-process sweeps and reported
as it comes out.

**E7 first attempt failed, 2026-11-15 13:47.** `bench_server_warm.py`
expected an "encoded in N ms" log line that only the command-line tool
prints; the server prints none, so the first cell stopped with no result
(by design: the script refuses to record a cell without an encoder
time). Fixed by taking the encoder time of each request from the
timestamps of the server's own log lines ("encoding mtmd batch" to
"decoding image batch 1/n"). The failed attempt's raw directory, which
held only a server log, was removed; the queue was restarted from E7.

**Amendment 7, 2026-11-15 15:36 (after the timing queue finished; this
check is post hoc and exploratory).** The warm `llama-bench` scaling
runs (E8) came out linear through the origin for Q4_K_M (21 + 11.91 N
ms) and Q8_0 (-134 + 10.20 N ms), but Q2_K has a large intercept
(1190 + 8.06 N ms, R2 = 0.9994, small run-to-run spread). A fixed cost
of that size inside a warm process was not expected. One candidate
explanation is the BLAS path of the CPU build (Accelerate): ggml routes
a matrix product to BLAS only when the batch has at least 32 tokens and
converts quantized weights to float on each call, which would be a cost
independent of the token count. If that is the mechanism, prefill time
should jump between 31 and 32 prompt tokens. Check: `llama-bench` on
the CPU build at n_prompt = 8, 16, 24, 31, 32, 33, 40, 46, three
repetitions, no cooldown, for Q2_K and for Q4_K_M; tags
`p9_blas_threshold_m5cpu_Q2_K`, `p9_blas_threshold_m5cpu_Q4_K_M`.
Caveat fixed in advance: the accuracy runs (Metal) are using the
machine at the same time, so absolute times are not comparable with E8;
only a step of several hundred milliseconds at 32 tokens would count as
evidence. Whatever comes out is reported; if there is no step, the
Q2_K intercept is reported as unexplained.

**Amendment 7, outcome of the first attempt, and rerun (2026-11-15
16:43).** The first attempt is not usable. It ran from 15:36 on battery
while the Metal accuracy run held about 11 GB and the system had about
15 GB of swap in use; the laptop then slept from 15:58 to 16:38. The
Q2_K file (`20261115-153614_p9_blas_threshold_m5cpu_Q2_K.json`) shows
3 to 14 s per prompt with standard deviations up to 3.6 s, against
1.5 s at 46 tokens in the quiet E8 run, so the noise is larger than the
step being looked for; by the caveat fixed in advance it is evidence of
nothing. It is kept in `results/` as a record and is not used. The
Q4_K_M part was stopped before it finished and wrote no result file.
Rerun: the accuracy chain was stopped (it resumes from its per-sample
file), the machine is on AC power with 70% memory free. Same prompt
lengths, now five repetitions with a 5 s delay, for Q2_K, Q4_K_M and
Q8_0; tags `p9b_blas_threshold_m5cpu_<quant>`. Same reading rule: a
step of several hundred milliseconds between 31 and 32 tokens counts
as evidence for the BLAS explanation; otherwise the Q2_K intercept is
reported as unexplained.

**Power source of the timing runs (noticed 2026-11-15 16:41).** The
laptop was unplugged at about 14:24. Every JSON records the power
source: E2, E4, the first E7 cells and everything before 14:24 ran on
AC power; the last two warm Metal cells (keep 0.1, 0.05), all E8
`llama-bench` runs, the repeat sweep `p5_h3_m5cpu_Q4_K_M_rep2` and the
`-t 4` cells ran on battery with Low Power Mode off. The repeat sweep
(battery) was faster than the first sweep (AC) at every ratio, so there
is no sign of battery throttling, but the condition is stated wherever
these numbers are used.

**Amendment 7, result of the rerun (2026-11-15 16:47).** Quiet machine,
AC power. Q2_K: 250, 497, 761, 998 ms at 8, 16, 24, 31 tokens (31
ms/token, linear), then 1358 ms at 32 and 1567, 1541, 1552 ms at 33,
40, 46 tokens. Q4_K_M: 101, 186, 264, 373, 348, 373, 448, 540 ms at
the same lengths, no step. Q8_0: 103, 156, 222, 341, 290, 380, 363,
436 ms, no step (two cells with a large spread). So there is a step at
32 tokens for Q2_K only. Source check (fork 82f2ccb5c,
`ggml/src/ggml-blas/ggml-blas.cpp`): the BLAS backend accepts a matrix
product only when the batch has at least 32 tokens (`min_batch = 32`)
and converts a non-float weight matrix to float on every call; the CPU
build has `GGML_BLAS=ON`, vendor Apple. Open point: by the source the
same routing applies to Q4_K_M and Q8_0, which show no step.

**Amendment 8, 2026-11-15 16:55 (exploratory, design before the run).**
To test the BLAS explanation directly: a second CPU build of the same
fork commit with `-DGGML_BLAS=OFF` (everything else as the CPU build),
`llama-bench` at n_prompt = 31, 32, 33, 46, 161, 593, three
repetitions, 5 s delay, for Q2_K, Q4_K_M and Q8_0; tags
`p9c_noblas_m5cpu_<quant>`. Predictions if the explanation is right:
without BLAS the Q2_K step at 32 tokens disappears and Q2_K stays near
31 ms/token at every length (about 18 s at 593 tokens). For Q4_K_M and
Q8_0 no prediction is made; whether their curves change shows whether
the BLAS path was carrying them. Reported as it comes out.

**Amendment 8, result (2026-11-15 16:56).** Build without the BLAS
backend, AC power. Q2_K: 957, 1012, 1052, 1501, 5638, 22492 ms at 31,
32, 33, 46, 161, 593 tokens: no step at 32 tokens, 31 to 38 ms/token
throughout, as predicted (the 593-token time is higher than the 18 s
guessed, because the per-token cost rises with length). With BLAS the
same model takes 5933 ms at 593 tokens (E8), so BLAS is 3.8 times
faster there and brings a fixed cost of about 1.2 s with it. Q4_K_M
without BLAS: 415, 361, 389, 590, 2229, 8036 ms; with BLAS (E8): 539
at 46, 1879 at 161, 6871 at 593. Q8_0 without BLAS: 349, 325, 348,
485, 1976, 7723 ms (spread of 827 ms at 593); with BLAS: 415, 1432,
5947. So the BLAS path also carries Q4_K_M and Q8_0 at long prompts
(15 to 30% faster), without a visible fixed cost. What is established:
the Q2_K fixed cost belongs to the BLAS path and starts at the
32-token threshold. What is not established: why the per-call
conversion is cheap enough to be invisible for Q4_K_M and Q8_0; the
conversion was not profiled. Three repetitions, one machine.

**Overlap with the reproducibility test (reported by the tester,
2026-11-15).** Two light single-core steps of the reproducibility test
ran inside cells of the first Q4_K_M sweep: a `pip install` at
12:19:22-12:19:28 (`p5_h3_m5cpu_Q4_K_M_keep0.75`) and a SHA-256 of the
4 GB model at 12:23:08-12:23:17 (`..._keep0.5`). The repeat sweep
(`_rep2`) had no such overlap and is the one the paper uses for the M5
CPU; the first sweep is reported next to it. The tester's reference
computation (15:40-16:38) overlapped only the discarded first attempt
of Amendment 7.

**Debug-print cross-check of the embedding dump, archived (2026-11-15
17:07).** The July check that the ctypes dump reads the same tensor the
CLI computes was done in-session and not saved. It is now repeated by
`scripts/phase1/debug_embd_crosscheck.py` on the fixed CPU build
(`../llama.cpp-both/build-both`). Result:
`results/20261115-170637_debug_embd_crosscheck.json`, PASS: shape
matches, all 32 printed values of token 0 equal the dump at the 6
decimals the CLI prints; whole-tensor mean, min, max agree to 1e-6 and
the sum to 0.005 (the CLI accumulates in float32; its std differs by
0.0008 and is not part of the criterion). An earlier file from the same
minute, `results/20261115-170441_debug_embd_crosscheck.json`, says FAIL.
That verdict is a parsing error in the first version of the script (it
read the log timestamps printed between the values as values); the raw
log of that run shows the same 32 values. The file is kept and is
superseded by the 17:06 run.

**Housekeeping after the reproducibility test (2026-11-15 17:25).**
- *Scripts changed between E5 and E3/E6.* The fixes from the
  reproducibility test were applied to the working tree while E5 was
  running. `textvqa_keep_sweep.py` and `pope_keep_sweep.py` gained a
  `--threads` argument (default 8, the value all runs use), a fallback
  to CLI mode when the server binary is missing, and two extra keys in
  the provenance block (`bin_accepts_visual_keep` and its note). The E5
  process had already loaded the old files; E3 and E6 start new
  processes with the edited ones. The command lines and request
  payloads for the E3/E5/E6 arguments were compared old against new
  with recorders and are identical. Pre-edit copies of the two scripts
  were kept outside the repository during the session.
- *Dataset revisions.* The materialization on 2026-11-15 did not pin a
  dataset revision. The local Hugging Face cache shows what was
  resolved then: `lmms-lab/textvqa` at
  `9c0699cd19768ac5ab97568f6b3cbac4c0062884` (11:33) and
  `lmms-lab/POPE` at `4db1276663dfa5eb8ad16a52d24c31a09e470896`
  (11:39). The materialize scripts now accept `--revision`.
- *Stale text in a provenance stamp.* `bench_baseline.py` writes a
  fixed `provenance.config_frozen` string ("-t 8 -tb 8 ... P-cores
  only") into every result. It is wrong for the three `p5_m5cpu_t4`
  cells (they ran with `-t 4`; `config.threads` and `command` in the
  same files are right) and its "P-cores only" remark describes the M4
  Pro, not the M5, which has four performance cores. The files are left
  as written. From now on the script adds a `config_frozen_note` when
  the thread count is not 8.
- *`metric` label.* The accuracy summaries say
  `textvqa_sim.vqa_accuracy`; the function now lives in
  `vqa_scoring.py` and is the same code.

**Amendment 9, 2026-11-15 17:40 (design before the runs; after the second
claims audit).** The audit of the rewritten manuscript found three
things about the quantization timing that the runs so far cannot
settle.

1. *The Q8_0 and Q2_K fresh-process sweeps (12:56-13:44) overlapped
   other work on the machine, including my own.* File times show a
   LaTeX build at 13:02:13, figure generation at 13:03:08 and 13:03:21
   and an analysis run at 13:05:09; the two slow runs of the Q8_0
   keep 0.75 cell (the one with a standard deviation of 1005 ms) ended
   at 13:02:35 and 13:03:31. The Q2_K keep 1.0 cell has one slow run
   (7252 ms against 6239-6524). The first Q4_K_M sweep ran while three
   review agents were working (1-minute load 1.8-5.9; 15-minute load
   35.6 at its start), which is the real reason it was repeated; the
   two short overlaps reported by the reproducibility tester are only
   part of it. Likewise a LaTeX build ran during the first two warm CPU
   cells (13:50-13:58), before I stopped all local work at 13:56.
2. *The 10-point rule (E2) was evaluated on those sweeps.* Its joint
   outcome is "does not hold". The manuscript's per-format reading
   ("Q2_K meets it at all five ratios") depends on the one slow run in
   the Q2_K keep 1.0 cell.
3. *The BLAS threshold is per decode batch, not per prompt.* ggml tests
   the token count of the batch being decoded. `llama-mtmd-cli` decodes
   the image tokens as their own batch and the text in separate
   batches, so in the keep-ratio sweeps the image batch takes the BLAS
   path when K >= 32 (keep 0.1 and above) and the non-BLAS path when
   K = 29 (keep 0.05); the 17 text tokens never reach 32. In
   `llama-bench` the whole prompt is one batch. Existing evidence: in
   the Q2_K sweep the 29-token image batch costs 30.8 ms/token, the
   non-BLAS rate, and the 58-token batch 21.6 ms/token. The manuscript
   sentences that speak of "prompts of 32 tokens or more" and of "keep
   ratios below about 2.5%" are wrong and are being corrected.

Reruns, on AC power, with nothing else running on the machine (no
agents, no builds, no analysis; the accuracy chain is held until they
finish): the six-ratio fresh-process sweep, same flags as E2, for
Q4_K_M, Q8_0 and Q2_K in this order; tags `p5_h3_m5cpu_Q4_K_M_rep3`,
`p5_h3_m5cpu_Q8_0_rep2`, `p5_h3_m5cpu_Q2_K_rep2`. The 10-point rule is
evaluated on this quiet-session triple, jointly as E2 states it, on the
prefill fraction and on the TTFT fraction (the quantity "ceiling
fraction" meant when E2 was written); the outcome on the earlier sweeps
is reported next to it and nothing is dropped.

To test point 3 directly: two Q2_K cells, keep 0.1 and keep 0.05, with
the `llama-mtmd-cli` of the build without the BLAS backend; tags
`p9d_noblas_m5cpu_Q2_K_keep<r>`. Prediction if the per-batch reading is
right: the keep 0.05 cell takes the same prefill time on both builds
(its batches are below 32 tokens on either), and the keep 0.1 cell is
slower without BLAS (near 31 ms for each of its 75 tokens).

**Correction to the times in entry headings.** The times in the
headings of Amendments 7 and 8 and of the entries after them were typed
by hand and are approximate. Amendment 8's heading says 16:55; the
build without BLAS was configured at 16:49:14 and its first run
started at 16:50:32, and the entry was written in the same command that
then started the build, so the design did precede the run but the
stated time is about six minutes late. The timestamps in the result
file names are authoritative. From this entry on the time comes from
the system clock.

### Result of Amendment 9: quiet-session sweeps and the p9d cells (written 2026-11-15 19:39)

The quiet window ran 18:19:45 to 19:31:22 on AC power, with no agent,
build or analysis running (chain log: `scratch/logs/quiet_then_accuracy.out`,
not archived; the times are also in the result file names). Prefill
fits over the six ratios, fresh processes:

| sweep | prefill fit (ms) | R2 | fixed share |
|---|---|---|---|
| `p5_h3_m5cpu_Q4_K_M_rep3` | 570 + 11.78 N | 0.9999 | 7.5% |
| `p5_h3_m5cpu_Q8_0_rep2` | 1370 + 9.31 N | 0.9989 | 19.6% |
| `p5_h3_m5cpu_Q2_K_rep2` | 1129 + 7.69 N | 0.9979 | 19.6% |

The 10-point rule of E2, evaluated jointly on this triple, does not
hold. Gaps to Q4_K_M in the realized fraction, in points, at keep
0.75 / 0.5 / 0.25 / 0.1 / 0.05:

- prefill, Q8_0: -3.4, -10.7, -11.6, -11.8, -12.6 (outside at 4 of 5)
- prefill, Q2_K: -7.0, -8.2, -12.8, -12.9, -11.5 (outside at 3 of 5)
- TTFT, Q8_0: -5.4, -11.5, -12.0, -11.9, -12.9 (outside at 4 of 5)
- TTFT, Q2_K: -10.9, -9.7, -13.4, -13.2, -12.7 (outside at 4 of 5)

So Q2_K, which was inside the band at all five ratios on the first
sweeps, is outside it in the quiet session. The first-sweep outcome
for Q2_K was fragile, as the second claims audit said. The noisy Q8_0
cell of the first sweep (keep 0.75, std 1005 ms) did not recur
(std 81 ms).

p9d (build without the BLAS backend, Q2_K, same session). Prediction
met on both counts:

- keep 0.05 (29 image tokens): prefill 1413.3 +- 2.7 ms without BLAS,
  1437.6 +- 39.1 ms with it. Same within 2%.
- keep 0.1 (58 image tokens): prefill 2292.0 +- 1.6 ms without BLAS,
  1783.8 +- 20.2 ms with it; the image batch takes 30.4 ms per token
  without BLAS and 21.5 ms per token with it.

### Observation from the existing logs: the first decode call (written 2026-11-15 19:39)

Exploratory, no advance rule; nothing new was run for it. The raw logs
of every fresh-process run (`results/raw/<cell>/run<i>.log`) carry log
timestamps, the "CPU_REPACK model buffer size" line and the
`/usr/bin/time -l` counters. The prompt is evaluated in three decode
steps: a first text chunk ("USER: ", about 5 tokens), the image batch,
and a second text chunk (about 12 tokens). The time of the first chunk
is the gap between the last tokenizer log line and the line
"encoding mtmd batch ... (done = 1, total = 3)". Means over the five
timed runs of each cell, range over the cells of a sweep:

| sweep | first decode call (ms) | second text chunk (ms) | major page faults per process | repacked weights (MiB) | peak footprint (MiB) |
|---|---|---|---|---|---|
| M4 Pro 24 GB, July, keep 1.0 to 0.05 | 55 to 58 | 97 to 121 | 14 to 561 | 3820 | 6526 to 6659 |
| M4 Pro, July, keep 0.03 to 0.01 (later session) | 341 to 647 | 111 to 133 | 75k to 110k | 3820 | 6526 to 6530 |
| M5 16 GB, Q4_K_M first sweep | 804 to 860 | 187 to 218 | 241k to 255k | 3820 | 6521 to 6653 |
| M5, Q4_K_M rep2 | 623 to 710 | 178 to 207 | 104k to 108k | 3820 | 6521 to 6653 |
| M5, Q4_K_M rep3 (quiet) | 598 to 747 | 169 to 216 | 22k to 82k | 3820 | 6521 to 6653 |
| M5, Q8_0 rep2 (quiet) | 1317 to 1354 | 183 to 216 | 568k to 604k | 6695 | 9398 to 9530 |
| M5, Q2_K rep2 (quiet) | 157 to 164 | 374 to 401 | 16 to 27 | 103 | 2802 to 3176 |

Reading: on the M5 the fresh-process fixed cost of the fits is the
first decode call. Five tokens at the per-token rate would take about
60 ms (Q4_K_M), 50 ms (Q8_0) and 155 ms (Q2_K, whose small batches run
at 31 ms per token); the excess is about 540 to 800 ms for Q4_K_M and
about 1270 to 1300 ms for Q8_0, close to the fitted intercepts
(570 to 813 ms and 1370 ms), and nil for Q2_K. The second text chunk
runs at the normal rate everywhere. The slow first call occurs in the
runs whose processes report many major page faults, and not in the
runs that report few: the M4 Pro main sweep (24 GB) has neither, the
M4 Pro extension cells have both. llama.cpp repacks Q4_K and Q8_0
weights into a second buffer at load on this CPU (3.8 GB and 6.7 GB;
0.1 GB for Q2_K), which makes the process footprint 6.5 GB and 9.4 GB
on a 16 GB machine. This is an association in logs, not a test.

### Amendment 10: a direct test of the first-call cost (design written 2026-11-15 19:39, before any run)

Runs after the accuracy chain has finished (marker
`scratch/logs/ACCURACY_DONE`), 120 s after the Metal server is gone,
on AC power only (the script aborts on battery), nothing else running.
Machine memory state (`vm_stat`, `sysctl vm.swapusage`,
`memory_pressure`) is written to
`results/<timestamp>_p10_machine_state.txt` before each sweep.

Cells: CPU build with BLAS, fresh processes, frozen flags, 1 warm-up
discarded and 5 timed runs, 30 s between runs, keep 1.0 / 0.25 / 0.05,
in this order:

1. `p10_repack_m5cpu_Q4_K_M`: default (control in the same session)
2. `p10_norepack_m5cpu_Q4_K_M`: with `--no-repack`
3. `p10_repack_m5cpu_Q8_0`: default (control)
4. `p10_norepack_m5cpu_Q8_0`: with `--no-repack`

`--no-repack` is a stock llama.cpp flag; it leaves the weights in the
memory-mapped file and removes the second buffer. The per-token rate
may change with it (other kernels); that does not bear on the
predictions.

Predictions for Q4_K_M with `--no-repack`, all three to count as
confirmed:

- P1: major page faults per process (`ru_majflt` from
  `/usr/bin/time -l`), mean over the timed runs, below 5,000 in each
  cell.
- P2: the first decode call below 150 ms in each cell (600 to 860 ms
  with repacking so far).
- P3: the fixed share of the three-point prefill fit below 3%
  (7.5 to 10.3% with repacking so far).

For Q8_0 the same direction is expected but the 6.7 GB file must then
stay in the page cache of a 16 GB machine, so the prediction is weaker
and stated separately: first decode call below 300 ms. If P2 fails
while P1 holds, the first-call cost is not a paging cost. If P1 fails,
repacking is not what causes the paging and the table above stays an
association. The control sweeps must show the slow first call again
for the comparison to mean anything; if they do not, the session is
reported as inconclusive.

### Which M5 CPU sweep the paper and README use (decided 2026-11-15 19:50, after seeing the results)

Until now the text used the second Q4_K_M sweep (`_rep2`, on battery)
for the M5 CPU row and the first sweeps for Q8_0 and Q2_K. From this
entry on it uses the quiet-session triple of Amendment 9 (`_rep3`,
`Q8_0_rep2`, `Q2_K_rep2`): the only CPU sweeps taken on AC power with
nothing else running, and the only ones where the three formats ran in
one session. The choice was made on the conditions of the runs, but it
was made after the numbers were known, so the earlier sweeps stay in
the paper (appendix table and the conditions paragraph) and in the
README: Q4_K_M 813 + 12.07 N (10.3%) and 610 + 11.29 N (8.3%) against
570 + 11.78 N (7.5%); Q8_0 1630 + 9.41 N (23.3%) against
1370 + 9.31 N (19.6%); Q2_K 961 + 9.25 N (14.7%) against
1129 + 7.69 N (19.6%). The H1 prediction is counted against all three
Q4_K_M sweeps (prefill: below at 3, 3 and 3 of 5 ratios for the third,
second and first; TTFT: 3, 3 and 1). The quiet session is not noise
free: its Q4_K_M cell at keep 0.1 has a prefill standard deviation of
247 ms (16.5% of the mean), which sits in the first decode call
(672 +- 250 ms). The Metal sweep, the warm cells and the llama-bench
runs were not repeated in the quiet session.

Units in the first-decode-call entry above: the repacked buffers are
3820 MiB (3.7 GiB) and 6695 MiB (6.5 GiB), the footprints about
6.4 to 6.5 GiB and 9.2 to 9.3 GiB; where that entry says "3.8 GB",
"6.7 GB", "6.5 GB" and "9.4 GB" it means these values.

### Results of E5 and E3 (written 2026-11-15 20:06)

E5, TextVQA on the first 1000 validation samples (641 distinct images),
M5 Metal build, Q4_K_M, tags `p7_textvqa1000_m5metal_keep<r>`:
accuracy 58.08% at keep 1.0; paired differences 
-1.03 pp [-2.67, +0.59] at keep 0.25, -3.15 pp [-5.02, -1.24] at
keep 0.1, -5.60 pp [-7.70, -3.50] at keep 0.05 (image-clustered
intervals [-2.59, +0.61], [-5.12, -1.23], [-7.67, -3.58]). The July
conclusion of no detectable loss on 200 samples was a matter of sample
size.

E3, TextVQA on the first 200 of those samples at Q8_0, Q4_K_M and Q2_K
(Metal), tags `p5_h3_textvqa_m5metal_<q>_keep<r>`; the Q4_K_M column
is the first 200 samples of E5. Accuracy at keep 1.0 / 0.25 / 0.1 /
0.05: Q8_0 53.00 / 54.35 / 54.25 / 52.90; Q4_K_M 54.95 / 54.65 / 51.45
/ 51.45; Q2_K 52.10 / 50.85 / 49.55 / 47.75. Interaction
I_q(r) = delta_q(r) - delta_Q4KM(r) with 95% paired bootstrap
intervals: Q8_0 +1.65 [-1.70, +5.15], +4.75 [+1.55, +8.25],
+3.40 [-0.10, +7.10]; Q2_K -0.95 [-6.35, +4.30], +0.95 [-4.75, +6.75],
-0.85 [-6.80, +5.35]. Decision rule as written before the runs: one of
the six intervals excludes zero, so the verdict is "interaction
detected". Caveats to carry into the write-up: no correction for six
comparisons was planned; paired standard errors are 1.7 to 3.1 pp; and
Q8_0 shows no loss at any ratio on these 200 samples, which is not
plausible as a general statement given E5.

Analysis file for both: `results/20261115-200452_followup_analysis.json`.

### Correction and Amendment 10b: the repacking test, redesigned before any run (written 2026-11-15 20:16)

Nothing of Amendment 10 has run: its script was still waiting for the
accuracy chain and was stopped. The third claims audit
(`paper/reports/01c_claims_audit_round3.md`) found two things that
change the design, both checked here against the logs and the source.

1. Q4_K_M and Q8_0 never use the BLAS backend in our runs. ggml's BLAS
   backend accepts only tensors in host buffers
   (`ggml-blas.cpp`, `supports_buft` returns `ggml_backend_buft_is_host`),
   and the CPU backend's repacked weight buffer is not one
   (`ggml-cpu/repack.cpp`, `.is_host = nullptr`). Every Q4_K_M and
   Q8_0 run log, on the M5 and on the M4, prints
   `sched_reserve: graph splits = 1`; the Q2_K logs of the standard
   build print `graph splits = 321 (with bs=1024), 1 (with bs=1)`, and
   the Q2_K logs of the build without BLAS print 1. Q2_K is the one
   format of the three that is not repacked on this CPU
   (`CPU_REPACK model buffer size` 102.5 MiB), which is why it alone
   reaches the BLAS path. Statements in Amendments 7 to 9, in the
   manuscript and in the README that Q4_K_M and Q8_0 "take the same
   path and show no step" are wrong: they do not take that path. The
   p9b/p9c comparison of the two builds for Q4_K_M and Q8_0 therefore
   compares the same code in two sessions; the differences (at 31 to 46
   tokens within one afternoon, 4 to 11% for Q4_K_M and -8 to +12% for
   Q8_0; at 593 tokens against the battery session, 17 and 30%) are
   session effects, not BLAS.
2. Major page faults do not track the slow first call run by run. In
   the quiet Q4_K_M sweep the correlation over the 30 runs is 0.00, and
   one run has 547 major faults and a 749 ms first call; 5 of the 20
   runs of the M4 cells below 5% keep have 73 to 112 thousand major
   faults and a first call of 56 to 106 ms. What the slow first call
   goes with, in every M5 run, is the repacked weight buffer
   (present for Q4_K_M and Q8_0, absent for Q2_K). "Paging" in the
   entry above was my reading, not something the counters show.

Consequence for the test: with `--no-repack` on the standard build,
Q4_K_M and Q8_0 weights become readable by the BLAS backend, so the
keep 1.0 and 0.25 cells would take the BLAS path and the keep 0.05
cell would not. That would confound the fit (P3). New design, replacing
Amendment 10; conditions as before (after `ACCURACY_DONE`, 120 s after
the Metal server is gone, AC power only, nothing else running; fresh
processes, frozen flags, 1 warm-up and 5 timed runs, 30 s between runs,
keep 1.0 / 0.25 / 0.05):

1. `p10_repack_noblas_m5cpu_Q4_K_M`: build without BLAS, default (control)
2. `p10_norepack_noblas_m5cpu_Q4_K_M`: build without BLAS, `--no-repack`
3. `p10_repack_noblas_m5cpu_Q8_0`: build without BLAS, default (control)
4. `p10_norepack_noblas_m5cpu_Q8_0`: build without BLAS, `--no-repack`
5. `p10_norepack_blas_m5cpu_Q4_K_M`: standard build, `--no-repack`
   (exploratory, run last)

During the window `vm_stat 1` (one line of system-wide paging and
compressor counters per second, with a timestamp) is written to
`results/<timestamp>_p10_vm_stat_1s.txt`. It is one light extra
process and is disclosed as such. Machine state before each sweep goes
to `results/<timestamp>_p10_machine_state.txt` as planned.

Predictions (replacing P1 to P3 of Amendment 10):

- P2, Q4_K_M: with `--no-repack` the first decode call is below
  150 ms in each of the three cells, while in the control it is above
  400 ms in each cell. If the control is not above 400 ms the session
  is inconclusive.
- P2 for Q8_0, weaker and stated separately: first decode call below
  300 ms with `--no-repack`.
- P3, Q4_K_M: the fixed share of the three-point prefill fit is below
  3% with `--no-repack` and above 6% in the control.
- P1 (major faults below 5,000 per process) is dropped as a criterion,
  for the reason in point 2; the counts are still reported.
- No prediction, only a question: do the compressor counters of
  `vm_stat` (decompressions) rise during the control runs and not
  during the `--no-repack` runs? Reported either way.
- P5, exploratory, sweep 5: the log reports more than one graph split,
  and the straight line through the image-batch times at K = 144 and
  K = 576 has an intercept above 200 ms, where the same line for
  sweep 2 has one below 100 ms. That would show that the
  token-independent part seen with Q2_K belongs to the BLAS path for
  any format it can read, not to Q2_K.

The per-token rate may change with `--no-repack` (other kernels);
that does not bear on the predictions.

### Further corrections from the third claims audit (written 2026-11-15 20:21)

- "Excess" of the first decode call: the entry "Observation from the
  existing logs" used an assumed 60 / 50 / 155 ms for five tokens; the
  analysis script, the paper and the README use the measured rate of
  the second text chunk of the same run
  (first call - 5 x second chunk / 12). The values differ slightly
  (527 to 657 ms against "about 540 to 800 ms" for the quiet Q4_K_M
  sweep); the script's definition is the one of record.
- "The second text chunk runs at the normal rate everywhere" in that
  entry is loose: it costs 14 to 18 ms per token on the M5 with Q4_K_M
  and 15 to 18 with Q8_0, above the fitted slopes (11.8 and 9.3).
- The load-time warm-up decode is slow in the same sweeps as the first
  call (log gap after "warming up the model": 286 to 732 ms for
  Q4_K_M and 2288 to 2469 ms for Q8_0 in the quiet session, 111 to
  126 ms for Q2_K, 80 to 86 ms on the M4). It lies outside the prompt
  eval window, which is why only the first call appears in prefill.
- On this CPU llama.cpp repacks q4_K, q5_K, q6_K and q8_0 tensors and
  not q2_K or q3_K (`ggml-cpu/repack.cpp`); the Q2_K file holds 129
  q2_K, 96 q3_K and one q6_K tensor, and that one tensor is the
  102.5 MiB of its repack buffer.
- The entry of 2026-11-15 about the paper using the `_rep2` sweep
  (around the "housekeeping" entries) is superseded by "Which M5 CPU
  sweep the paper and README use".
- Analysis file with the run-level fields used for these statements:
  `results/20261115-201915_followup_analysis.json`.

### Harness change before the Amendment 10b runs (written 2026-11-15 20:25)

`scripts/bench_baseline.py` now stores `process_start_epoch` (wall
clock, seconds since the epoch) for every run and writes it into the
raw log header, so that each process can be lined up with the
`vm_stat 1` samples. Nothing that is timed changes; result files
written before this entry do not have the field. The analysis
(`followup_analysis.py`, section `repack_test_p10_vm_stat`) sums the
system-wide counters over the seconds inside each process's lifetime.
These are counters for the whole machine, not for the process, and the
resolution is one second, so they can show whether the compressor is
busy during the runs of one arm and not the other, and nothing finer.

### Amendment 11: a replication session with randomized cell order, and Amendment 10c (design written 2026-11-15 20:47, before any run)

Reason. The second referee report (`paper/reports/05b_hostile_review_round2.md`,
blockers B1 and B2) points out that the M5 comparison rests on one
session per regime (Metal fresh, warm cells, llama-bench: one sweep
each, never repeated), that every sweep ran its cells in the fixed
order keep 1.0 to 0.05 so drift is aliased with token count, that the
M5 CPU row now in the paper was chosen among three sweeps after the
fact, and that the Metal intercept (178 to 189 ms with three decode
calls per prompt, 54 ms in llama-bench with one) looks like a
per-decode-call cost that was never tested. It also asks that the
repacking test alternate control and treatment.

Nothing below has run. The Amendment 10b script was still waiting for
the accuracy chain and is replaced by one driver,
`scripts/replication_session.py`, which writes its schedule and a
per-cell log (start and end time, power source, load, swap, memory
pressure) to `results/` and runs the cells through the existing
scripts. Conditions: starts after `ACCURACY_DONE`, after the Metal
server is gone and a further 10 minutes of idling (the quiet session
of Amendment 9 began 2 minutes after long Metal runs); AC power only,
checked before every cell (the session stops if the charger is out);
nothing else running; `vm_stat 1` sampled as in 10b.

**Block A (tags `p11_*`): replication, one session, random order.**
Cells, all Q4_K_M, frozen flags, 1 warm-up and 5 timed runs or
requests, 30 s between runs:

- fresh processes, standard CPU build, six keep ratios: `p11_m5cpu_Q4_K_M_keep<r>`
- fresh processes, Metal build, six keep ratios: `p11_metal_keep<r>`
- warm server, CPU, six keep ratios: `p11_warm_m5cpu_keep<r>`
- warm server, Metal, six keep ratios: `p11_warm_m5metal_keep<r>`
- llama-bench, six prompt lengths in random order, CPU and Metal:
  `p11_scaling_m5cpu`, `p11_scaling_m5metal`
- exploratory, per-decode-call cost: llama-bench with one call at 5,
  12, 17, 29, 46, 58 and 75 tokens (`p11_small_m5metal`,
  `p11_small_m5cpu`), and 593 tokens split into 1, 2, 3, 5 and 10
  decode calls by setting the batch size to 2048, 297, 198, 119 and 60
  (`p11_split_m5metal_b<n>`; CPU control with 2048, 198 and 60,
  `p11_split_m5cpu_b<n>`). `bench_prefill_scaling.py` gets a
  `--n-batch` option for this; its default is unchanged.

The 36 invocations run in one random permutation (seed 20261115), so
CPU and Metal, fresh and warm are interleaved.

Decided now, before the data: in the paper and README the M5 CPU and
M5 GPU rows (fresh, warm and llama-bench) will be the Block A values,
because they are the only ones taken in one session with randomized
order. All earlier sweeps stay in the appendix and the README. The H1
prediction (Metal fraction below the CPU fraction at every pruned
ratio) is counted on the Block A pair as the main reading, and on
every earlier pairing as before. The quantization comparison keeps the
quiet-session triple of Amendment 9, which has no counterpart here.
Fixed shares are reported with a 95% interval from the six-point fit
(t distribution, 4 degrees of freedom) and with the range over
sessions. No new hypothesis is attached to Block A.

Expectations for the exploratory per-call cells, stated so they can
fail:

- PC1, Metal: the time for 593 tokens grows by a constant per extra
  decode call; the slope over 1, 2, 3, 5 and 10 calls is between 40
  and 80 ms per call (from (178 - 54) / 2 = 62 ms).
- PC2, Metal: the sum of the single-call times at 5, 29 and 12 tokens
  is within 20% of the warm-server prefill at keep 0.05 of this
  session, and the sum at 5, 58 and 12 tokens within 20% of the one at
  keep 0.1.
- CPU control: slope below 15 ms per call.

**Block B (tags `p10_*`, `p10r2_*`): the repacking test, Amendment 10c.**
As Amendment 10b, with two changes. Control and treatment alternate
cell by cell, and Q4_K_M is run in two rounds with the order inside
each pair reversed in the second round:

- round 1, keep 1.0 / 0.25 / 0.05, each as control then `--no-repack`:
  `p10_repack_noblas_m5cpu_Q4_K_M`, `p10_norepack_noblas_m5cpu_Q4_K_M`
- round 2, same keeps, `--no-repack` then control:
  `p10r2_repack_noblas_m5cpu_Q4_K_M`, `p10r2_norepack_noblas_m5cpu_Q4_K_M`
- Q8_0, keep 1.0 and 0.05 only, control then `--no-repack`:
  `p10_repack_noblas_m5cpu_Q8_0`, `p10_norepack_noblas_m5cpu_Q8_0`
- exploratory, standard build with `--no-repack`, keep 1.0 / 0.25 / 0.05:
  `p10_norepack_blas_m5cpu_Q4_K_M`

Predictions P2, P3 and P5 of Amendment 10b stand, with these
clarifications: P2 must hold in every Q4_K_M cell of both rounds
(first call below 150 ms with `--no-repack`, above 400 ms in the
control); P3 is evaluated on the three-point fit of each round
separately and must hold in both; for Q8_0, with two cells, only the
first-call statement is evaluated (below 300 ms), no fit. A clean
result would show that the repacked buffer is necessary for the slow
first call on this machine; it would not show why, and the M4 already
shows it is not sufficient.

### E9: TextVQA without OCR tokens in the prompt (design written 2026-11-15 20:49, before the run)

Suggested by the second referee report: our TextVQA prompts carry the
reference OCR tokens, as LLaVA-1.5's evaluation script does, and the
score is unchanged for 843 to 911 of the 1000 samples under pruning.
FEATHER (Endo et al.) attributes small TextVQA losses in earlier work
to those tokens. E9 repeats E5 with the OCR line left out of every
prompt: same 1000 samples, same Metal build and Q4_K_M model, keep
1.0 / 0.25 / 0.1 / 0.05, `textvqa_keep_sweep.py --no-ocr` (new
option; the default is unchanged), tags
`p12_textvqa1000_noocr_m5metal_keep<r>`. It runs after the timing
session of Amendment 11, because accuracy runs must not overlap timing.
Analysis as E5 (paired bootstrap against keep 1.0 of the same run,
image-clustered interval). No decision rule; reported whichever way it
comes out. Expectation, stated so it can fail: the loss at keep 0.05
is larger without OCR tokens than the 5.60 points measured with them.

### Response to the second referee report, part 1: analysis and scripts (written 2026-11-15 21:01)

Report: `paper/reports/05b_hostile_review_round2.md` (major revision,
4 of 10; 36 spot-checks, no numeric mismatch). Changes that need no new
data, made while the POPE run (E6) continues:

- Fixed cost with uncertainty. `followup_analysis.py` now gives, for
  every fit through cell means, the residual-based standard error of
  the intercept, its 95% t interval, the residuals and the range of
  the intercept when one cell is left out. As shares of unpruned
  prefill: M4 -0.5% [-3.3, 2.2], x86 4.3% [2.7, 5.9], P100 38.8%
  [31.9, 45.7], M5 CPU third sweep 7.5% [6.7, 8.4], Metal first sweep
  13.5% [6.4, 20.7], Q8_0 19.6% [17.6, 21.7], Q2_K 19.6% [16.7, 22.5].
  These are the referee's numbers to the digit. The intervals describe
  the fit of one sweep; the M5 CPU share over its three sweeps so far
  is 7.5 / 8.3 / 10.3%, a spread the interval of one sweep does not
  contain. What is resolved: M4 against P100. What is not: the order
  of x86, M5 CPU and M5 GPU.
- The affine reading on the GPUs. Largest residual as a share of
  unpruned prefill: M4 1.7%, x86 1.2%, M5 CPU 0.5%, P100 5.4%, Metal
  4.4%. The four P100 cells below 5% keep (430, 421, 419 and 282 ms at
  34, 29, 26 and 23 prompt tokens) go into the per-ratio table and the
  figure as cells outside the fit; 282 ms is below the fitted
  intercept of 388 ms, so on the P100 the intercept is not a cost paid
  at every token count.
- The x86 intercept (480 ms): the image batch alone has an intercept
  of 152 ms; the 12 text tokens after the image cost 30 to 38 ms each
  against a slope of 17.9 ms.
- Prompt length: the speedups are for 17 text tokens; the proportional
  ceiling at 29 visual tokens is 12.9x, and 7.9x, 5.2x, 3.4x with 50,
  100, 200 text tokens (arithmetic, not a measurement).
- Encoder outputs across backends, from
  `results/20261115-130050_cross_backend_embedding_agreement.json`:
  P100 against M4 35 of 576 tokens below 0.99 cosine, 8 below 0.5,
  minimum -0.10; Metal against the CPU build 15 below 0.99, 1 below
  0.5, minimum 0.35. The paper said only "0.983 mean cosine".
- The 4.0-point gap to the HuggingFace implementation on 200 samples
  has a paired bootstrap interval of [-1.1, +9.1]: not distinguishable
  from zero.
- POPE analysis gains F1 and per-category false-positive rates. The
  new manifest has 1,543 positive and 1,500 negative pairs (500
  negatives per category), which is not the standard three-split
  protocol; this will be stated with the results.
- Anonymized supplement: commits that exist only in the fork, the
  repository name, and the notices about the earlier release and its
  archive are now masked (`paper/build_supplement.py`); leak scan 0.
- New: `scripts/replication_session.py` (Amendment 11),
  `bench_prefill_scaling.py --n-batch`, `textvqa_keep_sweep.py --no-ocr`
  (E9), `process_start_epoch` in `bench_baseline.py`.

Not done, and why: a random-selection or pooling baseline (needs a new
selection method in the fork and a new build; stated as a limitation),
a second prompt length in a timing sweep (the ceiling table above is
arithmetic only), a modern CUDA GPU (no free access).

### Result of E6 (POPE on the M5 Metal build), point values

Finished 23:01 on 2026-11-15, on AC power; 3,043 of 3,043 questions
scored at each keep ratio, none failed. Values copied from the four
`results/20261115-*_p7_pope_m5metal_keep*_summary.json` files;
intervals follow from the analysis run after the timing session.

| keep | accuracy | precision | recall | F1 | yes-rate | false positives (of 1,500 negatives) |
|---|---|---|---|---|---|---|
| 1.00 | 85.57% | 94.73% | 75.76% | 84.19% | 40.55% | 65 |
| 0.25 | 83.90% | 94.21% | 72.72% | 82.08% | 39.14% | 69 |
| 0.10 | 79.40% | 95.89% | 62.02% | 75.32% | 32.80% | 41 |
| 0.05 | 73.48% | 96.12% | 49.71% | 65.53% | 26.22% | 31 |

Reading: with fewer visual tokens the model answers "no" more often.
Recall falls by 26 points from keep 1.0 to keep 0.05 while precision
does not fall. On this benchmark aggressive pruning therefore shows up
as missed objects, not as invented ones.

The manifest is 3,043 unique image-question pairs (1,543 with the answer
yes, 1,500 with the answer no, 500 negatives from each POPE category).
It is not the standard three-split protocol, so per-category accuracy is
not comparable with published per-split numbers; the unpruned overall
accuracy of 85.57% is close to published values for this model.

### Results of Amendment 11 and Amendment 10c (written 2026-11-16 02:01)

The session ran 23:01:59 to 01:53:24 (10 minutes of idling, then 55
invocations in the planned order). Every invocation exited 0. The
machine was on AC power throughout and did not sleep. No agent, build
or analysis ran during the session. Conditions that were not ideal and
are recorded per invocation in `results/20261115-230159_p11_session.json`:
swap was already in use by other applications (2.0 to 2.6 GiB during
Block A, up to 3.4 GiB during the Q8_0 cells of Block B). Analysis file:
`results/20261116-015405_followup_analysis.json`.

**Block A, the replication.** As decided in advance, these values are
the paper's M5 rows; the earlier sweeps are reported beside them.

| regime | M5 CPU, this session | M5 CPU, earlier | M5 Metal, this session | M5 Metal, earlier |
|---|---|---|---|---|
| fresh process, prefill fit | 626 + 11.30 N, share 8.5% | 570 + 11.78 N (7.5%), 610 + 11.29 N (8.3%), 813 + 12.07 N (10.3%) | 182 + 1.76 N, share 14.3% | 178 + 1.83 N (13.5%) |
| warm server, prefill fit | 60 + 11.14 N (0.9%) | 31 + 11.43 N (0.5%) | 186 + 1.81 N (14.2%) | 189 + 1.80 N (14.5%) |
| llama-bench | -77 + 11.93 N (-1.1%) | 21 + 11.91 N (0.3%) | 56 + 1.70 N (5.1%) | 54 + 1.72 N (4.8%) |

The picture of the earlier sessions is reproduced with cells in random
order: a fixed part of 8 to 9% of unpruned prefill on the CPU in fresh
processes that is absent in the warm server and in llama-bench, and a
fixed part of about 14% on Metal that stays in the warm server.

H1 on the new pair (Metal fraction below the CPU fraction at each
pruned keep ratio): 3 of 5 on prefill, 3 of 5 on TTFT, 4 of 5 in the
warm server. Same counts as the earlier pairs. H1 is not supported as a
rule over all ratios; it holds at keep 0.25 and below.

First decode call in the new CPU sweep: 624 to 722 ms by cell (single
runs 528 to 750 ms), excess over the per-token rate 554 to 641 ms.

**Block B, the repacking test (10c).** All four predictions are met.

| prediction | result |
|---|---|
| P2: first call under 150 ms with `--no-repack` and over 400 ms in the control, in every Q4_K_M cell of both rounds | met: 117 to 119 ms against 663 to 727 ms, six cells each way |
| P3: fixed share under 3% with `--no-repack` and over 6% in the control, in each round | met: -0.8% and -0.7% against 9.1% and 8.8% |
| Q8_0: first call under 300 ms with `--no-repack` | met: 189 and 197 ms against 1,315 and 1,317 ms |
| P5: on the BLAS build with `--no-repack`, more than one graph split and an image-batch line with intercept over 200 ms, against under 100 ms on the no-BLAS build | met: 322 splits, intercept 824 ms against -262 and -214 ms |

What disabling repacking costs: the per-token time doubles (22.2 against
11.2 ms per token for Q4_K_M, 18.4 against 9.1 for Q8_0). Unpruned
prefill is 13,113 ms against 7,324 ms. At keep 0.05 the order flips
(1,016 against 1,200 ms): with 46 tokens the start-up cost of the
repacked copy is larger than what it saves. The two fitted lines cross
near 70 tokens.

**Memory counters (`vm_stat 1`, system-wide).** Per timed process, mean
over cells: with repacking, Q4_K_M, about 390,000 to 420,000 pages
decompressed and 475,000 to 497,000 pages compressed (6 GiB and 7 GiB);
with `--no-repack`, about 2,000 pages decompressed and none compressed.
Q8_0: about 1,030,000 decompressed with repacking against 24,000
without.

**Where in the run the decompression happens (not planned in advance).**
`vm_phase_for_sweep()` in `scripts/followup_analysis.py` splits each
one-second sample over the phases of a run by overlap in time, using
the timestamps of the raw log. One sample per second blurs phases
shorter than a second, so only means over runs are meaningful. Q4_K_M
with repacking, the 30 runs of the new CPU sweep:

| phase | mean duration | decompressed | compressed |
|---|---|---|---|
| load | 1.67 s | 0.46 GiB (0.27 GiB/s) | 0.90 GiB |
| warm-up decode | 0.60 s | 0.85 GiB (1.40 GiB/s) | 2.12 GiB |
| loading the vision model | 0.53 s | 0.93 GiB (1.74 GiB/s) | 1.87 GiB |
| first decode call | 0.68 s | 1.73 GiB (2.55 GiB/s) | 1.20 GiB |
| image encoder | 0.97 s | 1.07 GiB (1.10 GiB/s) | 0.14 GiB |
| image batch | 2.83 s | 0.27 GiB (0.10 GiB/s) | 0.16 GiB |
| second text chunk and generation | 1.46 s | 0.18 GiB (0.12 GiB/s) | 0.05 GiB |

The two rounds of Block B give the same picture (1.94 and 1.92 GiB
decompressed during the first call). For Q8_0 with repacking, 4.39 GiB
are decompressed during the first call and 7.38 GiB during the warm-up.
Without repacking every phase shows 0.00 GiB for Q4_K_M.

Reading. The process holds the repacked copy of the weights (3.7 GiB
for Q4_K_M) and a 2.0 GiB key-value cache on top of the 4.1 GiB mapped
file, on a 16 GB machine that already had 2 GB or more in swap. The
kernel compresses part of that memory while the model loads and warms
up, and the first decode call has to wait for it to be decompressed.
The image batch that follows runs with almost no compressor activity.
This fits every observation so far: the excess grows with the size of
the repacked copy, it is absent for Q2_K and with `--no-repack`, it is
absent on the M4 Pro with 24 GB (55 to 58 ms), and it did not track the
count of major page faults run by run, because that counter counts
reads from files, not decompressions. What is established by
intervention is that the excess goes away without repacking. That the
compressor is the mechanism is an inference from system-wide counters
on one machine; we did not test the repacked build on this machine with
memory to spare.

**Decode-call cells of Block A.** The per-call hypothesis is not
supported.

| prediction | result |
|---|---|
| PC1, Metal: 40 to 80 ms per extra decode call | slope 60.8 ms with standard error 28.6, inside the band, but the line does not describe the data (R2 0.60): 593 tokens take 1,142 ms in 1 call, 1,086 in 2, 1,074 in 3, 947 in 5 and 1,666 in 10. Counted as not supported. |
| PC2, Metal: sum of single-call times at 5, K and 12 tokens within 20% of warm prefill | not met: 28% above at K = 29 and at K = 58 |
| CPU control: under 15 ms per extra call | not met: 66.8 ms with standard error 31.3 (6,941, 7,365 and 7,633 ms for 1, 3 and 10 calls) |

What the Metal single-call cells show instead: 5 tokens take 69 ms, and
12, 17, 29, 46, 58 and 75 tokens take 162, 165, 163, 168, 172 and
176 ms. The time is almost flat between 12 and 75 tokens. The Metal
backend switches from matrix-vector to matrix-matrix kernels when a
batch has more than 8 tokens (`ne11_mm_min = 8`,
`ggml/src/ggml-metal/ggml-metal-ops.cpp` line 2068 at the pinned
commit). In the pipeline the same floor is visible: fresh-process
prefill is 301 ms at K = 29 and 309 ms at K = 58, and warm prefill 307
and 316 ms. So on this backend the "fixed cost" of the affine model is
better described as a floor on the time of a small batch than as a
constant added to every prompt. The CPU single-call times are
proportional to the token count (79, 139, 200, 321, 520, 646, 855 ms
for 5 to 75 tokens).

### Amendment 12: shape of the Metal curve at small batches (design written 2026-11-16 02:01, before any run; exploratory)

Not planned before the session above; it follows from what the
decode-call cells showed. It runs after E9 has finished (accuracy and
timing must not overlap), after 10 minutes of idling, on AC power, with
nothing else running. Metal build, `-ngl 99`, Q4_K_M.

- C1, llama-bench, one decode call per prompt, 5 repetitions, 10 s
  between tests (the session above used 30 s; N = 12, 75 and 161 are
  repeated here so the two settings can be compared), N in random
  order: 4, 6, 8, 9, 10, 12, 16, 24, 32, 48, 64, 75, 96, 112, 120, 128,
  129, 136, 144, 161, 176, 208, 240, 256, 257, 272, 320, 384, 385, 448,
  512, 513. Tag `p13_fine_m5metal`.
- C2, fresh processes, keep ratios 0.014, 0.016, 0.03, 0.05, 0.15, 0.2,
  0.22, 0.225, 0.25, 0.3 and 0.45 (K = 8, 9, 17, 29, 86, 115, 127, 130,
  144, 173, 259) in random order, 5 runs each, 10 s between runs (30 s
  in the session above; keep 0.05 and 0.25 are repeated for
  comparison). Tags `p13_metal_keep<r>`.

Predictions, written before the runs:

- PD1, kernel switch: in C1 the step from 8 to 9 tokens is at least
  30 ms, and in C2 prefill at K = 9 is at least 30 ms above K = 8.
- PD2, floor: in C1 the times at 9 to 120 tokens all lie between 150
  and 200 ms. In C2 prefill at K = 17, 29, 86 and 115 lies within a
  band of 40 ms.
- PD3, a step between 120 and 144 tokens of more than 80 ms in C1 (the
  earlier cells gave 189 ms per call at 119 tokens inside a split
  prompt and 335 ms at 161 tokens). If the backend works in blocks of
  128 tokens the step sits between 128 and 129; we do not know that it
  does.

Whatever comes out is reported. These cells do not change the paper's
main rows.

### Amendment 13: context size as a second intervention on the first decode call (design written 2026-11-16 02:21, before any run)

The repacking test removes the slow first call but changes two things
at once: the repacked copy is gone and the per-token kernels are
different. The memory counters point at memory pressure, which is an
inference. This test changes the memory the process needs and nothing
else. llama.cpp allocates the key-value cache for the whole context at
start-up: 2,048 MiB at the default context of 4,096 tokens, 1,024 MiB at
`-c 2048`, 512 MiB at `-c 1024`. Weights, repacking, kernels, prompt and
build stay the same.

Runs: after Amendment 12, 5 minutes of idling, AC power, nothing else
running. Standard CPU build, Q4_K_M, keep 0.05, one warm-up and five
timed fresh processes per cell, 10 s between runs. Six cells in two
rounds: default, `-c 1024`, `-c 2048`, then `-c 2048`, `-c 1024`,
default. Tags `p14_ctx{default,2048,1024}_m5cpu_Q4_K_M_keep0.05` and
`p14r2_...`. `vm_stat 1` is sampled as before
(`results/<ts>_p14_vm_stat_1s.txt`).

Predictions, written before the runs:

- PM1: the first decode call at `-c 1024` is at least 150 ms shorter
  than at the default context, in both rounds.
- PM2: less memory is decompressed during the first call at `-c 1024`
  than at the default, in both rounds.
- PM3: the order is default > 2048 > 1024 in first-call time, in both
  rounds.

If the first call at `-c 1024` is within 50 ms of the default in both
rounds, the reading that the cost depends on how much memory the
process needs is not supported, and the paper will say so. Whatever
comes out is reported. These cells do not change the paper's main rows.

### Response to the second referee report, part 2, and corrections from the fourth claims audit (written 2026-11-16 02:39)

Analysis file used from here on:
`results/20261116-023409_followup_analysis.json` (it adds the phase
analysis of the memory counters to `..._015405_...`; the numbers named
in the entry above are unchanged).

What the paper now does about the referee's blockers:

- Replication and uncertainty (B1). The M5 CPU and GPU rows are the
  fourth session (Amendment 11), as decided before it ran. Table 2
  names the session of every row and gives the 95% interval of each
  fitted share. The text says which order is resolved (M4 against
  P100) and which is not.
- The affine reading on GPUs (B2). The text no longer says "affine on
  every configuration". The Metal intercept is described as a floor on
  small batches, marked exploratory, and the per-call guess is reported
  as not supported. The P100 intercept is described as a summary of the
  sweep range, not a cost paid at every token count.
- Abstract and findings against limitations (B3). Rewritten; the memory
  explanation is worded as an inference wherever it appears.
- Completeness (B4). A compact first-call table is in the main text.
  POPE is filled in. E9 and Amendments 12 and 13 are the last open
  items.
- Post-hoc choices (B5). Section 3.6 states that the first three M5
  sessions were not planned as a set, that the fourth was, and which
  rows come from which.

Corrections after the fourth claims audit
(`paper/reports/01d_claims_audit_round4.md`; all checked numbers
matched, the problems were wording):

1. Wrong as first written: "without repacking a token costs twice as
   much". That holds on the build without BLAS that the test used
   (22.25 against 11.22 ms). On the standard build `--no-repack` sends
   batches of 32 tokens or more to BLAS: the sweep
   `p10_norepack_blas_m5cpu_Q4_K_M` fits 786 + 8.26 N ms and its three
   cells are faster than the default ones of the same session (5,646,
   2,307 and 1,015 ms against 7,369, 2,463 and 1,218 ms). The paper now
   says both. "Removes the fixed cost" became "removes the slow first
   call".
2. The split of the memory counters over phases smeared a burst over
   neighbouring phases (the encoder phase showed 1.07 GiB decompressed
   with only 40 to 55 ms of extra time). `vm_phase_for_sweep()` now also
   fits one constant rate per phase by non-negative least squares over
   all sample seconds that touch a run, with a bootstrap over runs.
   Decompression during the first decode call by this estimate:
   3.30 GiB [3.15, 3.40] in the 30 runs of the fourth-session sweep,
   3.47 [3.32, 3.58] and 3.53 [3.29, 3.66] in the two rounds of the
   test, 6.29 [6.19, 6.40] for Q8_0. The repacked copies are 3.7 and
   6.5 GiB. Compression falls in the warm-up decode and while the
   vision model loads (6.6 to 6.9 GiB for Q4_K_M). The proportional
   split is kept beside it in the table. Still system-wide counters;
   still an inference.
3. Before each invocation the system reported 66 to 77% of memory as
   free and 2.7 to 3.2 GiB of free pages before the Q4_K_M control
   cells. The paper now says so: the pressure, if that is what it is,
   arises while the process starts.
4. The M4 is not a clean counter-example: its four cells below 5% keep,
   taken in another machine state, have first calls of 341 to 647 ms.
   Stated next to the M4 argument.
5. "The step between 5 and 12 tokens" on Metal was not a step: 69 ms
   and 162 ms are both about 13.6 ms per token. Removed. What stands is
   the flat range from 12 to 75 tokens. Amendment 12 measures the range
   in between.
6. The Q8_0 to Q4_K_M ratio of the fitted fixed cost mixed sessions
   (2.2); the same-session value is 2.4.
7. Smaller points: "four sessions on one day" is "within 24 hours" (the
   fourth ended at 01:53); x86 and Metal intervals do not overlap, so
   the order of the middle three is "partly resolved"; the warm CPU
   intercept is 60 ms, "nearly absent", not "absent"; the within-cell
   variation is given for the sweeps it belongs to.

### Results of E9, Amendment 12 and Amendment 13 (written 2026-11-16 03:54)

All three ran unattended after the session above, on AC power, with
nothing else running during the two timing runs. Analysis file:
`results/20261116-034855_followup_analysis.json`.

**E9, TextVQA without OCR tokens** (01:53 to 03:06, 1,000 of 1,000
scored at each keep ratio). Unpruned accuracy 44.13% (58.08% with OCR
tokens).

| keep | accuracy | change | 95% interval | by image |
|---|---|---|---|---|
| 0.25 | 43.07% | -1.06 | [-2.64, +0.46] | [-2.60, +0.48] |
| 0.10 | 41.13% | -3.00 | [-4.86, -1.20] | [-4.84, -1.18] |
| 0.05 | 35.43% | -8.70 | [-10.97, -6.45] | [-11.00, -6.46] |

The expectation (a larger loss at keep 0.05 than the 5.60 points with
OCR tokens) is met in the point values; the two intervals overlap, and
no test of the difference was planned. At keep 0.25 and 0.1 the losses
are the same with and without OCR tokens.

**Amendment 12, Metal at small batches** (idle from 03:07, C1 03:17 to
03:23, C2 03:23 to 03:35; every cell exit 0). The three anchors of C1
(N = 12, 75, 161) and the two of C2 (keep 0.05, 0.25) agree with the
fourth session within 0.5%, so the shorter pause between tests did not
change the times.

| prediction | result |
|---|---|
| PD1: step of at least 30 ms from 8 to 9 tokens (C1) and from K = 8 to K = 9 (C2) | met: 55 ms (105 to 160 ms) and 54 ms (243 to 297 ms) |
| PD2: 150 to 200 ms for 9 to 120 tokens (C1); K = 17, 29, 86, 115 within 40 ms (C2) | met: 160 to 192 ms; 301 to 328 ms |
| PD3: a step of more than 80 ms between 120 and 144 tokens (C1) | met: 128 ms, between 128 and 129 tokens |

C1 in full (N: ms): 4: 61, 6: 78, 8: 105, 9: 160, 10: 161, 12: 162,
16: 164, 24: 161, 32: 163, 48: 168, 64: 172, 75: 176, 96: 181,
112: 189, 120: 192, 128: 194, 129: 322, 136: 323, 144: 327, 161: 334,
176: 342, 208: 354, 240: 357, 256: 365, 257: 516, 272: 521, 320: 543,
384: 546, 385: 762, 448: 791, 512: 793, 513: 1,050.
C2 prefill (K: ms): 8: 243, 9: 297, 17: 301, 29: 301, 86: 316,
115: 328, 127: 333, 130: 457, 144: 463, 173: 478, 259: 661.

Reading: on this backend prefill time is a staircase in the batch
size. Up to 8 tokens it is proportional (matrix-vector kernels), then a
step, then blocks of 128 tokens inside which the time rises by 30 to
43 ms, with steps of 128, 152, 216 and 257 ms at 129, 257, 385 and 513
tokens. The pipeline shows the same steps in the image batch (125 ms
between K = 127 and K = 130). This replaces the "floor" description and
explains why a line fits Metal only roughly and why keep 0.1 and keep
0.05 cost the same. What in the backend produces blocks of 128 tokens
was not identified (a search of `ggml-metal-ops.cpp` for the constant
gave no clear candidate in the time available).

**Amendment 13, context size** (idle from 03:35, cells 03:40 to 03:48;
every cell exit 0).

| round | context | KV cache | first call | excess | footprint | decompressed in first call (fit) | prefill, keep 0.05 |
|---|---|---|---|---|---|---|---|
| 1 | 4,096 | 2,048 MiB | 696 ± 50 ms | 625 ms | 6.4 GiB | 2.75 GiB | 1,190 ms |
| 1 | 2,048 | 1,024 MiB | 219 ± 217 ms | 155 ms | 5.4 GiB | 1.01 GiB | 723 ms |
| 1 | 1,024 | 512 MiB | 106 ± 20 ms | 45 ms | 4.9 GiB | 0.13 GiB | 588 ms |
| 2 | 4,096 | 2,048 MiB | 712 ± 14 ms | 641 ms | 6.4 GiB | 3.12 GiB | 1,208 ms |
| 2 | 2,048 | 1,024 MiB | 115 ± 38 ms | 47 ms | 5.4 GiB | 0.15 GiB | 682 ms |
| 2 | 1,024 | 512 MiB | 108 ± 23 ms | 46 ms | 4.9 GiB | 0.14 GiB | 583 ms |

| prediction | result |
|---|---|
| PM1: first call at `-c 1024` at least 150 ms shorter than at the default, both rounds | met: 590 and 605 ms shorter |
| PM2: less decompression during the first call at `-c 1024`, both rounds | met: 0.13 and 0.14 GiB against 2.75 and 3.12 GiB |
| PM3: order default > 2048 > 1024, both rounds | met: 696 > 219 > 106 and 712 > 115 > 108 ms |

At `-c 2048` the first round has single runs between 78 and 590 ms and
the second between 89 and 180 ms: near the limit of what fits.

Reading: with the weights, repacking, kernels and build unchanged, a
smaller key-value cache removes the slow first call. Together with the
repacking test this is a second intervention with the same outcome, and
both reduce the memory the process needs. The fixed cost in the M5 CPU
row (8.5% of unpruned prefill) is the cost of starting a process that
does not fit into the free memory of this laptop at the default context
of 4,096 tokens. It is not a property of the CPU, and a user who sets a
smaller context would not pay it. The paper's sweeps all used the
default context, on every configuration; the rows are not changed. What
stays an inference: that the pages compressed and decompressed are the
process's own (the counters are system-wide).

Not done: the same test on the M4 (no access now), `-c` values between
1,024 and 2,048, and the warm server at a smaller context.

### Corrections from the fifth claims audit (written 2026-11-16 04:08)

Report: `paper/reports/01e_claims_audit_round5.md`. No blocker; every
number in the new text reproduced from raw per-run values and raw
logs, and the predictions PD1 to PD3 and PM1 to PM3 were evaluated as
defined. Wording corrected in the paper, the README and here:

1. Too strong, in the entry above and in the paper as first written:
   "the cost of starting a process that does not fit into the free
   memory of this laptop". What the two interventions show is that the
   slow first call depends on how much memory the process allocates at
   start-up: it is gone when the process needs 1.5 GiB less (context of
   1,024 tokens; one cell, keep 0.05) or 3.7 GiB less (no repacking).
   Free memory was never varied, and before the runs the system
   reported 66 to 77% of memory as free. That the process "does not
   fit", and that the compressed pages are its own, are inferences.
2. Amendment 13 said the test changes the memory "and nothing else".
   At `-c 1024` llama.cpp also lowers its batch limit from 2,048 to
   1,024 tokens (a 46-token prompt does not reach it) and the compute
   buffer is 195 instead of 201 MiB. The key-value cache is cleared
   twice before the timed window: when allocated and again after the
   warm-up decode, so about 2 GiB are written shortly before the first
   call.
3. PM3 held in round 2 by 7 ms (115 against 108 ms), less than the
   spread of the runs. At `-c 2048` the cost is neither gone nor
   confined to the first call (prefill 723 and 682 ms with standard
   deviations of 239 and 169 ms). At `-c 1024` an excess of 45 to
   46 ms remains.
4. PD3 was written for llama-bench only, and PD2's pipeline part is the
   band of 40 ms for K = 17 to 115. The paper said "all three held in
   llama-bench and in the pipeline"; it now says which parts apply
   where. In the pipeline only the steps at 8/9 and 127/130 were
   bracketed. One llama-bench run; nothing above 513 tokens at fine
   steps.
5. The least-squares decompression estimates (3.3 to 3.5 GiB) are 88 to
   95% of the 3.7 GiB copy, and every interval excludes 3.7: "somewhat
   less than", not "about as much as". The intervals cover resampling
   of runs only, not the alignment of the samples with the log.
6. E9: the loss at keep 0.05 without OCR tokens is larger "in the point
   values". A paired comparison on the same samples, not planned, is
   now in the analysis file
   (`textvqa.noocr_minus_ocr_change_unplanned`): -3.10 points
   [-5.65, -0.57] at keep 0.05, +0.15 [-1.94, +2.22] at keep 0.1,
   -0.03 [-1.99, +1.94] at keep 0.25.

Analysis file after these additions:
`results/20261116-040703_followup_analysis.json`.

### Amendment 14: the encoder timed alone on Metal (design written 2026-11-16 04:24, before any run)

Reason: the third referee report (`paper/reports/05c_hostile_review_round3.md`,
blocker 1). Prefill is defined as TTFT minus the encoder time logged for
the same run. In `llama-mtmd-cli` and `llama-server` the 5-token text
chunk before the image is decoded just before the encoder starts. On
Metal and CUDA that decode call returns before its work is finished
(the Metal logs show it returning after about 1 ms), and the encoder's
logged time then includes whatever is left of it. If so, the logged
encoder time is too long and prefill too short on the two GPU
configurations, by a constant per run. The CPU builds decode
synchronously and are not affected. TTFT is not affected on any backend.
The referee's evidence: Metal pipeline prefill is 93 to 94 ms below the
sum of the three single-call llama-bench times at every K, and within
25 ms of the sum that leaves the 5-token chunk out; llama-bench needs
69 ms for a synchronized 5-token decode on Metal. This would also
explain why prediction PC2 failed.

Run: `scripts/bench_encoder_alone.py` (new) calls the same mtmd entry
point (`mtmd_encode_chunk`, then reads the output, which forces the
backend to finish) through ctypes with no language-model decode queued.
One process per keep ratio, one discarded and five timed encodes.
Metal build at the six sweep ratios and the eleven ratios of Amendment
12; standard CPU build at the six sweep ratios as a control. After 5
minutes of idling, AC power, nothing started by us running. Tags
`p15_encoder_alone_m5metal` and `p15_encoder_alone_m5cpu`.

Predictions, written before the run:

- PE1, Metal: at every one of the six sweep ratios the encoder alone
  takes at least 40 ms less than the encoder time logged in the
  fourth-session sweep (logged: 118 to 149 ms). The referee's reading
  predicts about 69 ms less.
- PE2, CPU control: at every ratio the encoder alone is within 10% of
  the encoder time logged in the fourth-session CPU sweep (936 to
  998 ms).

What follows from the outcome, decided now. If PE1 holds, the Metal
rows of the paper are recomputed with prefill = TTFT minus the encoder
time measured alone at the same keep ratio, the original values are
shown beside them, and the P100 rows are reported as bounds (its true
prefill lies between the reported prefill and TTFT). If PE1 fails, the
paper keeps its values and reports the test. Either way the result is
reported. The fitted slopes, the llama-bench cells (the staircase) and
all TTFT numbers are not touched.

Note added before the formal run (04:25): to check that the new script
works, one worker was run at keep 0.25 on the Metal build with two timed
encodes. It printed 66.4 and 67.3 ms. The predictions above were written
before that check; the formal run below is the one that counts.

### Result of Amendment 14 and response to the third referee report (written 2026-11-16 04:43)

Report: `paper/reports/05c_hostile_review_round3.md`. Verdict: major
revision, narrow; 6 of 10; more than 1,000 recomputed values without a
mismatch; three blockers.

**Blocker 1, the encoder timer on GPU backends: confirmed by
measurement.** Formal run 04:30:50 to 04:31:53 on AC power, after 5
minutes of idling; every worker exit 0.

| keep | Metal, alone | Metal, logged (fourth session) | difference | CPU, alone | CPU, logged | ratio |
|---|---|---|---|---|---|---|
| 1.00 | 68.6 ms | 125 ms | 56 ms | 958 ms | 996 ms | 0.96 |
| 0.75 | 66.8 ms | 149 ms | 82 ms | 956 ms | 998 ms | 0.96 |
| 0.50 | 65.7 ms | 121 ms | 55 ms | 986 ms | 964 ms | 1.02 |
| 0.25 | 65.1 ms | 118 ms | 53 ms | 956 ms | 943 ms | 1.01 |
| 0.10 | 64.6 ms | 118 ms | 54 ms | 961 ms | 936 ms | 1.03 |
| 0.05 | 64.5 ms | 136 ms | 71 ms | 970 ms | 955 ms | 1.02 |

- PE1 (Metal: alone at least 40 ms below logged at every sweep ratio):
  met, 53 to 82 ms.
- PE2 (CPU control: within 10%): met, 0.96 to 1.03.

So on Metal the encoder time logged in the pipeline contains 53 ms or
more of the 5-token text chunk decoded just before it, and "prefill =
TTFT minus logged encoder time" was too short by that much. As decided
before the run, the Metal rows are recomputed with the encoder time
measured alone at the same keep ratio (`cold_latency.*_encalone`,
`warm_latency.*_encalone` in the analysis file), and the values with
the logged time are kept beside them:

| Metal, fourth session | encoder alone | encoder as logged |
|---|---|---|
| fresh-process prefill fit | 241 + 1.77 N, share 18.1% [12.1, 24.2] | 182 + 1.76 N, 14.3% [7.9, 20.6] |
| unpruned prefill | 1,332 ms | 1,276 ms |
| prefill speedup at keep 0.05 | 3.6x | 4.2x |
| encoder share of TTFT, keep 1.0 and 0.05 | 4.9% and 14.7% | 8.9% and 31.1% |
| warm server fit | 251 + 1.81 N, 18.3% | 186 + 1.81 N, 14.2% |
| warm prefill speedup at keep 0.05 | 3.7x | 4.3x |
| Metal below CPU on prefill (of 5 ratios) | 4 | 3 |

Not changed by this: TTFT on every backend (so the prediction count on
TTFT stays 3 of 5), the CPU rows, the llama-bench cells and the steps
of the staircase (the fine fresh-process cells shift by a constant:
296, 351, 354, 386 and 512 ms at K = 8, 9, 29, 127 and 130). The
failure of prediction PC2 is mostly explained: with the corrected warm
prefill the three single-call times add up to 1.06 times the warm
prefill at K = 29 and at K = 58 (1.28 as first computed).

The P100 cannot be measured again. Its rows keep the logged encoder
time and are reported as bounds: true prefill lies between the reported
prefill and TTFT, so the fixed share lies between 38.8% and 46.8%, the
prefill speedup at keep 0.05 between 2.0x and 2.3x, and the encoder
shares of TTFT (12.4% and 25.0%) are upper bounds. Assumption of the
Metal correction: the encoder takes as long inside the pipeline as
alone.

**Blocker 2, memory state.** "Nothing else running" in the entries
above means: no other workload was started by us. The laptop was not
empty. From `results/20261115-230159_p11_session.json`, before the 55
invocations: 2.0 to 9.0 GiB of free pages, about 3.1 GiB wired, 6.5 to
8.7 GiB of other applications' memory held compressed (occupying 0.4 to
2.0 GiB), 2.0 to 3.4 GiB in swap; `memory_pressure` reported 66 to 77%
free. The slow first call of the M5 CPU is a result for this laptop in
this state. Shown by intervention: lowering what the process allocates
(no repacking, or a smaller context) removes it; the slow call is
present at a footprint of 6.4 GiB and absent at 4.9 GiB. Not shown: how
it depends on the memory available, which was never varied. The paper
and the README now say this.

**Blocker 3, wording.** The affine statement is restricted to the three
CPUs (the two GPUs fall in steps); "in fresh processes" added where the
38.8% is quoted; the heading of finding 2 now says that TTFT improves
less than prefill; the heading of finding 4 is scoped to fresh
processes on the M5 CPU; the abstract says the configurations differ in
the fixed share, not "most in the fixed cost"; "in our own log, which a
reader cannot verify" is attached to "predictions written in advance"
in the findings.

Smaller points taken: PM3 marginal in round 2 (already stated); the
staircase predictions were close to guaranteed, the run is called a
finer re-measurement; x86 load average 5.5 to 7.2 stated; 10 s pauses
in the context test stated; the bitwise check on x86 is not archived,
stated; POPE protocols differ, stated; Appendix D has numbered
subsections; the phrase about an earlier public version is reworded in
the paper; two repository commit hashes and an old working-directory
name are masked in the anonymized supplement.

Not done: counting near-ties as ties in the "of 5" counts; measuring
the encoder alone on the P100; the context-size test in the warm
server.

### Amendment 14b: the first encode of a fresh process (design written 2026-11-16 10:22, before any run)

Reason: the fourth referee report (`paper/reports/05d_hostile_review_round4.md`,
blocker 2; verdict: accept with minor revision, 7 of 10, 85 items
recomputed without a mismatch against the raw data). The encoder time
"measured alone" in Amendment 14 is the mean of the 2nd to 6th encode of
a process; the first encode was discarded and not saved. A fresh
`llama-mtmd-cli` process performs exactly one encode, its first. So a
warm encoder time was subtracted from fresh-process cells. The referee
sees no sign of a first-encode penalty in the logs (the logged encoder
time is not longer in fresh processes than in the warm server) but it
was not measured.

Run: `scripts/bench_encoder_alone.py` now records the first encode of
each process separately (`first_encode_ms`) and can start several fresh
processes per keep ratio (`--processes`). Five fresh processes per
ratio, each with its first encode and five further encodes. Metal build
at the same fifteen ratios as before, standard CPU build at the six
sweep ratios. After 5 minutes of idling, AC power, no workload started
by us. Tags `p16_encoder_alone_m5metal` and `p16_encoder_alone_m5cpu`.
The user is awake and may be using the laptop; the load average is
recorded.

Decided now, before the run:

- Fresh-process Metal cells (the sweeps of the first and fourth
  sessions and the fine cells of Amendment 12) will use the mean first
  encode of the five fresh processes at the same keep ratio. Warm-server
  Metal cells will use the mean of the later encodes of this run. This
  holds whatever the first encode turns out to be.
- No prediction is made about the size of the first-encode time. The
  later encodes should agree with Amendment 14 (64.5 to 68.6 ms on
  Metal) within 5 ms; if they do not, the two runs are reported side by
  side and the reason looked for.

### Result of Amendment 14b and response to the fourth referee report (written 2026-11-16 10:40)

Report: `paper/reports/05d_hostile_review_round4.md`. Verdict: accept
with minor revision, 7 of 10; 85 items recomputed, no mismatch against
the raw data; the analysis file and all table files regenerate exactly;
four blockers, all wording.

**Amendment 14b, the first encode of a fresh process.** Run 10:27:55 to
10:33:33 on AC power after 5 minutes of idling; load average 1.3 to 1.4
(daytime, the user's applications open); every worker exit 0. Five
fresh processes per keep ratio.

| keep | Metal, first encode | Metal, later encodes | later encodes in Amendment 14 | logged (fourth session) | CPU, first | CPU, later |
|---|---|---|---|---|---|---|
| 1.00 | 81.8 ms | 69.2 ms | 68.6 ms | 125 ms | 1,072 ms | 1,014 ms |
| 0.75 | 78.4 ms | 67.4 ms | 66.8 ms | 149 ms | 1,105 ms | 1,046 ms |
| 0.50 | 77.9 ms | 66.5 ms | 65.7 ms | 121 ms | 1,087 ms | 1,061 ms |
| 0.25 | 77.5 ms | 66.0 ms | 65.1 ms | 118 ms | 1,089 ms | 1,069 ms |
| 0.10 | 76.6 ms | 65.7 ms | 64.6 ms | 118 ms | 1,097 ms | 1,047 ms |
| 0.05 | 77.8 ms | 65.6 ms | 64.5 ms | 136 ms | 1,079 ms | 1,049 ms |

- On Metal the first encode of a fresh process takes 11 to 13 ms more
  than later encodes. The later encodes agree with Amendment 14 within
  1.7 ms at all fifteen ratios.
- The logged encoder time in fresh processes is still 40 to 70 ms above
  the first encode alone (median 43 ms), so the timer problem stands.
- On the CPU build this daytime run is slower than the night runs
  throughout (later encodes 6 to 12% above Amendment 14; first encode
  1.08 to 1.17 times the time logged in the fourth-session sweep). It
  is not used; the CPU control of Amendment 14, taken the same night as
  the sweep, stands (0.96 to 1.03).

As decided before the run, fresh-process Metal cells now use the first
encode and warm-server cells the later encodes of this run:

| Metal, fourth session | first-encode correction | Amendment 14 (later encodes) | encoder as logged |
|---|---|---|---|
| fresh-process prefill fit | 229 + 1.77 N, share 17.4% [11.3, 23.4] | 241 + 1.77 N, 18.1% [12.1, 24.2] | 182 + 1.76 N, 14.3% [7.9, 20.6] |
| unpruned prefill | 1,318 ms | 1,332 ms | 1,276 ms |
| prefill speedup at keep 0.05 | 3.7x | 3.6x | 4.2x |
| encoder share of TTFT, keep 1.0 and 0.05 | 5.8% and 17.8% | 4.9% and 14.7% | 8.9% and 31.1% |
| warm server fit | 250 + 1.81 N, 18.2% | 251 + 1.81 N, 18.3% | 186 + 1.81 N, 14.2% |
| Metal below CPU on prefill (of 5) | 4 | 4 | 3 |

First-session Metal sweep with the first-encode correction: 228 +
1.86 N, 16.5%. Fine cells of Amendment 12 (prefill): 285, 339, 341,
374 and 500 ms at K = 8, 9, 29, 127 and 130; the steps are unchanged
(54 and 126 ms). After the correction the three single-call llama-bench
times add up to 1.06 times the warm prefill; about 22 ms remain
unexplained. Analysis file:
`results/20261116-103431_followup_analysis.json`.

**The four blockers of the report, and what changed.**

1. A sentence in Section 4.1 said the M5 CPU interval overlaps the
   Metal interval. After the encoder correction it does not (8.5
   [6.4, 10.6] against 17.4 [11.3, 23.4]). The text now says so, and
   says why no order is claimed on that basis: the intervals leave out
   the spread between sessions, the misfit of a line on Metal and the
   uncertainty of the correction. What repeats in every M5 sweep is
   that the GPU's share is above the CPU's.
2. The assumption behind the Metal correction (the encoder takes as
   long in the pipeline as alone), the fact that it comes from later
   sessions, and its remaining error (about 22 ms) are now in Section
   3.4, and the first-encode measurement above replaces the argument.
3. Now stated in the paper: all sweeps except the fourth M5 session ran
   their cells in fixed order from keep 1.0 down (drift is aliased with
   token count there); the four P100 cells below 5% keep come from a
   second session a day later; the "of 5" counts compare point values
   and two of the TTFT gaps (1.2 and 2.3 points) are inside the spread
   between sessions; a two-encode trial had printed 66 and 67 ms before
   the formal run of Amendment 14.
4. The abstract's last sentence quoted a TTFT count for a claim about
   prefill. It now gives the prefill fractions on the M5 (79-85%
   against 90-92% at keep 0.25 and below), the failure at keep 0.75,
   and the reasons no general CPU-versus-GPU statement follows. The
   correction note in `PLAN.md` is updated to match.

Also taken: P100 values written as ranges (38.8 to 46.8%, 2.0x to
2.3x) instead of "at least"; bound labels on the P100 in Figures 1 and
2 and two appendix places; the Metal intercept is mostly the two text
chunks (69 and 162 ms as separate calls); the conclusion says "not a
line" for the P100; the main text no longer quotes an interval for the
memory-counter fit; the x86 first call (307 to 318 ms) is named; the
abstract and the findings list no longer repeat each other; the session
driver scripts are in the supplement (`scripts/sessions/`).

Not done: counting near-ties as ties; including the manuscript source
in the supplement (the generator of all numbers and its provenance
table are included); removing the time-zone signal from result files
(it would mean editing recorded values).

### Response to the fifth referee report (written 2026-11-16 11:26)

Report: `paper/reports/05e_hostile_review_round5.md`. Verdict: accept
with minor revision, 7 of 10. 80 items recomputed from the raw files,
76 match; no table cell is wrong; the analysis file and all table files
regenerate exactly. Three blockers. No new measurement was taken for
this response; the analysis file is
`results/20261116-111911_followup_analysis.json` (the previous one
plus the derived fields listed below; every earlier field is unchanged).

**Blocker 1: two figures and one sentence were stale.** After Amendment
14b the tables were regenerated but the two figures were not: Figure 1
still printed 18.1% for Metal (tables: 17.4%) and the Metal bars of
Figure 2 still used the later-encode time. Both are redrawn, and
`paper/build_packages.py` now redraws them on every build from the
analysis file named in the generated numbers, so they cannot lag
again. The sentence that the cells repeated in the staircase run agree
with the fourth session "within 1%" was true for the three
`llama-bench` lengths and for the keep 0.25 cell (TTFT 581 against
582 ms) but not for the keep 0.05 cell (419 against 437 ms, 4.2%
lower). It had been checked on prefill with the logged encoder time
only. Corrected.

**Blocker 2: the outcome of H2 was reported as "could not be tested".**
That is true only of the M4 cells below keep 0.05. For the P100 cells a
prediction was committed before the data (commit `5336c35`,
2026-07-18 23:10: "a cleaner break-even than CPU's noise-dominated
pattern"; data files 2026-07-19 07:08 to 07:11, committed in
`febb4ea`). It was not met: TTFT (prompt eval time) is 576, 575, 575
and 573 ms at 29, 17, 12 and 9 visual tokens and 427 ms at 6, with no
rise of more than 1 ms at any step from keep 0.1 down to 0.01. The
paper now says so, and says that this is the one prediction with a
version-control record older than its data. In the main range TTFT at
keep 0.05 is below TTFT at keep 0.1 in every sweep except the
fourth-session Metal sweep (437 against 427 ms), which is the noisy
cell described next.

**Blocker 3: heading of the third finding.** "The CPU's fixed cost is
paid once per process" holds for Q4_K_M weights at the default context;
with Q2_K the CPU has a fixed part of 1,190 ms in a warm process. The
heading now states that scope.

**Slow runs in the fourth-session Metal sweep (reviewer's point 2).**
Per-run values (logged encoder ms / TTFT ms):

| keep | run 1 | run 2 | run 3 | run 4 | run 5 |
|---|---|---|---|---|---|
| 1.00 | 125 / 1,396 | 123 / 1,407 | 129 / 1,408 | 123 / 1,397 | 123 / 1,394 |
| 0.75 | 170 / 1,105 | 162 / 1,098 | 119 / 1,054 | 174 / 1,112 | 119 / 1,050 |
| 0.50 | 119 / 796 | 119 / 797 | 120 / 797 | 119 / 797 | 128 / 805 |
| 0.25 | 119 / 583 | 118 / 583 | 118 / 582 | 117 / 582 | 118 / 581 |
| 0.10 | 117 / 426 | 118 / 427 | 118 / 426 | 118 / 426 | 120 / 429 |
| 0.05 | 118 / 418 | 163 / 463 | 163 / 468 | 117 / 419 | 118 / 419 |

Three runs at keep 0.75 and two at keep 0.05 carry about 50 ms extra
(53 and 47 ms on TTFT), all of it inside the logged encoder window.
With the logged encoder time the extra cancels out of prefill; with a
constant encoder time it stays in prefill. That is why the corrected
keep 0.05 cell (359 ms) is above the keep 0.1 cell (350 ms). With the
keep 0.05 cell as re-measured in the staircase run (341 ms) the prefill
speedup is 3.9x instead of 3.7x. The paper keeps the sweep cells as
measured and states this in the appendix.

**Other points taken.**
- Sensitivity and bounds of the Metal share: 18.1% with the later-encode
  time of Amendment 14, 17.4% with the first encode; without any
  correction between 14.3% (logged) and 21.8% (TTFT fit). The
  first-encode run had no valid CPU control (daytime; said before, now
  said next to the number it affects).
- Abstract: the prediction also failed at keep 0.5 on TTFT; the
  staircase is one run up to 513 tokens; the context test is one cell.
- Conditions: the fourth session started 10 minutes after about three
  hours of POPE runs on the Metal build (20:04:53 to 23:01:49; session
  script 23:01:59, first cell 23:11:59). The staircase run started 10
  minutes after the 73-minute no-OCR TextVQA run (01:53:34 to 03:06:33;
  idle from 03:07:01, first cell 03:17:01). Both now in the paper.
- Near-ties: across its four sweeps the CPU build's TTFT fraction varies
  by 4.0 points at keep 0.25 and 2.1 at keep 0.1; the two Metal sweeps
  differ by 0.4 and 0.7. The gaps between the builds are 1.2 and 2.3.
  The earlier sentence ("within the spread of either build") was wrong
  for Metal and marginal for the CPU at keep 0.1; reworded.
- Intervals for the warm-server and `llama-bench` intercepts are in
  the appendix. In `llama-bench` the Q4_K_M intercepts on both
  backends (CPU -201 to 46 ms, Metal -20 to 132 ms) and the Q8_0
  intercept (-324 to 55 ms) include zero.
- Upstream status in the anonymous text (closed as stale, one fix
  withdrawn, a third party's fix merged); the x86 log shows AMX
  repacking, which we did not vary; the linear-algebra library is not
  used by Q4_K_M weights, so it is a nominal difference between the
  five main rows; "far above the spread" softened; the P100 extension
  ran twelve hours after the main sweep, not a day; ranges with a
  negative lower end are written with "to"; the per-ratio tables now
  follow their heading; the harness edit between accuracy runs and the
  unpinned dataset revisions are mentioned in the appendix.

New derived fields in the analysis (no new data):
`cold_latency.m5_metal_Q4_K_M_p11_encalone_a14`,
`m5_metal_p11_slow_runs_exploratory`,
`metal_small_batches_exploratory.fresh_process.ttft_anchors_vs_amendment_11`,
`h1_m5_cpu_vs_metal.spread_across_sweeps__ttft` and `__prefill`.

Not done: a table of "row, session, encoder time used" in place of the
prose of Sections 3.4 and 3.6; moving the legend of Figure 1; an
independent implementation of the memory-counter fit.

### Response to the sixth referee report (written 2026-11-16 12:15)

Report: `paper/reports/05f_hostile_review_round6.md`. Verdict: accept
with minor revision, 7 of 10. 79 rows covering more than 1,000 values
recomputed from the raw files with the referee's own code; no numeric
mismatch. Four blockers, each a sentence that said more than the data
allow. No new measurement was taken; the analysis file is
`results/20261116-121503_followup_analysis.json` (derived fields
added, every earlier field unchanged).

**Blocker 1: the check on the Metal encoder correction.** Section 3.4
said that after the correction "about 22 ms, under two points of fixed
share, remain unexplained". That number is for the warm server. The
same sum for fresh processes, which the headline Metal row uses, had
not been computed:

| cell | sum of three single calls (5, K, 12 tokens) | corrected prefill | difference | TTFT minus the sum |
|---|---|---|---|---|
| warm server, K = 29 | 393 ms | 371 ms | 22 ms | |
| warm server, K = 58 | 403 ms | 379 ms | 23 ms | |
| fresh process, K = 58 (fourth session) | 403 ms | 350 ms | 52 ms | 24 ms |
| fresh process, K = 29 (re-measured cell) | 393 ms | 341 ms | 52 ms | 26 ms |
| fresh process, K = 29 (fourth session, noisy cell) | 393 ms | 359 ms | 34 ms | 44 ms |

52 ms is about 4 points of fixed share, not under two. And the
comparison is not a test of the correction at all: if the sum were the
true prefill of a fresh process, the encoder would have had 24 to 26 ms
inside the pipeline, a third of the 77 to 82 ms it takes alone. What
the comparison shows is that three synchronized single calls cost more
than the same three calls inside the pipeline. The paper now says that
the assumption behind the correction could not be tested and that the
error of the corrected 17.4% is not pinned down better than by the two
fits that need no encoder measurement: 14.3% (logged time) and 21.8%
(fit to TTFT). Both are in the abstract, in Section 3.4 and under
Table 2.

**Blocker 2: definition of the fixed cost.** The abstract and Section
3.5 called it "the part of prefill time that does not depend on the
token count". On the P100 prefill at 23 prompt tokens (282 ms) is below
the fitted intercept (388 ms), and on Metal the curve is a staircase,
as later sections say themselves. The definition is now the one Section
4.1 already used: the intercept of the six-point fit, the part of
unpruned prefill that proportional scaling does not account for; a cost
paid at every token count only where prefill is a line. The discussion
no longer says that prefill "fell in steps" on both GPUs: steps were
measured on Metal; the P100 shows a plateau and one drop of unknown
cause.

**Blocker 3: M4 fractions above 100%.** Section 4.1 put them down to a
noisy keep 1.0 cell "and not to a gain beyond linear". With each of the
four available keep 1.0 cells the prefill fraction stays above 100%:
104.4, 106.2, 109.9 and 111.4% at keep 0.75, and 103.2, 103.7, 105.0
and 105.5% at keep 0.5. The image batch costs 7.34 ms per token at 288
tokens and 7.79 at 576. The attribution is withdrawn: slightly
faster-than-linear growth at the top of the range, or heating in the
longest cells of a fixed-order sweep, cannot be excluded, and either
would pull the fitted intercept (-25 ms) down.

**Blocker 4: near-ties.** The main text said both small TTFT gaps (1.2
and 2.3 points) are "inside the spread between sessions"; the appendix
correctly said that the CPU build's fraction varies by 4.0 and 2.1
points. The main text now gives those numbers.

**Other points taken.**
- Raw-log evidence that calls return early on both GPU backends (asked
  for the CUDA half): over the 30 runs of each sweep the 5-token text
  call before the encoder returns after 0.4 to 0.5 ms on Metal and 5.9
  to 6.6 ms on the P100; at keep 1.0 the timer around the image batch
  reports 3 ms on Metal and 120 ms on the P100 (prefill 1,276 and
  998 ms).
- At the P100's drop between 9 and 6 visual tokens the same image-batch
  timer falls from 30-31 ms to 4 ms. We did not look for a kernel
  threshold in the CUDA backend.
- The refuted memory expectation of the July plan (peak memory shrinks
  with the kept tokens) is now listed with the other expectations.
- "Not repeated in the randomized session" for the quantization sweeps;
  the ceilings for longer text prompts are marked as arithmetic; the
  simplified answer normalization is mentioned next to the unpruned
  TextVQA accuracy; in milliseconds the CPU residuals of the fits are
  larger than the GPU ones, which is now said.
- Supplement: `paper_tables/README.md` says how to regenerate the
  numbers and where the script writes.
- Page limit: to make room, two related-work sentences moved to the
  appendix, two POPE sentences about the published F1 were merged, and
  several sentences were shortened. Nothing that states a caveat was
  removed.

Checked and left as is: the title of the Shao et al. survey in the
reference list is the one on its arXiv page and its TMLR listing (both
opened during the citation check).

Not done: a table "row, session, encoder time, cell order" in place of
the prose of Sections 3.4 and 3.6; the session-to-session range as a
column of Table 2 (it is in the text); a search of the CUDA source for
a small-batch threshold.

### Response to the seventh referee report (written 2026-11-16 13:00)

Report: `paper/reports/05g_hostile_review_round7.md`. Verdict: accept
with minor revision, 7 of 10. 72 spot-check rows covering several
hundred values, no numeric mismatch; analysis and table files
regenerate exactly; every prediction in the log is reported with its
true outcome. Two blockers, both wording. No new measurement and no
change to the analysis file (`results/20261116-121503_followup_analysis.json`).

**Blocker 1: the two GPU ranges were called "bounds".** What is true
per cell: on a GPU backend the true prefill lies between TTFT minus the
logged encoder time and TTFT. That does not bound the intercept of a
six-point fit. The two fitted shares bracket the true share only if the
encoder time and the excess of the logged time are the same at every
keep ratio, which is an assumption (and the slow Metal runs show the
excess is not constant from run to run). Each of the two fits also has
its own interval, and only one of the four had been reported:

| | fit with logged encoder time | fit to TTFT |
|---|---|---|
| P100 | 38.8% [31.9, 45.7] | 46.8% [40.8, 52.7] |
| Metal | 14.3% [7.9, 20.6] | 21.8% [16.0, 27.6] |

The paper now says "two fits that bracket it" with the assumption
attached (Section 3.4, caption of Table 2, Appendix D.14), gives all
four intervals, and says in the abstract that each P100 end has a fit
interval of about 6 to 7 points. The referee's own check, letting the
excess differ freely between cells, gives 31.1 to 56.8% for the P100
and 10.8 to 26.3% for Metal; we did not add those numbers.

**Blocker 2: "whatever memory pressure there is arises while the
process starts, not before"** (Appendix D.8). The same session record
shows 2.7 to 3.2 GiB of free pages before the control cells, for a
process with a footprint of about 6.5 GiB, and 6.5 to 8.7 GiB of other
applications' memory already compressed. The sentence is replaced: the
system did not report pressure before a run, but the state of the
machine before the run is part of what is measured.

**Other points taken.**
- "Above the spread of the runs inside a cell" was true of all five
  configurations and did not separate GPUs from CPUs; removed.
- "Exploratory" is now defined as "no prediction was written down
  before the run", and the two tables with predictions no longer carry
  the label.
- Section 4.4 names the run sets behind the compressor totals (the
  fourth-session sweep; the test cells without repacking).
- "Once the model is loaded, a user waits for TTFT", with a pointer to
  the whole-invocation times.
- "This staircase" for the P100 became "this pattern"; the Metal kernel
  change "coincides with" the step (no intervention was made).
- Caption of the BLAS-threshold table: the starred cells are the
  second-session battery runs, not the fourth-session ones.
- Heading of the third finding: "nearly all of" the CPU's fixed cost is
  paid once per process (warm intercept 60 ms, interval 20 to 99).
- Appendix A now says that the criterion set for the kept-index check
  (exact match in every cell) was not met and was replaced after the
  result was known.
- The unpruned cell of the 1000-sample TextVQA run was interrupted
  (sleep 15:58 to 16:38; stopped at 16:43 for a timing run) and resumed
  from its per-sample file; now stated. Not rerun.
- The key-value cache is explained at first use; "about 1 ms" became
  the measured 0.4 to 0.5 ms.
- Own check, not from the report: "the GPU's share is above the CPU's
  in every M5 sweep" holds for Q4_K_M only (Q8_0 and Q2_K sweeps are at
  about 20%); the sentence now says so.

Not done: a table "row, session, cell order, encoder time"; a source
check of the CUDA backend for a small-batch threshold; moving the
legend of Figure 1.

### Response to the eighth referee report (written 2026-11-16 13:34)

Report: `paper/reports/05h_hostile_review_round8.md`. Verdict: accept
with minor revision, 7 of 10. 72 spot-check rows, 71 match. One
blocker. No new measurement; analysis file
`results/20261116-133049_followup_analysis.json` (one field corrected,
derived fields added, everything else unchanged).

**The blocker: "the 5-token text call returns after 0.4-0.5 ms on
Metal".** Wrong, and introduced by the previous response, which
replaced "about 1 ms" by a number taken from the script. The script
measured from the previous timestamped log line to the line that
announces the encoder. On CPU builds and on CUDA that previous line is
the last tokenizer line, as Appendix D.6 defines the first call. On
Metal the backend prints four kernel-compile lines inside the call, so
the script measured from the last of those. From the last tokenizer
line (`add_text`) the call returns after 1.04 to 1.40 ms over the 30
runs of the fourth-session Metal sweep; the P100 value (5.9 to 6.6 ms)
is unchanged. The analysis now measures from the tokenizer line for
this evidence (`gpu_early_return_evidence`, with the old quantity kept
beside it); no other number used the Metal value. The inference is
unaffected (about 1 ms against 69 ms for a synchronized 5-token call).

**Other points taken.**
- The two-fit range in the abstract now carries its condition ("which
  bracket it if the encoder time is the same at every keep ratio").
  Appendix D.14 gives the range without the assumption, evaluated at all
  64 combinations of the two ends per cell: 31.1 to 56.8% for the P100
  (speedup at keep 0.05 between 1.7x and 2.6x) and 10.8 to 26.3% for
  Metal. The response to the seventh report had left these out; they
  are in now. On the P100 the logged encoder time is 141 to 148 ms in
  all six cells, so the assumption is mild there.
- P100 values in Section 4.1 and in the per-ratio table are labelled as
  computed with the logged encoder time (fractions and speedups upper
  bounds; 44 to 68% on TTFT).
- The warm P100 intercept (170 ms) is called an intercept, not a "fixed
  cost paid on warm requests"; the Metal llama-bench share of 5.1% is
  marked as not distinguishable from zero where it is used.
- x86: the intercept "sits mostly in the two text chunks"; whether it
  is a start-up cost or slow small batches cannot be told without a
  warm run, which does not exist.
- Slow runs of the Metal sweep: the two cells were invocations 9 and 10
  of the session (23:36 and 23:39), the first two on the Metal build
  after eight CPU invocations. Without the five slow runs the fit is
  222 + 1.77 N, share 16.8% [10.7, 23.0], speedup 3.87x, and the
  fraction at keep 0.75 is 107.6% on prefill and 102.3% on TTFT; the
  prediction counts do not change. Stated in D.14; tables keep all runs.
- Four statements narrowed to their data: compressor counters "close to
  zero" without repacking (Q4_K_M cells; Q8_0 shows 0.37 GiB
  decompressed); POPE false positives 65, 69, 41, 31 at keep 1.0, 0.25,
  0.1, 0.05, so "false negatives, not false positives" holds from keep
  0.1 down and the text now gives the counts; Q8_0 "almost no loss at
  keep 0.05" (53.00 to 52.90%); M4 fractions above 100% at keep 0.75
  and 0.5 only.
- The label "exploratory" is gone from the main text. Reviewers 7 and 8
  asked for opposite definitions; the paper now says that every
  follow-up run on the M5 was designed after earlier data and states,
  run by run, whether a prediction was written first (the BLAS runs had
  a written expectation of a step at 32 tokens, Amendments 7 and 8).
- Section 3.1 says the exact-match criterion of the kept-index check
  was not met; the staircase finding carries "one run, up to 513
  tokens"; the discussion gives the 30 to 43 ms rise inside a block;
  "graph split" and "AMX buffer type" are explained; D.10 cites the
  same-night agreement of the two builds (7,324 against 7,369 ms).
- Page limit: one related-work sentence that repeated Section 3.1 was
  removed and seven sentences were shortened.

Not done: renaming "fixed cost" to "fit intercept" throughout (the
definition now says what it is and is not); a table "row, session,
cell order, encoder time"; the legend of Figure 1; cleaning the July
analysis files and figures that carry withdrawn labels (each has a
correction note in the README).

### Response to the ninth referee report (written 2026-11-16 14:16)

Report: `paper/reports/05i_hostile_review_round9.md`. Verdict: accept
with minor revision, 7 of 10. 48 groups of numbers recomputed, no
mismatch. Three blockers, all wording. No new measurement; analysis
file `results/20261116-141118_followup_analysis.json` (one derived
section added, nothing else changed).

1. **P100 "at most" for speedups and fractions.** Per cell the P100
   prefill with the logged encoder time is a lower bound and the encoder
   share an upper bound; those statements stand. Speedups and realized
   fractions computed from it are upper bounds only if the excess of
   the logged time is the same in every cell; without that the speedup
   at keep 0.05 lies between 1.7x and 2.6x. Section 4.2 said "at most
   2.3x" without the condition. Every such "at most" is now either
   removed ("2.3x with the logged time, 2.0x on TTFT") or carries the
   condition (Section 3.4, captions of the per-ratio and warm tables).
   The abstract no longer speaks of a bracket: it gives the two fits
   (38.8% and 46.8%, 2.0x or 2.3x) and says the P100's encoder timer is
   unreliable.
2. **"Q4_K_M and Q8_0 never reach the BLAS backend", "every run log
   reports a single graph split".** False for the sweep with repacking
   disabled on the standard build (322 splits in all its logs), which
   the paper itself uses to show that Q4_K_M batches then do reach
   BLAS. Both sentences now say "with repacking enabled (the default)".
3. **Source of the memory expectation.** The paper said "the project
   plan had expected memory to shrink". The July log (entry of
   2026-07-18 and the audit of 2026-07-20) says the prediction could not
   be found in the plan's text or in any tracked version. The paper now
   says the expectation is recorded in the July log and that its source
   in the plan could not be traced.

**Other points taken.**
- Amendment 8 had two expectations for the build without BLAS. The
  first (no step at 32 tokens) was met and reported. The second (about
  31 ms per token at every length, about 18 s at 593 tokens) was not
  met (38 ms per token, 22.5 s) and had not been reported in the paper;
  it is now, together with the unusable first attempt of Amendment 7 and
  the hand-typed heading times.
- Runs without a written prediction are listed in the appendix (the
  four-thread cells, the first llama-bench runs with Q8_0 and Q2_K, the
  cross-backend embedding comparison, the memory-counter phase
  analysis, and the second encoder-alone run, which had a decision
  rule); Section 3.6 no longer says that a prediction is discussed for
  every run.
- The first-session Metal sweep has the same kind of slow run as the
  fourth: 9 of 30 runs with a logged encoder time of 141 to 183 ms, more
  than 10 ms above the minimum of their cell (117 to 130 ms), in all
  six cells.
- Reference for the P100's early return: one generated token takes
  about 23 ms there, so five tokens cannot be decoded in the 5.9 to
  6.6 ms the call takes to return.
- Narrowed: "almost all" added POPE errors are false negatives (finding
  list); the first-call cost "falls from about 625 to about 45 ms" at
  1,024 tokens of context instead of "disappears"; repacking pays above
  about 70 tokens in fresh processes; the 5- and 12-token Metal cells do
  not by themselves show the kernel switch; on the CPU build the
  5-token single call costs more per token than the longer ones; "the
  BLAS backend receives no part of the graph" instead of "the
  linear-algebra library is not used"; the TTFT intercept on the two
  CPUs is "of the size of" the encoder time (on the M4 the encoder time
  is the larger).
- Own sweep of the appendix for universal statements: "all Metal values
  use the encoder measured alone" now says "unless marked as using the
  logged time"; "without repacking every phase is near zero" is scoped
  to the Q4_K_M cells.

Not done: more bootstrap resamples for the 17-image July POPE interval
(seed-dependent upper end, no conclusion rests on it); halving the
abstract; the row/session/encoder-time table.

### Response to the tenth referee report (written 2026-11-16 14:54)

Report: `paper/reports/05j_hostile_review_round10.md`. Verdict: accept
with minor revision, 7 of 10. More than 900 printed values recomputed;
one wrong number and one universal statement out of scope, both in the
same appendix paragraph and both introduced by the previous response.
Three blockers, all wording. No new measurement and no change to the
analysis file (`results/20261116-141118_followup_analysis.json`).

1. **Abstract: "14.3-21.8% without it" for Metal** read as a bound. It
   now says "without it, two fits give 14.3% and 21.8%", as for the
   P100; the finding list and the conclusion say "38.8% or 46.8% (two
   fits)". The abstract gives the P100 prefill speedup as 2.3x "with
   its logged encoder time" and no longer lists the TTFT ratio as a
   second prefill measure.
2. **Appendix D.10.** (a) The Q4_K_M logs of the standard build with
   repacking disabled report 322 graph splits, not 321; the sentence had
   been typed by hand ("as do") instead of using the generated number.
   (b) "Every Q4_K_M and Q8_0 fresh-process log with default settings
   reports a single graph split" holds for the CPU builds; the Metal and
   CUDA logs report 2. (c) That the BLAS backend receives no part of the
   graph follows for the M4 and M5 CPU rows; the x86 and P100 builds
   have no BLAS backend; for the Metal row it was not established.
3. **The list of runs without a written prediction was presented as
   complete and was not.** Added: the warm-server cells (E7), the first
   llama-bench runs with all three formats (E8), the 1000-sample TextVQA
   run (E5), the POPE run (E6), and the cells of the fourth session,
   which carried no new hypothesis. The paper now says the list may not
   be complete.

**Other points taken.**
- Section 4.4 names the pairing: Metal is below the CPU at 3 of 5
  ratios on TTFT in the fourth session and at 1 of 5 in the
  first-session pairing for which the prediction was written.
- "Remove", "goes away" and "absent" became "all but remove", "all but
  goes away" and "nearly absent" (45 ms of excess remain at a context
  of 1,024 tokens).
- The llama-bench threshold runs (16:43 to 16:55 on 2026-11-15) belong
  to none of the four sessions; said so, with their conditions. The
  P100 cells below keep 0.05 come from a fresh session with no cell
  repeated. The M4's load average was 2.0 when its sweep started.
- Warm cells sent requests 30 s apart; a server idle for longer was not
  tested.
- Cost of the selection step: not timed by itself; the logged encoder
  window, which contains it when r < 1, is 998 against 996 ms (M5 CPU),
  693 against 743 ms (M4) and 2,139 against 2,183 ms (x86) at keep 0.75
  against keep 1.0.
- "Too short by a constant" became "by that unfinished part"; the memory
  estimate is qualified by "under the nominal alignment" with the cruder
  split next to it; "every sweep" became "every fresh-process sweep";
  the Metal early-return time names its sweep; "use somewhat different
  visual tokens" became "different visual tokens for some patches (kept
  sets not compared)".

Checked, no change: the PDF's creation date is written in UTC (raw
value `D:...-00'00'`); the "+03" a reader sees comes from the viewer's
local time zone.

Not done: the alignment sensitivity of the memory-counter fit as a
computed table (the referee's own check: 3.47 GiB nominal, 3.0 to 3.2
at a shift of 0.2 s, 1.4 to 1.5 at 0.5 s, with the fit best at the
nominal alignment); halving the abstract; the row/session/encoder-time
table.

### Amendment 15: a second fork build, and the gates it must pass (design written 2026-11-26 23:05, before any run)

Purpose: the experiments of Amendments 16 and 17 need two things the build that made the existing
data (fork commit 82f2ccb5c; `build-prune`, `build-prune-metal`) does not have. That build stays
untouched and is used again below as the reference.

Fork branch `vtp-baselines-sync` (local only, on top of 82f2ccb5c), two changes, both off by default:
1. `--visual-prune-method random`: a random-selection baseline. For each image, K = max(1,
   round(576 r)) distinct patches are drawn by a partial Fisher-Yates shuffle driven by splitmix64,
   seeded with the value of the environment variable `VTP_RANDOM_SEED` (default 0) xor an FNV-1a
   hash of the preprocessed pixels. The draw therefore depends on the seed and the image, not on
   request order or server slot. The kept patches pass in ascending (spatial) order through the
   projector, as for [CLS] selection. No scoring branch is built. Each draw is logged with K, the
   seed, the image hash and a hash of the kept indices.
2. `VTP_SYNC_BEFORE_ENCODE` (environment variable): when set, the command-line tool calls
   `llama_synchronize` before its encoder timer starts, and llama-server calls it before the log
   line that opens the encoder window. On GPU backends this waits for queued work of the preceding
   text decode (Section 3.4 of the paper), so the encoder time no longer contains it.
With method none/cls and the variable unset, the code paths are those of 82f2ccb5c.

Builds: `build-vtp2-cpu` and `build-vtp2-metal` (same CMake options as `build-prune` and
`build-prune-metal`, checked in CMakeCache.txt). Stock upstream (pinned commit e8f19cc0a, no
patches) in a separate worktree `../llama.cpp-stock`, `build-stock-cpu` and `build-stock-metal`:
llama-mtmd-cli and llama-bench only (llama-server does not build there: its web-UI asset download
fails for that build number, and the UI is not needed). Scripts: `textvqa_keep_sweep.py` and
`pope_keep_sweep.py` gain `--random-seed` (exported as VTP_RANDOM_SEED, recorded in the summary);
`bench_server_warm.py` gains `--stream` (client-side times to the first event and the first
generated text); `bench_baseline.py` records both environment variables. Defaults unchanged.

Gates (`scripts/sessions/gate_newbuild.sh`, tags `p17gate_*`; not timing runs). Expected:
- A. Command-line tool, one process per cell, Q4_K_M: the old and the new build give the same
  generated text at keep 1.0 and at keep 0.1 ([CLS]), on the CPU and on Metal; with
  VTP_SYNC_BEFORE_ENCODE=1 on Metal the text is the same again.
- B. llama-server, new Metal build, first 50 TextVQA samples (with OCR tokens) at keep 1.0 and 0.1
  ([CLS]): the predictions equal those of the November runs (`p7_textvqa1000_m5metal`) for all 50
  samples at both keep ratios.
- C. Random selection, first 20 samples at keep 0.1: seed 1 twice gives the same kept-index hash
  for every image and the same predictions; seed 2 gives a different kept-index hash for every image.
If A or B fails, the new build is not used for any comparison with existing data until the cause is
found; if C fails, the random baseline is not run.

### Amendment 16: timing session P17 — encoder-timer validation (E2), a second prompt length (E5), stock vs patched (design written 2026-11-26 23:40, before any run)

One session on the M5 (`scripts/validation_session.py`, seed 20261127, tags `p17_*`), on AC power,
600 s idle first, `vm_stat` sampled each second, nothing else started on the machine (no builds,
no accuracy runs, no subagents), all 48 invocations in one random order. Same frozen flags,
model files and image as before; cooldown 30 s. New build f5ec5cad1 unless stated.

Cells:
- E2, fresh Metal: six keeps with VTP_SYNC_BEFORE_ENCODE=1 (`p17_metal_sync_*`) and six without
  (`p17_metal_nosync_*`).
- E2, warm server with streamed responses (client-side TTFT): Metal, six keeps with the sync and six
  without; CPU, keeps 1.0, 0.25, 0.05 without (the CPU decode is synchronous).
- E5, the 99-text-token prompt (text in `validation_session.py`; 17 tokens before it, 82 more, all in
  the text chunk after the image, which grows from 12 to 94 tokens): fresh CPU, six keeps; fresh
  Metal with the sync, six keeps. Same-session CPU reference with the 17-token prompt at keeps 1.0,
  0.25, 0.05. llama-bench single decode calls of 5, 12, 17, 94, 99 tokens on both backends.
- Stock upstream e8f19cc0a, no patches, fresh, keep 1.0 (no pruning flags exist there), CPU and Metal.
- Old build 82f2ccb5c, fresh Metal, keep 1.0 and 0.05.

Predictions (written before any P17 run; sync-off Metal values compared with the Amendment 14/14b
encoder-alone times: first encode of a fresh process 76.6–81.8 ms, later encodes 65.6–69.2 ms):
- E2-1. Fresh Metal with the sync: logged encoder time within 10 ms of the first-encode-alone time
  of the same keep in every cell (so 66–92 ms); without the sync, 110–160 ms as before.
- E2-2. TTFT with and without the sync: cell means within 3% at every keep (the sync moves waiting,
  it adds no work).
- E2-3. Prefill with the sync (TTFT − logged encoder) and the corrected prefill without it (TTFT −
  first-encode-alone time): within 20 ms at every keep. The fixed share of the sync-on fit lies
  between the two uncorrected fits of the fourth session (14.3% and 21.8%) and within 3 points of
  17.4%. If E2-1 and E2-3 hold, the Metal correction is supported by a measurement inside the
  pipeline; if not, the paper reports the sync-on values and says the correction was wrong.
- E2-4. Warm Metal with the sync: encoder window within 10 ms of the later-encode-alone time
  (56–79 ms).
- E2-5. Client TTFT minus server prompt_ms: its cell mean varies by less than 10 ms across the six
  keeps on each Metal arm and across the three CPU keeps, so the server's prompt time contains all
  of the keep-dependent time. No prediction of its size.
- E2-6. The client-TTFT speedup at 5% keep is within 5% of the server prompt_ms speedup.
- E5-1 (the out-of-sample test). At equal K, prefill with the 99-token prompt minus prefill with the
  17-token prompt:
  - CPU: both the line of the fourth session (11.30 ms per token × 82 = 927 ms) and llama-bench
    single calls (12 tokens 139 ms; 94 tokens ≈ 1,070 ms by extrapolation) predict +930 ms; prediction
    780–1,080 ms at every keep (CPU reference cells of this session at 1.0, 0.25, 0.05; other keeps
    against the fourth session).
  - Metal (sync on, against the sync-on 17-token cells of this session): the line predicts
    1.77 × 82 = +145 ms; the staircase (llama-bench single calls: 12 tokens 162 ms, 96 tokens 181 ms,
    same block of 128) predicts about +19 ms. Rule: a mean difference below 60 ms supports the
    staircase and rejects the line for this change; above 100 ms supports the line; in between,
    neither.
- E5-2. Prefill speedup at 5% keep with the 99-token prompt: CPU 3.5–4.3× (point 3.9×); Metal
  3.4–4.0× if E5-1 supports the staircase (line: about 3.0×).
- Stock vs patched, keep 1.0: prefill within 3% (prefill does not depend on the two fixes); encoder
  time 2–8% shorter in the stock build (it runs one encoder layer fewer); no prediction for the text.
- Old vs new build, fresh Metal, keep 1.0 and 0.05, no sync: TTFT within 3%.
Analysis: new sections in `scripts/followup_analysis.py`, new timestamped output; nothing earlier
is overwritten.

### Amendment 17: a random-selection baseline (E1), with and without OCR tokens (design written 2026-11-26 23:50, before any run)

Question: at the same token budget, does [CLS]-attention selection give higher accuracy than
selecting patches at random, in this implementation? The paper had no such baseline.

Runs (`scripts/sessions/random_baseline_session.sh`, tags `p19_*`), M5 Metal, new build f5ec5cad1,
llama-server, same harness, data, prompts and request order as the [CLS] runs:
- TextVQA, first 1000 validation samples, with OCR tokens, keeps 0.05, 0.25, 0.1, seeds 1, 2, 3;
- POPE, 3,043 unique pairs, keeps 0.05, 0.25, 0.1, seeds 1, 2, 3;
- TextVQA without OCR tokens, keeps 0.05, 0.25, 0.1, seed 1 only.
Seeds fixed now; no other seed will be run or reported in their place. The unpruned arms and the
[CLS] arms are the existing runs (`p7_textvqa1000_m5metal`, `p7_pope_m5metal`,
`p12_textvqa1000_noocr_m5metal`); gate B of Amendment 15 checks that the new build reproduces them.
The runs start after the P17 timing session ends. Estimated 7.5 h.

Analysis (new section in `followup_analysis.py`): per seed and seed mean; paired difference
[CLS] − random (seed mean) per sample, 95% intervals from the bootstrap over images (641 TextVQA
images, 500 POPE images), 10,000 resamples, as for Tables 5 and 6.

Expectations, written before any run (FasterVLM's own Table 5: random 48.45 against [CLS] 55.28 on
TextVQA, and POPE 74.77 against 75.85, both at 90% reduction, 58 tokens):
- R1. TextVQA with OCR tokens: [CLS] beats random (seed mean) at keep 0.1 and 0.05 by at least
  2 points, with the image-clustered interval excluding zero at both. At keep 0.25: [CLS] − random
  ≥ 0, no claim about the interval.
- R2. POPE: [CLS] − random in accuracy and F1 is small (within ±2 points) at every keep; no sign is
  predicted.
- R3. TextVQA without OCR tokens: the [CLS] − random gap at keep 0.1 and 0.05 is larger than with
  OCR tokens (the OCR tokens give the language model the scene text without the image).
- R4. The three seeds differ from each other by less than 1.5 points on TextVQA at each keep.
Whatever the outcome, the result goes into the paper's accuracy section.

### Result of Amendment 15: the gates (written 2026-11-26 22:45)

All three gates passed; the new build is used for Amendments 16 and 17.
- A. Same generated text, old build against new build, at keep 1.0 and 0.1 ([CLS]) on the CPU and
  on Metal, and the same text with VTP_SYNC_BEFORE_ENCODE=1 on Metal (`p17gate_cli_*`). The CPU
  and Metal texts differ from each other at keep 1.0 (as before; backend numerics).
- B. llama-server, new Metal build: 50 of 50 TextVQA predictions identical to `p7_textvqa1000_m5metal`
  at keep 1.0 and 50 of 50 at keep 0.1.
- C. Random selection: in llama-server, seed 1 twice gave 20 of 20 identical predictions and seed 2
  changed 7 of 20. The server prints no clip log lines at its verbosity, so the kept-index hashes
  were checked with the command-line tool instead (3 TextVQA images, keep 0.1,
  `results/raw/*_p17gate_cli_random_hashes/`): K = 58 each time; seed 1 twice gave the same
  kept-index hash for every image, seed 2 a different one; the three images got different draws.
  This deviates from the written design (hashes from the server log), which could not be done.

### Amendment 19: prepared but not run — E3 (Tesla T4, CUDA graphs on and off) and E4 (x86 repeated in random order) (design written 2026-11-27 00:05, before any run)

Both need the author's accounts, so they are prepared here and not run: E3 runs on the author's
Kaggle account with a private dataset; E4 runs on GitHub Actions and needs a push.

E3 (`notebooks/kaggle_t4_validation.ipynb`, generated by `scripts/make_kaggle_t4_notebook.py`, with
`scratch/kaggle_e3_bundle.zip` as a private Kaggle dataset; tags `p21_t4_*`). Why a T4: Kaggle
retired the P100 on 2026-09-15; the T4 (Turing, compute capability 7.5) is free there, and at the
pinned commit llama.cpp disables CUDA graphs only below Volta (`ggml-cuda.cu`, `cc <
GGML_CUDA_CC_VOLTA`), so on the T4 they can be switched on and off (`GGML_CUDA_DISABLE_GRAPHS=1`)
on the same GPU. A graph is replayed only after two calls with the same properties
(`ggml_cuda_graph_check_compability` and the warm-up logic), so the three different prompt calls
of a fresh process run without one either way. Build: upstream e8f19cc0a + patches 1–4 (tree
checked against fork commit f5ec5cad1). One random order (seed 20261128) of: fresh cells, six keeps,
arms graphs on + sync, graphs off + sync, graphs on without sync; warm streamed cells, six keeps,
arms graphs on + sync, graphs on without sync, graphs off + sync; encoder alone (5 processes per
keep); llama-bench single calls 5–593 tokens, graphs on and off. 5 runs + 1 warm-up, cooldown 10 s.
Predictions:
- T1. Fresh processes: TTFT with graphs on and off within 5% at every keep.
- T2. Warm server (sync on): prefill with graphs on at most that with graphs off at every keep;
  any difference sits in the intercept (slopes within 10%).
- T3. Sync on vs off: TTFT within 3%; the logged encoder time with the sync is within 15% of the
  encoder-alone time (first encode for fresh processes).
- T4. Generation speed (tokens/s) with graphs on at least 10% above graphs off.
- No prediction for the size of the T4 fixed share or for the shape of the llama-bench curve
  (exploratory). Whatever the T4 shows is reported next to the P100, which stays as measured.
This is not a modern data-centre GPU; a rented Ampere-or-newer GPU (about USD 1–4) would need
the author's approval.

E4 (`.github/workflows/x86-cpu-repeat.yml`, manual dispatch with an `order_seed` input; tags
`p20_x86_seed<seed>_run<n>_*`): the July x86 sweep (same pinned commits, model files, flags,
cooldown 0 s) with the six keep ratios in a seeded random order; results are uploaded as a
workflow artifact, nothing is committed by the job. Plan: two runs on different days, seeds 1 and
2. Prediction: if the runner CPU is the same model as in July (Xeon Platinum 8573C), the fixed share
of each run lies within 3 points of 4.3%; with another CPU model, values are reported only.

### Amendment 18: timing session P18 — replication of E2, current llama.cpp (E7), a second model (E6) (design written 2026-11-27 00:40, before any run)

Runs after the E1 accuracy runs, in one random order (seed 20261129), same conditions as P17
(AC, 600 s idle, vm_stat, nothing else running). Tags `p18_*`.

E2 replication: the 24 Metal cells of P17 again (fresh and warm, sync on and off, six keeps), new
build f5ec5cad1. Predictions: E2-1 to E2-5 as in Amendment 16; in addition the sync-on fixed share
of P18 lies within 3 points of that of P17.

E7, current llama.cpp: patches 1–4 rebased onto upstream master as of 2026-11-27 (separate
worktree; if the rebase needs more than about two hours, E7 is recorded as not done). CPU and Metal
builds, llama-mtmd-cli and llama-bench only. Fresh cells at keeps 1.0, 0.25, 0.05 on both backends
(Metal with the sync), and llama-bench single calls of 9, 128, 129, 257 tokens on Metal.
Predictions (persistence, not direction of speed): M1. The M5 CPU first decode call is above
400 ms in every master CPU cell (repacking and the KV-cache allocation still default). M2. On Metal
the llama-bench step from 128 to 129 tokens is above 50 ms. No prediction for the change in speed
against the pinned commit.

E6, a second compatible model: BakLLaVA-1 (Mistral-7B language model, CLIP ViT-L/14-336 encoder
with [CLS], MLP projector; GGUF `mys/ggml_bakllava-1`, files `ggml-model-q4_k.gguf` and
`mmproj-model-f16.gguf`, hashes recorded at download). Feasibility gate, before any timing: the
files load in the new build; the log shows K kept tokens when pruning is on; keep 1.0 with the
pruning flags and without them gives the same text; the text for the timing image is a plausible
description; Metal runs without swap growth above 1 GB. If any fails, E6 is recorded as not
feasible. Cells: fresh, six keeps, CPU and Metal (Metal with the sync); then accuracy (after P18):
TextVQA, first 1000 samples with OCR tokens, [CLS] at keeps 1.0, 0.25, 0.1, 0.05, same harness and
chat template as for LLaVA-1.5 (vicuna; a mismatch with the model's training format would lower
accuracy at every keep alike).
Predictions: B1. Mistral-7B uses grouped-query attention, so its KV cache at the default context is
512 MiB instead of 2,048 MiB; by the memory account of Section 4.4 the first decode call on the M5
CPU should then be fast: below 200 ms in every cell, and the CPU fixed share below 4%. B2. CPU
prefill is affine (largest residual below 3% of unpruned prefill). B3. Metal: the fixed share is
between 8% and 30% (the three decode calls and the staircase are properties of the backend and
prompt, not of the model). B4. TextVQA loss at 5% keep within 3 points of LLaVA-1.5's 5.60.

### Result of Amendment 16 (P17), written 2026-11-27 01:40

Session `results/20261126-223636_p17_session.json`: 48 of 48 invocations, exit 0, AC power
throughout, 22:46–01:15. Analysis `results/20261127-011526_finalization_analysis.json`
(`scripts/finalization_analysis.py`). Verdicts by the rules written in Amendment 16:

E2, encoder timer on Metal:
- E2-1 not met. Fresh processes with the sync: logged encoder 119–131 ms, 42–49 ms above the
  first-encode-alone time; without the sync 119–126 ms (E2-1b met). The sync changes the logged
  encoder time of a fresh process by −5 to +6 ms, so that time did NOT contain queued work of the
  text decode. The encoder simply takes about 120 ms inside a fresh pipeline, against 77–82 ms
  alone; we have not found why.
- E2-2 met. TTFT with and without the sync within 1.2% at every keep.
- E2-3 not met. Prefill with the sync is 41–49 ms below the "corrected" prefill (TTFT minus the
  first-encode-alone time). The fixed share with the sync is 14.4% [8.4, 20.3]; without it, with the
  logged time, 14.5%; with the Amendment 14b correction 17.4%. The correction of fresh-process Metal
  prefill was therefore wrong by about 3 points of fixed share; the logged-time fit (14.3% in the
  fourth session) was the better one. The paper's Metal fresh-process row must change.
- E2-4 met. Warm server with the sync: encoder window 70–76 ms, 4–7 ms above the later-encode-alone
  time; without the sync 131–138 ms. In the warm server the logged window does contain about 60 ms
  of queued decode work, and the correction is right there: warm fixed share 19.0% with the sync,
  18.5% corrected, 14.5% logged.
- E2-5 met on the CPU (client TTFT minus server prompt time 30–38 ms, range 7 ms); not met on Metal
  (40–56 ms, range 13 ms with the sync and 13 ms without, with no trend in keep). E2-6 met on the
  CPU (−0.8%), not met on Metal (−5.3% and −6.7%): a constant client overhead of about 45 ms lowers
  the ratio at 5% keep, where TTFT is about 450 ms. The prediction ignored that arithmetic.
E5, the 99-text-token prompt (the text chunk after the image grows from 12 to 94 tokens):
- E5-1 Metal: met, decisively. Prefill rises by 20–28 ms at every keep (mean 21.9 ms), as the
  staircase predicted (≈19 ms), not by 145 ms as the line predicted. With this prompt the Metal fit
  gives an intercept of 57 ms (fixed share 4.4% [−3.0, 11.7]) instead of 185 ms (14.4%).
- E5-1 CPU: not met by 15 ms at keep 1.0: +1,095, +993 and +872 ms at keeps 1.0, 0.25, 0.05 (rule
  780–1,080; prediction 930). The added cost falls with fewer image tokens, as attention over a
  longer context would make it; the line assumes a constant cost per token.
- E5-2: CPU 3.85× (met); Metal 4.04× against a band of 3.4–4.0× (not met by 0.04).
Builds:
- Stock upstream vs patched, keep 1.0: CPU prefill 3.3% lower in the patched build (rule ±3%, not
  met), encoder 6.0% shorter in stock (met: one encoder layer fewer); Metal prefill +0.75% (met),
  encoder 1.6% shorter in stock (rule 2–8%, not met). One cell per build; the texts differ (the two
  fixes change the visual features).
- Old build vs new build, Metal: TTFT within 0.3% at keep 1.0 and 0.05, same text (met).

### Amendment 18, deviation for E7 (written 2026-11-27 01:55, before any E7 run)

The pruning patch does not apply to upstream master (9fa7a33cb, 2026-11-26): upstream removed
`tools/mtmd/clip.cpp`, `clip.h` and `clip-model.h` and moved their code into new mtmd files
(PR #31865, commit 7d7f02875). Porting would be a reimplementation needing its own gates, beyond the
two-hour limit set above, so E7 with pruning is not done. The two correctness fixes cherry-pick
cleanly (worktree `../llama.cpp-master`, branch `vtp-on-master-20261127`: 08ee57390, 0315c5148).
Reduced E7, run inside P18: that build (no pruning code) at keep 1.0 only, fresh processes on the CPU
and on Metal (5 runs + warm-up), and llama-bench single calls of 9, 128, 129, 257 tokens on Metal
and of 5, 12, 94 tokens on the CPU. Predictions M1 and M2 of Amendment 18 are tested on these cells
unchanged (M1: first decode call above 400 ms in the CPU cell; M2: 128→129 step above 50 ms).

### Provenance table (written 2026-11-27 01:25)

`scripts/provenance_table.py` lists every latency cell of the analysis (162 rows): configuration
key, keep, K, result file, start time, session (July platform; M5 S1–S4 by time window; P17), the
position in a randomized session where a session file records it (69 rows), the encoder time used
for prefill, power source, timed runs, and where the paper uses it. Output
`results/20261127-012342_provenance_table.{csv,md}`. The file `results/20261127-012314_provenance_table.*`
is a first version with wrong session labels for July M4, wrong power fields for warm rows and no
positions for warm rows; it is kept and superseded.

### Licensing of third-party material (written 2026-11-27 02:20)

A license check against the official sources (COCO terms of use and the per-photo `license` field
of the COCO 2017 annotations; Open Images; textvqa.org; the POPE repository; the model cards and
licenses) found that the seven COCO photographs carry per-photo Creative Commons licenses (CC BY
2.0, CC BY-SA 2.0, and two non-commercial ones), that two have no recoverable author, and that the
Flickr pages of one COCO and one TextVQA photograph now say "all rights reserved". The repository
labelled them MIT. Added `THIRD_PARTY_NOTICES.md` (per-file attribution and license, TextVQA
annotations CC BY 4.0, POPE MIT, llama.cpp MIT, models used but not distributed) and
`scripts/fetch_third_party_images.py` (downloads the COCO photographs from the official server and
checks the pinned SHA-256; checked: identical bytes). The anonymous supplement now ships only the
timing photograph (CC BY-SA 2.0) and its derived files; the others are listed in its
`EXCLUDED_FILES.txt`. Whether to remove the non-creditable photographs from the public repository,
including its history, is left to the author.

### Amendment 18, details fixed before P18 (written 2026-11-27 02:05, before any P18 or E6 run)

- BakLLaVA files downloaded from `mys/ggml_bakllava-1` (2026-11-27): `ggml-model-q4_k.gguf`
  (4,368,438,848 bytes, SHA-256 5be58c339d8762e72d482a3e071a58d2df07df4a7aaabf8869415ae2b0f088d6) and
  `mmproj-model-f16.gguf` (624,434,336 bytes, SHA-256
  2e467eba710002839e0966d5e329942bb836eabd4e787bc713b07eff1d8ea13b). The repository states no
  license; the original model card says Apache-2.0 with training data that is not commercially
  permissive (THIRD_PARTY_NOTICES.md). Not redistributed.
- The current-master build (fixes only) prints the log lines the harness parses; a single probe run
  (not a measurement, made while the E1 accuracy run occupied the GPU) took far longer than normal.
- P18 schedule: `validation_session.py --replication --prefix p18 --seed 20261129 --with-e6 --with-e7`,
  40 invocations (24 E2 replication, 12 BakLLaVA fresh cells, 4 current-master cells). E6 accuracy:
  `scripts/sessions/bakllava_accuracy_session.sh` (tags `p22_*`), after P18, only if the gate passed.

### Result of the E6 feasibility gate (written 2026-11-27 08:52, before P18)

Not feasible; E6 is not run. The BakLLaVA projector file from `mys/ggml_bakllava-1` (GGUF version 2,
2023) does not load in the new build: `clip_init: failed to load model ... load_hparams: unknown
projector type` (the file has no projector-type key, which the current mtmd loader requires), and
the tool aborts (`results/raw/20261127-085200_p18gate_bakllava/`). By the rule written in Amendment 18 the first gate condition fails. A
re-conversion from the original weights (about 14 GB) with the current conversion script was not
attempted. P18 therefore runs without the 12 BakLLaVA cells: 28 invocations (24 E2 replication, 4
current master), same seed 20261129 (so the order differs from the 40-cell dry run). Also observed
before the gate: system swap in use 9.0 of 10.2 GB (other applications).

### Result of Amendment 18 (P18), written 2026-11-27 10:25

Session `results/20261127-085245_p18_session.json`: 28 of 28 invocations, exit 0, AC power. Analysis
`results/20261127-102155_finalization_analysis.json`.
- E2 replication: as in P17. Fresh Metal with the sync: logged encoder 44–45 ms above the
  first-encode-alone time (E2-1 not met again), TTFT within 0.25% of the arm without the sync (E2-2
  met), prefill 43–46 ms below the corrected value (E2-3a not met). Fixed share with the sync 14.6%
  against 14.4% in P17 (replication rule met). Warm server with the sync: encoder window 4–8 ms above
  the encoder alone (E2-4 met); warm fixed share 19.0% with the sync, 18.8% corrected. Client TTFT
  minus server prompt time: 36–51 ms and 29–42 ms, ranges 15 and 13 ms (E2-5 not met; no trend).
- E7, current master with the two fixes (no pruning code), keep 1.0: M1 met (first decode call on the
  CPU 782–987 ms in the five runs); M2 met (Metal llama-bench step from 128 to 129 tokens 140 ms).
  Against the pinned build: CPU prefill 7,750 ms (pinned 7,369 ms in the fourth session, 7,830 ms in
  P17), CPU encoder 1,739 ms (about 1,000–1,130 ms pinned), Metal prefill 1,213 ms (1,276–1,282 ms),
  Metal encoder 116 ms (125 ms). Master's Metal llama-bench takes 72 ms for 9 tokens (160 ms pinned)
  and 204, 344 and 546 ms for 128, 129 and 257 tokens.
- Predictions of Amendments 16–18 together: 19 of 36 met
  (`predictions` in the analysis file; Appendix table of the paper).

### Correction: times in the headings of the entries of 26–27 November (written 2026-11-27 10:40)

The "written" times in the headings of Amendments 15–19 and the entries after them were typed
without checking the clock and are wrong; most are later than the truth. The commit times are the
record (local time), and every design was committed before the first file of its run:

| Entry | Heading said | Committed | First data of the run |
|---|---|---|---|
| Amendment 15 (gates) | 23:05 | 26 Nov 22:27 (2f7ffca) | 22:28:56 |
| Amendment 16 (P17) | 23:40 | 26 Nov 22:30 (66b9635) | session file 22:36:36, first cell 22:46 |
| Amendment 17 (E1) | 23:50 | 26 Nov 22:31 (e76fbcf) | 27 Nov 01:15 (first file 01:29) |
| Result of Amendment 15 | 22:45 | 26 Nov 22:36 (f8395fb) | — |
| Amendment 19 (E3, E4; not run) | 27 Nov 00:05 | 26 Nov 22:40 (8719f3b) | — |
| Amendment 18 (P18) | 27 Nov 00:40 | 26 Nov 22:47 (a59e8d7) | 27 Nov 08:52:45 |
| Result of Amendment 16 | 01:40 | 27 Nov 01:17 (b77f9de) | — |
| Amendment 18, E7 deviation | 01:55 | 27 Nov 01:20 (b90368f) | 08:52:45 |
| Provenance table | 01:25 | 27 Nov 01:23 (3fa4ecf) | — |
| Licensing | 02:20 | 27 Nov 01:34 (84e8f5c) | — |
| Amendment 18, details | 02:05 | 27 Nov 01:49 (392e472) | 08:52:45 |
| E6 gate result | 08:52 | 27 Nov 08:52 (faa7d23) | P18 session file 08:52:45 |
| Result of Amendment 18 | 10:25 | 27 Nov 10:22 (c795b24) | — |

(Note added 2026-12-02: the hashes in this table are those of the reconstructed public commits;
see the note on commit hashes and dates at the top of this log.)

### Close of the research phase (written 2026-11-27)

The author decided on 2026-11-27 to run no further experiments: the Kaggle T4 run (E3), the x86
repeats (E4) and any second model are not pursued, and the dataset is final. The predictions of
Amendment 19 remain untested; the notebook and the workflow stay in the repository, marked as
prepared and not run. Editorial changes made afterwards, with no new measurement:
- The P100 is qualified wherever its prefill, fixed share or prefill speedup appears: its encoder
  timer is not validated. Terminology: per cell, the true prefill lies between TTFT minus the logged
  encoder time and TTFT; the two fits (logged time 38.8%, TTFT 46.8%) are not bounds on the fixed
  share; over every split of the logged encoder time within those per-cell limits the share lies
  between 31.1% and 56.8% (prefill speedup 1.7–2.6×). TTFT values are not affected.
- "TTFT" in the paper is the runtime's internal prompt-processing time; "client-observed TTFT" is the
  time a streaming client measured in P17 (30–56 ms longer in the warm server, no trend in keep).
- AI-use disclosure names both assistants (Claude, Anthropic; ChatGPT, OpenAI).
- Licensing: eleven files were removed from the distribution (COCO 139, 285, 724, 872 and TextVQA
  validation image 1 with their derived files); hashes and restore instructions are in
  `THIRD_PARTY_NOTICES.md`, section 7. They remain in the repository history and in the backups.
- Anonymity: the fourth patch was regenerated as a plain diff (no author or date header), which
  reproduces the fork tree exactly when the four patches are applied to e8f19cc0a; the time-zone
  remark in the previous entry was removed.
