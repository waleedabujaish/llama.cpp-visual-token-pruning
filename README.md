# Visual token pruning in llama.cpp — a cross-backend wall-clock study

Artifact repository for the manuscript **"When Fewer Visual Tokens Do Not
Mean Proportionally Faster Inference: A Cross-Backend Performance Study of
llama.cpp"** (in preparation; earlier working titles appear in older
releases). It holds the measurement harness, every raw result file, the
analysis scripts, the scripts and provenance table behind every number of
the manuscript, and the methodology log.

Archived on Zenodo: [doi:10.5281/zenodo.21515511](https://doi.org/10.5281/zenodo.21515511)
(all versions). Release v2.0.0, the one the manuscript cites:
[doi:10.5281/zenodo.25131213](https://doi.org/10.5281/zenodo.25131213).

> **Correction, 2026-11-15. Applies to release v1.0.1 and to anything that
> cites its numbers.**
> v1.0.1 called llama.cpp's "prompt eval time" *LLM prefill* (`TTFT_llm`).
> In `llama-mtmd-cli` that timer also covers the vision encoder, so the
> v1.0.1 "prefill" numbers are in fact time to first token (encoder +
> prefill), and its `TTFT_vlm` counts the encoder twice. **No measurement
> changed**; the quantities below are recomputed from the same per-run
> values by `scripts/followup_analysis.py`. Three statements of v1.0.1 are
> withdrawn: (1) the headline "pruning realizes 78–100% of the theoretical
> prefill reduction on CPU against 44–68% on GPU" (wrong quantity, and a
> same-machine CPU/GPU comparison added in November does not support a
> general CPU-versus-GPU claim); (2) the "reproducible hallucination" at
> keep 0.05 (the test image does contain the two remote controls the model
> describes; what it omits is the two cats); (3) the "sub-5% latency
> anomaly" on the M4 (those four cells were taken in a different machine
> state). Details: `NOTES.md`, "Follow-up experiments" and its amendments.
> The files `results/p2_sweep*_analysis.json`, `figures/fig1`–`fig7` and
> `results/p2_sweep_report.html` are kept as released and still carry the
> old labels.

## What was measured

FasterVLM-style [CLS]-attention pruning (`--visual-keep`), implemented at
the encoder–projector boundary of llama.cpp's `mtmd` pipeline, for
LLaVA-1.5-7B (Q4_K_M language model, F16 projector). One protocol, five
backend configurations.

Terms: **prefill** is the language model's pass over all prompt tokens
(visual tokens plus 17 text tokens). **TTFT** (time to first token) is
vision encoder + prefill; model load is not included. Prefill time is
fitted to `C + a·N` for `N` prompt tokens over six keep ratios; the
**fixed cost** `C` is the intercept of that line (the part of unpruned
prefill that proportional scaling does not account for), and the
**fixed share** is `C` divided by unpruned prefill. `C` is a cost paid
at every token count only where prefill really is a line; on the two
GPUs it is not (see below).

| Configuration (fresh `llama-mtmd-cli` processes) | Unpruned prefill | Fixed cost `C` | Fixed share | Prefill speedup at keep 0.05 | TTFT speedup at keep 0.05 | Encoder share of TTFT, keep 1.0 → 0.05 |
|---|---:|---:|---:|---:|---:|---:|
| Apple M4 Pro CPU (July) | 4,665 ms | −25 ms | −0.5% | 12.6× | 5.25× | 13.7% → 64.1% |
| x86 Xeon, 4-vCPU CI runner (July) | 11,061 ms | 480 ms | 4.3% | 8.9× | 4.00× | 16.5% → 62.5% |
| Tesla P100, CUDA (July) \* | 998 ms | 388 ms | 38.8% (31.1–56.8% over all splits) | 2.3× (1.7–2.6×) | 1.98× | 12.4% → 25.0% (logged, not validated) |
| Apple M5 CPU (November, fourth session) | 7,369 ms | 626 ms | 8.5% | 6.1× | 3.85× | 11.9% → 44.0% |
| Apple M5 GPU, Metal (November, fourth session) | 1,276 ms | 182 ms | 14.3% | 4.2× | 3.20× | 8.9% → 31.1% |
| same, with the encoder-sync switch (P17, 2026-11-26) | 1,283 ms | 185 ms | 14.4% | 4.2× | 3.31× | — |

\* **Encoder timer on GPU backends.** Prefill is TTFT minus the encoder
time the tools log. On Metal and CUDA a decode call returns before its
work is done, so the logged encoder window could contain leftover work of
the text chunk decoded just before it. Session P17 (NOTES.md, Amendment
16) tested this with a switch, `VTP_SYNC_BEFORE_ENCODE=1`, that calls
`llama_synchronize` before the encoder timer starts. In fresh processes
the switch left the logged encoder time almost unchanged (119–131 ms with
it, 119–126 ms without) and TTFT within 1.2%: the logged time is valid,
and the encoder simply takes about 120 ms inside a fresh pipeline against
77–82 ms alone. An earlier correction that used the time measured alone
(fixed share 17.4%) was therefore wrong and is withdrawn. In the warm
server the switch shrank the window from 131–138 ms to 70–76 ms, close to
the encoder alone (66–69 ms), so there the correction holds (warm fixed
share 19.0% with the switch, 18.5% corrected, 14.5% with the logged
window). The P100 could not be measured again (Kaggle retired the card);
its encoder timer is not validated. In each cell the true prefill lies between TTFT
minus the logged encoder time and TTFT. It is reported with the logged time (38.8%)
and, beside it, a fit to TTFT (46.8% [40.8, 52.7]); neither fit bounds the fixed share:
over every split of the logged encoder time within those per-cell limits the share lies
between 31.1% and 56.8% (prefill speedup 1.7× to 2.6×), above every CPU share either way.
TTFT is not affected. TTFT here is llama.cpp's internal prompt-processing time; a client
observes 30–56 ms more in the warm server (P17).

95% intervals of the fixed share from the six-point fits: M4 −3.3 to
2.2%, x86 2.7 to 5.9%, P100 31.9 to 45.7%, M5 CPU 6.4 to 10.6%, M5
Metal 7.9 to 20.6%. They describe the scatter around the line only, not
the difference between sessions.

What the table says:

- Prefill time is close to affine in token count on the three CPU
  configurations. On the two GPUs a line is only a rough summary (largest
  residual 5.4% of unpruned prefill on the P100 and 3.7% on Metal). The
  configurations differ in the intercept of that line. (The split
  rests on residuals relative to unpruned prefill and on the shape of
  the curves; in milliseconds the CPU residuals are the larger ones, 80
  to 131 ms against 49 to 54 ms.) On the M4 the realized fraction is
  above 100% at keep 0.75 and 0.5 with each of the four available
  keep-1.0 cells (104–111% and 103–105%), and the image batch costs 7.34
  ms per token at 288 tokens against 7.79 at 576, so slightly
  faster-than-linear growth at the top of the range, or heating in the
  longest cells, cannot be excluded; an earlier version of this text
  put the excess down to a noisy baseline cell, which the numbers do
  not support. The M4 and the
  P100 are far apart. The three in between come out in the order x86,
  M5 CPU, M5 GPU with overlapping intervals, which leave out the spread
  between sessions (M5 CPU 7.5 to 10.3% over four sweeps). What repeats in every
  M5 sweep with Q4_K_M weights is that the GPU's share is above the
  CPU's (with Q8_0 and Q2_K the CPU's share is about 20%). All sweeps except
  the fourth M5 session ran their cells in fixed order from keep 1.0
  down, so drift within a session is aliased with token count there.
- Pruning after the vision encoder does not shorten the encoder, so TTFT
  improves less than prefill.
- The large fixed share is specific to the P100 (a 2016 card, CUDA compute
  capability 6.0, for which llama.cpp disables CUDA graphs). Part of it
  remains in warm requests, by server logs that were not designed for
  timing (`results/*_warm_server_timing_*.json`).
- The data do not support a general statement that pruning pays off more
  on CPUs than on GPUs.

### Fresh processes, warm processes, and `llama-bench` (M5, November)

The table above times fresh processes. On the M5 the same question was
also measured in a warm `llama-server` (prompt caching off) and with
`llama-bench` (warm, text tokens only). Prefill fitted as `C + a·N`:

| M5 build | Fresh process | Warm server | `llama-bench` |
|---|---:|---:|---:|
| CPU, Q4_K_M | 626 + 11.30·N ms (8.5%) | 60 + 11.14·N ms (0.9%) | −77 + 11.93·N ms (−1.1%) |
| GPU (Metal), Q4_K_M | 182 + 1.76·N ms (14.3%) | 250 + 1.81·N ms (18.2%) | 56 + 1.70·N ms (5.1%) |
| CPU, Q8_0 | 1,370 + 9.31·N ms (19.6%) | not run | −134 + 10.20·N ms (−2.3%) |
| CPU, Q2_K | 1,129 + 7.69·N ms (19.6%) | not run | 1,190 + 8.06·N ms (20.1%) |

Which session each row comes from. The M5 was measured in four sessions
on one day. The first three grew with the work (first: other jobs on the
machine; second: on battery; third: AC power, no other workload started).
After seeing them, a fourth session was planned and it was written down
before it ran (NOTES.md, Amendment 11) that its values would replace the
earlier ones: both fresh-process sweeps, the warm cells and the
`llama-bench` runs, 36 invocations in one random order, on AC power.
The two Q4_K_M rows above are that fourth session. The Q8_0 and Q2_K
rows are the third session (their `llama-bench` column the second); they
were not repeated.

Earlier values, kept in `results/` and in the analysis file: CPU Q4_K_M
fresh process 813 + 12.07·N ms (10.3%), 610 + 11.29·N ms (8.3%) and
570 + 11.78·N ms (7.5%) in sessions one to three; warm 31 + 11.43·N ms
(0.5%); `llama-bench` 21 + 11.91·N ms (0.3%). Metal, first session,
logged encoder time: 178 + 1.83·N ms (13.5%) fresh; warm with the
encoder measured alone 254 + 1.80·N ms (18.5%); 54 + 1.72·N ms (4.8%) in
`llama-bench`. The withdrawn fresh-process correction (encoder measured
alone) gave 228 + 1.86·N ms (16.5%) in the first session and
229 + 1.77·N ms (17.4%) in the fourth; the warm window as logged gave
186 + 1.81·N ms (14.2%) and 189 + 1.80·N ms (14.5%). First Q8_0 and Q2_K sweeps: 1,630 + 9.41·N ms (23.3%)
and 961 + 9.25·N ms (14.7%).

- The M5 CPU's fixed cost is paid in the first decode call of a new
  process; it is absent in a warm one. Metal's stays. Warm prefill at
  keep 0.05 is 11.7× shorter on the CPU and 3.7× on Metal.
- Where the CPU's cost sits: the prompt is decoded as a 5-token text
  chunk, the image batch and a 12-token text chunk. On the M5 the first
  call takes 624–722 ms (Q4_K_M, fourth session) and 1,317–1,354 ms
  (Q8_0), against 55–58 ms on the M4 Pro; the image batch has no fixed
  part. The slow first call goes with the weight format: on this CPU
  llama.cpp repacks Q4_K_M and Q8_0 weights into a second buffer at load
  (3.7 and 6.5 GiB) and leaves Q2_K almost untouched (0.1 GiB), and Q2_K
  has no slow first call (157–164 ms).
- The repacking test (NOTES.md, Amendment 10c; expected outcome written
  down first; control and `--no-repack` cells alternating, two rounds,
  both on a build without BLAS so that only repacking differs). All
  predictions were met. First call: 117–119 ms without repacking
  against 663–727 ms with it. Fixed share: −0.8% and −0.7% against 9.1%
  and 8.8%. Q8_0: 189–197 ms against 1,315–1,317 ms. On that build a
  token costs twice as much without repacking (22.2 against 11.2 ms),
  so repacking pays for itself above about 70 tokens. On the standard
  build, `--no-repack` sends batches of 32 tokens or more to BLAS
  instead: one sweep fits 786 + 8.26·N ms, with the same fast first
  call, and its three cells were faster than the default ones of the
  same session (5,646, 2,307 and 1,015 ms against 7,369, 2,463 and
  1,218 ms).
- What the first call appears to wait for is memory. System-wide
  `vm_stat` counters, sampled once per second during the fourth session,
  show 5.5 GiB decompressed and 6.4 GiB compressed per run with
  repacking in the 30-run sweep (5.9 and 7.2 GiB in the control cells of
  the test) and almost nothing without. A least-squares fit of the
  samples to the phases of each run (an analysis that was not planned)
  puts 3.3 GiB of decompression [3.2, 3.4] into the first decode call
  for Q4_K_M and 6.3 GiB for Q8_0, somewhat less than the repacked
  copies hold (3.7 and 6.5 GiB). The interval covers resampling of runs
  only. Reading: the process does not fit into the memory this 16 GB
  laptop has free when it starts (2.7–3.2 GiB of free pages, 2.0–2.6 GiB
  already in swap), the kernel compresses the repacked copy while the
  process is still starting, and the first call waits for it to be
  decompressed. This is an inference from system-wide counters on one
  machine. The M4 Pro (24 GB) does not show the cost in its sweep,
  though four of its cells taken in another machine state do
  (341–647 ms). Major page faults do not track the first call run by run
  (correlation −0.25 over 30 runs); that counter counts reads from
  files.
- A second test changed the context size and with it the key-value
  cache (NOTES.md, Amendment 13; predictions written down first; one
  cell, keep 0.05, two rounds). llama.cpp allocates that cache for the
  whole context at start-up: 2,048 MiB at the default context of 4,096
  tokens, 512 MiB at `-c 1024` (llama.cpp also lowers its batch limit to
  1,024 tokens at that setting, which a 46-token prompt does not
  reach). With the smaller context and the same weights, repacking and
  build, the first call takes 106 and 108 ms against 696 and 712 ms at
  the default, and prefill takes 583–588 ms instead of 1,190–1,208 ms.
  All three predictions were met, the third in round 2 by only 7 ms. At
  `-c 2048` the result is mixed (single runs between 78 and 590 ms in
  one round, and prefill varying by a quarter to a third between runs):
  that size looks close to the limit. So the fixed cost in the M5 CPU
  row depends on how much memory the process allocates at start-up on
  this laptop: the slow first call is gone when the process needs
  1.5 GiB less (smaller context) or 3.7 GiB less (no repacking). It is
  not a property of the CPU. That the process does not fit into
  available memory, and that the compressed pages are its own, are
  inferences from system-wide counters.
- Metal's fixed part reflects a staircase, not a constant per prompt
  (NOTES.md, Amendment 12; first seen in cells run for another purpose,
  then measured with three predictions written down first, all met). In
  `llama-bench` (one decode call) 4, 6 and 8 tokens take 61, 78 and
  105 ms; 9 tokens take 160 ms (the backend switches from matrix-vector
  to matrix-matrix kernels above 8 tokens, `ne11_mm_min = 8` in
  `ggml-metal-ops.cpp`); 9 to 128 tokens stay within 160–194 ms; 129
  tokens take 322 ms. Further steps of 152, 216 and 257 ms follow at
  257, 385 and 513 tokens; inside a block of 128 tokens the time rises
  by 30 to 43 ms. The pipeline shows the same steps in the image batch:
  prefill (TTFT minus the logged encoder time) is 243 ms at 8 visual
  tokens, 297 ms at 9, 301 ms at 29, 333 ms at 127 and 457 ms at 130
  (only these two steps were bracketed in the pipeline). On this backend
  pruning from keep 0.22 to keep 0.05 saves 32 ms of fresh-process
  prefill, and crossing one step saves 124 ms. Most of the fitted
  intercept is the two text chunks: as separate calls, 5 and 12 tokens
  take 69 and 162 ms, so the Metal fixed share is largely a property of
  a prompt that is decoded in three calls. The three predictions
  followed from cells already seen and were unlikely to fail; the run is
  a finer re-measurement more than a test. This is one `llama-bench` run; lengths above 513 tokens were
  not measured at fine steps.
  What in the backend produces blocks of 128 tokens was not identified.
  A guess written down before the fourth session, a fixed cost of 40 to
  80 ms per decode call, is not supported: 593 tokens take 1,142 ms in
  one call, 947 ms in five and 1,666 ms in ten.
- A prediction written down before the first M5 runs (the Metal build
  realizes a smaller fraction of the proportional saving than the CPU
  build at every pruned ratio) was **not met**: at keep 0.75 Metal
  realizes more than the CPU on TTFT and on prefill in every pairing of
  sweeps, and on TTFT also at keep 0.5. Counting ratios at which Metal
  is below gives 3 of 5 on TTFT (1 to 3 of 5 in the earlier sweeps) and
  3 of 5 on prefill with the logged encoder time, which the sync test
  validated for fresh processes. These counts compare point values: on TTFT the
  gaps at keep 0.25 and 0.1 are 1.2 and 2.3 points, while the CPU
  build's fraction varies by 4.0 and 2.1 points across its four sweeps
  (the Metal build's two sweeps differ by 0.4 and 0.7), and in the
  pairing of the two first-session sweeps both gaps have the opposite
  sign, so the counts are not firm. In the warm server, for
  which no rule was stated, the count is 4 of 5. On prefill at keep
  ≤ 0.25 Metal realizes 83–87% of the proportional saving against
  90–92% for the CPU in fresh processes, and 79–83% against 99% warm.
- The expectation of a break-even point (H2 in `PLAN.md`: below some
  keep ratio the pruning overhead exceeds the saving) is **not
  supported**. On the P100, where a prediction of a clean break-even
  was committed before the cells ran (commit `5336c35`, 2026-07-18,
  data 2026-07-19), TTFT is 573–576 ms for 29 down to 9 visual tokens
  and 427 ms at 6: no turnaround down to keep 0.01. The M4 cells below
  keep 0.05 ran in a different machine state and are not used. In the
  main range TTFT at keep 0.05 is below TTFT at keep 0.1 in every sweep
  except the fourth-session Metal sweep (437 against 427 ms), whose
  keep-0.05 cell holds the two slow runs named above; re-measured it
  gives 419 ms.
- Quantization. The rule written down before the runs (the realized
  fraction of Q8_0 and of Q2_K stays within 10 percentage points of
  Q4_K_M at every pruned ratio) does **not hold**. In the third session
  (the three formats one after another; Q4_K_M 570 + 11.78·N ms, 7.5%)
  the prefill fraction of Q8_0 is outside the band at 4 of 5 ratios
  (largest gap 12.6 points) and that of Q2_K at 3 of 5 (12.9 points); on
  the TTFT fraction the counts are 4 and 4. The first Q8_0 and Q2_K
  sweeps overlapped other work on the machine, including our own
  document builds; there Q8_0 was outside at 3 or 4 of 5, depending on
  which earlier Q4_K_M sweep is the reference, and Q2_K inside at all
  five.
  The two formats get their fixed cost in different places: Q8_0 in the
  first decode call (previous point), Q2_K inside the image batch
  (next point).
- Q2_K has a token-independent part even in a warm process:
  `llama-bench` (one batch per prompt) gives 1,190 + 8.06·N ms.
  Exploratory runs added afterwards show where it comes from: the CPU
  build routes a matrix product to ggml's BLAS backend (Accelerate) when
  the batch being decoded has at least 32 tokens. With Q2_K, prefill
  takes 998 ms at 31 tokens and 1,358 ms at 32; in a build with
  `-DGGML_BLAS=OFF` the step is gone (and 593 tokens take 22.5 s instead
  of 5.9 s, in a different session). The expectation written down for
  that build had two parts: no step at 32 tokens (met), and about 31 ms
  per token at every length, about 18 s at 593 tokens (not met: the
  cost per token rose to 38 ms). A first attempt at the BLAS runs was
  unusable (battery, heavy swap, the laptop slept) and is kept in
  `results/` unused; the heading times of these two log entries were
  typed by hand and one is later than its first result file. With
  repacking enabled (the default) Q4_K_M and Q8_0 never reach the
  BLAS backend: it only reads ordinary host buffers, and repacked
  weights are not in one (on the CPU builds their default-setting run
  logs report `graph splits = 1`, the Q2_K logs 321; the Metal and CUDA
  logs report 2, and which backend takes the second part there was not
  established). With repacking disabled on the standard build,
  Q4_K_M batches reach BLAS too (322 graph splits) and the image batch
  gets a fixed part of 824 ms, as predicted beforehand. What in the BLAS
  path costs the time was not profiled; it converts a quantized weight
  matrix to floating point on every call. The threshold is per
  batch: in the Q2_K keep-ratio sweeps the image tokens are one batch,
  so keep 0.1 and above are over it and keep 0.05 (29 tokens) is under
  it.
  Two Q2_K cells on the build without BLAS, with the expected outcome
  written down first, agree: keep 0.05 takes 1,413 ms of prefill
  without BLAS and 1,438 ms with it, keep 0.1 takes 2,292 ms without
  and 1,784 ms with.
- Conditions: the M5 is a fanless laptop. The fourth session ran on AC
  power with no other workload started; all 55 invocations completed
  and the machine did not sleep. It started after 10 minutes of idling
  that followed directly on about three hours of accuracy runs on the
  Metal build (POPE, 20:04 to 23:01); the staircase run likewise started
  10 minutes after a 73-minute accuracy run. On a laptop without a fan
  that may not be enough to return to resting temperature. The laptop was not empty: other
  applications stayed open and, before the runs, held 6.5–8.7 GiB in
  compressed memory (occupying 0.4–2.0 GiB) and 2.0–3.4 GiB in swap,
  with 2.0–9.0 GiB of free pages and about 3.1 GiB wired. The slow
  first call of the M5 CPU is a result for this laptop in this state,
  not for a 16 GB machine with nothing else open. In the earlier sessions the second CPU sweep,
  the six-length `llama-bench` runs, two warm Metal cells and the
  four-thread cells ran on battery (Low Power Mode off), and a document
  build ran during the first two warm CPU cells. Every timing result
  file of the M5 runs records the power source. The same code timed in
  two sessions of one afternoon differed by up to 12% (Q4_K_M and Q8_0
  in the two CPU builds, 31 to 46 tokens).

Every design, amendment and deviation is dated in `NOTES.md`
("Follow-up experiments" and after).

### Accuracy (M5 Metal build, November)

TextVQA, first 1,000 validation samples (641 images), Q4_K_M, paired
against keep 1.0 (58.08%), 95% bootstrap intervals:

| keep | visual tokens | accuracy | change (points) | 95% interval |
|---:|---:|---:|---:|---|
| 0.25 | 144 | 57.05% | −1.03 | [−2.67, +0.59] |
| 0.10 | 58 | 54.93% | −3.15 | [−5.02, −1.24] |
| 0.05 | 29 | 52.48% | −5.60 | [−7.70, −3.50] |

The July runs (200 samples) found no detectable loss at keep 0.05. With
a paired standard error of up to 2.6 points they could detect only
losses of about 7 points or more (5% test, 80% power); the larger
sample shows the loss.

TextVQA under quantization (first 200 samples; Q8_0, Q4_K_M, Q2_K): by
the rule written down before the runs, an interaction between weight
format and pruning was detected, because one of six intervals excludes
zero (Q8_0 at keep 0.1: +4.75 points relative to Q4_K_M,
[+1.55, +8.25]). The evidence is weak: no correction for six
comparisons was planned, paired standard errors reach 3.1 points, and
Q8_0 shows almost no loss at keep 0.05 on these 200 samples (53.00%
unpruned, 52.90% at keep 0.05). The Q4_K_M accuracy results should not be assumed
to carry over to other formats.

POPE, 3,043 unique (image, question) pairs on all 500 POPE images
(1,543 with the answer yes, 1,500 with the answer no), Q4_K_M. This is
not the usual protocol of three balanced splits, so only the overall
numbers compare with published ones. Changes are against keep 1.0, with
95% intervals from a bootstrap over images:

| keep | accuracy | precision | recall | F1 | yes-rate | change in recall |
|---:|---:|---:|---:|---:|---:|---|
| 1.00 | 85.6% | 94.7% | 75.8% | 84.2% | 40.6% | |
| 0.25 | 83.9% | 94.2% | 72.7% | 82.1% | 39.1% | −3.0 [−4.6, −1.5] |
| 0.10 | 79.4% | 95.9% | 62.0% | 75.3% | 32.8% | −13.7 [−16.0, −11.6] |
| 0.05 | 73.5% | 96.1% | 49.7% | 65.5% | 26.2% | −26.1 [−28.6, −23.6] |

With fewer visual tokens the model answers "yes" less often. Recall
falls and precision does not: heavy pruning shows up as objects the
model no longer reports, not as objects it invents. At keep 0.05
accuracy changes by −12.1 points [−13.4, −10.8] and F1 by −18.7
[−20.8, −16.7].

TextVQA without the reference OCR tokens in the prompt (same 1,000
samples, same build; run to see how much those tokens matter, with the
expectation of a larger loss at keep 0.05):

| keep | accuracy | change (points) | 95% interval |
|---:|---:|---:|---|
| 1.00 | 44.13% | | |
| 0.25 | 43.07% | −1.06 | [−2.64, +0.46] |
| 0.10 | 41.13% | −3.00 | [−4.86, −1.20] |
| 0.05 | 35.43% | −8.70 | [−10.97, −6.45] |

The losses at keep 0.25 and 0.1 are close to those with OCR tokens. At
keep 0.05 the loss is larger (8.70 against 5.60 points), as expected in
the point values. No test of the difference was planned; a paired
comparison on the same samples, made afterwards, gives −3.10 points
[−5.65, −0.57].

Random selection of the same number of patches (three seeds fixed in
advance; NOTES.md, Amendment 17), against [CLS] selection on the same
samples, 95% intervals from a bootstrap over images:

| keep | TextVQA, OCR tokens: [CLS] − random | TextVQA, no OCR (one seed) | POPE accuracy |
|---:|---:|---:|---:|
| 0.25 | +5.13 [3.35, 6.92] | +13.0 [10.5, 15.5] | +1.2 [0.3, 2.1] |
| 0.10 | +5.17 [3.07, 7.33] | +18.0 [15.3, 20.8] | +1.7 [0.4, 2.9] |
| 0.05 | +5.26 [3.02, 7.54] | +16.2 [13.5, 18.9] | +0.4 [−0.9, 1.8] |

Limits: one model, one pruning rule with a random baseline, one image and
two prompt lengths for latency, one old CUDA GPU, five runs per cell in
one session, configurations that differ in many ways at once. Accuracy
is measured on two benchmarks; there is no localization task and no
pooling baseline.

### Validation runs (26–27 November)

Designed and committed before they ran (NOTES.md, Amendments 15–19);
`scripts/finalization_analysis.py` scores every prediction. "Committed"
refers to the author's original history: the public history after v1.0.1
was reconstructed for sanitization, and its commit dates are copies, not
independent evidence ([`SANITIZATION.md`](SANITIZATION.md)).

- **Encoder-sync test** (session P17): see the note under the first table.
  The logged encoder time is valid in fresh Metal processes; in the warm
  server it holds about 60 ms of queued decode work.
- **Second prompt length** (99 text tokens, P17): on Metal prefill rose
  by 20–28 ms at every keep ratio, as the 128-token staircase predicted
  (about 19 ms), not by the 145 ms a straight line predicted; with this
  prompt the Metal fixed share is 4.4%. On the CPU prefill rose by
  872–1,095 ms (predicted about 930 ms).
- **Builds**: the new build reproduces the old one (same text, TTFT
  within 0.3%); stock upstream vs patched at keep 1.0 differ in prefill
  by −3.3% (CPU) and +0.8% (Metal), one cell each.
- **Current llama.cpp** (master of 2026-11-26): the pruning patch does not
  apply after upstream's multimodal refactor; a fixes-only build was
  timed at keep 1.0 (session P18).
- **Second model** (BakLLaVA-1): not feasible; its 2023 projector file
  does not load in the current loader.
- **Prepared, not run**: a Kaggle T4 notebook (CUDA graphs on and off)
  and an x86 workflow in random order. The author decided not to run them;
  the CUDA encoder timer therefore remains unvalidated, and the P100's
  prefill values are qualified accordingly.

## Two llama.cpp defects found on the way (unconfirmed upstream)

Validating the baseline against the HuggingFace reference exposed two
defects in llama.cpp's LLaVA vision path. Simulating each in the reference
reproduces llama.cpp's output.

- **Defect A — [CLS] ordering.** The class token is concatenated after the
  patch embeddings but consumed as if it were first: every patch gets its
  neighbor's position embedding, patch 0's output is dropped, and the
  projected [CLS] is fed to the language model as a visual token.
  Issue [ggml-org/llama.cpp#25814](https://github.com/ggml-org/llama.cpp/issues/25814),
  fix PR [#25844](https://github.com/ggml-org/llama.cpp/pull/25844).
  Details: `analysis/bug-a-cls-ordering.md`.
- **Defect B — vision layer count.** The layer meant to be skipped
  (`vision_feature_layer = -2`) is dropped twice, once at GGUF conversion
  and once at graph build, so features come from one layer too early.
  Issue [ggml-org/llama.cpp#25817](https://github.com/ggml-org/llama.cpp/issues/25817),
  fix PR [#25845](https://github.com/ggml-org/llama.cpp/pull/25845).
  Details: `analysis/bug-b-layer-count.md`.

Status on 2026-11-15: both issues were closed automatically as stale
without a maintainer response. PR #25844 is open, unreviewed and still
mergeable. PR #25845 was withdrawn the day it was opened (one-open-PR rule
for new contributors). Both defective lines are unchanged in upstream
`master`. A third party's fix for the same ordering error in the InternVL
graph (PR #30886) was merged on 2026-10-31 and cites #25844. Until a
maintainer reviews them, treat both as unconfirmed reports.

All measurements were taken with both fixes applied, on top of llama.cpp
commit `e8f19cc0ad70a243c8012bf17b4be601abfc8ea2`. With both fixes the
output matches the reference at 0.9965 mean cosine; 13 of 576 tokens on
the test image stay below 0.99 for a reason not yet found.

## Repository layout

- `results/` — timestamped raw JSON for every run: command, file hashes,
  per-run values, environment, determinism check. `results/raw/` holds
  logs, per-sample predictions and embedding dumps. Nothing in `results/`
  is ever overwritten; later analyses are new timestamped files.
- `scripts/` — harness and analysis:
  `bench_baseline.py` (one fresh-process cell), `sweep_prune.py` (keep
  sweep), `bench_server_warm.py` (warm-server cell),
  `bench_prefill_scaling.py` (llama-bench prefill against prompt length),
  `followup_analysis.py` (all derived quantities, corrected definitions),
  `warm_server_timing_analysis.py` (warm timing from server logs),
  `sweep_analysis.py` (July analysis, old labels),
  `phase1/` (reference comparison, gates, TextVQA and POPE runs).
- `analysis/` — defect write-ups, `pruning-implementation.md`, protocol
  notes.
- `patches/` — the two fixes and the pruning feature as patches against
  the pinned llama.cpp commit.
- `figures/` — figure scripts. `fig_prefill_scaling.py`,
  `fig_ttft_breakdown.py` and `fig_metal_staircase.py` draw the figures of
  the manuscript from the corrected quantities; `fig1`–`fig7` are the
  v1.0.1 figures with the old labels.
- `paper_tables/` — `gen_numbers.py` turns the analysis files into every
  number and table row of the manuscript; `generated/` is its output and
  `generated/PROVENANCE.tsv` names the result file and field behind each.
- `ENVIRONMENT.md` — machines, operating systems, builds, package versions
  and the AI tools used.
- `SANITIZATION.md` — how account names in recorded paths were replaced
  by placeholders, and what that changes (file hashes, commit hashes).
- `assets/` — test images and pinned evaluation manifests (TextVQA 200 and
  1000, POPE 300 and 3,043 unique questions on 500 images).
- `NOTES.md` — methodology log, including every correction.
  `PLAN.md` — the July plan, with a correction note.

## Setup

Python 3.12 or newer and cmake. The pinned `numpy==2.5.4` in
`requirements.txt` needs Python 3.12; macOS ships 3.9 as `python3`, so the
commands below call `python3.12`.

Disk, as measured on 2026-11-15: one llama.cpp clone with one build
0.7 GB, the two GGUF files 4.7 GB, Python environment 0.4 GB (1.2 GB with
torch), first reference-weight shard 5.0 GB (all three shards: 14.1 GB).
That is about 6 GB for measurements only, about 12 GB with the defect
verification as written below, and about 21 GB if all three weight shards
are downloaded. Each further llama.cpp tree adds up to 0.7 GB.

`requirements.txt` covers the harness, the analysis scripts and the
figures. `requirements-reference.txt` adds torch, transformers and
safetensors, which only the PyTorch reference computation needs (defect
and fix verification, further down).

```sh
# harness, analysis and figures (no torch)
python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt

# models; expected SHA-256 (also pinned in NOTES.md):
#   2687b20ac8b7a23f6c70296d5b1e7f908fef2ce4769ecdebd1bb9503528a75bf  llava-v1.5-7b-Q4_K_M.gguf
#   50da4e5b0a011615f77686f9b02613571e65d23083c225e107c08c3b1775d9b1  llava-v1.5-7b-mmproj-model-f16.gguf
mkdir -p models
curl -L -o models/llava-v1.5-7b-Q4_K_M.gguf https://huggingface.co/second-state/Llava-v1.5-7B-GGUF/resolve/main/llava-v1.5-7b-Q4_K_M.gguf
curl -L -o models/llava-v1.5-7b-mmproj-model-f16.gguf https://huggingface.co/second-state/Llava-v1.5-7B-GGUF/resolve/main/llava-v1.5-7b-mmproj-model-f16.gguf
shasum -a 256 models/*.gguf    # sha256sum on Linux
# only for the quantization runs (same repository; 7.2 GB and 2.5 GB):
#   634cc685fe7e37c426515a156f65e15f1c212f099b060f293824108bff09f366  llava-v1.5-7b-Q8_0.gguf
#   dde114456d7b4ea5cc07c75e363f9807db1dcf82f61168cc91969316601ca467  llava-v1.5-7b-Q2_K.gguf
```

llama.cpp trees. The scripts look for `$LLAMA_CPP_DIR`, or a sibling
`../llama.cpp`, and accept `--bin` / `--llama-repo` explicitly.

```sh
# pruning build (fixes + feature). Building from the fork branch makes the binary
# report commit 82f2ccb5c, which the result files record; applying patches/ to
# upstream e8f19cc0 gives the same source tree (see patches/README.md).
git clone --branch visual-token-pruning https://github.com/waleedabujaish/llama.cpp ../llama.cpp
cmake -S ../llama.cpp -B ../llama.cpp/build-prune -DCMAKE_BUILD_TYPE=Release -DGGML_METAL=OFF
cmake --build ../llama.cpp/build-prune --target llama-mtmd-cli llama-server llama-bench -j

# fixed but unpruned build, for the bitwise no-op check
git -C ../llama.cpp worktree add ../llama.cpp-both 5b90586353cadd295e46c23118c1329cfdc86d3c
cmake -S ../llama.cpp-both -B ../llama.cpp-both/build-both -DCMAKE_BUILD_TYPE=Release -DGGML_METAL=OFF
cmake --build ../llama.cpp-both/build-both --target llama-mtmd-cli -j
```

For a GPU build replace `-DGGML_METAL=OFF` with `-DGGML_METAL=ON` (Apple)
or `-DGGML_CUDA=ON`, use another build directory, and pass
`--extra-arg=-ngl --extra-arg=99` to the scripts.

## Reproducing the measurements

Every command writes new timestamped files under `results/` and skips
cells whose tag already exists, so **use your own `--tag-prefix`**; with
the default prefix the committed results make the sweep a no-op.

```sh
PY=.venv/bin/python

# bitwise no-op at keep=1.0 (Gate 1), with archived dumps
$PY scripts/phase1/gate1_bitwise_archive.py --tag gate1_bitwise_mine

# one latency cell as a smoke test: keep 0.25, 1 warm-up + 2 timed runs, no cooldown
# (30 s on an M5 MacBook Air with 4 threads). --platform-tag is required and names your
# machine. The frozen protocol uses 8 threads; pass --threads N to change it (the result
# JSON records the value). A skipped cell is reported with the file that caused the skip.
$PY scripts/sweep_prune.py --ratios 0.25 --runs 2 --cooldown-s 0 --tag-prefix mine_smoke --platform-tag my-machine-cpu

# fresh-process keep sweep: 6 ratios, 1 warm-up + 5 timed runs, 30 s cooldown
$PY scripts/sweep_prune.py --tag-prefix mine_cpu --platform-tag my-machine-cpu

# warm-server cells and llama-bench scaling
for r in 1.0 0.75 0.5 0.25 0.1 0.05; do
  $PY scripts/bench_server_warm.py --visual-keep $r --tag mine_warm_keep$r \
      --platform-tag my-machine-cpu --build-desc "CPU build"
done
$PY scripts/bench_prefill_scaling.py --tag mine_scaling --platform-tag my-machine-cpu --build-desc "CPU build"

# accuracy (needs network once, to materialize the pinned samples)
$PY scripts/phase1/materialize_textvqa_images.py --manifest assets/phase1/textvqa1000_manifest.jsonl --out scratch/textvqa1000
$PY scripts/phase1/textvqa_keep_sweep.py --data scratch/textvqa1000 --ratios 1.0,0.25,0.1,0.05 \
    --bin ../llama.cpp/build-prune/bin/llama-mtmd-cli --server-bin ../llama.cpp/build-prune/bin/llama-server \
    --tag-prefix mine_textvqa --platform-tag my-machine-cpu --build-desc "CPU build"
$PY scripts/phase1/materialize_pope_images.py --manifest assets/phase1/pope3043_unique_manifest.jsonl --out scratch/pope3043
$PY scripts/phase1/pope_keep_sweep.py --data scratch/pope3043 --ratios 1.0,0.25,0.1,0.05 \
    --bin ../llama.cpp/build-prune/bin/llama-mtmd-cli --server-bin ../llama.cpp/build-prune/bin/llama-server \
    --tag-prefix mine_pope --platform-tag my-machine-cpu --build-desc "CPU build"
```

Analysis of the committed results (no model needed):

```sh
$PY scripts/followup_analysis.py --no-write      # prints every table; drop --no-write to archive a JSON
$PY scripts/warm_server_timing_analysis.py --log-prefix p3_textvqa_kaggle_gpu --cold-prefix p2_sweep_kaggle_gpu
# reproduces results/20260720-215027_p3_textvqa_kaggle_gpu_paired_bootstrap.json (seed 42);
# every field except timestamp and command is equal. Without --out it adds a new file to results/.
$PY scripts/phase1/textvqa_paired_bootstrap.py --tag-prefix p3_textvqa_kaggle_gpu --out /tmp/p3_textvqa_kaggle_gpu_paired_bootstrap.json
# these two read the newest results/*_followup_analysis.json (written by followup_analysis.py without --no-write)
(cd figures && ../.venv/bin/python fig_prefill_scaling.py && ../.venv/bin/python fig_ttft_breakdown.py \
    && ../.venv/bin/python fig_metal_staircase.py)
# every number and table row of the manuscript; writes to paper/generated/ (ignored by git).
# Compare with paper_tables/generated/: see paper_tables/README.md
$PY scripts/finalization_analysis.py
$PY paper_tables/gen_numbers.py && diff -r paper/generated paper_tables/generated
# the v1.0.1 figures; --outdir keeps the committed PDFs untouched
(cd figures && for f in fig[1-7]_*.py; do ../.venv/bin/python $f --outdir /tmp/vtp_figures; done)
```

`followup_analysis.py` reads the tag prefixes of the committed runs; to
analyse your own runs, add your prefixes to the lists at the top of its
`main()`.

## Reproducing the defect verification

Needs the reference stack (`requirements-reference.txt`: torch,
transformers, safetensors) and the HuggingFace weights. The scripts used
here read only the index file and the first weight shard (about 5 GB);
downloading all shards takes about 14 GB. The download is pinned to the
snapshot the July reference runs used (`NOTES.md`).

```sh
.venv/bin/pip install -r requirements-reference.txt

# unmodified llama.cpp at the pinned commit
git clone https://github.com/ggml-org/llama.cpp ../llama.cpp-stock
git -C ../llama.cpp-stock checkout e8f19cc0ad70a243c8012bf17b4be601abfc8ea2
cmake -S ../llama.cpp-stock -B ../llama.cpp-stock/build -DCMAKE_BUILD_TYPE=Release -DGGML_METAL=OFF
cmake --build ../llama.cpp-stock/build --target llama-mtmd-cli -j

SNAP=$(.venv/bin/python -c "from huggingface_hub import snapshot_download; print(snapshot_download('llava-hf/llava-1.5-7b-hf', revision='b234b804b114d9e37bb655e11cbbb5f5e971b7a9', allow_patterns=['model.safetensors.index.json','model-00001-of-00003.safetensors']))")

cd scripts/phase1
../../.venv/bin/python dump_llamacpp_embd.py --lib-dir ../../../llama.cpp-stock/build/bin --image ../../assets/phase1/cat_336.png --out /tmp/e_cpp.npy
../../.venv/bin/python repro_cls_bug.py   --cpp /tmp/e_cpp.npy --image ../../assets/phase1/cat_336.png --snapshot "$SNAP"
../../.venv/bin/python repro_layer_bug.py --cpp /tmp/e_cpp.npy --image ../../assets/phase1/cat_336.png --snapshot "$SNAP"
```

Expected: each script reports the llama.cpp dump matching the variant
that simulates both defects at about 0.998 mean per-token cosine, and the
intended computation at about 0.50 (`repro_cls_bug.py`) and 0.95
(`repro_layer_bug.py`), plus a [CLS]-row match of about 0.99999.
`dump_llamacpp_embd.py` binds the build's shared libraries through ctypes
(`.dylib` on macOS, `.so` on Linux).

### Verifying the fixes

The two repro scripts only model the defective variants, so on a fixed
build they print no value near 1.0. To check a fixed build, compare its
dump with all four reference variants (still in `scripts/phase1`, with
`$SNAP` from above and the fixed, unpruned build from Setup):

```sh
../../.venv/bin/python dump_llamacpp_embd.py --lib-dir ../../../llama.cpp-both/build-both/bin --image ../../assets/phase1/cat_336.png --out /tmp/e_fixed.npy
../../.venv/bin/python hf_reference.py --image ../../assets/phase1/cat_336.png --snapshot "$SNAP" --outdir /tmp/hf_variants
../../.venv/bin/python compare_embd.py --cpp /tmp/e_fixed.npy --hfdir /tmp/hf_variants --tag mine_fixverify_both
```

Expected: the best-matching variant is `correct` (class token first, 23
layers) at 0.9965 mean per-token cosine (0.9964882772 in
`results/20260717-162745_p2_fixverify_both.json`); the other variants
score 0.947 (`layerbug`), 0.539 (`clsbug`) and 0.501 (`bothbugs`).
`compare_embd.py` prints the report and writes it to
`results/<timestamp>_<tag>.json`. The pruning build gives the same dump at
keep 1.0 (Gate 1); for it, point `--lib-dir` at `build-prune/bin` and add
`--pruned-abi`.

## Paths recorded in result files

Result files record the absolute paths of the machine they were made on:
the author's home directories on two machines in the July and November
files, with the account names replaced by `user1` and `user2`
([`SANITIZATION.md`](SANITIZATION.md)), `/kaggle/working/...` for
the Kaggle run, a runner directory for the CI run. Some contain
`vision_tokens`, the repository's earlier working name. These paths are
provenance. Nothing reads them back; the scripts take every path from
their arguments or from `$LLAMA_CPP_DIR`.

## Citing

See [`CITATION.cff`](CITATION.cff) (GitHub's "Cite this repository"
button) or cite the Zenodo DOI above.

## License

MIT — see [`LICENSE`](LICENSE).
The MIT License covers the original code and documentation only. Third-party
photographs, dataset annotations and the llama.cpp lines in `patches/` keep their own
licenses (some non-commercial or ShareAlike): see
[`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md). No model weights are distributed.
Some photographs used in July are no longer distributed (non-commercial or
non-creditable licenses); section 7 of the notice lists them with hashes and
how to restore them.
