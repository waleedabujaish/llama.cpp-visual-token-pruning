# Kaggle GPU sweep — how to run it

> **Status, 2026-11-15.** The notebook has been run on Kaggle on a Tesla
> P100 (2026-07-18 and 2026-07-19). Its results are committed under the
> tag prefixes `p2_sweep_kaggle_gpu` (latency), `p3_textvqa_kaggle_gpu`
> (TextVQA) and `p4_pope_kaggle_gpu` (POPE), platform tag
> `kaggle-gpu-tesla-p100-pcie-16gb`. The notebook file keeps the stored
> outputs of the 2026-07-18 run; the cells of section 13a (H2 extension)
> and section 17 (POPE) have no stored output, and their result files are
> dated 2026-07-19. POPE is implemented (section 17). MME is not.
>
> **A re-run as committed measures nothing new.** The notebook clones this
> repository at HEAD, and the latency, TextVQA and POPE sweeps skip every
> cell whose result file already exists in `results/`. To measure again,
> replace the three tag prefixes throughout the notebook (they appear in
> the sweep, analysis and summary cells of sections 12–17) with your own,
> for example `p2_sweep_kaggle_gpu_run2`. Put the new part at the end: a
> prefix that ends in an existing one, such as `mine_p2_sweep_kaggle_gpu`,
> is still matched by the `*_p2_sweep_kaggle_gpu_keep*` file patterns.
>
> `vision_tokens` in the notebook is the directory the repository is
> cloned into. It was the repository's working name; the repository is
> `llama.cpp-visual-token-pruning`.
>
> The rest of this file was written before the first run and is kept as
> written, except for the passages marked "Update".

This is the GPU counterpart to the CPU (Apple M4 Pro) and x86 (GitHub
Actions) sweeps already in `NOTES.md`/`PLAN.md`. It builds
`waleedabujaish/llama.cpp` with CUDA, re-validates correctness on that
backend, re-runs the same keep-ratio latency matrix, and runs a TextVQA
accuracy-vs-keep-ratio sweep — all on the same quantized model used on
CPU/x86, so the numbers are directly comparable.

**Update, 2026-11-15:** this paragraph used to say that the notebook had
never been run end-to-end. It has been run since (see Status above).
Everything that depends on real CUDA behavior is still guarded by an
explicit check that fails loudly instead of silently producing a wrong
number; on another GPU or Kaggle image, watch the output on the first
pass.

## Steps

1. Go to kaggle.com, create a new notebook.
2. Upload `kaggle_gpu_sweep.ipynb` (**File → Upload Notebook**), or copy
   its cells in manually.
3. In the right sidebar, under **Settings**:
   - **Accelerator**: GPU T4 x2, or GPU P100 (either works; T4 x2 is
     usually the faster free option to queue for).
   - **Internet**: **On**. Required — the notebook clones three GitHub
     repos, downloads the model from Hugging Face, and streams TextVQA
     images from Hugging Face datasets.
4. **Run All.**
5. Watch the output of at least these cells on the first run, since
   they're the ones that can silently go wrong if something about Kaggle's
   environment doesn't match what I assumed:
   - **Section 2 (GPU detection)** — should print a real GPU name and an
     `nvcc` version line. If this raises, the Accelerator setting isn't
     on, or Kaggle's image doesn't have the CUDA toolkit where expected —
     stop and check settings.
   - **Section 9 (GPU offload check)** — should print `offloaded N/M
     layers to GPU` with N>0. If this raises, the CUDA build compiled but
     isn't actually running on the GPU. **This is the single most
     important check in the whole notebook** — everything after it is
     meaningless if this didn't pass for real.
   - **Section 10 (Gate 0.5)** — prints whether this specific GPU/build is
     bitwise-deterministic run-to-run. Either answer is fine and expected;
     it just decides which criterion Gate 1 uses next. Read the printed
     line so you know which regime you're in.
   - **Section 11 (Gate 1)** — must print `PASS`. If it raises, stop —
     don't trust any latency/accuracy number produced after it.
   - **Section 15 (accuracy sweep)** — prints which mode it's using
     (`server` or `cli`) and why. `server` mode is ~200x fewer model
     loads; if you see a message about an equivalence mismatch and a
     fallback to `cli` mode, that phase will be much slower — see
     "Session time" below.

## What to download afterward

Kaggle's **Output** panel (or **Save & Run All** to keep a Version) will
have everything under `vision_tokens/results/`. Section 18 (the last code
cell) prints the exact file list. Pull those `.json` files (and the
`raw/` subfolder) into this repo's own `results/` directory. The latency
sweep's output is already the same schema `sweep_analysis.py` produces
for CPU/x86 (tagged `platform_tag="kaggle-gpu-<gpu-name>"`), so it slots
into the existing tooling with no changes. The accuracy sweep's per-ratio
summaries are a new schema — see the notebook's closing "Done" cell for
exactly what fields each one has; there was no prior CPU/x86 keep-ratio
accuracy output to match against.

## Session time — genuinely unknown, here's why

Kaggle's free GPU quota is roughly 30 hours/week, and a single interactive
session caps out somewhere in the 9-12 hour range (this has changed over
time on Kaggle's end; check your account's current limit rather than
trusting a specific number here). I don't know how long this notebook
actually takes, because I have no GPU to time it on. Rough shape of where
the time goes:

- Build (x2, CUDA) + model download: probably 10-20 minutes, hard to say
  without a real CUDA build to time.
- Latency sweep: 6 ratios × (1 warmup + 5 runs) × a few seconds cooldown —
  small, should be well under 30 minutes even generously.
- **Accuracy sweep: the genuinely uncertain one.** 200 samples × 6 ratios.
  In **server mode** (the intended fast path — one model load per ratio,
  not per sample) this should be a small number of minutes per ratio. In
  the **CLI fallback** (only triggered if the server/CLI equivalence probe
  in section 15 finds a mismatch) it's ~1,200 individual process launches,
  each reloading the model — this could plausibly take over an hour, maybe
  well over, and might not finish in one session.

If the accuracy sweep looks like it won't finish in your session's time
budget: it's fine to let the session end mid-sweep. Everything is
resumable — re-open the notebook and **Run All** again; already-completed
build/download/gate/latency-sweep steps are skipped (detected from files
already on disk), and the accuracy sweep resumes per-sample (not
per-ratio) from an incrementally-written `.preds.jsonl`, so at most the
one in-flight sample is repeated. Note that a *new* Kaggle session starts
with an empty `/kaggle/working`, though — if the whole session (not just
the notebook process) restarts, you'll re-clone/re-download/re-build, and
only the accuracy sweep's *already-downloaded-and-committed-to-results/*
progress survives that (nothing here currently persists results across a
full session loss on its own — see "possible follow-up" below).

To deliberately shrink scope for a single pass: edit the config cell
(section 1) before running — `ACCURACY_RATIOS` and `ACCURACY_LIMIT` are
there specifically so you can do a partial run first, confirm gates pass
and numbers look sane, then a full run.

## Scope decisions I made without asking first

A few places where I had to make a call rather than there being one
obvious right answer — flagging these so you can override if you'd have
chosen differently:

- **Cooldown between latency runs: 5 seconds, not CPU's 30.** CPU's 30s
  cooldown was a fix for sustained thermal throttling on a
  fanless/limited-cooling laptop chip — a specific, measured problem
  (`NOTES.md` "Thermal drift"). Datacenter T4/P100 have real cooling and
  are built for sustained load, so I don't expect that to reproduce here,
  but I have no data confirming it — it's a judgment call. The notebook
  says so inline (section 1) and tells you what to watch for (upward
  drift in per-run timings) if the guess was wrong.
- **MME: not implemented. POPE: implemented.** *Update, 2026-11-15:*
  this item used to say both were stubbed. Section 17 now runs POPE with
  `scripts/phase1/pope_keep_sweep.py` on the pinned 300-question subset
  (`assets/phase1/pope300_manifest.jsonl`); the results are the
  `p4_pope_kaggle_gpu` files. MME has its own metric (accuracy and
  accuracy+) and still has no harness.
- **Accuracy sweep tries server mode first, with an automatic
  equivalence-verified fallback to the slower, already-validated CLI
  mode.** This one isn't really optional — 1,200 individual CLI
  invocations was very unlikely to finish in a single Kaggle session, so
  I built a server-based path to cut that to ~6 model loads. But the
  server's prompt-templating code is different code than the CLI's
  (confirmed by reading both, in `waleedabujaish/llama.cpp`'s
  `tools/server/` vs `tools/mtmd/mtmd-cli.cpp`), so I did not assume they
  produce identical text — the notebook empirically checks this on one
  sample before trusting server mode for the bulk run, and falls back
  loudly if they disagree. One refinement worth knowing about: a text
  mismatch on that one probe sample doesn't by itself prove the server's
  template rendering is wrong — greedy (temp=0) decoding is only
  bit-reproducible if the GPU's kernels are, which section 10 (Gate 0.5)
  may find is not the case here. So on a mismatch, the CLI path is
  re-run once more on the same sample first: if it doesn't even
  reproduce its own prior answer, that mismatch is noise, not a harness
  bug, and server mode is used anyway. Only a mismatch against a CLI
  answer that DID reproduce itself triggers the real fallback. I could
  not verify which branch this takes without a GPU; read what section 15
  prints.
- **Did not expand TextVQA past the pinned 200 samples.** The manifest
  (`assets/phase1/textvqa200_manifest.jsonl`) is a specific, pinned,
  already-reproducible slice. Drawing more samples from the dataset would
  create a new, unpinned eval slice with no established provenance —
  contrary to how every other eval set in this project has been handled.
  If more samples are wanted, that's a new pin to establish first, not
  something to improvise inside this notebook.

## What was actually tested (and what wasn't)

Tested for real, without a GPU:
- `nbformat.validate()` on the generated notebook, and `ast.parse()` on
  every code cell's source — no syntax errors, valid notebook structure.
- The exact clone + pinned-commit-verification sequence in section 4 —
  ran it live against the real repos (`git clone` + `git rev-parse HEAD`
  cross-checked against all three pinned SHAs). Passed.
- `materialize_textvqa_images.py` (new script, section 14) — ran it live:
  streamed `lmms-lab/textvqa`, matched all 200 pinned samples by question
  text, saved all 200 images + `meta.jsonl`.
- `textvqa_keep_sweep.py`'s CLI mode (new script, section 15's fallback
  path) — ran a real 1-sample, 2-ratio sweep against the local CPU build;
  produced a correct answer and a real scored summary JSON.
- `dump_llamacpp_embd.py`'s new `--n-gpu-layers` flag — ran against the
  local CPU build; confirmed the default (`-1`) is unchanged from prior
  behavior (verified empirically against the compiled struct default,
  not assumed) and is correctly threaded through to the model params.
- `bench_baseline.py`'s new `gpu_env_info()` — confirmed it returns `{}`
  cleanly on a machine with no `nvidia-smi` (this Mac), and that the
  KV-buffer-size regex change still matches the old CPU-only log line
  format (no regression) in addition to a CUDA-backend one.
- The `"offloaded N/M layers to GPU"` log line section 9 greps for —
  confirmed present in `src/llama-model.cpp` at the exact pinned base
  commit (`e8f19cc0`), not just current upstream.
- GPU presence detection (section 2, and `bench_baseline.py`'s
  `gpu_env_info()`) queries `nvidia-smi`'s `name` field alone for the
  pass/fail gate, with the richer fields (`memory.total`,
  `driver_version`, `compute_cap`) fetched separately and best-effort.
  This was a real fix, not preemptive caution: the first version queried
  all four fields in one combined call, which means an older
  nvidia-smi/driver not recognizing `compute_cap` (a newer field) would
  have failed the *whole* query and misreported "no GPU" on a perfectly
  working setup.

*Update, 2026-11-15:* the list below describes the state before the first
Kaggle run. That run exercised each of these on a Tesla P100; the stored
notebook outputs and the committed result files are the record.

**Not tested, because it needs a real GPU:**
- The actual CUDA build (`-DGGML_CUDA=ON`) compiling cleanly on Kaggle's
  toolchain/image.
- Whether GPU layer offload actually happens at runtime (section 9's
  check is real and will catch it if not, but I haven't seen it pass).
- GPU run-to-run determinism (section 10) — genuinely don't know which
  way this goes; the notebook handles either outcome.
- `textvqa_keep_sweep.py`'s server mode and its CLI-equivalence probe —
  the HTTP request format (OpenAI-style `image_url` content blocks) is
  based on reading `tools/server/server-common.cpp`, not on having sent a
  real request to a running `llama-server` with this fork's
  `--visual-keep` flag.
- Real runtime for any phase — see "Session time" above.

## Possible follow-ups (not done here, flagging rather than scope-creeping)

- Persisting intermediate state to a Kaggle Dataset so a full session
  restart (not just a notebook re-run) doesn't lose build/download
  progress — skipped because it needs a one-time manual Kaggle Dataset
  setup step, which would've broken the "single-session runnable without
  manual intervention beyond enabling the GPU accelerator" requirement.
- An MME harness (POPE is done, see above).
- A controlled (dedicated, non-shared) GPU comparison, if the free-tier
  Kaggle runner turns out to be noisy the way the GitHub Actions x86
  runner was.
