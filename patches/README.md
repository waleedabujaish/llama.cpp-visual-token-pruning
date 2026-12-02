# Patches: the correctness fixes and the pruning implementation

The C++ implementation measured in the study lives in a llama.cpp fork.
These three patches reproduce it exactly from upstream llama.cpp, so the
implementation is archived here alongside the results that were measured
with it. The same code is also on the public fork branch
[`waleedabujaish/llama.cpp@visual-token-pruning`](https://github.com/waleedabujaish/llama.cpp/tree/visual-token-pruning)
@ `82f2ccb5cc4c12f610726c71a6f941c64e11daac`.

## Lineage

Apply in this order, each on top of the previous:

| # | Patch | Base tree (before) | Result tree (after) | What it is |
|---|-------|--------------------|---------------------|------------|
| 1 | `fix-a-cls-order.patch` | upstream `e8f19cc0ad70a243c8012bf17b4be601abfc8ea2` | `ab81d8fc1e6309568e489504abbe8c4068c3b62e` | [CLS] token ordering fix (upstream PR [#25844](https://github.com/ggml-org/llama.cpp/pull/25844)) |
| 2 | `fix-b-layer-count.patch` | `ab81d8fc1e6309568e489504abbe8c4068c3b62e` | `5b90586353cadd295e46c23118c1329cfdc86d3c` | vision layer count fix (upstream PR [#25845](https://github.com/ggml-org/llama.cpp/pull/25845)) |
| 3 | `visual-token-pruning.patch` | `5b90586353cadd295e46c23118c1329cfdc86d3c` | `82f2ccb5cc4c12f610726c71a6f941c64e11daac` | the `--visual-keep` / `--visual-prune-method` feature itself |
| 4 | `vtp-baselines-sync.patch` | `82f2ccb5cc4c12f610726c71a6f941c64e11daac` | tree of fork commit `f5ec5cad1` (branch `vtp-baselines-sync`) | the random-selection baseline (`--visual-prune-method random`, seed from `VTP_RANDOM_SEED`) and the `VTP_SYNC_BEFORE_ENCODE` timing switch (NOTES.md, Amendment 15); used only for the November 26–27 runs (tags `p17_*` and later) |

Patch 4 reproduces the tree of a commit on a fork branch that is not published. Applying the
four patches in order to `e8f19cc0` gives the Git tree
`26c819eb3eed411577866f021636e9dbf2f28305` (after the first three:
`137d2fe52d0686c6b977be51a7950c3f634c0c3b`, the tree of the public commit `82f2ccb5c`);
checked with `git apply --index` and `git write-tree` on 2026-12-02.

The patches are plain `git diff` output between those commits; applying
all three to a clean checkout of `e8f19cc0` reproduces the feature tree
byte-for-byte (`git diff` against `82f2ccb5c` is empty — verified before
committing them here).

## Reproducing the measured binary (`build-prune`)

```sh
git clone https://github.com/ggml-org/llama.cpp
cd llama.cpp
git checkout e8f19cc0ad70a243c8012bf17b4be601abfc8ea2
git apply path/to/patches/fix-a-cls-order.patch
git apply path/to/patches/fix-b-layer-count.patch
git apply path/to/patches/visual-token-pruning.patch

# CPU build (M4 / x86 measurements; Accelerate is picked up automatically on macOS).
# llama-mtmd-cli is enough for the latency cells; the TextVQA/POPE sweeps and the
# warm-server cells also need llama-server, bench_prefill_scaling.py needs llama-bench.
cmake -B build-prune -DCMAKE_BUILD_TYPE=Release -DGGML_METAL=OFF
cmake --build build-prune --target llama-mtmd-cli llama-server llama-bench -j

# CUDA build (P100 measurements)
cmake -B build-prune -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON
# note: the Kaggle container additionally needed -DGGML_CUDA_NO_VMM=ON
# (toolchain issue on that image; recorded in the result files' env blocks)
```

Sanity checks after building: `llama-mtmd-cli --help | grep visual-keep`
should be non-empty. Note on `--version`: llama.cpp bakes the *git commit*
into the binary, and `git apply` does not create a commit, so a tree built
by applying these patches reports the base commit (`e8f19cc0a`), not
`82f2ccb5c`. The measured binaries were built from the fork branch itself
and therefore report `82f2ccb5c` (pruning build) and `5b9058635` (fixed,
unpruned build); the result files record that string as `bin_commit`. A
result file made with a patch-built binary records the base commit as
`bin_commit` and, since 2026-11-15, `bin_accepts_visual_keep: true`
(`scripts/llama_provenance.py`), which is what tells it from plain
upstream. To get the same self-reported version, build from the fork
branch instead:

```sh
git clone --branch visual-token-pruning https://github.com/waleedabujaish/llama.cpp
git -C llama.cpp rev-parse HEAD   # 82f2ccb5cc4c12f610726c71a6f941c64e11daac
```

Either way the source tree is the same: on the patched tree,
`git fetch https://github.com/waleedabujaish/llama.cpp visual-token-pruning && git diff FETCH_HEAD`
prints nothing (re-checked from a fresh clone on 2026-11-15; the fetch is
needed because commit `82f2ccb5c` is not in the upstream repository).
The unfixed baseline binary used for the bug verification is
the same recipe with no patches applied; the fixed-but-unpruned binary
(`build-both` in the result files) is patches 1+2 only.
