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

# CPU build (M4 / x86 measurements; Accelerate is picked up automatically on macOS)
cmake -B build-prune -DCMAKE_BUILD_TYPE=Release -DGGML_METAL=OFF
cmake --build build-prune --target llama-mtmd-cli -j

# CUDA build (P100 measurements)
cmake -B build-prune -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON
# note: the Kaggle container additionally needed -DGGML_CUDA_NO_VMM=ON
# (toolchain issue on that image; recorded in the result files' env blocks)
```

Sanity checks after building: `llama-mtmd-cli --version` should report
`82f2ccb5c`, and `llama-mtmd-cli --help | grep visual-keep` should be
non-empty. The unfixed baseline binary used for the bug verification is
the same recipe with no patches applied; the fixed-but-unpruned binary
(`build-both` in the result files) is patches 1+2 only.
