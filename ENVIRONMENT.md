# Environment of the measurements

Every result file under `results/` records its own command, binary, commit, model file
hashes and platform tag. This file collects the environment in one place; where it and a
result file disagree, the result file is the record.

## Machines

| Configuration | Hardware | Operating system | Build | Where recorded |
|---|---|---|---|---|
| M4 Pro CPU (July 2026) | Apple M4 Pro, 8 performance + 4 efficiency cores, 24 GB | macOS 15.2 (Darwin 24.2.0) | CPU, Apple Accelerate, `-DGGML_METAL=OFF` | `NOTES.md`, "Hardware" |
| x86 CPU (July 2026) | Intel Xeon Platinum 8573C, 4 vCPU, GitHub-hosted runner | `ubuntu-latest` image of the run | CPU, no BLAS | `.github/workflows/x86-cpu-sweep.yml`, `results/*_p2_sweep_x86_*.json` |
| P100 (July 2026) | NVIDIA Tesla P100 16 GB, 4 host cores, Kaggle session | Kaggle image of the run | CUDA 12.8 | `notebooks/kaggle_gpu_sweep.ipynb`, `results/*_kaggle_gpu_*.json` |
| M5 CPU and M5 GPU (November 2026) | MacBook Air, Apple M5 (`Mac17,4`), 4 performance + 6 efficiency cores, 16 GB, fanless | macOS 26.6 | CPU with Apple Accelerate (`-DGGML_METAL=OFF`); Metal (`-DGGML_METAL=ON`, `-ngl 99`) | `NOTES.md`, "Platform" |

The Tesla P100 is no longer offered by Kaggle, so that configuration cannot be rerun there.

## llama.cpp

- Pinned upstream commit: `e8f19cc0ad70a243c8012bf17b4be601abfc8ea2` (2026-07-16).
- Measurement builds: that commit with the patches in `patches/`, applied in order
  (`patches/README.md`). Runs from 2026-11-26 on use the build with the fourth patch
  (random-selection baseline and the encoder-sync switch, both off by default).
- Current-master check of 2026-11-27: upstream main branch of 2026-11-26 with the two fixes
  only (`NOTES.md`, Amendment 18).
- Run flags, frozen for every cell: `-n 32 --temp 0 --seed 42 -t 8 -tb 8 -b 2048 -ub 1024`,
  vicuna chat template.

## Models

Not distributed. Names and SHA-256 hashes are in `README.md` ("Setup") and in every result
file; licences are in `THIRD_PARTY_NOTICES.md`, section 6.

## Python

Python 3.12. `requirements.txt` pins the packages of the harness, the analysis and the
figures; `requirements-reference.txt` pins the PyTorch reference stack of July 2026. The
complete package list of the virtual environment used for the November 2026 runs and for
the analysis (`pip freeze`, 2026-11-26):

```
anyio==4.16.0
attrs==26.1.0
certifi==2026.10.23
cffconvert==2.0.0
charset-normalizer==3.5.2
click==8.5.1
contourpy==1.4.0
cycler==0.12.1
datasets==5.2.0
dill==0.4.1
docopt==0.6.2
filelock==4.2.10
fonttools==4.68.0
fsspec==2026.9.0
h11==0.16.0
hf-xet==1.8.0
httpcore2==2.16.0
httpx2==2.16.0
huggingface_hub==2.4.0
idna==3.20
jsonschema==3.2.0
kiwisolver==1.5.1
matplotlib==3.11.2
multiprocess==0.70.19
numpy==2.5.4
packaging==26.3
pandas==3.1.1
pillow==13.0.0
pyarrow==26.0.1
pykwalify==1.8.0
pyparsing==3.3.3
pyrsistent==0.20.0
python-dateutil==4.0.0
PyYAML==6.0.3
requests==2.34.2
ruamel.yaml==0.19.1
setuptools==84.2.1
six==1.17.0
tqdm==4.70.1
truststore==0.10.5
typing_extensions==4.16.0
tzdata==2026.6
urllib3==2.8.0
xxhash==4.1.0
```

## AI tools used in producing this repository

Code in this repository (the llama.cpp patches, the harness, the analysis and figure
scripts) was written and modified with AI assistance, and measurement sessions were started
and monitored with it. What the local session records show:

| Dates | Tool | Model |
|---|---|---|
| 15–16 November 2026 | Claude Code 2.1.325 (Anthropic) | Claude Fable 5.2 |
| 26–30 November 2026 | Claude Code 2.1.332 (Anthropic) | Claude Opus 5.5 |
| 27 November 2026 (manuscript audit) | Claude Code 2.1.332 (Anthropic) | Claude Fable 5.2 |
| 2 December 2026 (release preparation) | Claude Code 2.1.333 (Anthropic) | Claude Fable 5.2 |

The work of July 2026 was done on another machine; Claude Code was used there too (its
scratch paths appear in five July result files), but the tool and model versions were not
recorded. Commits made with the assistant from 26 November 2026 on carry a `Co-Authored-By`
trailer that names the model. The author defined the questions, made the decisions and
reviewed the work; see the article for the full statement.
