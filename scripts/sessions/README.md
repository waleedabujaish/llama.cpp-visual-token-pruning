# Session drivers

The shell scripts that ran the unattended November sessions on the M5
laptop, kept as they were run (only the `cd` line was made relative).
They wait for marker files in `scratch/logs/` (not in the repository),
idle before timing runs, and stop if the machine is not on AC power.
The designs and predictions they implement are in `NOTES.md`.

| script | what it ran | NOTES.md |
|---|---|---|
| `after_accuracy_session.sh` | `scripts/replication_session.py` (the randomized session and the repacking test), then TextVQA without OCR tokens | Amendments 11, 10c; E9 |
| `metal_fine_session.sh` | Metal at finer batch sizes: `llama-bench` and fresh processes | Amendment 12 |
| `ctx_session.sh` | context size against the first decode call, with `vm_stat 1` sampled | Amendment 13 |
| `encoder_alone_session.sh` | `scripts/bench_encoder_alone.py` on the Metal and CPU builds | Amendment 14 |

They assume a sibling checkout of the llama.cpp fork with the builds
`build-prune` (CPU), `build-prune-noblas` and `build-prune-metal`, and
the models under `models/` (see the top-level README).
