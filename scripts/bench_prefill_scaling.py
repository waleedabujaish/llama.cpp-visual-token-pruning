#!/usr/bin/env python3
"""Prefill time versus prompt length, measured warm and in-process with llama-bench.

The keep-ratio sweeps time a whole multimodal request. What pruning changes
for the language model is only the number of tokens it has to prefill, and
the latency consequence does not depend on which tokens were kept. This
script measures that dependence directly: llama-bench loads the model once,
runs a warm-up, then times prompt processing of n random text tokens,
repeated r times, for each n in the list. The default list is the six prompt
lengths of the keep sweep (K image tokens + 17 text tokens: 593, 449, 305,
161, 75, 46).

Differences from the keep sweep, to be stated wherever these numbers are
used: text tokens instead of image embeddings (same matrix sizes, causal
attention), no vision encoder, one process for all lengths, no chat template.

Writes results/<timestamp>_<tag>.json (llama-bench's own JSON records plus
provenance) and never overwrites.
"""

import argparse
import datetime
import json
import os
import platform
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))
from bench_baseline import cpu_env_info, gpu_env_info, power_info, sha256  # noqa: E402
from llama_provenance import resolve_build_provenance  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    llama_cpp_dir = os.environ.get("LLAMA_CPP_DIR", str(REPO_ROOT.parent / "llama.cpp"))
    ap.add_argument("--bench-bin", default=llama_cpp_dir + "/build-prune/bin/llama-bench")
    ap.add_argument("--llama-repo", default=llama_cpp_dir)
    ap.add_argument("--model", default=str(REPO_ROOT / "models/llava-v1.5-7b-Q4_K_M.gguf"))
    ap.add_argument("--n-prompt", default="593,449,305,161,75,46")
    ap.add_argument("--repetitions", type=int, default=5)
    ap.add_argument("--delay-s", type=int, default=30, help="llama-bench --delay between tests")
    ap.add_argument("--n-gpu-layers", type=int, default=0)
    ap.add_argument("--n-batch", type=int, default=2048,
                    help="llama-bench -b: tokens per decode call. A prompt longer than this is processed "
                         "in several calls (ceil(n_prompt / n_batch)); -ub is min(1024, n_batch). "
                         "Default 2048, one call per prompt, as in the frozen protocol.")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--platform-tag", required=True)
    ap.add_argument("--build-desc", required=True)
    args = ap.parse_args()

    results_dir = REPO_ROOT / "results"
    if list(results_dir.glob(f"*_{args.tag}.json")):
        print(f"[scaling] {args.tag}: already done, skipping")
        return
    ts = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    n_ubatch = min(1024, args.n_batch)
    cmd = [args.bench_bin, "-m", args.model, "-p", args.n_prompt, "-n", "0",
           "-r", str(args.repetitions), "-t", "8", "-b", str(args.n_batch), "-ub", str(n_ubatch),
           "-ngl", str(args.n_gpu_layers), "--delay", str(args.delay_s), "-o", "json"]
    print(f"[scaling] command: {' '.join(cmd)}", flush=True)
    load_start = list(os.getloadavg())
    proc = subprocess.run(cmd, capture_output=True, text=True)
    raw_dir = results_dir / "raw" / f"{ts}_{args.tag}"
    raw_dir.mkdir(parents=True)
    (raw_dir / "llama_bench_stdout.json").write_text(proc.stdout)
    (raw_dir / "llama_bench_stderr.log").write_text(proc.stderr)
    if proc.returncode != 0:
        raise SystemExit(f"llama-bench failed (exit {proc.returncode}); see {raw_dir}")
    records = json.loads(proc.stdout)

    rows = []
    for rec in records:
        if rec.get("n_gen", 0) != 0:
            continue
        samples = [float(x) for x in rec.get("samples_ns", [])]
        rows.append({
            "n_prompt": rec["n_prompt"],
            "prefill_ms_mean": rec["avg_ns"] / 1e6, "prefill_ms_std": rec["stddev_ns"] / 1e6,
            "prefill_ms_samples": [x / 1e6 for x in samples],
            "tokens_per_s_mean": rec["avg_ts"],
        })
        print(f"[scaling] n_prompt={rec['n_prompt']:4d}  {rec['avg_ns'] / 1e6:9.1f} ms "
              f"± {rec['stddev_ns'] / 1e6:.1f}  ({rec['avg_ts']:.1f} tok/s)", flush=True)

    out = {
        "tag": args.tag, "timestamp": ts,
        "kind": "prefill time vs prompt length, llama-bench (warm, in-process, text tokens, no encoder)",
        "command": cmd,
        "config": {"n_prompt": [int(x) for x in args.n_prompt.split(",")], "n_gen": 0,
                   "repetitions": args.repetitions, "threads": 8, "batch": args.n_batch, "ubatch": n_ubatch,
                   "decode_calls_per_prompt": [-(-int(x) // args.n_batch) for x in args.n_prompt.split(",")],
                   "n_gpu_layers": args.n_gpu_layers, "delay_s_between_tests": args.delay_s,
                   "warmup": "llama-bench default (one warm-up run per test)"},
        "platform_tag": args.platform_tag,
        "environment": {
            "llama_cpp_build": resolve_build_provenance(args.bench_bin, args.llama_repo),
            "build": args.build_desc, **cpu_env_info(), **gpu_env_info(),
            "os": f"{platform.system()} {platform.release()} ({platform.machine()})",
            "load_avg_1_5_15_at_start": load_start,
            "load_avg_1_5_15_at_end": list(os.getloadavg()),
            "power": power_info(),
        },
        "files": {"model": {"path": args.model, "sha256": sha256(Path(args.model))}},
        "rows": rows, "llama_bench_records": records,
        "raw_logs_dir": str(raw_dir.relative_to(REPO_ROOT)),
    }
    path = results_dir / f"{ts}_{args.tag}.json"
    path.write_text(json.dumps(out, indent=2))
    print(f"[scaling] wrote {path}", flush=True)


if __name__ == "__main__":
    main()
