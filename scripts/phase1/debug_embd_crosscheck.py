#!/usr/bin/env python3
"""Cross-check the ctypes embedding dump against llama.cpp's own debug print.

dump_llamacpp_embd.py reads the encoder+projector output through ctypes
bindings whose struct layouts were transcribed by hand from the headers. To
show that it reads the same tensor the CLI computes, compare it with what
`llama-mtmd-cli` prints when MTMD_DEBUG_EMBEDDINGS is set: the first and last
16 values of token 0 and the mean/std/min/max/sum of the whole tensor
(tools/mtmd/clip.cpp, "=== MTMD_DEBUG_EMBEDDINGS ===").

This check was first done in July 2026 "in-session" and its output was not
saved (NOTES.md, Phase 1 provenance). This script repeats it and archives
the result: results/<timestamp>_<tag>.json plus the raw CLI log.

PASS criterion: all 32 printed token-0 values equal the dump's values after
rounding the dump to the 6 decimals the CLI prints, and the shape matches.
The tensor statistics are reported with their absolute differences but are
not part of the criterion (the CLI accumulates them in float32, the dump
script in float64).
"""

import argparse
import datetime
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
DUMP = Path(__file__).parent / "dump_llamacpp_embd.py"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def floats(s: str) -> list:
    # the CLI prefixes every printed value with a log timestamp ("0.27.475.684 I "); drop those first
    s = re.sub(r"\d+\.\d+\.\d+\.\d+ [A-Z] ", " ", s)
    return [float(x) for x in re.findall(r"-?\d+\.\d+(?:[eE][-+]?\d+)?", s)]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bin-dir", type=Path, required=True,
                    help="build bin/ directory holding llama-mtmd-cli and the shared libraries")
    ap.add_argument("--pruned-abi", action="store_true",
                    help="set for a build of the pruning branch (extra fields in mtmd_context_params)")
    ap.add_argument("--image", type=Path, default=REPO_ROOT / "assets/phase1/cat_336.png")
    ap.add_argument("--model", default=str(REPO_ROOT / "models/llava-v1.5-7b-Q4_K_M.gguf"))
    ap.add_argument("--mmproj", default=str(REPO_ROOT / "models/llava-v1.5-7b-mmproj-model-f16.gguf"))
    ap.add_argument("--tag", default="debug_embd_crosscheck")
    args = ap.parse_args()

    ts = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    raw_dir = REPO_ROOT / "results" / "raw" / f"{ts}_{args.tag}"
    raw_dir.mkdir(parents=True)
    cli = args.bin_dir / "llama-mtmd-cli"
    version = subprocess.run([str(cli), "--version"], capture_output=True, text=True)
    version_line = (version.stderr + version.stdout).strip().splitlines()[0]

    # 1. the CLI's own debug print
    cli_cmd = [str(cli), "-m", args.model, "--mmproj", args.mmproj, "--image", str(args.image),
               "-p", "Describe the image.", "-n", "1", "--temp", "0", "--seed", "42",
               "-t", "8", "-tb", "8", "-b", "2048", "-ub", "1024", "--chat-template", "vicuna", "-v"]
    env = dict(os.environ, MTMD_DEBUG_EMBEDDINGS="1")
    proc = subprocess.run(cli_cmd, capture_output=True, text=True, env=env, timeout=900)
    log = proc.stdout + "\n" + proc.stderr
    (raw_dir / "cli_debug.log").write_text(log)
    m = re.search(r"=== MTMD_DEBUG_EMBEDDINGS ===(.*?)=== END MTMD_DEBUG_EMBEDDINGS ===", log, re.S)
    if not m:
        raise SystemExit(f"no MTMD_DEBUG_EMBEDDINGS block in the CLI output (see {raw_dir}/cli_debug.log)")
    block = m.group(1)
    shape = [int(x) for x in re.search(r"Shape: \[(\d+), (\d+)\]", block).groups()]
    first = floats(re.search(r"Token 0 \(first 16 values\):(.*)", block).group(1))
    last = floats(re.search(r"Token 0 \(last 16 values\):(.*)", block).group(1))
    st = re.search(r"Stats: mean=(\S+), std=(\S+), min=(\S+), max=(\S+), sum=(\S+)", block)
    cli_stats = dict(zip(("mean", "std", "min", "max", "sum"), (float(x.rstrip(",")) for x in st.groups())))

    # 2. the ctypes dump from the same build
    npy = raw_dir / "ctypes_dump.npy"
    dump_cmd = [sys.executable, str(DUMP), "--image", str(args.image), "--out", str(npy),
                "--lib-dir", str(args.bin_dir), "--model", args.model, "--mmproj", args.mmproj]
    if args.pruned_abi:
        dump_cmd += ["--pruned-abi", "--visual-keep", "1.0", "--visual-prune-method", "none"]
    subprocess.run(dump_cmd, check=True)
    emb = np.load(npy)

    d_first = [round(float(x), 6) for x in emb[0, :16]]
    d_last = [round(float(x), 6) for x in emb[0, -16:]]
    max_abs = max(abs(a - b) for a, b in zip(first + last, d_first + d_last))
    values_equal = (first == d_first) and (last == d_last)
    shape_ok = shape == [emb.shape[1], emb.shape[0]]
    e64 = emb.astype(np.float64)
    dump_stats = {"mean": float(e64.mean()), "std": float(e64.std()), "min": float(e64.min()),
                  "max": float(e64.max()), "sum": float(e64.sum())}

    out = {
        "tag": args.tag, "timestamp": ts,
        "purpose": "archive the cross-check between the ctypes dump and the CLI's "
                   "MTMD_DEBUG_EMBEDDINGS print (July 2026 check was not saved)",
        "binary": {"bin_dir": str(args.bin_dir), "version": version_line, "pruned_abi": args.pruned_abi},
        "files": {"image": {"path": str(args.image), "sha256": sha256(args.image)},
                  "model_sha256": sha256(Path(args.model)), "mmproj_sha256": sha256(Path(args.mmproj)),
                  "ctypes_dump_sha256": sha256(npy)},
        "cli_command": cli_cmd, "dump_command": dump_cmd,
        "cli": {"shape_n_embd_n_tokens": shape, "token0_first16": first, "token0_last16": last,
                "stats_float32": cli_stats},
        "ctypes_dump": {"shape_n_tokens_n_embd": list(emb.shape), "token0_first16": d_first,
                        "token0_last16": d_last, "stats_float64": dump_stats},
        "comparison": {
            "shape_matches": shape_ok,
            "token0_32_values_equal_at_6_decimals": values_equal,
            "token0_max_abs_diff": max_abs,
            "stats_abs_diff": {k: abs(cli_stats[k] - dump_stats[k]) for k in cli_stats},
        },
        "verdict": "PASS" if (values_equal and shape_ok) else "FAIL",
        "raw_dir": str(raw_dir.relative_to(REPO_ROOT)),
    }
    path = REPO_ROOT / "results" / f"{ts}_{args.tag}.json"
    path.write_text(json.dumps(out, indent=1) + "\n")
    print(f"[crosscheck] {out['verdict']} -> {path.relative_to(REPO_ROOT)}")
    print(json.dumps(out["comparison"], indent=1))
    if out["verdict"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
