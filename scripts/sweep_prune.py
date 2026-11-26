#!/usr/bin/env python3
"""Keep-ratio sweep driver for the visual-token-pruning feature.

Runs bench_baseline.py once per keep ratio against build-prune, with the
frozen G2 protocol (--cooldown-s 30, same flags otherwise) plus
--visual-keep/--visual-prune-method. Resumable at cell granularity: each
cell is one bench_baseline.py invocation that writes its own timestamped
JSON only on successful completion, so a crash mid-sweep loses at most
one in-progress cell, not prior ones. Skip logic here looks for an
existing results/*_<tag-prefix>_keep<r>.json before invoking a cell.

The committed results already hold every cell of the default tag prefix
(p2_sweep), so with the default prefix nothing is measured: each cell is
reported as skipped, with the file that caused it. Pass your own
--tag-prefix to measure. There is deliberately no --force: a second file
with the same tag would be read as a duplicate cell by sweep_analysis.py
and figures/vtp_style.py.

Does not compute the prune-overhead isolation or the H1/H2 analysis --
those are derived from the sweep's own (K, encode_ms) points across all
cells afterward (see NOTES.md), not measured as a separate cell.
"""

import argparse
import glob
import os
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


def cell_results(tag):
    """Existing result files for a cell tag (empty list: the cell has not been run)."""
    return sorted(glob.glob(str(REPO_ROOT / "results" / f"*_{tag}.json")))


def main():
    ap = argparse.ArgumentParser()
    # Same convention as bench_baseline.py: LLAMA_CPP_DIR, else a sibling ../llama.cpp checkout.
    llama_cpp_dir = os.environ.get("LLAMA_CPP_DIR", str(REPO_ROOT.parent / "llama.cpp"))
    ap.add_argument("--bin", default=llama_cpp_dir + "/build-prune/bin/llama-mtmd-cli")
    ap.add_argument("--llama-repo", default=llama_cpp_dir)
    ap.add_argument("--model", default=None, help="forwarded to bench_baseline.py --model if set "
                    "(e.g. a different GGUF quantization)")
    ap.add_argument("--mmproj", default=None, help="forwarded to bench_baseline.py --mmproj if set")
    ap.add_argument("--threads", type=int, default=None,
                    help="forwarded to bench_baseline.py --threads if set (frozen default: 8); "
                         "this is the only supported way to change the thread count -- "
                         "bench_baseline.py rejects -t/-tb passed through --extra-arg")
    ap.add_argument("--ratios", default="1.0,0.75,0.5,0.25,0.1,0.05")
    ap.add_argument("--prompt", default=None, help="forwarded to bench_baseline.py --prompt if set "
                    "(default: bench_baseline.py's frozen 17-token prompt)")
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--cooldown-s", type=float, default=30.0)
    ap.add_argument("--tag-prefix", default="p2_sweep")
    ap.add_argument("--platform-tag", required=True,
                    help="forwarded to bench_baseline.py -- see its --platform-tag help. Required: "
                         "name the machine/backend the run is made on (tags in the existing result "
                         "files: apple-m4-pro-dedicated, github-actions-x86-shared, "
                         "kaggle-gpu-tesla-p100-pcie-16gb, apple-m5-air-cpu, apple-m5-air-metal)")
    ap.add_argument("--build-desc", default=None,
                    help="forwarded to bench_baseline.py's --build-desc if set, else its default")
    ap.add_argument("--extra-arg", action="append", default=[],
                    help="additional llama-mtmd-cli flag forwarded to every cell, on top of the "
                         "--visual-keep/--visual-prune-method flags this driver already adds -- "
                         "repeatable, e.g. --extra-arg=-ngl --extra-arg=999 for a GPU build")
    ap.add_argument("--dry-run", action="store_true", help="print what would run, do nothing")
    args = ap.parse_args()

    ratios = [float(r) for r in args.ratios.split(",")]
    n_skipped = 0
    for r in ratios:
        tag = f"{args.tag_prefix}_keep{r:g}"
        existing = cell_results(tag)
        if existing:
            n_skipped += 1
            print(f"[sweep] {tag}: SKIPPED, not measured -- a result for this tag already exists: "
                  f"{Path(existing[0]).relative_to(REPO_ROOT)}. Pass a different --tag-prefix to "
                  f"measure this cell yourself.", flush=True)
            continue

        cmd = [
            sys.executable, str(REPO_ROOT / "scripts" / "bench_baseline.py"),
            "--bin", args.bin, "--llama-repo", args.llama_repo,
            "--cooldown-s", str(args.cooldown_s),
            "--warmup", str(args.warmup), "--runs", str(args.runs),
            "--tag", tag, "--platform-tag", args.platform_tag,
            "--extra-arg=--visual-keep", f"--extra-arg={r}",
            "--extra-arg=--visual-prune-method", "--extra-arg=cls",
        ]
        for extra in args.extra_arg:
            cmd.append(f"--extra-arg={extra}")
        if args.build_desc is not None:
            cmd += ["--build-desc", args.build_desc]
        if args.model is not None:
            cmd += ["--model", args.model]
        if args.mmproj is not None:
            cmd += ["--mmproj", args.mmproj]
        if args.threads is not None:
            cmd += ["--threads", str(args.threads)]
        if args.prompt is not None:
            cmd += ["--prompt", args.prompt]
        print(f"[sweep] {tag}: {' '.join(cmd)}", flush=True)
        if args.dry_run:
            continue
        r_ = subprocess.run(cmd)
        if r_.returncode != 0:
            print(f"[sweep] {tag}: FAILED (exit {r_.returncode}) -- stopping sweep, rerun this "
                  f"script to resume (completed cells are skipped)", flush=True)
            sys.exit(1)

    if args.dry_run:
        print("[sweep] dry-run complete")
        return
    print(f"[sweep] all cells complete ({len(ratios) - n_skipped} measured in this run, "
          f"{n_skipped} skipped because a result file already exists)")
    if n_skipped == len(ratios):
        print(f"[sweep] NOTHING WAS MEASURED: every cell of tag prefix '{args.tag_prefix}' already "
              f"has a result file (the committed results use the default prefix). Re-run with "
              f"your own --tag-prefix.")


if __name__ == "__main__":
    main()
