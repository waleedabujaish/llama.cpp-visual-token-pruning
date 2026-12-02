#!/usr/bin/env python3
"""The Metal staircase: prompt-processing time against batch size on the M5 GPU build.

Reads: the newest results/*_followup_analysis.json (or the path given as the first
       argument), section metal_small_batches_exploratory:
         llama_bench_single_call.rows[] (n_prompt, prefill_ms_mean)   -> left panel
         fresh_process.rows[]           (K, prefill_ms_mean)          -> right panel
These are the values of paper_tables/generated/tab_metalfine_bench.tex and
tab_metalfine_fresh.tex; the figure adds no measurement.
Writes figures/fig_metal_staircase.pdf (or the path given as the second argument).
"""

import argparse
import glob
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import vtp_style as S

METAL = "#CC79A7"   # the Metal colour of fig_prefill_scaling


def cli():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("analysis_json", nargs="?", default=None,
                    help="default: the newest results/*_followup_analysis.json")
    ap.add_argument("out_pdf", nargs="?", default=os.path.join(S.REPO, "figures", "fig_metal_staircase.pdf"),
                    help="default: figures/fig_metal_staircase.pdf")
    return ap.parse_args()


def main():
    args = cli()
    src = args.analysis_json
    if src is None:
        hits = sorted(glob.glob(os.path.join(S.RESULTS, "*_followup_analysis.json")))
        if not hits:
            raise SystemExit("no results/*_followup_analysis.json found -- run scripts/followup_analysis.py "
                             "first, or pass the path of an analysis JSON as the first argument")
        src = hits[-1]
    d = S.load_json(src)["metal_small_batches_exploratory"]
    bench = sorted(d["llama_bench_single_call"]["rows"], key=lambda r: r["n_prompt"])
    fresh = sorted(d["fresh_process"]["rows"], key=lambda r: r["K"])

    S.apply_style()
    plt.rcParams.update({"font.size": 10, "axes.labelsize": 10, "xtick.labelsize": 9,
                         "ytick.labelsize": 9, "legend.fontsize": 9})
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(6.9, 2.7), gridspec_kw={"width_ratios": [1.5, 1]})

    x = [r["n_prompt"] for r in bench]
    y = [r["prefill_ms_mean"] for r in bench]
    for edge in (128, 256, 384, 512):
        ax.axvline(edge + 0.5, color=S.GRAY_LIGHT, lw=0.7, ls=":", zorder=1)
    ax.plot(x, y, color=METAL, marker="v", lw=0.9, zorder=3)
    ax.set_xticks([0, 128, 256, 384, 512])
    ax.set_xlim(-8, 530)
    ax.set_ylim(0, max(y) * 1.08)
    ax.set_xlabel("tokens in one decode call ($N$)")
    ax.set_ylabel("prompt-processing time (ms)")
    ax.set_title("llama-bench, one call", loc="left")
    ax.grid(True, axis="y")

    kx = [r["K"] for r in fresh]
    ky = [r["prefill_ms_mean"] for r in fresh]
    bx.axvline(128.5, color=S.GRAY_LIGHT, lw=0.7, ls=":", zorder=1)
    bx.axvline(256.5, color=S.GRAY_LIGHT, lw=0.7, ls=":", zorder=1)
    bx.plot(kx, ky, color=METAL, marker="v", lw=0.9, zorder=3)
    bx.set_xticks([0, 64, 128, 192, 256])
    bx.set_xlim(-6, 270)
    bx.set_ylim(0, max(ky) * 1.08)
    bx.set_xlabel("visual tokens in the image batch ($K$)")
    bx.set_ylabel("prefill (ms)")
    bx.set_title("fresh processes, full pipeline", loc="left")
    bx.grid(True, axis="y")

    fig.tight_layout(w_pad=1.6)
    fig.savefig(args.out_pdf, metadata={"CreationDate": None})
    print("wrote", args.out_pdf, "from", os.path.relpath(src, S.REPO))


if __name__ == "__main__":
    main()
