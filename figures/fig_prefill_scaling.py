#!/usr/bin/env python3
"""Prefill time against prompt tokens, per backend configuration.

Reads: the newest results/*_followup_analysis.json (or the path given as the
       first argument), section cold_latency: rows[].n_prompt_tokens and
       rows[].prefill_ms_mean (prefill = prompt_eval_ms - encode_ms per run),
       and fit_vs_prompt_tokens.prefill.
Left panel: each configuration normalized to its own unpruned cell, with the
linear reference (dashed) and the fitted line C + a*N. Right panel: the fitted
token-independent share C / prefill(keep=1.0).
Writes figures/fig_prefill_scaling.pdf (or the path given as second argument).
"""

import argparse
import glob
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import vtp_style as S

CONFIGS = [  # key in cold_latency, label, color, marker
    ("july_m4_cpu", "M4 Pro CPU", "#0072B2", "o"),
    ("july_x86_cpu", "x86 CPU", "#D55E00", "s"),
    ("m5_cpu", "M5 CPU", "#56B4E9", "D"),
    ("m5_metal_Q4_K_M", "M5 GPU (Metal)", "#CC79A7", "v"),
    ("july_p100_cuda", "P100 (CUDA)", "#009E73", "^"),
]


def load(path=None):
    if path is None:
        hits = sorted(glob.glob(os.path.join(S.RESULTS, "*_followup_analysis.json")))
        if not hits:
            raise SystemExit("no results/*_followup_analysis.json found -- run "
                             "scripts/followup_analysis.py without --no-write first, or pass the "
                             "path of an analysis JSON as the first argument")
        path = hits[-1]
    full = S.load_json(path)
    cold = full["cold_latency"]
    # the M5 rows follow the paper: the session with randomized cell order when it exists
    # (NOTES.md amendment 11), else the latest CPU sweep
    cold["m5_cpu"] = (cold.get("m5_cpu_Q4_K_M_p11") or cold.get("m5_cpu_Q4_K_M_rep3")
                      or cold.get("m5_cpu_Q4_K_M_rep2") or cold.get("m5_cpu_Q4_K_M"))
    # Metal: prefill from the encoder time measured alone when that exists (NOTES.md amendment 14)
    # logged encoder time: validated for fresh processes by the encoder-sync test (NOTES.md, Amendment 16)
    for k in ("m5_metal_Q4_K_M_p11",):
        if cold.get(k):
            cold["m5_metal_Q4_K_M"] = cold[k]
            break
    # P100 cells below 5% keep: measured, shown as open markers, not part of the fit
    cold["_p100_below_5pct"] = [r for r in full.get("july_extension_cells_machine_state", {}).get("july_p100_cuda", [])
                                if r["keep"] < 0.05]
    return cold


def cli(doc, default_pdf):
    """The two optional positional arguments of this script and fig_ttft_breakdown.py
    (same order as before; argparse only adds --help)."""
    ap = argparse.ArgumentParser(description=doc, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("analysis_json", nargs="?", default=None,
                    help="default: the newest results/*_followup_analysis.json")
    ap.add_argument("out_pdf", nargs="?", default=os.path.join(S.REPO, "figures", default_pdf),
                    help=f"default: figures/{default_pdf}")
    return ap.parse_args()


def main():
    args = cli(__doc__, "fig_prefill_scaling.pdf")
    cold = load(args.analysis_json)
    out = args.out_pdf
    S.apply_style()
    # the paper prints this figure at about 60% of the text width, so fonts are set larger than
    # the shared style
    plt.rcParams.update({"font.size": 11, "axes.labelsize": 11, "xtick.labelsize": 10,
                         "ytick.labelsize": 10, "legend.fontsize": 9.5})
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(6.6, 2.75), gridspec_kw={"width_ratios": [1.45, 1]})

    ax.plot([0, 1], [0, 1], ls="--", color=S.GRAY_DARK, lw=0.9, zorder=1)
    ax.text(0.24, 0.16, "linear reference", rotation=34, color=S.GRAY_DARK, fontsize=8.5, ha="center", va="center")
    labels, shares, colors, cis = [], [], [], []
    for key, label, color, marker in CONFIGS:
        s = cold.get(key)
        if not s:
            continue
        rows = s["rows"]
        n1, t1 = rows[0]["n_prompt_tokens"], rows[0]["prefill_ms_mean"]
        x = np.array([r["n_prompt_tokens"] / n1 for r in rows])
        y = np.array([r["prefill_ms_mean"] / t1 for r in rows])
        fit = s["fit_vs_prompt_tokens"]["prefill"]
        xs = np.linspace(0, 1, 50)
        ax.plot(xs, (fit["F_intercept_ms"] + fit["c_ms_per_token"] * xs * n1) / t1, color=color, lw=0.8, alpha=0.6, zorder=2)
        ax.plot(x, y, ls="none", marker=marker, color=color, label=label, zorder=3)
        if key == "july_p100_cuda" and cold.get("_p100_below_5pct"):
            n_text = n1 - 576
            ax.plot([(r["K"] + n_text) / n1 for r in cold["_p100_below_5pct"]],
                    [r["prefill_ms_mean"] / t1 for r in cold["_p100_below_5pct"]],
                    ls="none", marker=marker, mfc="none", mec=color, zorder=3)
        labels.append(label)
        shares.append(100 * fit["C_share_of_unpruned"])
        cis.append([100 * v for v in fit.get("C_share_ci95", [fit["C_share_of_unpruned"]] * 2)])
        colors.append(color)
    ax.set_xlim(0, 1.03)
    ax.set_ylim(0, 1.06)
    ax.set_xlabel("prompt tokens, relative to keep = 1.0")
    ax.set_ylabel("prefill time, relative to keep = 1.0")
    ax.legend(loc="lower right", handletextpad=0.3, borderaxespad=0.3, labelspacing=0.2)
    ax.grid(True)

    ypos = np.arange(len(labels))[::-1]
    bx.barh(ypos, shares, color=colors, height=0.6)
    # 95% interval of the fitted intercept (six-point fit, t distribution with 4 degrees of freedom)
    bx.errorbar(shares, ypos, xerr=[[sh - c[0] for sh, c in zip(shares, cis)], [c[1] - sh for sh, c in zip(shares, cis)]],
                fmt="none", ecolor=S.INK, elinewidth=0.8, capsize=2)
    bx.axvline(0, color=S.INK, lw=0.7)
    for yv, sh, c in zip(ypos, shares, cis):
        bx.text(max(c[1], 0) + 1.5, yv, f"{sh:.1f}%", va="center", fontsize=9.5)
    bx.set_yticks(ypos)
    bx.set_yticklabels(labels)
    bx.set_xlim(min(-5, min(c[0] for c in cis) - 2), max(c[1] for c in cis) + 16)
    bx.set_xlabel("fitted intercept as share of\nunpruned prefill, $C/T(1)$ (%)")
    fig.tight_layout(w_pad=1.5)
    fig.savefig(out)
    print("wrote", out)


if __name__ == "__main__":
    main()
