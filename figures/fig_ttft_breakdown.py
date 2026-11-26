#!/usr/bin/env python3
"""Time to first token split into vision encoder and LLM prefill.

Reads: the newest results/*_followup_analysis.json (or the path given as the
       first argument), section cold_latency: rows[].encode_ms_mean,
       rows[].prefill_ms_mean, rows[].ttft_ms_mean at keep 1.0, 0.25, 0.05.
One group of three bars per configuration, each normalized to that
configuration's unpruned TTFT; the absolute TTFT is printed above each bar.
Writes figures/fig_ttft_breakdown.pdf (or the path given as second argument).
"""

import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import vtp_style as S
from fig_prefill_scaling import CONFIGS, cli, load

KEEPS = [1.0, 0.25, 0.05]


def main():
    args = cli(__doc__, "fig_ttft_breakdown.pdf")
    cold = load(args.analysis_json)
    out = args.out_pdf
    S.apply_style()
    fig, ax = plt.subplots(figsize=(6.6, 2.5))
    xt, xl, x = [], [], 0.0
    for key, label, color, _ in CONFIGS:
        s = cold.get(key)
        if not s:
            continue
        rows = {r["keep"]: r for r in s["rows"]}
        base = rows[1.0]["ttft_ms_mean"]
        for j, k in enumerate(KEEPS):
            r = rows[k]
            enc, pre = r["encode_ms_mean"] / base, r["prefill_ms_mean"] / base
            ax.bar(x, enc, width=0.8, color=S.GRAY_DARK)
            ax.bar(x, pre, width=0.8, bottom=enc, color=color, alpha=0.85)
            t = r["ttft_ms_mean"]
            ax.text(x, enc + pre + 0.02, f"{t / 1000:.2f} s" if t < 10000 else f"{t / 1000:.1f} s",
                    ha="center", va="bottom", fontsize=6.5)
            ax.text(x, -0.045, f"{k:g}", ha="center", va="top", fontsize=7)
            x += 0.9
        xt.append(x - 0.9 * 2)
        xl.append(label)
        x += 0.7
    ax.set_xticks(xt)
    ax.set_xticklabels(xl)
    ax.tick_params(axis="x", length=0, pad=12)
    ax.set_ylim(0, 1.16)
    ax.set_ylabel("time to first token,\nrelative to keep = 1.0")
    ax.text(-0.75, -0.045, "keep", ha="right", va="top", fontsize=7)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=S.GRAY_DARK, label="vision encoder"),
                       Patch(facecolor="white", edgecolor=S.INK, label="LLM prefill (colour = configuration)")],
              loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, handlelength=1.0, columnspacing=1.5)
    fig.savefig(out)
    print("wrote", out)


if __name__ == "__main__":
    main()
