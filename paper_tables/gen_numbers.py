#!/usr/bin/env python3
"""Generate every number and table of the manuscript from result files.

Reads the newest results/*_followup_analysis.json (written by
scripts/followup_analysis.py) plus a few July result files, and writes

    paper/generated/numbers.tex      one \\newcommand per scalar used in the text
    paper/generated/tab_*.tex        table bodies
    paper/generated/PROVENANCE.tsv   macro or table cell -> source file -> field

The manuscript contains no hand-typed measured values: it \\input's these
files. A value whose source run does not exist yet expands to \\pending.

Usage (from the repository root):  .venv/bin/python paper/gen_numbers.py
"""

import glob
import json
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
RES = REPO / "results"
OUT = REPO / "paper" / "generated"

MACROS, PROV = {}, []


def latest(pattern):
    hits = sorted(glob.glob(str(RES / pattern)))
    return Path(hits[-1]) if hits else None


def macro(name, value, source, field):
    assert re.fullmatch(r"[A-Za-z]+", name), name
    assert name not in MACROS, f"duplicate macro {name}"
    MACROS[name] = value
    PROV.append((f"\\{name}", str(value), source, field))


def pend(name, source="(not run yet)", field=""):
    macro(name, r"\pending", source, field)


def f0(x):
    t = f"{abs(x):,.0f}".replace(",", "{,}")
    return t if x >= 0 or t == "0" else "\\ensuremath{-}" + t


def f1(x):
    return f"{x:.1f}"


def f2(x):
    return f"{x:.2f}"


def pct(x, d=1):
    t = f"{abs(100 * x):.{d}f}"
    return t if x >= 0 or float(t) == 0 else "\\ensuremath{-}" + t


def _span(lo_txt, hi_txt, lo_value):
    """A range for a table cell: an en dash, or 'to' when the lower end is negative
    (a minus sign next to an en dash is hard to read)."""
    return f"{lo_txt} to {hi_txt}" if lo_value < 0 else f"{lo_txt}--{hi_txt}"


def signed(x, d=1):
    return f"{x:+.{d}f}".replace("-", "\\ensuremath{-}").replace("+", "\\ensuremath{+}")


def ci(lo, hi, d=1):
    return f"[{signed(lo, d)}, {signed(hi, d)}]"


# --------------------------------------------------------------------- load
# default: newest analysis in results/; an explicit path (e.g. an interim analysis under
# scratch/analysis/) can be given as the first argument
if len(sys.argv) > 1:
    fa_path = Path(sys.argv[1]).resolve()
else:
    fa_path = latest("*_followup_analysis.json")
if fa_path is None or not fa_path.exists():
    sys.exit("no followup_analysis.json yet: run scripts/followup_analysis.py first")
FA = json.loads(fa_path.read_text())
FA_SRC = str(fa_path.relative_to(REPO))
# runs of 2026-11-26/27 (NOTES.md Amendments 15-19): scripts/finalization_analysis.py
_fin_path = latest("*_finalization_analysis.json")
FIN = json.loads(_fin_path.read_text()) if _fin_path else {}
FIN_SRC = str(_fin_path.relative_to(REPO)) if _fin_path else "(not run yet)"
cold = FA["cold_latency"]



def _pick(*keys):
    """First key that exists in cold_latency (the last one if none does)."""
    for k in keys:
        if k in cold:
            return k
    return keys[-1]


# The M5 CPU sweeps used in the text are those of the quiet session (NOTES.md amendment 9: AC power,
# nothing else running, all three quantizations in one session). The earlier sweeps of the same day
# are reported next to them (EARLIER).
PLATFORMS = [  # macro prefix, key in cold_latency, table label
    ("mfour", "july_m4_cpu", "M4 Pro CPU"),
    ("xeon", "july_x86_cpu", "x86 CPU"),
    ("pone", "july_p100_cuda", "P100 (CUDA)"),
    ("mfive", _pick("m5_cpu_Q4_K_M_p11", "m5_cpu_Q4_K_M_rep3", "m5_cpu_Q4_K_M_rep2", "m5_cpu_Q4_K_M"), "M5 CPU"),
    # Metal: prefill from the encoder time measured alone when that measurement exists (NOTES.md
    # amendment 14); the sweep with the encoder time as logged is kept as "metallogged"
    # Metal fresh processes: encoder time as logged, validated by the encoder-sync test of P17 (NOTES.md,
    # Amendment 16); the correction with the encoder timed alone is kept as "metalcorr" (withdrawn)
    ("metal", _pick("m5_metal_Q4_K_M_p11", "m5_metal_Q4_K_M"), "M5 GPU (Metal)"),
]
# Q4_K_M sweep of the quiet session: the reference of the quantization comparison (Q8_0 and Q2_K
# ran directly after it), whatever the main M5 CPU row is
QFOUR_KEY = _pick("m5_cpu_Q4_K_M_rep3", "m5_cpu_Q4_K_M_rep2", "m5_cpu_Q4_K_M")
QUANTS = [("qeight", _pick("m5_cpu_Q8_0_rep2", "m5_cpu_Q8_0"), "Q8\\_0"),
          ("qtwo", _pick("m5_cpu_Q2_K_rep2", "m5_cpu_Q2_K"), "Q2\\_K")]
_USED = {k for _, k, _ in PLATFORMS + QUANTS}
EARLIER = [(p_, k_, l_) for p_, k_, l_ in [
    ("mfivefirst", "m5_cpu_Q4_K_M", "CPU, Q4\\_K\\_M, first session"),
    ("mfivesecond", "m5_cpu_Q4_K_M_rep2", "CPU, Q4\\_K\\_M, second session"),
    ("mfivethird", "m5_cpu_Q4_K_M_rep3", "CPU, Q4\\_K\\_M, third session"),
    ("metalfirst", "m5_metal_Q4_K_M", "GPU (Metal), first session"),
    ("metalcorr", "m5_metal_Q4_K_M_p11_encalone", "GPU (Metal), fourth session, withdrawn encoder correction"),
    ("metallogged", "m5_metal_Q4_K_M_p11", "GPU (Metal), fourth session, encoder as logged"),
    ("qeightfirst", "m5_cpu_Q8_0", "CPU, Q8\\_0, first session"),
    ("qtwofirst", "m5_cpu_Q2_K", "CPU, Q2\\_K, first session")] if k_ not in _USED and k_ in cold]


def sweep_macros(prefix, key):
    names = ["FitC", "FitA", "FitShare", "FitCtok", "FitRsq", "TtftFitC", "TtftFitShare",
             "PrefillBase", "TtftBase", "EncBase", "EncShareBase", "EncShareMin",
             "PrefillSpeedMin", "TtftSpeedMin", "WallSpeedMin", "PrefillMin", "TtftMin",
             "FracPrefillLo", "FracPrefillHi", "FracTtftLo", "FracTtftHi", "DecodeGain",
             "DecodeBase", "DecodeMin", "FitShareLo", "FitShareHi", "FitCSe", "FitCLo", "FitCHi",
             "ResidRms", "ResidMaxMs", "SdMaxMs", "LooShareLo", "LooShareHi", "ResidShare",
             "TtftSpeedQuarter", "PrefillSpeedQuarter", "PrefillQuarter", "TtftSdMin"]
    if key not in cold:
        for n in names:
            pend(prefix + n)
        return
    s = cold[key]
    src = f"{FA_SRC} :: cold_latency.{key}"
    rows = {r["keep"]: r for r in s["rows"]}
    fp, ft = s["fit_vs_prompt_tokens"]["prefill"], s["fit_vs_prompt_tokens"]["ttft"]
    kmin = min(rows)
    pr = [r for r in s["rows"] if r["keep"] < 1]
    macro(prefix + "FitC", f0(fp["F_intercept_ms"]), src, "fit_vs_prompt_tokens.prefill.F_intercept_ms")
    macro(prefix + "FitA", f2(fp["c_ms_per_token"]), src, "fit_vs_prompt_tokens.prefill.c_ms_per_token")
    macro(prefix + "FitShare", pct(fp["C_share_of_unpruned"]), src, "fit_vs_prompt_tokens.prefill.C_share_of_unpruned")
    macro(prefix + "FitCtok", f0(fp["F_in_token_equivalents"]), src, "fit_vs_prompt_tokens.prefill.F_in_token_equivalents")
    macro(prefix + "FitRsq", f"{fp['r2']:.3f}", src, "fit_vs_prompt_tokens.prefill.r2")
    macro(prefix + "TtftFitC", f0(ft["F_intercept_ms"]), src, "fit_vs_prompt_tokens.ttft.F_intercept_ms")
    macro(prefix + "TtftFitShare", pct(ft["C_share_of_unpruned"]), src, "fit_vs_prompt_tokens.ttft.C_share_of_unpruned")
    if ft.get("C_share_ci95"):
        macro(prefix + "TtftFitShareLo", pct(ft["C_share_ci95"][0]), src, "fit_vs_prompt_tokens.ttft.C_share_ci95[0]")
        macro(prefix + "TtftFitShareHi", pct(ft["C_share_ci95"][1]), src, "fit_vs_prompt_tokens.ttft.C_share_ci95[1]")
        # half-widths of the two fit intervals, in points (for the abstract)
        macro(prefix + "TtftFitShareHw", f0(100 * (ft["C_share_ci95"][1] - ft["C_share_ci95"][0]) / 2), src,
              "(fit_vs_prompt_tokens.ttft.C_share_ci95[1] - [0]) / 2 * 100")
        if fp.get("C_share_ci95"):
            macro(prefix + "FitShareHw", f0(100 * (fp["C_share_ci95"][1] - fp["C_share_ci95"][0]) / 2), src,
                  "(fit_vs_prompt_tokens.prefill.C_share_ci95[1] - [0]) / 2 * 100")
    macro(prefix + "PrefillBase", f0(rows[1.0]["prefill_ms_mean"]), src, "rows[keep=1].prefill_ms_mean")
    macro(prefix + "TtftBase", f0(rows[1.0]["ttft_ms_mean"]), src, "rows[keep=1].ttft_ms_mean")
    macro(prefix + "EncBase", f0(rows[1.0]["encode_ms_mean"]), src, "rows[keep=1].encode_ms_mean")
    if 0.75 in rows:   # logged encoder time at keep 0.75 (contains the selection step)
        macro(prefix + "EncThreeQuarter", f0(rows[0.75]["encode_ms_mean"]), src, "rows[keep=0.75].encode_ms_mean")
    macro(prefix + "EncShareBase", pct(rows[1.0]["encoder_share_of_ttft"]), src, "rows[keep=1].encoder_share_of_ttft")
    macro(prefix + "EncShareMin", pct(rows[kmin]["encoder_share_of_ttft"]), src, f"rows[keep={kmin}].encoder_share_of_ttft")
    macro(prefix + "PrefillSpeedMin", f1(rows[kmin]["speedup_prefill"]), src, f"rows[keep={kmin}].speedup_prefill")
    macro(prefix + "TtftSpeedMin", f1(rows[kmin]["speedup_ttft"]), src, f"rows[keep={kmin}].speedup_ttft")
    if rows[kmin].get("speedup_wall_process"):
        macro(prefix + "WallSpeedMin", f1(rows[kmin]["speedup_wall_process"]), src, f"rows[keep={kmin}].speedup_wall_process")
    else:
        pend(prefix + "WallSpeedMin")
    macro(prefix + "PrefillMin", f0(rows[kmin]["prefill_ms_mean"]), src, f"rows[keep={kmin}].prefill_ms_mean")
    macro(prefix + "TtftMin", f0(rows[kmin]["ttft_ms_mean"]), src, f"rows[keep={kmin}].ttft_ms_mean")
    macro(prefix + "TtftSdMin", f0(rows[kmin]["ttft_ms_std"]), src, f"rows[keep={kmin}].ttft_ms_std")
    if 0.25 in rows:
        macro(prefix + "TtftSpeedQuarter", f1(rows[0.25]["speedup_ttft"]), src, "rows[keep=0.25].speedup_ttft")
        macro(prefix + "PrefillSpeedQuarter", f1(rows[0.25]["speedup_prefill"]), src, "rows[keep=0.25].speedup_prefill")
        macro(prefix + "PrefillQuarter", f0(rows[0.25]["prefill_ms_mean"]), src, "rows[keep=0.25].prefill_ms_mean")
        if 0.1 in rows:
            macro(prefix + "TtftAtTenth", f0(rows[0.1]["ttft_ms_mean"]), src, "rows[keep=0.1].ttft_ms_mean")
    else:
        pend(prefix + "TtftSpeedQuarter"); pend(prefix + "PrefillSpeedQuarter"); pend(prefix + "PrefillQuarter")
    macro(prefix + "FracPrefillLo", pct(min(r["fraction_prefill"] for r in pr), 0), src, "min rows[keep<1].fraction_prefill")
    macro(prefix + "FracPrefillHi", pct(max(r["fraction_prefill"] for r in pr), 0), src, "max rows[keep<1].fraction_prefill")
    macro(prefix + "FracTtftLo", pct(min(r["fraction_ttft"] for r in pr), 0), src, "min rows[keep<1].fraction_ttft")
    macro(prefix + "FracTtftHi", pct(max(r["fraction_ttft"] for r in pr), 0), src, "max rows[keep<1].fraction_ttft")
    macro(prefix + "DecodeGain", f1(s["decode_gain_keep1_to_min_pct"]), src, "decode_gain_keep1_to_min_pct")
    macro(prefix + "DecodeBase", f1(rows[1.0]["decode_tok_per_s_mean"]), src, "rows[keep=1].decode_tok_per_s_mean")
    macro(prefix + "DecodeMin", f1(rows[kmin]["decode_tok_per_s_mean"]), src, f"rows[keep={kmin}].decode_tok_per_s_mean")
    if "C_share_ci95" in fp:
        macro(prefix + "FitShareLo", pct(fp["C_share_ci95"][0]), src, "fit_vs_prompt_tokens.prefill.C_share_ci95[0]")
        macro(prefix + "FitShareHi", pct(fp["C_share_ci95"][1]), src, "fit_vs_prompt_tokens.prefill.C_share_ci95[1]")
        macro(prefix + "FitCSe", f0(fp["F_intercept_se_ms"]), src, "fit_vs_prompt_tokens.prefill.F_intercept_se_ms")
        macro(prefix + "FitCLo", f0(fp["F_intercept_ci95_ms"][0]), src, "fit_vs_prompt_tokens.prefill.F_intercept_ci95_ms[0]")
        macro(prefix + "FitCHi", f0(fp["F_intercept_ci95_ms"][1]), src, "fit_vs_prompt_tokens.prefill.F_intercept_ci95_ms[1]")
        macro(prefix + "ResidRms", f0(fp["residual_rms_ms"]), src, "fit_vs_prompt_tokens.prefill.residual_rms_ms")
        macro(prefix + "ResidMaxMs", f0(max(abs(v) for v in fp["residuals_ms"])), src, "max |fit_vs_prompt_tokens.prefill.residuals_ms|")
        macro(prefix + "SdMaxMs", f0(fp["within_cell_std_max_ms"]), src, "fit_vs_prompt_tokens.prefill.within_cell_std_max_ms")
        macro(prefix + "ResidShare", f1(100 * max(abs(v) for v in fp["residuals_ms"]) / rows[1.0]["prefill_ms_mean"]), src,
              "max |fit_vs_prompt_tokens.prefill.residuals_ms| / rows[keep=1].prefill_ms_mean")
    else:
        for n in ("FitShareLo", "FitShareHi", "FitCSe", "FitCLo", "FitCHi", "ResidRms", "ResidMaxMs", "SdMaxMs", "ResidShare"):
            pend(prefix + n)
    if "C_share_leave_one_out_range" in fp:
        macro(prefix + "LooShareLo", pct(fp["C_share_leave_one_out_range"][0]), src, "fit_vs_prompt_tokens.prefill.C_share_leave_one_out_range[0]")
        macro(prefix + "LooShareHi", pct(fp["C_share_leave_one_out_range"][1]), src, "fit_vs_prompt_tokens.prefill.C_share_leave_one_out_range[1]")
    else:
        pend(prefix + "LooShareLo"); pend(prefix + "LooShareHi")


for prefix, key, _ in PLATFORMS + QUANTS:
    sweep_macros(prefix, key)

# earlier M5 CPU sweeps of the same day, reported next to the quiet-session ones
for prefix, key, _ in EARLIER:
    sweep_macros(prefix, key)
sweep_macros("qfour", QFOUR_KEY)
sweep_macros("mfivetfour", "m5_cpu_Q4_K_M_t4")
# fixed share of the M5 CPU over all its Q4_K_M sweeps of the day (range over sessions)
_m5_all = [cold[k]["fit_vs_prompt_tokens"]["prefill"]["C_share_of_unpruned"]
           for k in ("m5_cpu_Q4_K_M", "m5_cpu_Q4_K_M_rep2", "m5_cpu_Q4_K_M_rep3", "m5_cpu_Q4_K_M_p11") if k in cold]
macro("mfiveShareAllLo", pct(min(_m5_all)), FA_SRC, "min over the M5 CPU Q4_K_M sweeps of fit_vs_prompt_tokens.prefill.C_share_of_unpruned")
macro("mfiveShareAllHi", pct(max(_m5_all)), FA_SRC, "max over the M5 CPU Q4_K_M sweeps of fit_vs_prompt_tokens.prefill.C_share_of_unpruned")
macro("mfiveNsweeps", str(len(_m5_all)), FA_SRC, "number of M5 CPU Q4_K_M sweeps in cold_latency")
_mt_all = [cold[k]["fit_vs_prompt_tokens"]["prefill"]["C_share_of_unpruned"]
           for k in ("m5_metal_Q4_K_M", "m5_metal_Q4_K_M_p11") if k in cold]
macro("metalShareAllLo", pct(min(_mt_all)), FA_SRC, "min over the Metal sweeps of fit_vs_prompt_tokens.prefill.C_share_of_unpruned")
macro("metalShareAllHi", pct(max(_mt_all)), FA_SRC, "max over the Metal sweeps of fit_vs_prompt_tokens.prefill.C_share_of_unpruned")
macro("metalNsweeps", str(len(_mt_all)), FA_SRC, "number of Metal sweeps in cold_latency")


# ------------------------------------------------------------ latency tables
def tab_latency(platforms, fname):
    lines = []
    for i, (prefix, key, label) in enumerate(platforms):
        if key not in cold:
            lines.append(f"{label} & \\multicolumn{{9}}{{c}}{{\\pending}} \\\\")
            continue
        for j, r in enumerate(cold[key]["rows"]):
            cells = [label if j == 0 else "", f"{r['keep']:.2f}", str(r["K"]),
                     f"${f0(r['ttft_ms_mean'])} \\pm {f0(r['ttft_ms_std'])}$",
                     f0(r["encode_ms_mean"]),
                     f"${f0(r['prefill_ms_mean'])} \\pm {f0(r['prefill_ms_std'])}$",
                     f"{r['speedup_ttft']:.2f}", f"{r['speedup_prefill']:.2f}",
                     "---" if r["keep"] == 1 else pct(r["fraction_ttft"], 0),
                     "---" if r["keep"] == 1 else pct(r["fraction_prefill"], 0)]
            lines.append(" & ".join(cells) + " \\\\")
            PROV.append((f"{fname} row {label} keep={r['keep']}", "table row", r["source"],
                         "runs[].prompt_eval_ms, runs[].encode_ms (prefill = difference per run)"))
        if i < len(platforms) - 1:
            lines.append("\\midrule")
    (OUT / fname).write_text("\n".join(lines) + "\n")


# when each sweep was taken (shown in the fits table)
SESSION = {"july_m4_cpu": "Jul", "july_x86_cpu": "Jul", "july_p100_cuda": "Jul",
           "m5_cpu_Q4_K_M": "Nov, 1st", "m5_cpu_Q4_K_M_rep2": "Nov, 2nd", "m5_cpu_Q4_K_M_rep3": "Nov, 3rd",
           "m5_metal_Q4_K_M": "Nov, 1st", "m5_cpu_Q8_0": "Nov, 1st", "m5_cpu_Q2_K": "Nov, 1st",
           "m5_cpu_Q8_0_rep2": "Nov, 3rd", "m5_cpu_Q2_K_rep2": "Nov, 3rd",
           "m5_cpu_Q4_K_M_p11": "Nov, 4th", "m5_metal_Q4_K_M_p11": "Nov, 4th",
           "m5_metal_Q4_K_M_p11_encalone": "Nov, 4th", "m5_metal_Q4_K_M_encalone": "Nov, 1st"}


def tab_fits(fname):
    lines = []
    for prefix, key, label in PLATFORMS + QUANTS:
        if key not in cold:
            lines.append(f"{label} & \\multicolumn{{7}}{{c}}{{\\pending}} \\\\")
            continue
        s = cold[key]
        fp = s["fit_vs_prompt_tokens"]["prefill"]
        rows = {r["keep"]: r for r in s["rows"]}
        kmin = min(rows)
        lab = label if (prefix, key, label) in PLATFORMS else f"M5 CPU, {label}"
        if key == "july_p100_cuda":
            lab += "$^{\\ast}$"   # encoder time as logged on an asynchronous backend: see the caption
        share = pct(fp["C_share_of_unpruned"])
        if "C_share_ci95" in fp:
            share += f" [{pct(fp['C_share_ci95'][0])}, {pct(fp['C_share_ci95'][1])}]"
        lines.append(" & ".join([
            lab, SESSION.get(key, ""), f0(rows[1.0]["prefill_ms_mean"]), f0(fp["F_intercept_ms"]),
            f2(fp["c_ms_per_token"]), share,
            f1(100 * max(abs(v) for v in fp["residuals_ms"]) / rows[1.0]["prefill_ms_mean"])
            if "residuals_ms" in fp else "--",
            f"{rows[kmin]['speedup_prefill']:.1f}$\\times$"]) + " \\\\")
        PROV.append((f"{fname} row {lab}", "table row", FA_SRC, f"cold_latency.{key}.fit_vs_prompt_tokens.prefill"))
        if prefix == "metal" and FIN.get("e2"):
            s3 = FIN["e2"]["fresh"]["sync"]
            f3 = s3["fit_vs_prompt_tokens"]["prefill"]
            r3 = {r["keep"]: r for r in s3["rows"]}
            sh3 = pct(f3["C_share_of_unpruned"]) + f" [{pct(f3['C_share_ci95'][0])}, {pct(f3['C_share_ci95'][1])}]"
            lines.append(" & ".join([
                "\\quad with encoder sync", "Nov, P17", f0(r3[1.0]["prefill_ms_mean"]), f0(f3["F_intercept_ms"]),
                f2(f3["c_ms_per_token"]), sh3,
                f1(100 * max(abs(v) for v in f3["residuals_ms"]) / r3[1.0]["prefill_ms_mean"]),
                f"{r3[min(r3)]['speedup_prefill']:.1f}$\\times$"]) + " \\\\")
            PROV.append((f"{fname} row Metal with encoder sync", "table row", FIN_SRC, "e2.fresh.sync.fit_vs_prompt_tokens.prefill"))
        if prefix == "metal" and key.endswith("_encalone") and "m5_metal_Q4_K_M_p11" in cold:
            s2 = cold["m5_metal_Q4_K_M_p11"]
            f2_ = s2["fit_vs_prompt_tokens"]["prefill"]
            r2 = {r["keep"]: r for r in s2["rows"]}
            sh2 = pct(f2_["C_share_of_unpruned"]) + f" [{pct(f2_['C_share_ci95'][0])}, {pct(f2_['C_share_ci95'][1])}]"
            lines.append(" & ".join([
                "\\quad encoder time as logged$^{\\ast}$", "Nov, 4th", f0(r2[1.0]["prefill_ms_mean"]),
                f0(f2_["F_intercept_ms"]), f2(f2_["c_ms_per_token"]), sh2,
                f1(100 * max(abs(v) for v in f2_["residuals_ms"]) / r2[1.0]["prefill_ms_mean"]),
                f"{r2[min(r2)]['speedup_prefill']:.1f}$\\times$"]) + " \\\\")
            PROV.append((f"{fname} row Metal as logged", "table row", FA_SRC,
                         "cold_latency.m5_metal_Q4_K_M_p11.fit_vs_prompt_tokens.prefill"))
    (OUT / fname).write_text("\n".join(lines) + "\n")


OUT.mkdir(parents=True, exist_ok=True)
tab_latency(PLATFORMS[:3], "tab_latency_july.tex")
_ext_p = FA.get("july_extension_cells_machine_state", {}).get("july_p100_cuda")
if _ext_p and "july_p100_cuda" in cold:
    base_ = cold["july_p100_cuda"]["rows"][0]
    n1_ = base_["n_prompt_tokens"]
    extra = ["\\midrule"]
    for j, r in enumerate([r for r in _ext_p if r["keep"] < 0.05]):
        n_ = r["K"] + (n1_ - 576)
        fr = lambda t_r, t_1: (1 - t_r / t_1) / (1 - n_ / n1_)
        extra.append(" & ".join([
            "P100, below 5\\%" if j == 0 else "", f"{r['keep']:.3f}".rstrip("0"), str(r["K"]),
            f"${f0(r['ttft_ms_mean'])} \\pm {f0(r['ttft_ms_std'])}$", f0(r["encode_ms_mean"]),
            f"${f0(r['prefill_ms_mean'])} \\pm {f0(r['prefill_ms_std'])}$",
            f"{base_['ttft_ms_mean'] / r['ttft_ms_mean']:.2f}", f"{base_['prefill_ms_mean'] / r['prefill_ms_mean']:.2f}",
            pct(fr(r["ttft_ms_mean"], base_["ttft_ms_mean"]), 0), pct(fr(r["prefill_ms_mean"], base_["prefill_ms_mean"]), 0)]) + " \\\\")
    with open(OUT / "tab_latency_july.tex", "a") as fh:
        fh.write("\n".join(extra) + "\n")
    PROV.append(("tab_latency_july.tex rows P100 below 5%", "table rows", FA_SRC,
                 "july_extension_cells_machine_state.july_p100_cuda (speedups and fractions against the keep=1.0 cell)"))
tab_latency(PLATFORMS[3:] + [(p, k, f"M5 CPU, {lab}") for p, k, lab in QUANTS], "tab_latency_m5.tex")
tab_latency(EARLIER, "tab_latency_earlier.tex")
tab_fits("tab_fits.tex")

# --------------------------------------------- M4 baseline sensitivity (July)
sens = FA.get("july_m4_baseline_sensitivity", [])
if sens:
    lo = min(r["fraction_prefill"] for s in sens for r in s["rows"] if r["keep"] == 0.75)
    hi = max(r["fraction_prefill"] for s in sens for r in s["rows"] if r["keep"] == 0.75)
    macro("mfourSensPrefillLo", pct(lo, 0), FA_SRC, "july_m4_baseline_sensitivity[*].rows[keep=0.75].fraction_prefill (min)")
    macro("mfourSensPrefillHi", pct(hi, 0), FA_SRC, "july_m4_baseline_sensitivity[*].rows[keep=0.75].fraction_prefill (max)")
    # the same at keep 0.5, and both ratios with the sweep's own keep=1.0 cell included: do the
    # fractions stay above 100% whatever the baseline?
    _own = {r["keep"]: r["fraction_prefill"] for r in cold["july_m4_cpu"]["rows"] if r["keep"] < 1}
    for k_, nm in ((0.75, "ThreeQuarter"), (0.5, "Half")):
        _all = [r["fraction_prefill"] for s in sens for r in s["rows"] if r["keep"] == k_] + [_own[k_]]
        macro("mfourSensAllLo" + nm, pct(min(_all), 0), FA_SRC,
              f"min of july_m4_baseline_sensitivity[*].rows[keep={k_}].fraction_prefill and cold_latency.july_m4_cpu rows[keep={k_}].fraction_prefill")
        macro("mfourSensAllHi" + nm, pct(max(_all), 0), FA_SRC,
              f"max of july_m4_baseline_sensitivity[*].rows[keep={k_}].fraction_prefill and cold_latency.july_m4_cpu rows[keep={k_}].fraction_prefill")
    macro("mfourSensNbaselines", str(len(sens) + 1), FA_SRC, "len(july_m4_baseline_sensitivity) + 1")
    b = [s["prefill_ms_mean"] for s in sens]
    macro("mfourBaselineSpreadLo", f0(min(b)), FA_SRC, "july_m4_baseline_sensitivity[*].prefill_ms_mean (min of the three other keep=1.0 cells)")
    macro("mfourBaselineSpreadHi", f0(max(b)), FA_SRC, "july_m4_baseline_sensitivity[*].prefill_ms_mean (max of the three other keep=1.0 cells)")

# ----------------------------------------------- July extension cells (H2)
ext = FA.get("july_extension_cells_machine_state", {}).get("july_m4_cpu")
if ext:
    main = [r for r in ext if r["keep"] >= 0.05]
    sub = [r for r in ext if r["keep"] < 0.05]
    src = f"{FA_SRC} :: july_extension_cells_machine_state.july_m4_cpu"
    macro("extLoadMainLo", f0(min(r["load_ms_mean"] for r in main)), src, "load_ms_mean, keep>=0.05 (min)")
    macro("extLoadMainHi", f0(max(r["load_ms_mean"] for r in main)), src, "load_ms_mean, keep>=0.05 (max)")
    macro("extLoadSubLo", f0(min(r["load_ms_mean"] for r in sub)), src, "load_ms_mean, keep<0.05 (min)")
    macro("extLoadSubHi", f0(max(r["load_ms_mean"] for r in sub)), src, "load_ms_mean, keep<0.05 (max)")
    macro("extTextMainLo", f0(min(r["text_and_other_ms_mean"] for r in main)), src, "text_and_other_ms_mean, keep>=0.05 (min)")
    macro("extTextMainHi", f0(max(r["text_and_other_ms_mean"] for r in main)), src, "text_and_other_ms_mean, keep>=0.05 (max)")
    macro("extTextSubLo", f0(min(r["text_and_other_ms_mean"] for r in sub)), src, "text_and_other_ms_mean, keep<0.05 (min)")
    macro("extTextSubHi", f0(max(r["text_and_other_ms_mean"] for r in sub)), src, "text_and_other_ms_mean, keep<0.05 (max)")
ext = FA.get("july_extension_cells_machine_state", {}).get("july_p100_cuda")
if ext:
    src = f"{FA_SRC} :: july_extension_cells_machine_state.july_p100_cuda"
    by = {r["keep"]: r for r in ext}
    flat = [by[k]["prefill_ms_mean"] for k in (0.05, 0.03, 0.02, 0.015)]
    macro("poneFlatLo", f0(min(flat)), src, "prefill_ms_mean keep 0.05..0.015 (min)")
    macro("poneFlatHi", f0(max(flat)), src, "prefill_ms_mean keep 0.05..0.015 (max)")
    macro("poneKsix", f0(by[0.01]["prefill_ms_mean"]), src, "prefill_ms_mean keep 0.01")
    # time to first token of the same cells (valid on this backend): is there a turnaround?
    flat_t = [by[k]["ttft_ms_mean"] for k in (0.05, 0.03, 0.02, 0.015)]
    macro("poneExtTtftLo", f0(min(flat_t)), src, "ttft_ms_mean keep 0.05..0.015 (min)")
    macro("poneExtTtftHi", f0(max(flat_t)), src, "ttft_ms_mean keep 0.05..0.015 (max)")
    macro("poneExtTtftKsix", f0(by[0.01]["ttft_ms_mean"]), src, "ttft_ms_mean keep 0.01")
    _seq = [by[k]["ttft_ms_mean"] for k in (0.1, 0.05, 0.03, 0.02, 0.015, 0.01)]
    macro("poneExtTtftRises", str(sum(1 for a_, b_ in zip(_seq, _seq[1:]) if b_ > a_ + 1.0)), src,
          "count of steps from keep 0.1 down to 0.01 where ttft_ms_mean rises by more than 1 ms")
else:
    for n_ in ("poneExtTtftLo", "poneExtTtftHi", "poneExtTtftKsix", "poneExtTtftRises"):
        pend(n_)

# ------------------------------------------------- warm: July server logs
for prefix, tag in [("warmpone", "p3_textvqa_kaggle_gpu"), ("warmmfour", "p3_textvqa_m4_cpu")]:
    p = latest(f"*_warm_server_timing_{tag}.json")
    names = ["CachedC", "CachedA", "FullC", "FullA", "FracLo", "FracHi", "FracEncLo", "FracEncHi", "Npairs"]
    if p is None:
        for n in names:
            pend(prefix + n)
        continue
    d = json.loads(p.read_text())
    src = str(p.relative_to(REPO))
    pf = d["pooled_fits"]
    macro(prefix + "CachedC", f0(pf["cached_image_requests"]["intercept_ms"]), src, "pooled_fits.cached_image_requests.intercept_ms")
    macro(prefix + "CachedA", f2(pf["cached_image_requests"]["slope_ms_per_token"]), src, "pooled_fits.cached_image_requests.slope_ms_per_token")
    macro(prefix + "FullC", f0(pf["full_image_requests"]["intercept_ms"]), src, "pooled_fits.full_image_requests.intercept_ms")
    macro(prefix + "FullA", f2(pf["full_image_requests"]["slope_ms_per_token"]), src, "pooled_fits.full_image_requests.slope_ms_per_token")
    rows = [r["paired_vs_keep1"] for r in d["table"] if "paired_vs_keep1" in r]
    macro(prefix + "FracLo", pct(min(r["ceiling_fraction_median"] for r in rows), 0), src, "table[*].paired_vs_keep1.ceiling_fraction_median (min)")
    macro(prefix + "FracHi", pct(max(r["ceiling_fraction_median"] for r in rows), 0), src, "table[*].paired_vs_keep1.ceiling_fraction_median (max)")
    macro(prefix + "FracEncLo", pct(min(r["encoder_subtracted"]["ceiling_fraction_median"] for r in rows), 0), src, "table[*].paired_vs_keep1.encoder_subtracted.ceiling_fraction_median (min)")
    macro(prefix + "FracEncHi", pct(max(r["encoder_subtracted"]["ceiling_fraction_median"] for r in rows), 0), src, "table[*].paired_vs_keep1.encoder_subtracted.ceiling_fraction_median (max)")
    macro(prefix + "Npairs", str(rows[0]["n_pairs"]), src, "table[*].paired_vs_keep1.n_pairs")
    lines = []
    for r in d["table"]:
        pv = r.get("paired_vs_keep1")
        lines.append(" & ".join([
            f"{r['keep']:.2f}", str(r["k_image"]), f0(r["full_image_requests"]["prompt_ms_median"]),
            "---" if not pv else f"{pv['speedup_median']:.2f}",
            "---" if not pv else pct(pv["ceiling_fraction_median"], 0),
            "---" if not pv else pct(pv["encoder_subtracted"]["ceiling_fraction_median"], 0)]) + " \\\\")
    (OUT / f"tab_{prefix}.tex").write_text("\n".join(lines) + "\n")
    PROV.append((f"tab_{prefix}.tex", "table", src, "table[*]"))

# ------------------------------------------------- warm: E7 and llama-bench
warm, scal = FA.get("warm_latency", {}), FA.get("llama_bench_scaling", {})
W_CPU = "m5_cpu_Q4_K_M_p11" if "m5_cpu_Q4_K_M_p11" in warm else "m5_cpu_Q4_K_M"
W_METAL = next(k for k in ("m5_metal_Q4_K_M_p11_encalone", "m5_metal_Q4_K_M_p11", "m5_metal_Q4_K_M")
               if k in warm or k == "m5_metal_Q4_K_M")
W_METAL_FIRST = "m5_metal_Q4_K_M_encalone" if "m5_metal_Q4_K_M_encalone" in warm else "m5_metal_Q4_K_M"
B_CPU = "m5_cpu_Q4_K_M_p11" if "m5_cpu_Q4_K_M_p11" in scal else "m5_cpu_Q4_K_M"
B_METAL = "m5_metal_Q4_K_M_p11" if "m5_metal_Q4_K_M_p11" in scal else "m5_metal_Q4_K_M"
_wlist = [("wmfive", W_CPU), ("wmetal", W_METAL)]
if W_CPU != "m5_cpu_Q4_K_M":
    _wlist += [("wmfivefirst", "m5_cpu_Q4_K_M"), ("wmetalfirst", W_METAL_FIRST)]
if W_METAL.endswith("_encalone"):
    _wlist += [("wmetallogged", "m5_metal_Q4_K_M_p11")]
for prefix, key in _wlist:
    names = ["FitC", "FitA", "FitShare", "PrefillBase", "PrefillSpeedMin", "FracLo", "FracHi", "EncBase"]
    if key not in warm:
        for n in names:
            pend(prefix + n)
    else:
        s = warm[key]
        src = f"{FA_SRC} :: warm_latency.{key}"
        f = s["fit_prefill_vs_tokens"]
        rows = {r["keep"]: r for r in s["rows"]}
        pr = [r for r in s["rows"] if r["keep"] < 1]
        macro(prefix + "FitC", f0(f["F_intercept_ms"]), src, "fit_prefill_vs_tokens.F_intercept_ms")
        if f.get("F_intercept_ci95_ms"):
            macro(prefix + "FitCLo", f0(f["F_intercept_ci95_ms"][0]), src, "fit_prefill_vs_tokens.F_intercept_ci95_ms[0]")
            macro(prefix + "FitCHi", f0(f["F_intercept_ci95_ms"][1]), src, "fit_prefill_vs_tokens.F_intercept_ci95_ms[1]")
        macro(prefix + "FitA", f2(f["c_ms_per_token"]), src, "fit_prefill_vs_tokens.c_ms_per_token")
        macro(prefix + "FitShare", pct(f["C_share_of_unpruned"]), src, "fit_prefill_vs_tokens.C_share_of_unpruned")
        macro(prefix + "PrefillBase", f0(rows[1.0]["prefill_ms_mean"]), src, "rows[keep=1].prefill_ms_mean")
        macro(prefix + "EncBase", f0(rows[1.0]["encode_ms_mean"]), src, "rows[keep=1].encode_ms_mean")
        macro(prefix + "PrefillSpeedMin", f1(rows[min(rows)]["speedup_prefill"]), src, "rows[keep=min].speedup_prefill")
        macro(prefix + "FracLo", pct(min(r["ceiling_fraction_prefill"] for r in pr), 0), src, "min ceiling_fraction_prefill")
        macro(prefix + "FracHi", pct(max(r["ceiling_fraction_prefill"] for r in pr), 0), src, "max ceiling_fraction_prefill")
_blist = [("lbmfive", B_CPU), ("lbmetal", B_METAL), ("lbqfour", "m5_cpu_Q4_K_M"),
          ("lbqeight", "m5_cpu_Q8_0"), ("lbqtwo", "m5_cpu_Q2_K")]
if B_CPU != "m5_cpu_Q4_K_M":
    _blist += [("lbmetalfirst", "m5_metal_Q4_K_M")]
for prefix, key in _blist:
    names = ["FitC", "FitA", "FitShare", "Base", "SpeedMin"]
    if key not in scal:
        for n in names:
            pend(prefix + n)
    else:
        s = scal[key]
        src = f"{FA_SRC} :: llama_bench_scaling.{key}"
        f = s["fit"]
        macro(prefix + "FitC", f0(f["F_intercept_ms"]), src, "fit.F_intercept_ms")
        if f.get("F_intercept_ci95_ms"):
            macro(prefix + "FitCLo", f0(f["F_intercept_ci95_ms"][0]), src, "fit.F_intercept_ci95_ms[0]")
            macro(prefix + "FitCHi", f0(f["F_intercept_ci95_ms"][1]), src, "fit.F_intercept_ci95_ms[1]")
        macro(prefix + "FitA", f2(f["c_ms_per_token"]), src, "fit.c_ms_per_token")
        macro(prefix + "FitShare", pct(f["C_share_of_longest"]), src, "fit.C_share_of_longest")
        macro(prefix + "Base", f0(s["rows"][0]["prefill_ms_mean"]), src, "rows[N=593].prefill_ms_mean")
        macro(prefix + "SpeedMin", f1(s["rows"][-1]["speedup"]), src, "rows[N=46].speedup")

# regime table: cold CLI / warm server / llama-bench, per M5 backend
lines = []
for label, ck, wk, bk in [("M5 CPU", PLATFORMS[3][1], W_CPU, B_CPU), ("M5 GPU (Metal)", PLATFORMS[4][1], W_METAL, B_METAL)]:
    def cell(fit, base_key):
        if fit is None:
            return ["\\pending"] * 3
        return [f0(fit["F_intercept_ms"]), f2(fit["c_ms_per_token"]), pct(fit[base_key])]
    c = cold[ck]["fit_vs_prompt_tokens"]["prefill"] if ck in cold else None
    w = warm[wk]["fit_prefill_vs_tokens"] if wk in warm else None
    b = scal[bk]["fit"] if bk in scal else None
    lines.append(" & ".join([label] + cell(c, "C_share_of_unpruned") + cell(w, "C_share_of_unpruned")
                            + cell(b, "C_share_of_longest")) + " \\\\")
for label, ck, wk in [("M5 CPU, Q8\\_0", QUANTS[0][1], "m5_cpu_Q8_0"), ("M5 CPU, Q2\\_K", QUANTS[1][1], "m5_cpu_Q2_K")]:
    c = cold[ck]["fit_vs_prompt_tokens"]["prefill"] if ck in cold else None
    b = scal[wk]["fit"] if wk in scal else None
    lines.append(" & ".join([label] + cell(c, "C_share_of_unpruned") + ["--"] * 3 + cell(b, "C_share_of_longest")) + " \\\\")
(OUT / "tab_regimes.tex").write_text("\n".join(lines) + "\n")
# the same three regimes in the earlier sessions (appendix), when a replication session exists
lines = []
if W_CPU != "m5_cpu_Q4_K_M":
    for label, ck, wk, bk in [("M5 CPU, third session", "m5_cpu_Q4_K_M_rep3", "m5_cpu_Q4_K_M", "m5_cpu_Q4_K_M"),
                              ("M5 GPU (Metal), first session", "m5_metal_Q4_K_M",   # fresh: logged encoder time (validated)
                               W_METAL_FIRST, "m5_metal_Q4_K_M")]:
        c = cold[ck]["fit_vs_prompt_tokens"]["prefill"] if ck in cold else None
        w = warm[wk]["fit_prefill_vs_tokens"] if wk in warm else None
        b = scal[bk]["fit"] if bk in scal else None
        lines.append(" & ".join([label] + cell(c, "C_share_of_unpruned") + cell(w, "C_share_of_unpruned")
                                + cell(b, "C_share_of_longest")) + " \\\\")
else:
    lines.append("\\multicolumn{10}{c}{\\pending} \\\\")
(OUT / "tab_regimes_earlier.tex").write_text("\n".join(lines) + "\n")

# small-ratio detail on the M5 (keep <= 0.25), fresh process and warm server
for prefix, sect, key, field in [("mfive", cold, PLATFORMS[3][1], "fraction_prefill"),
                                 ("metal", cold, PLATFORMS[4][1], "fraction_prefill"),
                                 ("wmfive", warm, W_CPU, "ceiling_fraction_prefill"),
                                 ("wmetal", warm, W_METAL, "ceiling_fraction_prefill")]:
    names = ["FracSmallLo", "FracSmallHi", "PrefillTenth", "PrefillTwentieth"]
    if key not in sect:
        for n in names:
            pend(prefix + n)
        continue
    rows = {r["keep"]: r for r in sect[key]["rows"]}
    src = f"{FA_SRC} :: {'cold_latency' if sect is cold else 'warm_latency'}.{key}"
    small = [rows[k][field] for k in (0.25, 0.1, 0.05)]
    macro(prefix + "FracSmallLo", pct(min(small), 0), src, f"rows[keep<=0.25].{field} (min)")
    macro(prefix + "FracSmallHi", pct(max(small), 0), src, f"rows[keep<=0.25].{field} (max)")
    macro(prefix + "PrefillTenth", f0(rows[0.1]["prefill_ms_mean"]), src, "rows[keep=0.1].prefill_ms_mean")
    macro(prefix + "PrefillTwentieth", f0(rows[0.05]["prefill_ms_mean"]), src, "rows[keep=0.05].prefill_ms_mean")
if B_METAL in scal:
    r_ = {r["n_prompt"]: r for r in scal[B_METAL]["rows"]}
    src = f"{FA_SRC} :: llama_bench_scaling.{B_METAL}"
    macro("lbmetalTenth", f0(r_[75]["prefill_ms_mean"]), src, "rows[N=75].prefill_ms_mean")
    macro("lbmetalTwentieth", f0(r_[46]["prefill_ms_mean"]), src, "rows[N=46].prefill_ms_mean")
else:
    pend("lbmetalTenth"); pend("lbmetalTwentieth")

# H1 on the M5: at how many of the five pruned ratios is the Metal fraction below the CPU fraction
h1 = FA.get("h1_m5_cpu_vs_metal", {})
_P11 = "cold_prefill__p11" in h1
_EA = "cold_prefill__p11_encalone" in h1   # Metal prefill from the encoder measured alone (amendment 14)
def _h(a_, b_):
    return a_ if (_EA and a_ in h1) else b_
for nm, key in [("honeColdBelow", _h("cold_prefill__p11_encalone", "cold_prefill__p11" if _P11 else "cold_prefill__cpu=m5_cpu_Q4_K_M_rep3")),
                ("honeColdLoggedBelow", "cold_prefill__p11"),
                ("honeColdThirdBelow", _h("cold_prefill__encalone__cpu=m5_cpu_Q4_K_M_rep3", "cold_prefill__cpu=m5_cpu_Q4_K_M_rep3")),
                ("honeColdSecondBelow", _h("cold_prefill__encalone__cpu=m5_cpu_Q4_K_M_rep2", "cold_prefill__cpu=m5_cpu_Q4_K_M_rep2")),
                ("honeColdFirstBelow", _h("cold_prefill__encalone__cpu=m5_cpu_Q4_K_M", "cold_prefill__cpu=m5_cpu_Q4_K_M")),
                ("honeWarmBelow", _h("warm_prefill__p11_encalone", "warm_prefill__p11" if "warm_prefill__p11" in h1 else "warm_prefill")),
                ("honeWarmFirstBelow", _h("warm_prefill__encalone", "warm_prefill"))]:
    if key in h1:
        macro(nm, str(sum(1 for r in h1[key]["rows"] if r["metal_below_cpu"])), FA_SRC,
              f"h1_m5_cpu_vs_metal.{key}.rows[*].metal_below_cpu (count of 5)")
    else:
        pend(nm)

# exploratory BLAS-threshold runs (NOTES.md amendments 7 and 8)
thr = FA.get("blas_threshold_exploratory", {})
THR_NS = [8, 16, 24, 31, 32, 33, 40, 46, 161, 593]
if thr:
    cols = ["blas_Q2_K", "noblas_Q2_K", "blas_Q4_K_M", "noblas_Q4_K_M", "blas_Q8_0", "noblas_Q8_0"]
    by = {c: {r["n_prompt"]: r["prefill_ms_mean"] for r in thr[c]["rows"]} for c in cols if c in thr}
    # the BLAS build at 161 and 593 tokens was measured in E8 (llama_bench_scaling), not in the threshold runs
    e8 = {"blas_Q2_K": "m5_cpu_Q2_K", "blas_Q4_K_M": "m5_cpu_Q4_K_M", "blas_Q8_0": "m5_cpu_Q8_0"}
    lines = []
    for n in THR_NS:
        cells = []
        for c in cols:
            v = by.get(c, {}).get(n)
            if v is None and c in e8 and e8[c] in scal and n in (161, 593):
                v = {r["n_prompt"]: r["prefill_ms_mean"] for r in scal[e8[c]]["rows"]}.get(n)
                cells.append(f0(v) + "$^{\\ast}$" if v is not None else "--")
            else:
                cells.append(f0(v) if v is not None else "--")
        lines.append(" & ".join([str(n)] + cells) + " \\\\")
    (OUT / "tab_threshold.tex").write_text("\n".join(lines) + "\n")
    PROV.append(("tab_threshold.tex", "table", FA_SRC, "blas_threshold_exploratory.*.rows[*].prefill_ms_mean; starred cells llama_bench_scaling.*.rows"))
    t = thr.get("blas_Q2_K", {}); b2 = by.get("blas_Q2_K", {})
    src = f"{FA_SRC} :: blas_threshold_exploratory.blas_Q2_K"
    macro("thrQtwoPerTok", f0(t["ms_per_token_at_31"]), src, "ms_per_token_at_31")
    for nm, n in [("thrQtwoThirtyOne", 31), ("thrQtwoThirtyTwo", 32), ("thrQtwoThirtyThree", 33), ("thrQtwoFortySix", 46)]:
        macro(nm, f0(b2[n]), src, f"rows[N={n}].prefill_ms_mean")
    for q, nm in [("Q2_K", "Qtwo"), ("Q4_K_M", "Qfour"), ("Q8_0", "Qeight")]:
        nb = thr.get(f"noblas_{q}")
        srcn = f"{FA_SRC} :: blas_threshold_exploratory.noblas_{q}"
        if nb and "noblas_over_blas_e8" in nb:
            macro(f"nb{nm}RatioLong", f2(nb["noblas_over_blas_e8"]["593"]), srcn, "noblas_over_blas_e8[593]")
            macro(f"nb{nm}RatioMid", f2(nb["noblas_over_blas_e8"]["161"]), srcn, "noblas_over_blas_e8[161]")
            macro(f"nb{nm}Long", f0({r["n_prompt"]: r["prefill_ms_mean"] for r in nb["rows"]}[593]), srcn, "rows[N=593].prefill_ms_mean")
            lo = min(r["ms_per_token"] for r in nb["rows"]); hi = max(r["ms_per_token"] for r in nb["rows"])
            macro(f"nb{nm}PerTokLo", f0(lo), srcn, "rows[*].ms_per_token (min)")
            macro(f"nb{nm}PerTokHi", f0(hi), srcn, "rows[*].ms_per_token (max)")
        else:
            for x in ("RatioLong", "RatioMid", "Long", "PerTokLo", "PerTokHi"):
                pend(f"nb{nm}{x}")
    # Q4_K_M and Q8_0 run the same code in both builds (no BLAS for repacked weights): the largest
    # relative difference between the two builds' same-afternoon runs at 31..46 tokens
    _d = [abs(by[f"noblas_{q}"][n] / by[f"blas_{q}"][n] - 1) for q in ("Q4_K_M", "Q8_0") for n in (31, 32, 33, 46)
          if f"noblas_{q}" in by and f"blas_{q}" in by and n in by[f"noblas_{q}"] and n in by[f"blas_{q}"]]
    if _d:
        macro("thrSessionSpreadPct", f0(100 * max(_d)), FA_SRC,
              "max over Q4_K_M, Q8_0 and N in {31,32,33,46} of |noblas/blas - 1| (blas_threshold_exploratory.*.rows)")
    else:
        pend("thrSessionSpreadPct")
else:
    pend("thrSessionSpreadPct")
    (OUT / "tab_threshold.tex").write_text("\\multicolumn{7}{c}{\\pending} \\\\\n")
    for nm in ("thrQtwoPerTok", "thrQtwoThirtyOne", "thrQtwoThirtyTwo", "thrQtwoThirtyThree", "thrQtwoFortySix"):
        pend(nm)

if B_METAL in scal:
    macro("lbmetalFracHi", pct(max(r["fraction"] for r in scal[B_METAL]["rows"] if "fraction" in r), 0),
          f"{FA_SRC} :: llama_bench_scaling.{B_METAL}", "rows[*].fraction (max)")
else:
    pend("lbmetalFracHi")
if "m5_cpu_Q8_0" in cold:
    macro("qeightWorstStd", f0(max(r["prefill_ms_std"] for r in cold["m5_cpu_Q8_0"]["rows"])),
          f"{FA_SRC} :: cold_latency.m5_cpu_Q8_0", "rows[*].prefill_ms_std (max)")
else:
    pend("qeightWorstStd")
if FA.get("h3_latency") and "prefill__vs__m5_cpu_Q4_K_M" in FA["h3_latency"]:
    rs = [r for r in FA["h3_latency"]["prefill__vs__m5_cpu_Q4_K_M"]["rows"] if r["quant"] == "m5_cpu_Q8_0"]
    macro("hthreeQeightOutsideFirst", str(sum(1 for r in rs if not r["within_10pp"])), FA_SRC,
          "h3_latency.prefill__vs__m5_cpu_Q4_K_M.rows[quant=m5_cpu_Q8_0].within_10pp (count false of 5)")
    rs = [r for r in FA["h3_latency"]["prefill__vs__m5_cpu_Q4_K_M"]["rows"] if r["quant"] == "m5_cpu_Q2_K"]
    macro("hthreeQtwoOutsideFirst", str(sum(1 for r in rs if not r["within_10pp"])), FA_SRC,
          "h3_latency.prefill__vs__m5_cpu_Q4_K_M.rows[quant=m5_cpu_Q2_K].within_10pp (count false of 5)")
else:
    pend("hthreeQeightOutsideFirst"); pend("hthreeQtwoOutsideFirst")

# per-quantization H3 detail: number of pruned ratios outside the 10 pp band, largest gap
if FA.get("h3_latency"):
    key = "prefill__vs__m5_cpu_Q4_K_M_rep2" if "prefill__vs__m5_cpu_Q4_K_M_rep2" in FA["h3_latency"] else "prefill__vs__m5_cpu_Q4_K_M"
    for q, nm in [("m5_cpu_Q8_0", "hthreeQeight"), ("m5_cpu_Q2_K", "hthreeQtwo")]:
        rs = [r for r in FA["h3_latency"][key]["rows"] if r["quant"] == q]
        macro(nm + "Outside", str(sum(1 for r in rs if not r["within_10pp"])), FA_SRC, f"h3_latency.{key}.rows[quant={q}].within_10pp (count false of 5)")
        macro(nm + "MaxGap", f1(max(abs(r["gap_pp"]) for r in rs)), FA_SRC, f"h3_latency.{key}.rows[quant={q}].gap_pp (max abs)")
else:
    for nm in ("hthreeQeightOutside", "hthreeQeightMaxGap", "hthreeQtwoOutside", "hthreeQtwoMaxGap"):
        pend(nm)
PROV.append(("tab_regimes.tex", "table", FA_SRC, "cold_latency.*.fit_vs_prompt_tokens.prefill; warm_latency.*.fit_prefill_vs_tokens; llama_bench_scaling.*.fit"))

# ---------------------------------------------------------------- H3 latency
h3 = FA.get("h3_latency")
if h3:
    for q in ("prefill", "ttft"):
        keys = [k for k in h3 if k.startswith(q + "__vs__")]
        key = sorted(keys)[-1]  # prefer the repeat sweep as reference when present
        gaps = [abs(r["gap_pp"]) for r in h3[key]["rows"]]
        nm = "hthree" + ("Prefill" if q == "prefill" else "Ttft")
        macro(nm + "MaxGap", f1(max(gaps)), FA_SRC, f"h3_latency.{key}.rows[*].gap_pp (max abs)")
        macro(nm + "Verdict", h3[key]["verdict"], FA_SRC, f"h3_latency.{key}.verdict")
else:
    for nm in ("hthreePrefillMaxGap", "hthreePrefillVerdict", "hthreeTtftMaxGap", "hthreeTtftVerdict"):
        pend(nm)

# ------------------------------------------------------------------ accuracy
def textvqa_macros(prefix, key, fname):
    """Macros and table rows of one 1,000-sample TextVQA section of the analysis file."""
    tv = FA.get("textvqa", {}).get(key)
    if tv and not all("mean_diff_pp" in r for r in tv.get("per_ratio", []) if r["keep"] < 1):
        tv = None   # some keep ratios are still running: treat the whole section as pending
    lines = []
    if tv:
        src = f"{FA_SRC} :: textvqa.{key}"
        macro(prefix + "N", str(tv["n_samples"]), src, "n_samples")
        macro(prefix + "Nimg", str(tv["n_unique_images"]), src, "n_unique_images")
        macro(prefix + "Base", pct(tv["baseline_acc_mean"], 2), src, "baseline_acc_mean")
        lines.append(" & ".join(["1.00", "576", pct(tv["baseline_acc_mean"], 2), "---", "---", "---", "---"]) + " \\\\")
        for r in tv["per_ratio"]:
            tagk = {0.25: "Quarter", 0.1: "Tenth", 0.05: "Twentieth"}[r["keep"]]
            macro(f"{prefix}Diff{tagk}", signed(r["mean_diff_pp"], 2), src, f"per_ratio[keep={r['keep']}].mean_diff_pp")
            macro(f"{prefix}Loss{tagk}", f2(-r["mean_diff_pp"]), src, f"-per_ratio[keep={r['keep']}].mean_diff_pp")
            macro(f"{prefix}Ci{tagk}", ci(*r["ci95_pp"], 2), src, f"per_ratio[keep={r['keep']}].ci95_pp")
            macro(f"{prefix}CiImg{tagk}", ci(*r["ci95_pp_image_clustered"], 2), src, f"per_ratio[keep={r['keep']}].ci95_pp_image_clustered")
            macro(f"{prefix}Acc{tagk}", pct(r["acc_mean"], 2), src, f"per_ratio[keep={r['keep']}].acc_mean")
            macro(f"{prefix}Se{tagk}", f2(r["paired_se_pp"]), src, f"per_ratio[keep={r['keep']}].paired_se_pp")
            # largest loss compatible with the data: minus the lower end of the image-clustered 95% interval
            macro(f"{prefix}Loss{tagk}Bound", f1(-min(r["ci95_pp"][0], r["ci95_pp_image_clustered"][0])), src,
                  f"-min(ci95_pp[0], ci95_pp_image_clustered[0]) at keep={r['keep']}")
            lines.append(" & ".join([f"{r['keep']:.2f}", str(max(1, round(576 * r["keep"]))), pct(r["acc_mean"], 2),
                                     signed(r["mean_diff_pp"], 2), ci(*r["ci95_pp"], 2), ci(*r["ci95_pp_image_clustered"], 2),
                                     f"{r['wins']}/{r['losses']}/{r['ties']}"]) + " \\\\")
    else:
        for n in [prefix + x for x in ("N", "Nimg", "Base")] + [f"{prefix}{a}{b}" for a in ("Diff", "Loss", "Ci", "CiImg", "Acc", "Se") for b in ("Quarter", "Tenth", "Twentieth")] + [f"{prefix}Loss{b}Bound" for b in ("Quarter", "Tenth", "Twentieth")]:
            pend(n)
        lines.append("\\multicolumn{7}{c}{\\pending} \\\\")
    (OUT / fname).write_text("\n".join(lines) + "\n")
    return tv


tv = textvqa_macros("tvqa", "textvqa1000", "tab_textvqa.tex")
tvno = textvqa_macros("tvno", "textvqa1000_noocr", "tab_textvqa_noocr.tex")
# unplanned paired contrast: no-OCR change minus with-OCR change, same samples
_ct = {r["keep"]: r for r in FA.get("textvqa", {}).get("noocr_minus_ocr_change_unplanned", [])}
for k_, nm in ((0.05, "Twentieth"), (0.1, "Tenth"), (0.25, "Quarter")):
    if k_ in _ct:
        src = f"{FA_SRC} :: textvqa.noocr_minus_ocr_change_unplanned[keep={k_}]"
        macro("tvnoContrast" + nm, signed(_ct[k_]["diff_of_changes_pp"], 2), src, "diff_of_changes_pp")
        macro("tvnoContrastCi" + nm, ci(*_ct[k_]["ci95_pp"], 2), src, "ci95_pp")
    else:
        pend("tvnoContrast" + nm); pend("tvnoContrastCi" + nm)

# July TextVQA (n=200) on both backends, from the archived bootstrap files
for prefix, tag in [("tvjulyp", "p3_textvqa_kaggle_gpu"), ("tvjulym", "p3_textvqa_m4_cpu")]:
    hits = sorted(glob.glob(str(RES / f"*_{tag}_paired_bootstrap.json")))
    d = json.loads(Path(hits[0]).read_text())
    src = str(Path(hits[0]).relative_to(REPO))
    macro(prefix + "Base", pct(d["baseline"]["acc_mean"], 2), src, "baseline.acc_mean")
    r = [x for x in d["per_ratio"] if x["keep"] == 0.05][0]
    macro(prefix + "AccMin", pct(r["acc_mean"], 2), src, "per_ratio[keep=0.05].acc_mean")
    macro(prefix + "DiffMin", signed(r["mean_diff_pp"], 2), src, "per_ratio[keep=0.05].mean_diff_pp")
    macro(prefix + "CiMin", ci(*r["ci95_pp"], 2), src, "per_ratio[keep=0.05].ci95_pp")

# HF reference prototype of the same rule (July)
d = json.loads((RES / "20260717-025827_p1_textvqa_prune_sim.json").read_text())
for k, nm in [("1", "One"), ("0.5", "Half"), ("0.25", "Quarter"), ("0.1", "Tenth")]:
    macro(f"hfsim{nm}", pct(d["summary"][k]["acc_mean"], 2), "results/20260717-025827_p1_textvqa_prune_sim.json", f"summary.{k}.acc_mean")

# H3 accuracy
h3a = FA.get("h3_accuracy")
lines = []
if h3a and "interaction" in h3a:
    src = f"{FA_SRC} :: h3_accuracy"
    macro("hthreeAccVerdict", h3a["verdict"], src, "verdict")
    macro("hthreeAccMaxSe", f1(max(r["paired_se_pp"] for r in h3a["interaction"])), src, "interaction[*].paired_se_pp (max)")
    # two decimals: per-sample scores are multiples of 0.1/3, means of 200 often end in 5 at the
    # second decimal, and one-decimal rounding of such values is not stable
    from decimal import Decimal, ROUND_HALF_UP

    def _d2(x):
        return str(Decimal(repr(round(x, 6))).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))

    def _s2(x):
        t = _d2(abs(x))
        return ("\\ensuremath{-}" if x < 0 and float(t) != 0 else "\\ensuremath{+}") + t
    macro("hthreeAccNexcl", str(sum(1 for r in h3a["interaction"] if not r["ci_includes_zero"])), src,
          "interaction[*].ci_includes_zero (count false)")
    macro("hthreeAccNcomp", str(len(h3a["interaction"])), src, "len(interaction)")
    for q, lab, qn in [("Q8_0", "Q8\\_0", "Qeight"), ("Q4_K_M", "Q4\\_K\\_M", "Qfour"), ("Q2_K", "Q2\\_K", "Qtwo")]:
        pq = h3a["per_quant"][q]
        cells = [lab] + [_d2(100 * pq[f"keep{k:g}"]["acc_mean"]) for k in (1.0, 0.25, 0.1, 0.05)]
        for k, kn in ((1.0, "Base"), (0.25, "Quarter"), (0.1, "Tenth"), (0.05, "Twentieth")):
            macro(f"hthreeAcc{qn}{kn}", _d2(100 * pq[f"keep{k:g}"]["acc_mean"]), src, f"per_quant.{q}.keep{k:g}.acc_mean")
            if k < 1:
                macro(f"hthreeDelta{qn}{kn}", _s2(pq[f"keep{k:g}"]["delta_vs_keep1_pp"]), src, f"per_quant.{q}.keep{k:g}.delta_vs_keep1_pp")
        for k, kn in ((0.25, "Quarter"), (0.1, "Tenth"), (0.05, "Twentieth")):
            hit = [r for r in h3a["interaction"] if r["quant"] == q and r["keep"] == k]
            if hit:
                v_, c_ = _s2(hit[0]["interaction_pp"]), f"[{_s2(hit[0]['ci95_pp'][0])}, {_s2(hit[0]['ci95_pp'][1])}]"
                macro(f"hthreeInt{qn}{kn}", v_, src, f"interaction[quant={q},keep={k:g}].interaction_pp")
                macro(f"hthreeInt{qn}{kn}Ci", c_, src, f"interaction[quant={q},keep={k:g}].ci95_pp")
                cells.append(f"{v_} {c_}")
            else:
                cells.append("---")
        lines.append(" & ".join(cells) + " \\\\")
else:
    pend("hthreeAccVerdict")
    pend("hthreeAccMaxSe")
    lines.append("\\multicolumn{8}{c}{\\pending} \\\\")
(OUT / "tab_h3acc.tex").write_text("\n".join(lines) + "\n")

# POPE
def pope_table(key, fname, prefix):
    s = FA.get("pope", {}).get(key)
    names = ["Nq", "Npairs", "Npos", "Nimg", "AccBase", "AccMin", "PrecBase", "PrecMin", "RecBase", "RecMin", "YesBase", "YesMin",
             "DaccMin", "DaccCiMin", "DprecMin", "DprecCiMin", "DrecMin", "DrecCiMin", "DyesMin", "DyesCiMin",
             "DaccQuarter", "DaccCiQuarter", "DrecQuarter", "DrecCiQuarter",
             "FoneBase", "FoneMin", "DfoneMin", "DfoneCiMin", "Nneg", "NposCounted",
             "FprAdvBase", "FprAdvMin", "FprPopBase", "FprPopMin", "FprRandBase", "FprRandMin"]
    if not s:
        for n in names:
            pend(prefix + n)
        (OUT / fname).write_text("\\multicolumn{9}{c}{\\pending} \\\\\n")
        return
    src = f"{FA_SRC} :: pope.{key}"
    rows = {r["keep"]: r for r in s["per_ratio"] if "accuracy" in r}
    macro(prefix + "Nq", f0(s["n_questions"]), src, "n_questions")
    macro(prefix + "Npairs", f0(s["n_unique_pairs"]), src, "n_unique_pairs")
    macro(prefix + "Npos", f0(s["n_unique_positive_pairs"]), src, "n_unique_positive_pairs")
    macro(prefix + "Nimg", str(s["n_unique_images"]), src, "n_unique_images")
    b, m = rows[1.0], rows[min(rows)]
    for nm, k in [("Acc", "accuracy"), ("Prec", "precision"), ("Rec", "recall"), ("Yes", "yes_rate"), ("Fone", "f1")]:
        if k in b:
            macro(prefix + nm + "Base", pct(b[k]), src, f"per_ratio[keep=1].{k}")
            macro(prefix + nm + "Min", pct(m[k]), src, f"per_ratio[keep=min].{k}")
        else:
            pend(prefix + nm + "Base"); pend(prefix + nm + "Min")
    if "n_negative_counted" in s:
        macro(prefix + "Nneg", f0(s["n_negative_counted"]), src, "n_negative_counted")
        macro(prefix + "NposCounted", f0(s["n_positive_counted"]), src, "n_positive_counted")
    else:
        pend(prefix + "Nneg"); pend(prefix + "NposCounted")
    for cat, nm in (("adversarial", "FprAdv"), ("popular", "FprPop"), ("random", "FprRand")):
        vb, vm = b.get("per_category", {}).get(cat, {}), m.get("per_category", {}).get(cat, {})
        if "false_positive_rate" in vb and "false_positive_rate" in vm:
            macro(prefix + nm + "Base", pct(vb["false_positive_rate"]), src, f"per_ratio[keep=1].per_category.{cat}.false_positive_rate")
            macro(prefix + nm + "Min", pct(vm["false_positive_rate"]), src, f"per_ratio[keep=min].per_category.{cat}.false_positive_rate")
        else:
            pend(prefix + nm + "Base"); pend(prefix + nm + "Min")
    if "f1" in m.get("diff_vs_keep1", {}):
        dv = m["diff_vs_keep1"]["f1"]
        macro(prefix + "DfoneMin", signed(dv["diff_pp"]), src, "per_ratio[keep=min].diff_vs_keep1.f1.diff_pp")
        macro(prefix + "DfoneCiMin", ci(*dv["ci95_pp"]), src, "per_ratio[keep=min].diff_vs_keep1.f1.ci95_pp")
    else:
        pend(prefix + "DfoneMin"); pend(prefix + "DfoneCiMin")
    for nm, k in [("Dacc", "accuracy"), ("Dprec", "precision"), ("Drec", "recall"), ("Dyes", "yes_rate")]:
        dv = m["diff_vs_keep1"][k]
        macro(prefix + nm + "Min", signed(dv["diff_pp"]), src, f"per_ratio[keep=min].diff_vs_keep1.{k}.diff_pp")
        if nm == "Drec":
            macro(prefix + "RecLossMin", f1(-dv["diff_pp"]), src, "-per_ratio[keep=min].diff_vs_keep1.recall.diff_pp")
        macro(prefix + nm + "CiMin", ci(*dv["ci95_pp"]), src, f"per_ratio[keep=min].diff_vs_keep1.{k}.ci95_pp")
    q = rows.get(0.25)
    for nm, k in [("Dacc", "accuracy"), ("Drec", "recall")]:
        if q:
            dv = q["diff_vs_keep1"][k]
            macro(prefix + nm + "Quarter", signed(dv["diff_pp"]), src, f"per_ratio[keep=0.25].diff_vs_keep1.{k}.diff_pp")
            if nm == "Drec":
                macro(prefix + "RecLossQuarter", f1(-dv["diff_pp"]), src, "-per_ratio[keep=0.25].diff_vs_keep1.recall.diff_pp")
            macro(prefix + nm + "CiQuarter", ci(*dv["ci95_pp"]), src, f"per_ratio[keep=0.25].diff_vs_keep1.{k}.ci95_pp")
        else:
            pend(prefix + nm + "Quarter")
            pend(prefix + nm + "CiQuarter")
    lines = []
    for keep in sorted(rows, reverse=True):
        r = rows[keep]
        d = r.get("diff_vs_keep1")
        lines.append(" & ".join([
            f"{keep:.2f}", pct(r["accuracy"]), pct(r["precision"]), pct(r["recall"]),
            pct(r["f1"]) if "f1" in r else "--", pct(r["yes_rate"]),
            "---" if not d else f"{signed(d['accuracy']['diff_pp'])} {ci(*d['accuracy']['ci95_pp'])}",
            "---" if not d else f"{signed(d['precision']['diff_pp'])} {ci(*d['precision']['ci95_pp'])}",
            "---" if not d else f"{signed(d['recall']['diff_pp'])} {ci(*d['recall']['ci95_pp'])}"]) + " \\\\")
    (OUT / fname).write_text("\n".join(lines) + "\n")
    PROV.append((fname, "table", src, "per_ratio[*]"))


pope_table("july_pope300_p100", "tab_pope_july.tex", "popejuly")
pope_table("july_pope300_p100_unique_pairs", "tab_pope_july_unique.tex", "popejulyu")
pope_table("pope_unique_pairs", "tab_pope_new.tex", "popenew")

# ----------------------------------------------- misc macros used in the text
def J(rel):
    return json.loads((REPO / rel).read_text())


# encoder-only limit on TTFT speedup, per platform (TTFT / encoder at keep=1.0)
for prefix, key, _ in PLATFORMS:
    if key in cold:
        r, rk = cold[key]["rows"][0], cold[key]["rows"][-1]
        macro(prefix + "EncLimit", f1(r["ttft_ms_mean"] / rk["encode_ms_mean"]), f"{FA_SRC} :: cold_latency.{key}",
              "rows[keep=1].ttft_ms_mean / rows[keep=min].encode_ms_mean")
        macro(prefix + "EncDrop", f1(100 * (1 - rk["encode_ms_mean"] / r["encode_ms_mean"])), f"{FA_SRC} :: cold_latency.{key}",
              "100 * (1 - rows[keep=min].encode_ms_mean / rows[keep=1].encode_ms_mean)")
        macro(prefix + "EncMin", f0(rk["encode_ms_mean"]), f"{FA_SRC} :: cold_latency.{key}", "rows[keep=min].encode_ms_mean")
    else:
        pend(prefix + "EncLimit"); pend(prefix + "EncDrop"); pend(prefix + "EncMin")

# Metal: the per-chunk image-decode timer (invalid on asynchronous backends)
if PLATFORMS[4][1] in cold:
    macro("metalImgDecode", f0(cold[PLATFORMS[4][1]]["rows"][0]["image_decode_ms_mean"]),
          f"{FA_SRC} :: cold_latency.{PLATFORMS[4][1]}", "rows[keep=1].image_decode_ms_mean")
else:
    pend("metalImgDecode")

# memory, July M4 sweep cells
for nm, keep in [("memPeakBase", "1"), ("memPeakMin", "0.05")]:
    f = sorted(glob.glob(str(RES / f"*_p2_sweep_keep{keep}.json")))[0]
    d = json.loads(Path(f).read_text())
    macro(nm, f0(d["aggregate"]["peak_footprint_mib"]["mean"]), str(Path(f).relative_to(REPO)), "aggregate.peak_footprint_mib.mean")
    if keep == "1":
        macro("memKv", f0(d["kv_buffer_mib"]), str(Path(f).relative_to(REPO)), "kv_buffer_mib")

# gate 2
g2 = J("results/20260718-025754_p2_gate2_kept_index_parity.json")
slots = only_cpp = exact = 0
for im in g2["images"]:
    for _, cell in im["ratios"].items():
        kk = cell.get("K") or cell.get("k")
        oc = cell.get("only_in_cpp")
        n_oc = len(oc) if isinstance(oc, list) else oc
        slots += kk
        only_cpp += n_oc
        exact += (n_oc == 0)
src = "results/20260718-025754_p2_gate2_kept_index_parity.json"
macro("gateTwoSlots", f0(slots), src, "sum images[*].ratios[*].K")
macro("gateTwoDiff", str(only_cpp), src, "sum images[*].ratios[*].only_in_cpp")
macro("gateTwoDiffPct", f1(100 * only_cpp / slots), src, "only_in_cpp / K")
macro("gateTwoCellsExact", str(exact), src, "cells with no mismatch")
g2e = J("results/20260718-043401_p2_gate2_epsilon_optimal.json")
macro("gateTwoEpsMax", f2(g2e["other_bucket"]["max"]), "results/20260718-043401_p2_gate2_epsilon_optimal.json", "other_bucket.max")
macro("gateTwoEpsMedian", f"{g2e['other_bucket']['median']:.3f}", "results/20260718-043401_p2_gate2_epsilon_optimal.json", "other_bucket.median")

# defects: cosine evidence
bv = J("results/20260717-022533_p1_bugverify_fa_auto.json")["per_variant"]
src = "results/20260717-022533_p1_bugverify_fa_auto.json"
macro("bugNeither", f"{bv['correct']['mean']:.3f}", src, "per_variant.correct.mean")
macro("bugBonly", f"{bv['layerbug']['mean']:.3f}", src, "per_variant.layerbug.mean")
macro("bugAonly", f"{bv['clsbug']['mean']:.3f}", src, "per_variant.clsbug.mean")
macro("bugBoth", f"{bv['bothbugs']['mean']:.3f}", src, "per_variant.bothbugs.mean")
macro("bugShiftFrac", pct(J("results/20260717-022533_p1_bugverify_fa_auto.json")["diagnostics"]["shift_test"]["shifted_wins_frac"]),
      src, "diagnostics.shift_test.shifted_wins_frac")
fa = J("results/20260717-162735_p2_fixverify_fixA.json")["per_variant"]
fb = J("results/20260717-162740_p2_fixverify_fixB.json")["per_variant"]
macro("bugFixAbuild", f"{fa['layerbug']['mean']:.4f}", "results/20260717-162735_p2_fixverify_fixA.json", "per_variant.layerbug.mean")
macro("bugFixBbuild", f"{fb['clsbug']['mean']:.4f}", "results/20260717-162740_p2_fixverify_fixB.json", "per_variant.clsbug.mean")
bb = J("results/20260717-162745_p2_fixverify_both.json")["per_variant"]["correct"]
src = "results/20260717-162745_p2_fixverify_both.json"
macro("bugFixedMean", f"{bb['mean']:.4f}", src, "per_variant.correct.mean")
macro("bugFixedMedian", f"{bb['median']:.5f}", src, "per_variant.correct.median")
macro("bugFixedMin", f2(bb["min"]), src, "per_variant.correct.min")
macro("bugFixedNlow", str(round((1 - bb["frac_gt_0.99"]) * 576)), src, "(1 - per_variant.correct.frac_gt_0.99) * 576")
ft = J("results/20260717-171500_p2_textvqa_paired_fixed_vs_unfixed.json")["paired_fixed_vs_unfixed"]
src = "results/20260717-171500_p2_textvqa_paired_fixed_vs_unfixed.json"
macro("fixTaskFixed", pct(ft["fixed_acc"], 2), src, "paired_fixed_vs_unfixed.fixed_acc")
macro("fixTaskUnfixed", pct(ft["unfixed_acc"], 2), src, "paired_fixed_vs_unfixed.unfixed_acc")
macro("fixTaskDiff", signed(100 * ft["mean_diff"], 2), src, "paired_fixed_vs_unfixed.mean_diff")
macro("fixTaskCi", ci(100 * ft["bootstrap_95ci"][0], 100 * ft["bootstrap_95ci"][1], 2), src, "paired_fixed_vs_unfixed.bootstrap_95ci")

# CLI vs server on the same M4 build (keep=1.0), and M4 vs P100 parity
cli = {json.loads(l)["i"]: json.loads(l) for l in (RES / "20260717-163502_p2_textvqa_llamacpp_fixed.preds.jsonl").read_text().splitlines() if l.strip()}
srv = {json.loads(l)["i"]: json.loads(l) for l in (RES / "raw/p3_textvqa_m4_cpu_keep1.preds.jsonl").read_text().splitlines() if l.strip()}
macro("cliServerDiff", str(sum(1 for i in cli if cli[i].get("pred", "").strip() != srv[i].get("pred", "").strip())),
      "results/20260717-163502_p2_textvqa_llamacpp_fixed.preds.jsonl vs results/raw/p3_textvqa_m4_cpu_keep1.preds.jsonl",
      "count of samples whose pred text differs")
par = {r["keep"]: r for r in J("results/20260719-002506_p3_textvqa_cpu_gpu_parity.json")["per_ratio"]}
macro("parityExactOne", pct(par[1.0]["exact_match_rate"]), "results/20260719-002506_p3_textvqa_cpu_gpu_parity.json", "per_ratio[keep=1].exact_match_rate")
macro("parityExactMin", pct(par[0.05]["exact_match_rate"]), "results/20260719-002506_p3_textvqa_cpu_gpu_parity.json", "per_ratio[keep=0.05].exact_match_rate")

# encoder outputs across backends
xb_path = latest("*_cross_backend_embedding_agreement.json")
if xb_path:
    xb = {(q["a"], q["b"]): q for q in json.loads(xb_path.read_text())["pairs"] if "error" not in q}
    src = str(xb_path.relative_to(REPO))
    q = xb[("m4_cpu", "p100_cuda")]
    macro("crossBackendCos", f"{q['cos_mean']:.3f}", src, "pairs[m4_cpu,p100_cuda].cos_mean")
    macro("crossBackendNlow", str(q["n_below_0.99"]), src, "pairs[m4_cpu,p100_cuda].n_below_0.99")
    macro("crossBackendNhalf", str(q["n_below_0.5"]), src, "pairs[m4_cpu,p100_cuda].n_below_0.5")
    macro("crossBackendMin", f"{q['cos_min']:.2f}".replace("-", "\\ensuremath{-}"), src, "pairs[m4_cpu,p100_cuda].cos_min")
    macro("crossBackendMedian", f"{q['cos_median']:.4f}", src, "pairs[m4_cpu,p100_cuda].cos_median")
    if ("m5_cpu", "m5_metal") in xb:
        qm_ = xb[("m5_cpu", "m5_metal")]
        macro("crossMetalNhalf", str(qm_["n_below_0.5"]), src, "pairs[m5_cpu,m5_metal].n_below_0.5")
        macro("crossMetalMin", f"{qm_['cos_min']:.2f}", src, "pairs[m5_cpu,m5_metal].cos_min")
    if ("m5_cpu", "m5_metal") in xb:
        q = xb[("m5_cpu", "m5_metal")]
        macro("crossMetalCos", f"{q['cos_mean']:.4f}", src, "pairs[m5_cpu,m5_metal].cos_mean")
        macro("crossMetalNlow", str(q["n_below_0.99"]), src, "pairs[m5_cpu,m5_metal].n_below_0.99")
    if ("m4_cpu", "m5_cpu") in xb:
        macro("crossCpuBitwise", "bitwise identical" if xb[("m4_cpu", "m5_cpu")]["bitwise_equal"] else "not bitwise identical",
              src, "pairs[m4_cpu,m5_cpu].bitwise_equal")

# combined warm table (P100 | M4), July server logs
wp, wm = latest("*_warm_server_timing_p3_textvqa_kaggle_gpu.json"), latest("*_warm_server_timing_p3_textvqa_m4_cpu.json")
if wp and wm:
    dp, dm = json.loads(wp.read_text()), json.loads(wm.read_text())
    lines = []
    for rp, rm in zip(dp["table"], dm["table"]):
        def cells(r):
            pv = r.get("paired_vs_keep1")
            return [f0(r["full_image_requests"]["prompt_ms_median"]),
                    "---" if not pv else f"{pv['speedup_median']:.2f}",
                    "---" if not pv else pct(pv["ceiling_fraction_median"], 0),
                    "---" if not pv else pct(pv["encoder_subtracted"]["ceiling_fraction_median"], 0)]
        lines.append(" & ".join([f"{rp['keep']:.2f}", str(rp["k_image"])] + cells(rp) + cells(rm)) + " \\\\")
    (OUT / "tab_warm_july.tex").write_text("\n".join(lines) + "\n")
    PROV.append(("tab_warm_july.tex", "table", f"{wp.relative_to(REPO)} ; {wm.relative_to(REPO)}", "table[*]"))

# ------------------------------------------- derived quantities used in prose
import numpy as _np

# largest within-cell coefficient of variation of prefill, per platform
for prefix, key, _ in PLATFORMS:
    if key in cold:
        cv = max(r["prefill_ms_std"] / r["prefill_ms_mean"] for r in cold[key]["rows"])
        macro(prefix + "CvMax", f1(100 * cv), f"{FA_SRC} :: cold_latency.{key}", "max rows[*].prefill_ms_std / prefill_ms_mean")
    else:
        pend(prefix + "CvMax")

for prefix, key in [(p_, k_) for p_, k_, _ in QUANTS + EARLIER]:
    if key in cold:
        cv = max(r["prefill_ms_std"] / r["prefill_ms_mean"] for r in cold[key]["rows"])
        macro(prefix + "CvMax", f1(100 * cv), f"{FA_SRC} :: cold_latency.{key}", "max rows[*].prefill_ms_std / prefill_ms_mean")
    else:
        pend(prefix + "CvMax")

# smallest R^2 among the prefill fits of the five configurations (rounded DOWN to two decimals)
import math as _math
r2s = [cold[k]["fit_vs_prompt_tokens"]["prefill"]["r2"] for _, k, _ in PLATFORMS if k in cold]
macro("minFitRsq", f"{_math.floor(min(r2s) * 100) / 100:.2f}", FA_SRC,
      "floor to 2 decimals of min over the five configurations of cold_latency.*.fit_vs_prompt_tokens.prefill.r2")

# largest relative residual of the affine prefill fit, per configuration: (measured - fitted) / measured
_res_all = []
for prefix, key, _ in PLATFORMS:
    if key in cold:
        f_ = cold[key]["fit_vs_prompt_tokens"]["prefill"]
        res = [(r["keep"], (r["prefill_ms_mean"] - (f_["F_intercept_ms"] + f_["c_ms_per_token"] * r["n_prompt_tokens"])) / r["prefill_ms_mean"])
               for r in cold[key]["rows"]]
        k_, v_ = max(res, key=lambda t: abs(t[1]))
        _res_all.append(abs(v_))
        macro(prefix + "ResidMax", signed(100 * v_, 0), f"{FA_SRC} :: cold_latency.{key}",
              f"largest |measured - fitted| / measured over rows (at keep={k_:g}), signed")
        macro(prefix + "ResidAbs", f0(100 * abs(v_)), f"{FA_SRC} :: cold_latency.{key}",
              f"largest |measured - fitted| / measured over rows (at keep={k_:g})")
    else:
        pend(prefix + "ResidMax"); pend(prefix + "ResidAbs")
if _res_all:
    macro("maxResidPct", f0(100 * max(_res_all)), FA_SRC, "max over the five configurations of the largest relative fit residual")

# H1 counts for the other readings of the prediction
for nm, key in [("honeTtftBelow", "cold_ttft__p11" if _P11 else "cold_ttft__cpu=m5_cpu_Q4_K_M_rep3"),
                ("honeTtftThirdBelow", "cold_ttft__cpu=m5_cpu_Q4_K_M_rep3"),
                ("honeTtftFirstBelow", "cold_ttft__cpu=m5_cpu_Q4_K_M"), ("honeTtftSecondBelow", "cold_ttft__cpu=m5_cpu_Q4_K_M_rep2")]:
    if key in FA.get("h1_m5_cpu_vs_metal", {}):
        macro(nm, str(sum(1 for r in FA["h1_m5_cpu_vs_metal"][key]["rows"] if r["metal_below_cpu"])), FA_SRC,
              f"h1_m5_cpu_vs_metal.{key}.rows[*].metal_below_cpu (count of 5)")
    else:
        pend(nm)

_h1 = FA.get("h1_m5_cpu_vs_metal", {})
for q_, nm in (("prefill", "honeColdAll"), ("ttft", "honeTtftAll")):
    cnt = [sum(1 for r in v["rows"] if r["metal_below_cpu"]) for k, v in _h1.items()
           if k.startswith(f"cold_{q_}__") and (q_ != "prefill" or not _EA or ("encalone" in k and "p11" not in k))]
    macro(nm + "Lo", str(min(cnt)), FA_SRC, f"h1_m5_cpu_vs_metal.cold_{q_}__*: smallest count of ratios with Metal below CPU")
    macro(nm + "Hi", str(max(cnt)), FA_SRC, f"h1_m5_cpu_vs_metal.cold_{q_}__*: largest count of ratios with Metal below CPU")

# run-level bootstrap interval of the Q2_K prefill fraction at keep 0.75 (first Q2_K sweep)
if "m5_cpu_Q2_K" in cold:
    r_ = {r["keep"]: r for r in cold["m5_cpu_Q2_K"]["rows"]}[0.75]
    macro("qtwofirstFracCiLo", pct(r_["fraction_prefill_ci95"][0], 0), f"{FA_SRC} :: cold_latency.m5_cpu_Q2_K", "rows[keep=0.75].fraction_prefill_ci95[0]")
    macro("qtwofirstFracCiHi", pct(r_["fraction_prefill_ci95"][1], 0), f"{FA_SRC} :: cold_latency.m5_cpu_Q2_K", "rows[keep=0.75].fraction_prefill_ci95[1]")

# quiet-session reruns (NOTES.md amendment 9): fits, and the 10-point rule on that triple
if QUANTS[1][1] in cold:
    macro("qtwoPrefillTenth", f0({r["keep"]: r for r in cold[QUANTS[1][1]]["rows"]}[0.1]["prefill_ms_mean"]),
          f"{FA_SRC} :: cold_latency.{QUANTS[1][1]}", "rows[keep=0.1].prefill_ms_mean")
else:
    pend("qtwoPrefillTenth")
_h3 = FA.get("h3_latency", {})
for q, nm in [("prefill", "hthreeQuiet"), ("ttft", "hthreeQuietTtft")]:
    key = f"{q}__vs__quiet_session"
    if key in _h3:
        macro(nm + "Verdict", _h3[key]["verdict"], FA_SRC, f"h3_latency.{key}.verdict")
        for qq, qn in [("m5_cpu_Q8_0_rep2", "Qeight"), ("m5_cpu_Q2_K_rep2", "Qtwo")]:
            rs = [r for r in _h3[key]["rows"] if r["quant"] == qq]
            macro(nm + qn + "Outside", str(sum(1 for r in rs if not r["within_10pp"])), FA_SRC, f"h3_latency.{key}.rows[quant={qq}].within_10pp (count false of 5)")
            macro(nm + qn + "MaxGap", f1(max(abs(r["gap_pp"]) for r in rs)), FA_SRC, f"h3_latency.{key}.rows[quant={qq}].gap_pp (max abs)")
    else:
        pend(nm + "Verdict")
        for qn in ("Qeight", "Qtwo"):
            pend(nm + qn + "Outside"); pend(nm + qn + "MaxGap")

# image batch on CPU builds: per-token cost of the 29-token batch (below the BLAS threshold) and of
# the 58-token batch (above it), text tokens, and the fit over batches of 32 tokens or more
_ib = FA.get("image_batch_cpu", {})
for prefix, key in [("ibQtwo", QUANTS[1][1]), ("ibQeight", QUANTS[0][1]), ("ibMfive", PLATFORMS[3][1]),
                    ("ibQfour", QFOUR_KEY), ("ibMfour", "july_m4_cpu"), ("ibXeon", "july_x86_cpu")]:
    names = ["PerTokSmall", "PerTokTenth", "TextPerTok", "TextMs", "FitC", "FitA"]
    if key not in _ib or "fit_image_batch_K_ge_32" not in _ib[key]:
        for n in names:
            pend(prefix + n)
        continue
    src = f"{FA_SRC} :: image_batch_cpu.{key}"
    rows = {r["keep"]: r for r in _ib[key]["rows"]}
    macro(prefix + "PerTokSmall", f1(rows[0.05]["image_batch_ms_per_token"]), src, "rows[keep=0.05].image_batch_ms_per_token")
    macro(prefix + "PerTokTenth", f1(rows[0.1]["image_batch_ms_per_token"]), src, "rows[keep=0.1].image_batch_ms_per_token")
    if 0.5 in rows and 1.0 in rows:   # two decimals: the difference between the two is the point
        macro(prefix + "PerTokHalfFine", f2(rows[0.5]["image_batch_ms_per_token"]), src, "rows[keep=0.5].image_batch_ms_per_token")
        macro(prefix + "PerTokFullFine", f2(rows[1.0]["image_batch_ms_per_token"]), src, "rows[keep=1].image_batch_ms_per_token")
    macro(prefix + "TextPerTok", f1(rows[0.05]["text_and_other_ms_per_text_token"]), src, "rows[keep=0.05].text_and_other_ms_per_text_token")
    _tm = [r["text_and_other_ms"] for r in _ib[key]["rows"]]
    macro(prefix + "TextMs", f0(sum(_tm) / len(_tm)), src, "mean over rows of text_and_other_ms")
    macro(prefix + "FitC", f0(_ib[key]["fit_image_batch_K_ge_32"]["F_intercept_ms"]), src, "fit_image_batch_K_ge_32.F_intercept_ms")
    macro(prefix + "FitA", f2(_ib[key]["fit_image_batch_K_ge_32"]["c_ms_per_token"]), src, "fit_image_batch_K_ge_32.c_ms_per_token")
_nb = FA.get("noblas_multimodal_Q2_K")
if _nb:
    rows = {r["keep"]: r for r in _nb["rows"]}
    src = f"{FA_SRC} :: noblas_multimodal_Q2_K"
    for nm, k in [("Tenth", 0.1), ("Twentieth", 0.05)]:
        macro("nbmmQtwoPrefill" + nm, f0(rows[k]["prefill_ms_mean"]), src, f"rows[keep={k}].prefill_ms_mean")
        macro("nbmmQtwoPerTok" + nm, f1(rows[k]["image_batch_ms_per_token"]), src, f"rows[keep={k}].image_batch_ms_per_token")
else:
    for nm in ("PrefillTenth", "PrefillTwentieth", "PerTokTenth", "PerTokTwentieth"):
        pend("nbmmQtwo" + nm)

# flash attention on/off on the unmodified build: tokens below 0.99 against the both-defects reference
for nm, f_ in [("bugUnfixedNlowFaAuto", "results/20260717-022533_p1_bugverify_fa_auto.json"),
               ("bugUnfixedNlowFaOff", "results/20260717-022600_p1_bugverify_fa_off.json")]:
    macro(nm, str(round((1 - J(f_)["per_variant"]["bothbugs"]["frac_gt_0.99"]) * 576)), f_,
          "(1 - per_variant.bothbugs.frac_gt_0.99) * 576")

# M4 session-to-session spread of unpruned prefill (four keep=1.0 cells)
if sens:
    b = [x["prefill_ms_mean"] for x in sens] + [cold["july_m4_cpu"]["rows"][0]["prefill_ms_mean"]]
    macro("mfourBaselineSpreadPct", f1(100 * (max(b) - min(b)) / (sum(b) / len(b))), FA_SRC,
          "(max - min) / mean of prefill_ms_mean over four keep=1.0 cells")

# July TextVQA n=200: paired standard error at keep=0.05 and the loss detectable at 80% power
def _scores(tag, keep):
    rows = [json.loads(l) for l in (RES / "raw" / f"{tag}_keep{keep}.preds.jsonl").read_text().splitlines() if l.strip()]
    return _np.array([r["acc"] for r in sorted(rows, key=lambda r: r["i"])])
ses = []
for tag in ("p3_textvqa_kaggle_gpu", "p3_textvqa_m4_cpu"):
    d_ = _scores(tag, "0.05") - _scores(tag, "1")
    ses.append(100 * d_.std(ddof=1) / _np.sqrt(d_.size))
src = "results/raw/p3_textvqa_{kaggle_gpu,m4_cpu}_keep{1,0.05}.preds.jsonl"
macro("tvjulySe", f1(max(ses)), src, "paired standard error of per-sample differences, keep 0.05 vs 1.0 (max of two backends)")
macro("tvjulyMde", f0(2.8 * max(ses)), src, "2.8 x paired SE (two-sided 5% test, 80% power)")
sim = J("results/20260717-025827_p1_textvqa_prune_sim.json")
macro("tvOcrN", str(sim["n_with_ocr_line"]), "results/20260717-025827_p1_textvqa_prune_sim.json", "n_with_ocr_line")
gpu_base = json.loads(Path(sorted(glob.glob(str(RES / "*_p3_textvqa_kaggle_gpu_paired_bootstrap.json")))[0]).read_text())["baseline"]["acc_mean"]
macro("hfGap", f1(100 * (sim["summary"]["1"]["acc_mean"] - gpu_base)), "results/20260717-025827_p1_textvqa_prune_sim.json ; *_p3_textvqa_kaggle_gpu_paired_bootstrap.json",
      "summary.1.acc_mean - baseline.acc_mean")
# paired bootstrap interval of that gap over the 200 samples (10,000 resamples, seed 42)
_hf = {r["i"]: r["pred"]["1"]["acc"] for r in sim["records"]}
_lc = {r["i"]: r["acc"] for r in (json.loads(l) for l in
       (RES / "raw" / "p3_textvqa_kaggle_gpu_keep1.preds.jsonl").read_text().splitlines() if l.strip())}
_ids = sorted(set(_hf) & set(_lc))
_dv = _np.array([_hf[i] - _lc[i] for i in _ids])
_rng = _np.random.default_rng(42)
_bs = _dv[_rng.integers(0, _dv.size, (10000, _dv.size))].mean(1)
macro("hfGapCi", ci(*[100 * v for v in _np.percentile(_bs, [2.5, 97.5])]),
      "results/20260717-025827_p1_textvqa_prune_sim.json ; results/raw/p3_textvqa_kaggle_gpu_keep1.preds.jsonl",
      f"percentile bootstrap of the mean per-sample difference, n={_dv.size}, 10000 resamples, seed 42")
macro("hfGapN", str(_dv.size), "same", "number of paired samples")

# minutes between the last main M4 cell and the first extension cell
ext_m4 = FA.get("july_extension_cells_machine_state", {}).get("july_m4_cpu")
if ext_m4:
    import datetime as _dt
    ts_ = {r["keep"]: _dt.datetime.strptime(r["timestamp"], "%Y%m%d-%H%M%S") for r in ext_m4}
    macro("extGapMin", str(round((ts_[0.03] - ts_[0.05]).total_seconds() / 60)), FA_SRC,
          "july_extension_cells_machine_state.july_m4_cpu timestamps: keep 0.03 minus keep 0.05")

if QUANTS[0][1] in cold and PLATFORMS[3][1] in cold:
    macro("qeightFitCRatio", f1(cold[QUANTS[0][1]]["fit_vs_prompt_tokens"]["prefill"]["F_intercept_ms"]
                                / cold[QFOUR_KEY]["fit_vs_prompt_tokens"]["prefill"]["F_intercept_ms"]),
          FA_SRC, f"cold_latency.{QUANTS[0][1]} / cold_latency.{QFOUR_KEY} : fit_vs_prompt_tokens.prefill.F_intercept_ms (same session)")
else:
    pend("qeightFitCRatio")

# first decode call of each fresh process, read from the raw run logs (exploratory), and the
# repack / no-repack test of NOTES.md amendment 10
_fc = FA.get("first_decode_call", {})
FC = [("fcMfour", "july_m4_cpu", "M4 Pro, July sweep"),
      ("fcMfourExt", "july_m4_cpu_extension", "M4 Pro, cells below 5\\% keep"),
      ("fcXeon", "july_x86_cpu", "x86"),
      ("fcMfiveFirst", "m5_cpu_Q4_K_M", "M5, Q4\\_K\\_M, first session"),
      ("fcMfiveSecond", "m5_cpu_Q4_K_M_rep2", "M5, Q4\\_K\\_M, second session"),
      ("fcMfive", "m5_cpu_Q4_K_M_rep3", "M5, Q4\\_K\\_M, third session"),
      ("fcMfiveFourth", "p11_m5cpu_Q4_K_M", "M5, Q4\\_K\\_M, fourth session"),
      ("fcTfour", "m5_cpu_Q4_K_M_t4", "M5, Q4\\_K\\_M, four threads"),
      ("fcQeightFirst", "m5_cpu_Q8_0", "M5, Q8\\_0, first session"),
      ("fcQeight", "m5_cpu_Q8_0_rep2", "M5, Q8\\_0, third session"),
      ("fcQtwoFirst", "m5_cpu_Q2_K", "M5, Q2\\_K, first session"),
      ("fcQtwo", "m5_cpu_Q2_K_rep2", "M5, Q2\\_K, third session"),
      ("fcPtenRepackQfour", "p10_repack_noblas_Q4_K_M", "M5, Q4\\_K\\_M, repacking test, default"),
      ("fcPtenNorepackQfour", "p10_norepack_noblas_Q4_K_M", "M5, Q4\\_K\\_M, repacking test, no repacking"),
      ("fcPtenRepackQfourTwo", "p10r2_repack_noblas_Q4_K_M", "M5, Q4\\_K\\_M, repacking test, default, round 2"),
      ("fcPtenNorepackQfourTwo", "p10r2_norepack_noblas_Q4_K_M", "M5, Q4\\_K\\_M, repacking test, no repacking, round 2"),
      ("fcPtenRepackQeight", "p10_repack_noblas_Q8_0", "M5, Q8\\_0, repacking test, default"),
      ("fcPtenNorepackQeight", "p10_norepack_noblas_Q8_0", "M5, Q8\\_0, repacking test, no repacking"),
      ("fcPtenBlasNorepackQfour", "p10_norepack_blas_Q4_K_M", "M5, Q4\\_K\\_M, repacking test, no repacking, BLAS build")]
# the sweep the Section 4.4 text describes: the main M5 CPU row
FC.append(("fcMain", "p11_m5cpu_Q4_K_M" if isinstance(_fc.get("p11_m5cpu_Q4_K_M"), dict) else "m5_cpu_Q4_K_M_rep3", None))
_fc_lines = []
for prefix, key, label in FC:
    names = ["FirstLo", "FirstHi", "ExcessLo", "ExcessHi", "FaultsLo", "FaultsHi", "RepackGib", "FootLo", "FootHi",
             "RunLo", "RunHi", "WarmLo", "WarmHi", "Corr", "MinFaultsRun", "MinFaultsRunFirst", "Splits", "Nruns"]
    s_ = _fc.get(key)
    if not isinstance(s_, dict):
        for n in names:
            pend(prefix + n)
        if key.startswith(("p10", "p11")) and label:
            _fc_lines.append(f"{label} & \\multicolumn{{6}}{{c}}{{\\pending}} \\\\")
        continue
    src = f"{FA_SRC} :: first_decode_call.{key}"

    def _rng(field, fmt, scale=1.0, name=None):
        v = s_.get(f"{field}_range")
        if not v:
            if name:
                pend(prefix + name + "Lo"); pend(prefix + name + "Hi")
            return "--"
        if name:
            macro(prefix + name + "Lo", fmt(v[0] * scale), src, f"{field}_range[0]")
            macro(prefix + name + "Hi", fmt(v[1] * scale), src, f"{field}_range[1]")
        return _span(fmt(v[0] * scale), fmt(v[1] * scale), v[0])
    cells = [label, _rng("first_call_ms", f0, name="First"), _rng("second_text_ms", f0),
             _rng("first_call_excess_ms", f0, name="Excess"), _rng("major_faults", f0, name="Faults")]
    if s_.get("repack_mib") is not None:
        macro(prefix + "RepackGib", f1(s_["repack_mib"] / 1024), src, "repack_mib / 1024")
        cells.append(f1(s_["repack_mib"] / 1024))
    else:
        pend(prefix + "RepackGib")
        cells.append("--")
    cells.append(_rng("peak_footprint_mib", f1, scale=1 / 1024, name="Foot"))
    _rng("warmup_ms", f0, name="Warm")
    macro(prefix + "RunLo", f0(s_["first_call_ms_run_range"][0]), src, "first_call_ms_run_range[0]")
    macro(prefix + "RunHi", f0(s_["first_call_ms_run_range"][1]), src, "first_call_ms_run_range[1]")
    macro(prefix + "Nruns", str(s_["n_runs_total"]), src, "n_runs_total")
    if "corr_first_call_vs_major_faults_over_runs" in s_:
        c_ = s_["corr_first_call_vs_major_faults_over_runs"]
        macro(prefix + "Corr", ("\\ensuremath{-}" if round(c_, 2) < 0 else "") + f"{abs(c_):.2f}", src, "corr_first_call_vs_major_faults_over_runs")
    else:
        pend(prefix + "Corr")
    if "run_with_fewest_major_faults" in s_:
        macro(prefix + "MinFaultsRun", f0(s_["run_with_fewest_major_faults"]["major_faults"]), src, "run_with_fewest_major_faults.major_faults")
        macro(prefix + "MinFaultsRunFirst", f0(s_["run_with_fewest_major_faults"]["first_call_ms"]), src, "run_with_fewest_major_faults.first_call_ms")
    else:
        pend(prefix + "MinFaultsRun"); pend(prefix + "MinFaultsRunFirst")
    if s_.get("graph_splits_values"):
        macro(prefix + "Splits", ", ".join(str(v) for v in s_["graph_splits_values"]), src, "graph_splits_values")
    else:
        pend(prefix + "Splits")
    if label:
        _fc_lines.append(" & ".join(cells) + " \\\\")
        PROV.append((f"tab_firstcall.tex row {label}", "table row", src, "ranges over the cells of the sweep of per-cell means"))
(OUT / "tab_firstcall.tex").write_text("\n".join(_fc_lines) + "\n")
# compact version for the main text: the sweeps the argument of Sections 4.4 and 4.5 uses
_main_rows = [("M4 Pro, Q4\\_K\\_M", "july_m4_cpu"),
              ("M5, Q4\\_K\\_M", "p11_m5cpu_Q4_K_M" if isinstance(_fc.get("p11_m5cpu_Q4_K_M"), dict) else "m5_cpu_Q4_K_M_rep3"),
              ("M5, Q8\\_0", "m5_cpu_Q8_0_rep2"), ("M5, Q2\\_K", "m5_cpu_Q2_K_rep2"),
              ("M5, Q4\\_K\\_M, test: default", "p10_repack_noblas_Q4_K_M"),
              ("M5, Q4\\_K\\_M, test: no repacking", "p10_norepack_noblas_Q4_K_M")]
_lines = []
for label, key in _main_rows:
    s_ = _fc.get(key)
    if not isinstance(s_, dict):
        _lines.append(f"{label} & \\multicolumn{{4}}{{c}}{{\\pending}} \\\\")
        continue
    def _r(field, fmt, scale=1.0):
        v = s_.get(f"{field}_range")
        return "--" if not v else _span(fmt(v[0] * scale), fmt(v[1] * scale), v[0])
    _lines.append(" & ".join([label, _r("first_call_ms", f0), _r("first_call_excess_ms", f0),
                              f1(s_["repack_mib"] / 1024) if s_.get("repack_mib") is not None else "--",
                              _r("peak_footprint_mib", f1, 1 / 1024)]) + " \\\\")
(OUT / "tab_firstcall_main.tex").write_text("\n".join(_lines) + "\n")
for prefix, key in (("fcXeon", "july_x86_cpu"), ("fcMfour", "july_m4_cpu")):
    v_ = _fc.get(key, {}).get("second_text_ms_range") if isinstance(_fc.get(key), dict) else None
    if v_:
        macro(prefix + "SecondPerTokLo", f0(v_[0] / 12), f"{FA_SRC} :: first_decode_call.{key}", "second_text_ms_range[0] / 12")
        macro(prefix + "SecondPerTokHi", f0(v_[1] / 12), f"{FA_SRC} :: first_decode_call.{key}", "second_text_ms_range[1] / 12")
        macro(prefix + "SecondLo", f0(v_[0]), f"{FA_SRC} :: first_decode_call.{key}", "second_text_ms_range[0]")
        macro(prefix + "SecondHi", f0(v_[1]), f"{FA_SRC} :: first_decode_call.{key}", "second_text_ms_range[1]")
    else:
        for n in ("SecondPerTokLo", "SecondPerTokHi", "SecondLo", "SecondHi"):
            pend(prefix + n)

_p10 = FA.get("repack_test_p10", {})
for prefix, key in [("ptenRepackQfour", "repack_noblas_Q4_K_M"), ("ptenNorepackQfour", "norepack_noblas_Q4_K_M"),
                    ("ptenRepackQeight", "repack_noblas_Q8_0"), ("ptenNorepackQeight", "norepack_noblas_Q8_0"),
                    ("ptenBlasNorepackQfour", "norepack_blas_Q4_K_M"),
                    ("ptenRepackQfourTwo", "repack_noblas_Q4_K_M_round2"),
                    ("ptenNorepackQfourTwo", "norepack_noblas_Q4_K_M_round2")]:
    names = ["FitC", "FitA", "FitShare", "PrefillBase", "PrefillMin", "PrefillQuarter", "ImgLineC", "ImgLineA", "ImgPerTokMin"]
    if key not in _p10:
        for n in names:
            pend(prefix + n)
        continue
    s_ = _p10[key]
    src = f"{FA_SRC} :: repack_test_p10.{key}"
    fp_ = s_["fit_vs_prompt_tokens"]["prefill"]
    rows = {r["keep"]: r for r in s_["rows"]}
    macro(prefix + "FitC", f0(fp_["F_intercept_ms"]), src, "fit_vs_prompt_tokens.prefill.F_intercept_ms (three cells)")
    macro(prefix + "FitA", f2(fp_["c_ms_per_token"]), src, "fit_vs_prompt_tokens.prefill.c_ms_per_token (three cells)")
    macro(prefix + "FitShare", pct(fp_["C_share_of_unpruned"]), src, "fit_vs_prompt_tokens.prefill.C_share_of_unpruned (three cells)")
    macro(prefix + "PrefillBase", f0(rows[1.0]["prefill_ms_mean"]), src, "rows[keep=1].prefill_ms_mean")
    macro(prefix + "PrefillMin", f0(rows[0.05]["prefill_ms_mean"]), src, "rows[keep=0.05].prefill_ms_mean")
    macro(prefix + "PrefillQuarter", f0(rows[0.25]["prefill_ms_mean"]), src, "rows[keep=0.25].prefill_ms_mean") if 0.25 in rows else pend(prefix + "PrefillQuarter")
    if "image_batch_line_K144_K576" in s_:
        macro(prefix + "ImgLineC", f0(s_["image_batch_line_K144_K576"]["F_intercept_ms"]), src, "image_batch_line_K144_K576.F_intercept_ms")
        macro(prefix + "ImgLineA", f2(s_["image_batch_line_K144_K576"]["c_ms_per_token"]), src, "image_batch_line_K144_K576.c_ms_per_token")
        macro(prefix + "ImgPerTokMin", f1(s_["image_batch_ms_per_token"]["0.05"]), src, "image_batch_ms_per_token[0.05]")
    else:
        for n in ("ImgLineC", "ImgLineA", "ImgPerTokMin"):
            pend(prefix + n)

_cv_p10 = [r["prefill_ms_std"] / r["prefill_ms_mean"] for s_ in _p10.values() for r in s_["rows"]]
macro("ptenCvMax", pct(max(_cv_p10)), f"{FA_SRC} :: repack_test_p10", "max over all cells of prefill_ms_std / prefill_ms_mean") if _cv_p10 else pend("ptenCvMax")

# system-wide compressor / paging activity during the runs of the repack test (vm_stat 1), in GiB
# per timed process (pages of 16 KiB, mean over the cells of the sweep)
_vm = FA.get("repack_test_p10_vm_stat", {})
for prefix, key in [("ptenRepackQfour", "repack_noblas_Q4_K_M"), ("ptenNorepackQfour", "norepack_noblas_Q4_K_M"),
                    ("ptenRepackQeight", "repack_noblas_Q8_0"), ("ptenNorepackQeight", "norepack_noblas_Q8_0"),
                    ("ptenBlasNorepackQfour", "norepack_blas_Q4_K_M"),
                    ("ptenRepackQfourTwo", "repack_noblas_Q4_K_M_round2"),
                    ("ptenNorepackQfourTwo", "norepack_noblas_Q4_K_M_round2")]:
    for col, nm in [("dcomprs", "DcomprGib"), ("comprs", "ComprGib"), ("pageins", "PageinGib"), ("swapins", "SwapinGib")]:
        v_ = _vm.get(key, {}).get(f"{col}_pages_mean_per_run_over_cells") if isinstance(_vm.get(key), dict) else None
        if v_ is None:
            pend(prefix + nm)
        else:
            macro(prefix + nm, f2(v_ * 16384 / 2 ** 30), f"{FA_SRC} :: repack_test_p10_vm_stat.{key}",
                  f"{col}_pages_mean_per_run_over_cells * 16384 / 2^30")

# cost of a decode call (exploratory, NOTES.md amendment 11)
_dc = FA.get("decode_call_cost_exploratory", {})
_dc_lines = []
for prefix, key, label in [("dcMetal", "m5metal", "M5 GPU (Metal)"), ("dcCpu", "m5cpu", "M5 CPU")]:
    e_ = _dc.get(key, {})
    src = f"{FA_SRC} :: decode_call_cost_exploratory.{key}"
    fit_ = e_.get("split_593", {}).get("fit_time_vs_calls")
    if fit_:
        macro(prefix + "PerCall", f0(fit_["ms_per_extra_call"]), src, "split_593.fit_time_vs_calls.ms_per_extra_call")
        macro(prefix + "PerCallSe", f0(fit_["ms_per_extra_call_se"]), src, "split_593.fit_time_vs_calls.ms_per_extra_call_se")
        by_ = {r["decode_calls"]: r for r in e_["split_593"]["rows"]}
        macro(prefix + "SplitOne", f0(by_[1]["prefill_ms_mean"]), src, "split_593.rows[decode_calls=1].prefill_ms_mean")
        macro(prefix + "SplitThree", f0(by_[3]["prefill_ms_mean"]), src, "split_593.rows[decode_calls=3].prefill_ms_mean")
        macro(prefix + "SplitTen", f0(by_[10]["prefill_ms_mean"]), src, "split_593.rows[decode_calls=10].prefill_ms_mean")
    else:
        for n in ("PerCall", "PerCallSe", "SplitOne", "SplitThree", "SplitTen"):
            pend(prefix + n)
    single_ = {r["n_prompt"]: r for r in e_.get("single_call", {}).get("rows", [])}
    for n_, nm in ((5, "SingleFive"), (12, "SingleTwelve"), (29, "SingleTwentyNine"), (58, "SingleFiftyEight"), (75, "SingleSeventyFive")):
        if n_ in single_:
            macro(prefix + nm, f0(single_[n_]["prefill_ms_mean"]), src, f"single_call.rows[N={n_}].prefill_ms_mean")
        else:
            pend(prefix + nm)
    pred_ = {r["keep"]: r for r in e_.get("three_calls_vs_warm_server", [])}
    for k_, nm in ((0.05, "Twentieth"), (0.1, "Tenth")):
        if k_ in pred_:
            macro(prefix + "Sum" + nm, f0(pred_[k_]["sum_of_three_single_calls_ms"]), src, f"three_calls_vs_warm_server[keep={k_}].sum_of_three_single_calls_ms")
            macro(prefix + "Warm" + nm, f0(pred_[k_]["warm_server_prefill_ms"]), src, f"three_calls_vs_warm_server[keep={k_}].warm_server_prefill_ms")
            macro(prefix + "Ratio" + nm, f2(pred_[k_]["ratio_sum_over_warm"]), src, f"three_calls_vs_warm_server[keep={k_}].ratio_sum_over_warm")
        else:
            for x in ("Sum", "Warm", "Ratio"):
                pend(prefix + x + nm)
    if e_:
        split_ = {r["decode_calls"]: r for r in e_.get("split_593", {}).get("rows", [])}
        _dc_lines.append(" & ".join(
            [label] + [f0(single_[n_]["prefill_ms_mean"]) if n_ in single_ else "--" for n_ in (5, 12, 17, 29, 46, 58, 75)]
            + [f0(split_[c_]["prefill_ms_mean"]) if c_ in split_ else "--" for c_ in (1, 2, 3, 5, 10)]) + " \\\\")
        PROV.append((f"tab_decodecall.tex row {label}", "table row", src, "single_call.rows; split_593.rows"))
    else:
        _dc_lines.append(f"{label} & \\multicolumn{{12}}{{c}}{{\\pending}} \\\\")
(OUT / "tab_decodecall.tex").write_text("\n".join(_dc_lines) + "\n")

# more of the decode-call cells: the Metal floor and the split cells
for prefix, key in [("dcMetal", "m5metal"), ("dcCpu", "m5cpu")]:
    e_ = _dc.get(key, {})
    src = f"{FA_SRC} :: decode_call_cost_exploratory.{key}"
    single_ = {r["n_prompt"]: r["prefill_ms_mean"] for r in e_.get("single_call", {}).get("rows", [])}
    split_ = {r["decode_calls"]: r for r in e_.get("split_593", {}).get("rows", [])}
    for n_, nm in ((17, "SingleSeventeen"), (46, "SingleFortySix")):
        macro(prefix + nm, f0(single_[n_]), src, f"single_call.rows[N={n_}].prefill_ms_mean") if n_ in single_ else pend(prefix + nm)
    flat_ = [single_[n_] for n_ in (12, 17, 29, 46, 58, 75) if n_ in single_]
    if len(flat_) == 6:
        macro(prefix + "FloorLo", f0(min(flat_)), src, "min of single_call prefill_ms_mean over N = 12..75")
        macro(prefix + "FloorHi", f0(max(flat_)), src, "max of single_call prefill_ms_mean over N = 12..75")
    else:
        pend(prefix + "FloorLo"); pend(prefix + "FloorHi")
    for c_, nm in ((2, "SplitTwo"), (5, "SplitFive")):
        macro(prefix + nm, f0(split_[c_]["prefill_ms_mean"]), src, f"split_593.rows[decode_calls={c_}].prefill_ms_mean") if c_ in split_ else pend(prefix + nm)
    if 5 in split_:
        macro(prefix + "SplitFivePerCall", f0(split_[5]["prefill_ms_mean"] / 5), src, "split_593.rows[decode_calls=5].prefill_ms_mean / 5")
    else:
        pend(prefix + "SplitFivePerCall")
    fit_ = e_.get("split_593", {}).get("fit_time_vs_calls")
    macro(prefix + "PerCallRsq", f2(fit_["r2"]), src, "split_593.fit_time_vs_calls.r2") if fit_ else pend(prefix + "PerCallRsq")

# where the two fitted lines of the repacking test cross (tokens)
for nm, a_, b_ in (("ptenCrossTokens", "repack_noblas_Q4_K_M", "norepack_noblas_Q4_K_M"),
                   ("ptenCrossTokensTwo", "repack_noblas_Q4_K_M_round2", "norepack_noblas_Q4_K_M_round2")):
    if a_ in _p10 and b_ in _p10:
        fa_, fb_ = _p10[a_]["fit_vs_prompt_tokens"]["prefill"], _p10[b_]["fit_vs_prompt_tokens"]["prefill"]
        macro(nm, f0((fa_["F_intercept_ms"] - fb_["F_intercept_ms"]) / (fb_["c_ms_per_token"] - fa_["c_ms_per_token"])),
              f"{FA_SRC} :: repack_test_p10", f"(C[{a_}] - C[{b_}]) / (a[{b_}] - a[{a_}]) of the prefill fits")
    else:
        pend(nm)

# compressor activity by phase of a run (exploratory; vm_phase_for_sweep in followup_analysis.py)
_ph = FA.get("first_call_vm_stat_phases_exploratory", {})
_PH_LABEL = [("load", "model load"), ("warmup", "warm-up decode"), ("clip_load", "loading the vision model"),
             ("first_call", "first decode call"), ("image_encode", "image encoder"), ("image_batch", "image batch"),
             ("rest", "second text chunk, generation")]
for prefix, key in [("vmMain", "m5_cpu_Q4_K_M_p11"), ("vmRepack", "repack_noblas_Q4_K_M"),
                    ("vmRepackTwo", "repack_noblas_Q4_K_M_round2"), ("vmNorepack", "norepack_noblas_Q4_K_M"),
                    ("vmQeight", "repack_noblas_Q8_0"), ("vmQeightNorepack", "norepack_noblas_Q8_0")]:
    v_ = _ph.get(key)
    names = ["Nruns", "FirstGib", "FirstRate", "FirstLo", "FirstHi", "FirstSplitGib", "WarmupGib", "EncGib", "ImgGib",
             "ImgRate", "TotalGib", "ComprTotalGib", "PreComprGib"]
    if not isinstance(v_, dict) or "least_squares" not in v_:
        for n in names:
            pend(prefix + n)
        continue
    src = f"{FA_SRC} :: first_call_vm_stat_phases_exploratory.{key}"
    P_ = v_["phases"]
    macro(prefix + "Nruns", str(v_["n_runs"]), src, "n_runs")
    macro(prefix + "FirstGib", f1(P_["first_call"]["dcomprs_gib_ls"]), src, "phases.first_call.dcomprs_gib_ls")
    macro(prefix + "FirstRate", f1(P_["first_call"]["dcomprs_gib_per_s_ls"]), src, "phases.first_call.dcomprs_gib_per_s_ls")
    macro(prefix + "FirstLo", f1(v_["least_squares"]["first_call_dcomprs_gib_ci95"][0]), src, "least_squares.first_call_dcomprs_gib_ci95[0]")
    macro(prefix + "FirstHi", f1(v_["least_squares"]["first_call_dcomprs_gib_ci95"][1]), src, "least_squares.first_call_dcomprs_gib_ci95[1]")
    macro(prefix + "FirstSplitGib", f1(P_["first_call"]["dcomprs_gib_mean_per_run"]), src, "phases.first_call.dcomprs_gib_mean_per_run")
    macro(prefix + "WarmupGib", f1(P_["warmup"]["dcomprs_gib_ls"]), src, "phases.warmup.dcomprs_gib_ls")
    macro(prefix + "EncGib", f1(P_["image_encode"]["dcomprs_gib_ls"]), src, "phases.image_encode.dcomprs_gib_ls")
    macro(prefix + "ImgGib", f1(P_["image_batch"]["dcomprs_gib_ls"]), src, "phases.image_batch.dcomprs_gib_ls")
    macro(prefix + "ImgRate", f1(P_["image_batch"]["dcomprs_gib_per_s_ls"]), src, "phases.image_batch.dcomprs_gib_per_s_ls")
    macro(prefix + "TotalGib", f1(v_["dcomprs_gib_total_mean_per_run"]), src, "dcomprs_gib_total_mean_per_run")
    macro(prefix + "ComprTotalGib", f1(sum(P_[p_]["comprs_gib_mean_per_run"] for p_ in P_)), src, "sum over phases of comprs_gib_mean_per_run")
    macro(prefix + "PreComprGib", f1(P_["warmup"]["comprs_gib_ls"] + P_["clip_load"]["comprs_gib_ls"]), src,
          "phases.warmup.comprs_gib_ls + phases.clip_load.comprs_gib_ls")
_vm_lines = []
_a, _b = _ph.get("repack_noblas_Q4_K_M"), _ph.get("norepack_noblas_Q4_K_M")
if isinstance(_a, dict) and isinstance(_b, dict) and "least_squares" in _a and "least_squares" in _b:
    for k_, lab_ in _PH_LABEL:
        ra_, rb_ = _a["phases"][k_], _b["phases"][k_]
        _vm_lines.append(" & ".join([lab_, f2(ra_["seconds_mean"]), f2(ra_["dcomprs_gib_ls"]),
                                     f2(ra_["dcomprs_gib_mean_per_run"]), f2(ra_["comprs_gib_ls"]),
                                     f2(rb_["seconds_mean"]), f2(rb_["dcomprs_gib_ls"]),
                                     f2(rb_["comprs_gib_ls"])]) + " \\\\")
    PROV.append(("tab_vmphases.tex", "table", f"{FA_SRC} :: first_call_vm_stat_phases_exploratory",
                 "repack_noblas_Q4_K_M and norepack_noblas_Q4_K_M, phases.*"))
else:
    _vm_lines.append("\\multicolumn{8}{c}{\\pending} \\\\")
(OUT / "tab_vmphases.tex").write_text("\n".join(_vm_lines) + "\n")

# conditions of the replication session (per-invocation state written by replication_session.py)
_sess_f = latest("*_p11_session.json")
if _sess_f:
    _sess = json.loads(_sess_f.read_text())
    def _swap_gb(x):
        return float(re.search(r"used = ([\d.]+)M", x["state_before"]["swapusage"]).group(1)) / 1024
    _inv = _sess["invocations"]
    _sa = [_swap_gb(x) for x in _inv if x["block"] == "A"]
    _sb = [_swap_gb(x) for x in _inv if x["block"] == "B"]
    src = _sess_f.name
    macro("sessNinv", str(len(_inv)), src, "len(invocations)")
    macro("sessNfailed", str(sum(1 for x in _inv if x.get("exit_code") != 0)), src, "invocations with exit_code != 0")
    macro("sessNbattery", str(sum(1 for x in _inv if "AC Power" not in x["state_before"]["power"])), src, "invocations not on AC power")
    macro("sessSwapALo", f1(min(_sa)), src, "min swap used before a Block A invocation, GB")
    macro("sessSwapAHi", f1(max(_sa)), src, "max swap used before a Block A invocation, GB")
    macro("sessSwapBHi", f1(max(_sb)), src, "max swap used before a Block B invocation, GB")
    macro("sessIdleMin", f0(_sess["idle_s_before_first_cell"] / 60), src, "idle_s_before_first_cell / 60")
    _free_pct = [int(re.search(r"(\d+)%", x["state_before"]["memory_pressure"]).group(1)) for x in _inv]
    macro("sessFreePctLo", str(min(_free_pct)), src, "min over invocations of memory_pressure free percentage before the invocation")
    macro("sessFreePctHi", str(max(_free_pct)), src, "max over invocations of memory_pressure free percentage before the invocation")
    _ctrl = [x for x in _inv if re.match(r"p10(r2)?_repack_noblas_m5cpu_Q4_K_M", x["tag"])]
    _free_gib = [int(re.search(r"Pages free:\s+(\d+)", x["state_before"]["vm_stat"]).group(1)) * 16384 / 2 ** 30 for x in _ctrl]
    macro("sessCtrlFreeLo", f1(min(_free_gib)), src, "min free pages before a Q4_K_M control cell of the repacking test, GiB")
    macro("sessCtrlFreeHi", f1(max(_free_gib)), src, "max free pages before a Q4_K_M control cell of the repacking test, GiB")
    def _pg(x, key):
        return int(re.search(key + r":\s+(\d+)", x["state_before"]["vm_stat"]).group(1)) * 16384 / 2 ** 30
    for nm, key in (("sessFree", "Pages free"), ("sessWired", "Pages wired down"),
                    ("sessComprStored", "Pages stored in compressor"), ("sessComprOcc", "Pages occupied by compressor")):
        v_ = [_pg(x, key) for x in _inv]
        macro(nm + "Lo", f1(min(v_)), src, f"min over invocations of '{key}' before the invocation, GiB")
        macro(nm + "Hi", f1(max(v_)), src, f"max over invocations of '{key}' before the invocation, GiB")
else:
    for n in ("sessNinv", "sessNfailed", "sessNbattery", "sessSwapALo", "sessSwapAHi", "sessSwapBHi", "sessIdleMin",
              "sessFreePctLo", "sessFreePctHi", "sessCtrlFreeLo", "sessCtrlFreeHi", "sessFreeLo", "sessFreeHi",
              "sessWiredLo", "sessWiredHi", "sessComprStoredLo", "sessComprStoredHi", "sessComprOccLo", "sessComprOccHi"):
        pend(n)

# NOTES.md amendment 12: Metal at small batches (exploratory, predictions PD1-PD3)
_mf = FA.get("metal_small_batches_exploratory", {})
_b = _mf.get("llama_bench_single_call")
_bench_names = ["NEight", "NNine", "StepEightNine", "FloorLo", "FloorHi", "Rise", "BigFrom", "BigTo", "BigMs",
                "AnchorLo", "AnchorHi", "Npoints", "NOneTwenty", "NOneTwentyEight", "NOneTwentyNine", "NOneFortyFour",
                "NTwoFiftySix", "NTwoFiftySeven", "NThreeEightyFour", "NThreeEightyFive", "NFiveTwelve", "NFiveThirteen"]
_bench_lines = []
if _b:
    src = f"{FA_SRC} :: metal_small_batches_exploratory.llama_bench_single_call"
    t_ = {r["n_prompt"]: r["prefill_ms_mean"] for r in _b["rows"]}
    for n_, nm in ((8, "NEight"), (9, "NNine"), (120, "NOneTwenty"), (128, "NOneTwentyEight"), (129, "NOneTwentyNine"),
                   (144, "NOneFortyFour"), (256, "NTwoFiftySix"), (257, "NTwoFiftySeven"), (384, "NThreeEightyFour"),
                   (385, "NThreeEightyFive"), (512, "NFiveTwelve"), (513, "NFiveThirteen")):
        macro("mfBench" + nm, f0(t_[n_]), src, f"rows[N={n_}].prefill_ms_mean") if n_ in t_ else pend("mfBench" + nm)
    macro("mfBenchStepEightNine", f0(_b["pd1_step_8_to_9_ms"]), src, "pd1_step_8_to_9_ms") if "pd1_step_8_to_9_ms" in _b else pend("mfBenchStepEightNine")
    if "pd2_range_9_to_120_ms" in _b:
        macro("mfBenchFloorLo", f0(_b["pd2_range_9_to_120_ms"][0]), src, "pd2_range_9_to_120_ms[0]")
        macro("mfBenchFloorHi", f0(_b["pd2_range_9_to_120_ms"][1]), src, "pd2_range_9_to_120_ms[1]")
    else:
        pend("mfBenchFloorLo"); pend("mfBenchFloorHi")
    if "pd3_largest_single_step" in _b:
        macro("mfBenchRise", f0(_b["pd3_rise_120_to_144_ms"]), src, "pd3_rise_120_to_144_ms")
        macro("mfBenchBigFrom", str(_b["pd3_largest_single_step"]["from"]), src, "pd3_largest_single_step.from")
        macro("mfBenchBigTo", str(_b["pd3_largest_single_step"]["to"]), src, "pd3_largest_single_step.to")
        macro("mfBenchBigMs", f0(_b["pd3_largest_single_step"]["delta_ms"]), src, "pd3_largest_single_step.delta_ms")
    else:
        for n in ("Rise", "BigFrom", "BigTo", "BigMs"):
            pend("mfBench" + n)
    an_ = [a["ratio"] for a in _b.get("anchors_vs_amendment_11", [])]
    if an_:
        macro("mfBenchAnchorLo", f2(min(an_)), src, "min anchors_vs_amendment_11[*].ratio")
        macro("mfBenchAnchorHi", f2(max(an_)), src, "max anchors_vs_amendment_11[*].ratio")
    else:
        pend("mfBenchAnchorLo"); pend("mfBenchAnchorHi")
    macro("mfBenchNpoints", str(len(_b["rows"])), src, "len(rows)")
    for a_, b_, nm in ((128, 129, "StepOne"), (256, 257, "StepTwo"), (384, 385, "StepThree"), (512, 513, "StepFour")):
        macro("mfBench" + nm, f0(t_[b_] - t_[a_]), src, f"rows[N={b_}] - rows[N={a_}] prefill_ms_mean") if a_ in t_ and b_ in t_ else pend("mfBench" + nm)
    _rise = [t_[hi] - t_[lo] for lo, hi in ((9, 128), (129, 256), (257, 384), (385, 512)) if lo in t_ and hi in t_]
    if len(_rise) == 4:
        macro("mfBenchBlockRiseLo", f0(min(_rise)), src, "min over the four blocks of (last N - first N of the block) prefill_ms_mean")
        macro("mfBenchBlockRiseHi", f0(max(_rise)), src, "max over the four blocks of (last N - first N of the block) prefill_ms_mean")
    else:
        pend("mfBenchBlockRiseLo"); pend("mfBenchBlockRiseHi")
    for n_, nm in ((4, "NFour"), (12, "NTwelve")):
        macro("mfBench" + nm, f0(t_[n_]), src, f"rows[N={n_}].prefill_ms_mean") if n_ in t_ else pend("mfBench" + nm)
    rows_ = _b["rows"]
    ncol = 4
    per = -(-len(rows_) // ncol)
    for i in range(per):
        cells = []
        for c in range(ncol):
            j = c * per + i
            cells += [str(rows_[j]["n_prompt"]), f0(rows_[j]["prefill_ms_mean"])] if j < len(rows_) else ["", ""]
        _bench_lines.append(" & ".join(cells) + " \\\\")
    PROV.append(("tab_metalfine_bench.tex", "table", src, "rows[*].n_prompt, prefill_ms_mean"))
else:
    for n in _bench_names + ["StepOne", "StepTwo", "StepThree", "StepFour", "BlockRiseLo", "BlockRiseHi", "NFour", "NTwelve"]:
        pend("mfBench" + n)
    _bench_lines.append("\\multicolumn{8}{c}{\\pending} \\\\")
(OUT / "tab_metalfine_bench.tex").write_text("\n".join(_bench_lines) + "\n")

_f = _mf.get("fresh_process")
_fresh_lines = []
_KNAME = {8: "Eight", 9: "Nine", 17: "Seventeen", 29: "TwentyNine", 86: "EightySix", 115: "OneFifteen",
          127: "OneTwentySeven", 130: "OneThirty", 144: "OneFortyFour", 173: "OneSeventyThree", 259: "TwoFiftyNine"}
if _f:
    src = f"{FA_SRC} :: metal_small_batches_exploratory.fresh_process"
    tk_ = {r["K"]: r for r in _f["rows"]}
    _PF = "prefill_ms_mean"   # logged encoder time: valid for fresh Metal processes (encoder-sync test, Amendment 16)
    for k_, nm in _KNAME.items():
        macro("mfFreshK" + nm, f0(tk_[k_][_PF]), src, f"rows[K={k_}].{_PF}") if k_ in tk_ else pend("mfFreshK" + nm)
    macro("mfFreshStepEightNine", f0(tk_[9][_PF] - tk_[8][_PF]), src, f"rows[K=9].{_PF} - rows[K=8].{_PF}") if 8 in tk_ and 9 in tk_ else pend("mfFreshStepEightNine")
    if all(k_ in tk_ for k_ in (17, 29, 86, 115)):
        _band = [tk_[k_][_PF] for k_ in (17, 29, 86, 115)]
        macro("mfFreshBandLo", f0(min(_band)), src, f"min rows[K in 17,29,86,115].{_PF}")
        macro("mfFreshBandHi", f0(max(_band)), src, f"max rows[K in 17,29,86,115].{_PF}")
        macro("mfFreshBandWidth", f0(max(_band) - min(_band)), src, f"max - min rows[K in 17,29,86,115].{_PF}")
    else:
        pend("mfFreshBandLo"); pend("mfFreshBandHi"); pend("mfFreshBandWidth")
    an_ = [a["ratio"] for a in _f.get("anchors_vs_amendment_11", [])]
    if an_:
        macro("mfFreshAnchorLo", f2(min(an_)), src, "min anchors_vs_amendment_11[*].ratio")
        macro("mfFreshAnchorHi", f2(max(an_)), src, "max anchors_vs_amendment_11[*].ratio")
    else:
        pend("mfFreshAnchorLo"); pend("mfFreshAnchorHi")
    macro("mfFreshNcells", str(len(_f["rows"])), src, "len(rows)")
    if 29 in tk_:
        macro("mfFreshTtftTwentieth", f0(tk_[29]["ttft_ms_mean"]), src, "rows[K=29].ttft_ms_mean")
        macro("mfFreshTtftSdTwentieth", f0(tk_[29]["ttft_ms_std"]), src, "rows[K=29].ttft_ms_std")
    else:
        pend("mfFreshTtftTwentieth"); pend("mfFreshTtftSdTwentieth")
    if 127 in tk_ and 130 in tk_:
        macro("mfFreshStepBlock", f0(tk_[130][_PF] - tk_[127][_PF]), src, f"rows[K=130] - rows[K=127] {_PF}")
    else:
        pend("mfFreshStepBlock")
    if 127 in tk_ and 29 in tk_:
        macro("mfFreshFlatRise", f0(tk_[127][_PF] - tk_[29][_PF]), src, f"rows[K=127] - rows[K=29] {_PF}")
    else:
        pend("mfFreshFlatRise")
    for r in _f["rows"]:
        _fresh_lines.append(" & ".join([f"{r['keep']:g}", str(r["K"]), f"${f0(r['ttft_ms_mean'])} \\pm {f0(r['ttft_ms_std'])}$",
                                        f0(r["encode_ms_mean"]), f0(r[_PF])]) + " \\\\")
    PROV.append(("tab_metalfine_fresh.tex", "table", src, "rows[*]"))
else:
    for nm in list(_KNAME.values()):
        pend("mfFreshK" + nm)
    for n in ("StepEightNine", "BandLo", "BandHi", "BandWidth", "AnchorLo", "AnchorHi", "Ncells", "StepBlock", "FlatRise",
              "TtftTwentieth", "TtftSdTwentieth"):
        pend("mfFresh" + n)
    _fresh_lines.append("\\multicolumn{5}{c}{\\pending} \\\\")
(OUT / "tab_metalfine_fresh.tex").write_text("\n".join(_fresh_lines) + "\n")

# NOTES.md amendment 13: context size and the first decode call (predictions PM1-PM3)
_cx = FA.get("context_size_test_p14", {})
_cx_lines = []
for rnd_, rkey in (("One", "round1"), ("Two", "round2")):
    r_ = _cx.get(rkey, {})
    src = f"{FA_SRC} :: context_size_test_p14.{rkey}"
    for lab_, lkey in (("Default", "default"), ("TwoK", "2048"), ("OneK", "1024")):
        c_ = r_.get(lkey)
        names = ["First", "FirstSd", "Excess", "Foot", "Dcompr", "RunDcompr", "Prefill", "Warmup", "RunLo", "RunHi", "DcomprFit"]
        if not isinstance(c_, dict):
            for n in names:
                pend(f"ctx{rnd_}{lab_}{n}")
            continue
        macro(f"ctx{rnd_}{lab_}First", f0(c_["first_call_ms_mean"]), src, f"{lkey}.first_call_ms_mean")
        macro(f"ctx{rnd_}{lab_}FirstSd", f0(c_["first_call_ms_std"]), src, f"{lkey}.first_call_ms_std")
        macro(f"ctx{rnd_}{lab_}Excess", f0(c_["first_call_excess_ms_mean"]), src, f"{lkey}.first_call_excess_ms_mean")
        macro(f"ctx{rnd_}{lab_}Foot", f1(c_["peak_footprint_mib_mean"] / 1024), src, f"{lkey}.peak_footprint_mib_mean / 1024")
        macro(f"ctx{rnd_}{lab_}Dcompr", f2(c_["first_call_dcomprs_gib"]), src, f"{lkey}.first_call_dcomprs_gib") if "first_call_dcomprs_gib" in c_ else pend(f"ctx{rnd_}{lab_}Dcompr")
        macro(f"ctx{rnd_}{lab_}RunDcompr", f1(c_["run_dcomprs_gib"]), src, f"{lkey}.run_dcomprs_gib") if "run_dcomprs_gib" in c_ else pend(f"ctx{rnd_}{lab_}RunDcompr")
        macro(f"ctx{rnd_}{lab_}Prefill", f0(c_["prefill_ms_mean"]), src, f"{lkey}.prefill_ms_mean") if "prefill_ms_mean" in c_ else pend(f"ctx{rnd_}{lab_}Prefill")
        macro(f"ctx{rnd_}{lab_}Warmup", f0(c_["warmup_ms_mean"]), src, f"{lkey}.warmup_ms_mean") if "warmup_ms_mean" in c_ else pend(f"ctx{rnd_}{lab_}Warmup")
        macro(f"ctx{rnd_}{lab_}RunLo", f0(c_["first_call_ms_run_range"][0]), src, f"{lkey}.first_call_ms_run_range[0]")
        macro(f"ctx{rnd_}{lab_}RunHi", f0(c_["first_call_ms_run_range"][1]), src, f"{lkey}.first_call_ms_run_range[1]")
        if c_.get("first_call_dcomprs_gib_ls") is not None:
            macro(f"ctx{rnd_}{lab_}DcomprFit", f2(c_["first_call_dcomprs_gib_ls"]), src, f"{lkey}.first_call_dcomprs_gib_ls")
        else:
            pend(f"ctx{rnd_}{lab_}DcomprFit")
        _cx_lines.append(" & ".join([
            {"One": "1", "Two": "2"}[rnd_], f"{c_['context_tokens']:,}".replace(",", "{,}"), f"{c_['kv_cache_mib']:,}".replace(",", "{,}"),
            f"${f0(c_['first_call_ms_mean'])} \\pm {f0(c_['first_call_ms_std'])}$", f0(c_["first_call_excess_ms_mean"]),
            f1(c_["peak_footprint_mib_mean"] / 1024),
            f2(c_["first_call_dcomprs_gib_ls"]) if c_.get("first_call_dcomprs_gib_ls") is not None else "--",
            f1(c_["run_dcomprs_gib"]) if "run_dcomprs_gib" in c_ else "--",
            f0(c_["prefill_ms_mean"]) if "prefill_ms_mean" in c_ else "--"]) + " \\\\")
    if "pm1_default_minus_1024_ms" in r_:
        macro(f"ctx{rnd_}Diff", f0(r_["pm1_default_minus_1024_ms"]), src, "pm1_default_minus_1024_ms")
    else:
        pend(f"ctx{rnd_}Diff")
if _cx_lines:
    PROV.append(("tab_ctx.tex", "table", f"{FA_SRC} :: context_size_test_p14", "round1/round2 cells"))
else:
    _cx_lines.append("\\multicolumn{9}{c}{\\pending} \\\\")
(OUT / "tab_ctx.tex").write_text("\n".join(_cx_lines) + "\n")

# NOTES.md amendment 14: the encoder timed alone (predictions PE1, PE2)
_ea = FA.get("encoder_alone", {})
for prefix, key in (("encMetal", "m5_metal"), ("encCpu", "m5_cpu")):
    v_ = _ea.get(key, {}).get("vs_logged_fourth_session")
    names = ["AloneLo", "AloneHi", "LoggedLo", "LoggedHi", "DiffLo", "DiffHi", "DiffMedian", "RatioLo", "RatioHi", "Nratios"]
    if not v_:
        for n in names:
            pend(prefix + n)
        continue
    src = f"{FA_SRC} :: encoder_alone.{key}.vs_logged_fourth_session"
    macro(prefix + "AloneLo", f1(min(c["alone_ms"] for c in v_)), src, "min alone_ms over the six sweep ratios")
    macro(prefix + "AloneHi", f1(max(c["alone_ms"] for c in v_)), src, "max alone_ms")
    macro(prefix + "LoggedLo", f0(min(c["logged_ms"] for c in v_)), src, "min logged_ms")
    macro(prefix + "LoggedHi", f0(max(c["logged_ms"] for c in v_)), src, "max logged_ms")
    macro(prefix + "DiffLo", f0(min(c["logged_minus_alone_ms"] for c in v_)), src, "min logged_minus_alone_ms")
    macro(prefix + "DiffHi", f0(max(c["logged_minus_alone_ms"] for c in v_)), src, "max logged_minus_alone_ms")
    macro(prefix + "DiffMedian", f0(float(_np.median([c["logged_minus_alone_ms"] for c in v_]))), src, "median logged_minus_alone_ms")
    macro(prefix + "RatioLo", f2(min(c["alone_over_logged"] for c in v_)), src, "min alone_over_logged")
    macro(prefix + "RatioHi", f2(max(c["alone_over_logged"] for c in v_)), src, "max alone_over_logged")
    macro(prefix + "Nratios", str(len(_ea[key]["rows"])), f"{FA_SRC} :: encoder_alone.{key}", "len(rows)")
# the sum of three single llama-bench calls against warm prefill from the encoder measured alone
_pred = {r["keep"]: r for r in _dc.get("m5metal", {}).get("three_calls_vs_warm_server", [])}
for k_, nm in ((0.05, "Twentieth"), (0.1, "Tenth")):
    r_ = _pred.get(k_, {})
    if "ratio_sum_over_warm_enc_alone" in r_:
        src = f"{FA_SRC} :: decode_call_cost_exploratory.m5metal.three_calls_vs_warm_server[keep={k_}]"
        macro("dcMetalWarmEncAlone" + nm, f0(r_["warm_server_prefill_enc_alone_ms"]), src, "warm_server_prefill_enc_alone_ms")
        macro("dcMetalRatioEncAlone" + nm, f2(r_["ratio_sum_over_warm_enc_alone"]), src, "ratio_sum_over_warm_enc_alone")
    else:
        pend("dcMetalWarmEncAlone" + nm); pend("dcMetalRatioEncAlone" + nm)

# table of the encoder timed alone against the logged encoder time (amendments 14 and 14b)
_enc_lines = []
_m, _c = _ea.get("m5_metal", {}).get("vs_logged_fourth_session"), _ea.get("m5_cpu", {}).get("vs_logged_fourth_session")
_mf = _ea.get("m5_metal_first_encode", {}).get("vs_logged_fourth_session")
_cf = _ea.get("m5_cpu_first_encode", {}).get("vs_logged_fourth_session")
if _m and _c and _mf and _cf:
    cm_, cc_ = {x["keep"]: x for x in _m}, {x["keep"]: x for x in _c}
    fm_, fc_ = {x["keep"]: x for x in _mf}, {x["keep"]: x for x in _cf}
    for k_ in sorted(cm_, reverse=True):
        _enc_lines.append(" & ".join([f"{k_:.2f}", str(max(1, round(576 * k_))),
                                      f1(fm_[k_]["first_ms"]), f1(fm_[k_]["later_ms"]), f1(cm_[k_]["alone_ms"]),
                                      f0(cm_[k_]["logged_ms"]), f0(fm_[k_]["logged_minus_first_ms"]),
                                      f0(cc_[k_]["alone_ms"]), f0(cc_[k_]["logged_ms"]), f2(cc_[k_]["alone_over_logged"]),
                                      f0(fc_[k_]["first_ms"]), f0(fc_[k_]["later_ms"])]) + " \\\\")
    PROV.append(("tab_encalone.tex", "table", f"{FA_SRC} :: encoder_alone",
                 "m5_metal, m5_cpu, m5_metal_first_encode, m5_cpu_first_encode: vs_logged_fourth_session"))
    src = f"{FA_SRC} :: encoder_alone.m5_metal_first_encode.vs_logged_fourth_session"
    macro("encMetalFirstLo", f1(min(x["first_ms"] for x in _mf)), src, "min first_ms over the six sweep ratios")
    macro("encMetalFirstHi", f1(max(x["first_ms"] for x in _mf)), src, "max first_ms")
    macro("encMetalLaterLo", f1(min(x["later_ms"] for x in _mf)), src, "min later_ms")
    macro("encMetalLaterHi", f1(max(x["later_ms"] for x in _mf)), src, "max later_ms")
    macro("encMetalFirstPenaltyLo", f0(min(x["first_minus_later_ms"] for x in _mf)), src, "min first_minus_later_ms")
    macro("encMetalFirstPenaltyHi", f0(max(x["first_minus_later_ms"] for x in _mf)), src, "max first_minus_later_ms")
    macro("encMetalLoggedMinusFirstLo", f0(min(x["logged_minus_first_ms"] for x in _mf)), src, "min logged_minus_first_ms")
    macro("encMetalLoggedMinusFirstHi", f0(max(x["logged_minus_first_ms"] for x in _mf)), src, "max logged_minus_first_ms")
    macro("encMetalLoggedMinusFirstMedian", f0(float(_np.median([x["logged_minus_first_ms"] for x in _mf]))), src, "median logged_minus_first_ms")
    _ld = [abs(x["diff_ms"]) for x in _ea["m5_metal_first_encode"].get("later_minus_amendment_14_ms", [])]
    macro("encMetalLaterVsFirstRunMax", f1(max(_ld)), f"{FA_SRC} :: encoder_alone.m5_metal_first_encode", "max |later_minus_amendment_14_ms|") if _ld else pend("encMetalLaterVsFirstRunMax")
    src = f"{FA_SRC} :: encoder_alone.m5_cpu_first_encode.vs_logged_fourth_session"
    macro("encCpuFirstOverLoggedLo", f2(min(x["first_over_logged"] for x in _cf)), src, "min first_over_logged")
    macro("encCpuFirstOverLoggedHi", f2(max(x["first_over_logged"] for x in _cf)), src, "max first_over_logged")
    macro("encCpuFirstPenaltyLo", f0(min(x["first_minus_later_ms"] for x in _cf)), src, "min first_minus_later_ms")
    macro("encCpuFirstPenaltyHi", f0(max(x["first_minus_later_ms"] for x in _cf)), src, "max first_minus_later_ms")
    macro("encFirstNprocesses", str(_ea["m5_metal_first_encode"]["rows"][0]["n_processes"]), f"{FA_SRC} :: encoder_alone.m5_metal_first_encode", "rows[0].n_processes")
else:
    _enc_lines.append("\\multicolumn{12}{c}{\\pending} \\\\")
    for n in ("encMetalFirstLo", "encMetalFirstHi", "encMetalLaterLo", "encMetalLaterHi", "encMetalFirstPenaltyLo",
              "encMetalFirstPenaltyHi", "encMetalLoggedMinusFirstLo", "encMetalLoggedMinusFirstHi",
              "encMetalLoggedMinusFirstMedian", "encMetalLaterVsFirstRunMax", "encCpuFirstOverLoggedLo",
              "encCpuFirstOverLoggedHi", "encCpuFirstPenaltyLo", "encCpuFirstPenaltyHi", "encFirstNprocesses"):
        pend(n)
(OUT / "tab_encalone.tex").write_text("\n".join(_enc_lines) + "\n")
# what the single-call sums leave unexplained after the correction (ms and share of unpruned prefill)
for k_, nm in ((0.05, "Twentieth"), (0.1, "Tenth")):
    r_ = _pred.get(k_, {})
    if "warm_server_prefill_enc_alone_ms" in r_:
        macro("dcMetalGapEncAlone" + nm, f0(r_["sum_of_three_single_calls_ms"] - r_["warm_server_prefill_enc_alone_ms"]),
              f"{FA_SRC} :: decode_call_cost_exploratory.m5metal.three_calls_vs_warm_server[keep={k_}]",
              "sum_of_three_single_calls_ms - warm_server_prefill_enc_alone_ms")
    else:
        pend("dcMetalGapEncAlone" + nm)
# TTFT fraction gaps (Metal minus CPU, points) in the fourth session: which "holds" are near-ties
_ht = {r["keep"]: r for r in h1.get("cold_ttft__p11", {}).get("rows", [])}
for k_, nm in ((0.75, "ThreeQuarter"), (0.5, "Half"), (0.25, "Quarter"), (0.1, "Tenth"), (0.05, "Twentieth")):
    if k_ in _ht:
        macro("honeTtftGap" + nm, f1(abs(100 * (_ht[k_]["metal"] - _ht[k_]["cpu"]))), FA_SRC,
              f"|h1_m5_cpu_vs_metal.cold_ttft__p11.rows[keep={k_}].metal - .cpu| * 100")
    else:
        pend("honeTtftGap" + nm)
# the single-call sum against fresh-process Metal cells (referee round 6)
_tf = [r for r in FA.get("decode_call_cost_exploratory", {}).get("m5metal", {}).get("three_calls_vs_fresh_process", [])]
_tf_clean = [r for r in _tf if not (r["K"] == 29 and r["cell"].startswith("fourth-session"))]   # the noisy sweep cell aside
if _tf_clean:
    _src = f"{FA_SRC} :: decode_call_cost_exploratory.m5metal.three_calls_vs_fresh_process (the noisy fourth-session cell at K=29 left out)"
    macro("dcMetalFreshGapLo", f0(min(r["sum_minus_fresh_ms"] for r in _tf_clean)), _src, "min sum_minus_fresh_ms")
    macro("dcMetalFreshGapHi", f0(max(r["sum_minus_fresh_ms"] for r in _tf_clean)), _src, "max sum_minus_fresh_ms")
    macro("dcMetalFreshRatioLo", f2(min(r["ratio_sum_over_fresh"] for r in _tf_clean)), _src, "min ratio_sum_over_fresh")
    macro("dcMetalFreshRatioHi", f2(max(r["ratio_sum_over_fresh"] for r in _tf_clean)), _src, "max ratio_sum_over_fresh")
    macro("dcMetalFreshImpliedEncLo", f0(min(r["implied_encoder_ms"] for r in _tf_clean)), _src, "min implied_encoder_ms")
    macro("dcMetalFreshImpliedEncHi", f0(max(r["implied_encoder_ms"] for r in _tf_clean)), _src, "max implied_encoder_ms")
    _t1 = {r["keep"]: r for r in cold[PLATFORMS[4][1]]["rows"]}[1.0]["prefill_ms_mean"]
    macro("dcMetalFreshGapShare", f0(100 * max(r["sum_minus_fresh_ms"] for r in _tf_clean) / _t1), _src,
          f"max sum_minus_fresh_ms / cold_latency.{PLATFORMS[4][1]}.rows[keep=1].prefill_ms_mean * 100")
    _noisy = [r for r in _tf if r not in _tf_clean]
    if _noisy:
        macro("dcMetalFreshGapNoisy", f0(_noisy[0]["sum_minus_fresh_ms"]), _src.split(" (")[0], "sum_minus_fresh_ms of the fourth-session cell at K=29")
    else:
        pend("dcMetalFreshGapNoisy")
else:
    for n_ in ("dcMetalFreshGapLo", "dcMetalFreshGapHi", "dcMetalFreshRatioLo", "dcMetalFreshRatioHi",
               "dcMetalFreshImpliedEncLo", "dcMetalFreshImpliedEncHi", "dcMetalFreshGapShare", "dcMetalFreshGapNoisy"):
        pend(n_)
# raw-log evidence of early-returning calls on the two GPU backends
_ga = FA.get("gpu_early_return_evidence", {})
for name, prefix in (("july_p100_cuda", "asyncPone"), ("m5_metal_p11", "asyncMetal")):
    e_ = _ga.get(name)
    if e_:
        _src = f"{FA_SRC} :: gpu_early_return_evidence.{name}"
        macro(prefix + "FirstLo", f1(e_["first_text_call_ms_run_range"][0]), _src, "first_text_call_ms_run_range[0]")
        macro(prefix + "FirstHi", f1(e_["first_text_call_ms_run_range"][1]), _src, "first_text_call_ms_run_range[1]")
        macro(prefix + "ImgTimerBase", f0(e_["keep1_image_decode_timer_ms_mean"]), _src, "keep1_image_decode_timer_ms_mean")
        macro(prefix + "Nruns", str(e_["n_runs_total"]), _src, "n_runs_total")
    else:
        for n_ in ("FirstLo", "FirstHi", "ImgTimerBase", "Nruns"):
            pend(prefix + n_)
_pk = {r["keep"]: r["image_decode_timer_ms_mean"]
       for r in _ga.get("july_p100_cuda", {}).get("image_decode_timer_by_keep", [])}
if all(k_ in _pk for k_ in (0.05, 0.03, 0.02, 0.015, 0.01)):
    _src = f"{FA_SRC} :: gpu_early_return_evidence.july_p100_cuda.image_decode_timer_by_keep"
    _flat = [_pk[k_] for k_ in (0.05, 0.03, 0.02, 0.015)]
    macro("asyncPoneImgTimerFlatLo", f0(min(_flat)), _src, "min image_decode_timer_ms_mean, keep 0.05..0.015")
    macro("asyncPoneImgTimerFlatHi", f0(max(_flat)), _src, "max image_decode_timer_ms_mean, keep 0.05..0.015")
    macro("asyncPoneImgTimerKsix", f0(_pk[0.01]), _src, "image_decode_timer_ms_mean, keep 0.01")
else:
    pend("asyncPoneImgTimerFlatLo"); pend("asyncPoneImgTimerFlatHi"); pend("asyncPoneImgTimerKsix")
# logged encoder time of the P100 over its six sweep cells (how constant is it?)
if "july_p100_cuda" in cold:
    _pe = [r["encode_ms_mean"] for r in cold["july_p100_cuda"]["rows"]]
    macro("poneEncLoggedLo", f0(min(_pe)), f"{FA_SRC} :: cold_latency.july_p100_cuda", "min rows[*].encode_ms_mean")
    macro("poneEncLoggedHi", f0(max(_pe)), f"{FA_SRC} :: cold_latency.july_p100_cuda", "max rows[*].encode_ms_mean")
else:
    pend("poneEncLoggedLo"); pend("poneEncLoggedHi")
# first-session Metal sweep: runs with a long logged encoder time (referee round 9)
_sp6 = FA.get("m5_metal_p6_logged_encoder_spikes_exploratory")
if _sp6 and _sp6.get("spike_ms_range"):
    _src = f"{FA_SRC} :: m5_metal_p6_logged_encoder_spikes_exploratory"
    macro("metalfirstSpikeN", str(_sp6["n_spike_runs_total"]), _src, "n_spike_runs_total")
    macro("metalfirstSpikeNruns", str(_sp6["n_runs_total"]), _src, "n_runs_total")
    macro("metalfirstSpikeNcells", str(_sp6["n_cells_with_spikes"]), _src, "n_cells_with_spikes")
    macro("metalfirstSpikeLo", f0(_sp6["spike_ms_range"][0]), _src, "spike_ms_range[0]")
    macro("metalfirstSpikeHi", f0(_sp6["spike_ms_range"][1]), _src, "spike_ms_range[1]")
    macro("metalfirstSpikeFloorLo", f0(_sp6["cell_min_ms_range"][0]), _src, "cell_min_ms_range[0]")
    macro("metalfirstSpikeFloorHi", f0(_sp6["cell_min_ms_range"][1]), _src, "cell_min_ms_range[1]")
else:
    for n_ in ("N", "Nruns", "Ncells", "Lo", "Hi", "FloorLo", "FloorHi"):
        pend("metalfirstSpike" + n_)
# P100: time of one generated token (synchronous), as a reference for the 5-token text call
if "july_p100_cuda" in cold:
    _r1 = {r["keep"]: r for r in cold["july_p100_cuda"]["rows"]}[1.0]
    macro("poneMsPerGenTok", f0(1000 / _r1["decode_tok_per_s_mean"]), f"{FA_SRC} :: cold_latency.july_p100_cuda",
          "1000 / rows[keep=1].decode_tok_per_s_mean")
else:
    pend("poneMsPerGenTok")
# no-BLAS llama-bench runs with Q2_K: per-token cost at the shortest and the longest prompt
_nb2 = FA.get("blas_threshold_exploratory", {}).get("noblas_Q2_K")
if _nb2:
    _rr = {r["n_prompt"]: r for r in _nb2["rows"]}
    _src = f"{FA_SRC} :: blas_threshold_exploratory.noblas_Q2_K"
    if 31 in _rr and 593 in _rr:
        macro("nbQtwoPerTokShort", f0(_rr[31]["ms_per_token"]), _src, "rows[n_prompt=31].ms_per_token")
        macro("nbQtwoPerTokLong", f0(_rr[593]["ms_per_token"]), _src, "rows[n_prompt=593].ms_per_token")
        macro("nbQtwoLongSec", f1(_rr[593]["prefill_ms_mean"] / 1000), _src, "rows[n_prompt=593].prefill_ms_mean / 1000")
    else:
        pend("nbQtwoPerTokShort"); pend("nbQtwoPerTokLong"); pend("nbQtwoLongSec")
else:
    pend("nbQtwoPerTokShort"); pend("nbQtwoPerTokLong"); pend("nbQtwoLongSec")
# M4: one-minute load average when its sweep started (first cell)
import glob as _glob
_m4 = sorted(_glob.glob(str(REPO / "results" / "*_p2_sweep_keep1.json")))
if _m4:
    _env = json.loads(Path(_m4[0]).read_text())["environment"]
    macro("mfourLoadStart", f1(_env["load_avg_1_5_15_at_start"][0]), str(Path(_m4[0]).relative_to(REPO)),
          "environment.load_avg_1_5_15_at_start[0]")
else:
    pend("mfourLoadStart")
# the two GPU ranges without the constant-excess assumption (referee rounds 7 and 8)
_fr = FA.get("gpu_share_range_free_excess", {})
for name, prefix in (("july_p100_cuda", "freePone"), ("m5_metal_Q4_K_M_p11", "freeMetal")):
    e_ = _fr.get(name)
    if e_:
        _src = f"{FA_SRC} :: gpu_share_range_free_excess.{name}"
        macro(prefix + "ShareLo", pct(e_["share_min"]), _src, "share_min")
        macro(prefix + "ShareHi", pct(e_["share_max"]), _src, "share_max")
        macro(prefix + "SpeedLo", f1(e_["speedup_keep005_min"]), _src, "speedup_keep005_min")
        macro(prefix + "SpeedHi", f1(e_["speedup_keep005_max"]), _src, "speedup_keep005_max")
    else:
        for n_ in ("ShareLo", "ShareHi", "SpeedLo", "SpeedHi"):
            pend(prefix + n_)
# the fourth-session Metal sweep without its slow runs (sensitivity)
_wf = FA.get("m5_metal_p11_without_slow_runs_exploratory")
if _wf:
    _src = f"{FA_SRC} :: m5_metal_p11_without_slow_runs_exploratory"
    macro("metalFastFitC", f0(_wf["F_intercept_ms"]), _src, "F_intercept_ms")
    macro("metalFastFitA", f2(_wf["c_ms_per_token"]), _src, "c_ms_per_token")
    macro("metalFastShare", pct(_wf["C_share_of_unpruned"]), _src, "C_share_of_unpruned")
    macro("metalFastShareLo", pct(_wf["C_share_ci95"][0]), _src, "C_share_ci95[0]")
    macro("metalFastShareHi", pct(_wf["C_share_ci95"][1]), _src, "C_share_ci95[1]")
    macro("metalFastSpeed", f1(_wf["speedup_prefill_keep005"]), _src, "speedup_prefill_keep005")
    macro("metalFastNdropped", str(_wf["n_runs_dropped"]), _src, "n_runs_dropped")
    _r75 = next(r for r in _wf["rows"] if r["keep"] == 0.75)
    macro("metalFastFracPrefillThreeQuarter", pct(_r75["fraction_prefill"], 0), _src, "rows[keep=0.75].fraction_prefill")
    macro("metalFastFracTtftThreeQuarter", pct(_r75["fraction_ttft"], 0), _src, "rows[keep=0.75].fraction_ttft")
else:
    for n_ in ("metalFastFitC", "metalFastFitA", "metalFastShare", "metalFastShareLo", "metalFastShareHi",
               "metalFastSpeed", "metalFastNdropped", "metalFastFracPrefillThreeQuarter", "metalFastFracTtftThreeQuarter"):
        pend(n_)
# POPE confusion counts (unique pairs): false positives and false negatives per keep ratio
_pp = {r["keep"]: r for r in FA.get("pope", {}).get("pope_unique_pairs", {}).get("per_ratio", []) if "fp" in r}
for k_, nm in ((1.0, "Base"), (0.25, "Quarter"), (0.1, "Tenth"), (0.05, "Min")):
    if k_ in _pp:
        _src = f"{FA_SRC} :: pope.pope_unique_pairs.per_ratio[keep={k_}]"
        macro("popenewFp" + nm, str(_pp[k_]["fp"]), _src, "fp")
        macro("popenewFn" + nm, str(_pp[k_]["fn"]), _src, "fn")
    else:
        pend("popenewFp" + nm); pend("popenewFn" + nm)
# spread of the TTFT fraction across the sweeps of each build, for the two smallest gaps
_sp = {r["keep"]: r for r in h1.get("spread_across_sweeps__ttft", {}).get("rows", [])}
for k_, nm in ((0.25, "Quarter"), (0.1, "Tenth")):
    if k_ in _sp:
        macro("honeTtftSpreadCpu" + nm, f1(100 * _sp[k_]["cpu_spread"]), FA_SRC,
              f"h1_m5_cpu_vs_metal.spread_across_sweeps__ttft.rows[keep={k_}].cpu_spread * 100")
        macro("honeTtftSpreadMetal" + nm, f1(100 * _sp[k_]["metal_spread"]), FA_SRC,
              f"h1_m5_cpu_vs_metal.spread_across_sweeps__ttft.rows[keep={k_}].metal_spread * 100")
    else:
        pend("honeTtftSpreadCpu" + nm); pend("honeTtftSpreadMetal" + nm)
# sensitivity of the Metal correction: the later-encode time of the first alone-run instead
_a14 = cold.get("m5_metal_Q4_K_M_p11_encalone_a14")
if _a14:
    _fp = _a14["fit_vs_prompt_tokens"]["prefill"]
    _src = f"{FA_SRC} :: cold_latency.m5_metal_Q4_K_M_p11_encalone_a14"
    macro("metalAfourteenFitShare", pct(_fp["C_share_of_unpruned"]), _src, "fit_vs_prompt_tokens.prefill.C_share_of_unpruned")
    macro("metalAfourteenFitC", f0(_fp["F_intercept_ms"]), _src, "fit_vs_prompt_tokens.prefill.F_intercept_ms")
else:
    pend("metalAfourteenFitShare"); pend("metalAfourteenFitC")
# runs of the fourth-session Metal sweep with extra time inside the logged encoder window
_slow = {s["keep"]: s for s in FA.get("m5_metal_p11_slow_runs_exploratory", [])}
for k_, nm in ((0.75, "ThreeQuarter"), (0.05, "Twentieth")):
    s_ = _slow.get(k_)
    if s_ and s_.get("n_slow_runs"):
        _src = f"{FA_SRC} :: m5_metal_p11_slow_runs_exploratory[keep={k_}]"
        macro("metalSlowN" + nm, str(s_["n_slow_runs"]), _src, "n_slow_runs")
        macro("metalSlowExtra" + nm, f0(s_["ttft_slow_minus_fast_ms"]), _src, "ttft_slow_minus_fast_ms")
    else:
        pend("metalSlowN" + nm); pend("metalSlowExtra" + nm)
if _slow:
    macro("metalSlowOtherCells", str(sum(1 for s_ in _slow.values() if s_["n_slow_runs"] == 0)), FA_SRC,
          "count of m5_metal_p11_slow_runs_exploratory[*] with n_slow_runs == 0")
else:
    pend("metalSlowOtherCells")
# the two fresh-process cells repeated in the staircase run, on time to first token
_fr = FA.get("metal_small_batches_exploratory", {}).get("fresh_process", {})
_ta = {a["K"]: a for a in _fr.get("ttft_anchors_vs_amendment_11", [])}
for k_, nm in ((144, "Quarter"), (29, "Twentieth")):
    if k_ in _ta:
        _src = f"{FA_SRC} :: metal_small_batches_exploratory.fresh_process.ttft_anchors_vs_amendment_11[K={k_}]"
        macro("mfFreshTtftAnchorPct" + nm, f1(abs(100 * (1 - _ta[k_]["ratio"]))), _src, "|1 - ratio| * 100")
        macro("mfFreshTtftAnchorThis" + nm, f0(_ta[k_]["this_ms"]), _src, "this_ms")
        macro("mfFreshTtftAnchorPrev" + nm, f0(_ta[k_]["amendment_11_ms"]), _src, "amendment_11_ms")
    else:
        pend("mfFreshTtftAnchorPct" + nm); pend("mfFreshTtftAnchorThis" + nm); pend("mfFreshTtftAnchorPrev" + nm)
# prefill speedup at keep 0.05 with the re-measured cell of the staircase run instead of the sweep's
_mrow = {r["keep"]: r for r in cold.get(PLATFORMS[4][1], {}).get("rows", [])}
_frow = {r["K"]: r for r in _fr.get("rows", [])}
if 1.0 in _mrow and 29 in _frow and _frow[29].get("prefill_enc_alone_ms_mean"):
    macro("metalPrefillSpeedRemeasured", f1(_mrow[1.0]["prefill_ms_mean"] / _frow[29]["prefill_enc_alone_ms_mean"]),
          f"{FA_SRC} :: cold_latency.{PLATFORMS[4][1]} and metal_small_batches_exploratory.fresh_process",
          "rows[keep=1.0].prefill_ms_mean / rows[K=29].prefill_enc_alone_ms_mean")
else:
    pend("metalPrefillSpeedRemeasured")
# fractions at keep 0.75 in the fourth session (the ratio at which Metal is not below the CPU)
for prefix, key in (("metal", PLATFORMS[4][1]), ("mfive", PLATFORMS[3][1])):
    if key in cold:
        r_ = {r["keep"]: r for r in cold[key]["rows"]}.get(0.75)
        macro(prefix + "FracThreeQuarter", pct(r_["fraction_prefill"], 0), f"{FA_SRC} :: cold_latency.{key}", "rows[keep=0.75].fraction_prefill")
    else:
        pend(prefix + "FracThreeQuarter")

# ------------------------------------------- runs of 2026-11-26/27 (Amendments 15-19)
def _rng(vals, d=0):
    vals = [v for v in vals if v is not None]
    fm = (lambda v: f"{v:,.{d}f}")
    return fm(min(vals)), fm(max(vals))

_e2, _e5, _bd, _e1 = FIN.get("e2"), FIN.get("e5"), FIN.get("builds"), FIN.get("e1")
if _e2:
    pk = _e2["fresh_per_keep"]
    for nm, vals in (("syncEncFresh", [x["encoder_logged_sync_ms"] for x in pk]),
                     ("nosyncEncFresh", [x["encoder_logged_nosync_ms"] for x in pk]),
                     ("syncEncWarm", [x["encode_ms_mean"] for x in _e2["warm_client"]["metal_sync"]]),
                     ("nosyncEncWarm", [x["encode_ms_mean"] for x in _e2["warm_client"]["metal_nosync"]]),
                     ("clientOverheadMetal", [x["client_minus_server_prompt_ms_mean"] for arm in ("metal_sync", "metal_nosync")
                                              for x in _e2["warm_client"][arm]]),
                     ("clientOverheadCpu", [x["client_minus_server_prompt_ms_mean"] for x in _e2["warm_client"]["cpu_nosync"]])):
        lo, hi = _rng(vals)
        macro(nm + "Lo", lo, FIN_SRC, f"e2 min ({nm})"); macro(nm + "Hi", hi, FIN_SRC, f"e2 max ({nm})")
    macro("syncTtftDiffMax", f1(max(abs(x["ttft_sync_over_nosync_minus_1_pct"]) for x in pk)), FIN_SRC,
          "e2.fresh_per_keep max |ttft_sync_over_nosync_minus_1_pct|")
    _fs = _e2["fresh"]["sync"]["fit_vs_prompt_tokens"]["prefill"]
    macro("syncFreshShare", pct(_fs["C_share_of_unpruned"]), FIN_SRC, "e2.fresh.sync.fit_vs_prompt_tokens.prefill.C_share_of_unpruned")
    macro("syncFreshShareLo", pct(_fs["C_share_ci95"][0]), FIN_SRC, "C_share_ci95[0]")
    macro("syncFreshShareHi", pct(_fs["C_share_ci95"][1]), FIN_SRC, "C_share_ci95[1]")
    macro("syncFreshSpeed", f"{_e2['fresh']['sync']['rows'][-1]['speedup_prefill']:.1f}", FIN_SRC, "e2.fresh.sync.rows[-1].speedup_prefill")
    macro("syncFreshTtftSpeed", f"{_e2['fresh']['sync']['rows'][-1]['speedup_ttft']:.1f}", FIN_SRC, "e2.fresh.sync.rows[-1].speedup_ttft")
    for nm, k in (("syncWarmShare", "metal_sync"), ("loggedWarmShare", "metal_nosync"), ("corrWarmShare", "metal_nosync_corrected")):
        macro(nm, pct(_e2["warm_fits"][k]["fit_prefill_vs_tokens"]["C_share_of_unpruned"]), FIN_SRC, f"e2.warm_fits.{k}.fit_prefill_vs_tokens.C_share_of_unpruned")
else:
    for nm in ("syncEncFreshLo", "syncEncFreshHi", "nosyncEncFreshLo", "nosyncEncFreshHi", "syncEncWarmLo", "syncEncWarmHi",
               "nosyncEncWarmLo", "nosyncEncWarmHi", "clientOverheadMetalLo", "clientOverheadMetalHi", "clientOverheadCpuLo",
               "clientOverheadCpuHi", "syncTtftDiffMax", "syncFreshShare", "syncFreshShareLo", "syncFreshShareHi",
               "syncFreshSpeed", "syncFreshTtftSpeed", "syncWarmShare", "loggedWarmShare", "corrWarmShare"):
        pend(nm)
if _e5 and "m5_metal_Q4_K_M_p11" in cold and "m5_cpu_Q4_K_M_p11" in cold:
    _dm = [d["prefill_long_minus_short_ms"] for d in _e5["metal_sync"]["same_session_differences"]]
    _dc = [d["prefill_long_minus_short_ms"] for d in _e5["cpu"]["same_session_differences"]]
    lo, hi = _rng(_dm); macro("longMetalDiffLo", lo, FIN_SRC, "e5.metal_sync min difference"); macro("longMetalDiffHi", hi, FIN_SRC, "max")
    lo, hi = _rng(_dc); macro("longCpuDiffLo", lo, FIN_SRC, "e5.cpu min difference"); macro("longCpuDiffHi", hi, FIN_SRC, "max")
    _extra = _e5["metal_sync"]["long"]["rows"][0]["n_prompt_tokens"] - _e5["metal_sync"]["short"]["rows"][0]["n_prompt_tokens"]
    macro("longExtraTokens", str(_extra), FIN_SRC, "n_prompt long - short")
    macro("longLinePred", f0(cold["m5_metal_Q4_K_M_p11"]["fit_vs_prompt_tokens"]["prefill"]["c_ms_per_token"] * _extra),
          FA_SRC, "fourth-session Metal slope x extra tokens (the line's prediction, Amendment 16)")
    macro("longCpuPred", f0(cold["m5_cpu_Q4_K_M_p11"]["fit_vs_prompt_tokens"]["prefill"]["c_ms_per_token"] * _extra),
          FA_SRC, "fourth-session CPU slope x extra tokens")
    _p13 = latest("*_p13_fine_m5metal.json")
    if _p13:
        _r = {r["n_prompt"]: r["prefill_ms_mean"] for r in json.loads(_p13.read_text())["rows"]}
        macro("longStairPred", f0(_r[96] - _r[12]), str(_p13.relative_to(REPO)), "llama-bench t(96) - t(12) (the staircase prediction)")
    else:
        pend("longStairPred")
    macro("shortCpuSpeed", f"{_e5['cpu']['short']['rows'][-1]['speedup_prefill']:.1f}", FIN_SRC,
          "e5.cpu.short.rows[keep=0.05].speedup_prefill (same session as the long prompt)")
    for nm, key in (("longMetal", "metal_sync"), ("longCpu", "cpu")):
        f_ = _e5[key]["long"]["fit_vs_prompt_tokens"]["prefill"]
        macro(nm + "C", f0(f_["F_intercept_ms"]), FIN_SRC, f"e5.{key}.long.fit.prefill.F_intercept_ms")
        macro(nm + "Share", pct(f_["C_share_of_unpruned"]), FIN_SRC, f"e5.{key}.long.fit.prefill.C_share_of_unpruned")
        macro(nm + "Speed", f"{_e5[key]['speedup_prefill_keep005_long']:.1f}", FIN_SRC, f"e5.{key}.speedup_prefill_keep005_long")
        macro(nm + "TtftSpeed", f"{_e5[key]['speedup_ttft_keep005_long']:.1f}", FIN_SRC, f"e5.{key}.speedup_ttft_keep005_long")
else:
    for nm in ("longMetalDiffLo", "longMetalDiffHi", "longCpuDiffLo", "longCpuDiffHi", "longExtraTokens", "longLinePred",
               "longCpuPred", "longStairPred", "shortCpuSpeed", "longMetalC", "longMetalShare", "longMetalSpeed", "longMetalTtftSpeed",
               "longCpuC", "longCpuShare", "longCpuSpeed", "longCpuTtftSpeed"):
        pend(nm)
if _bd:
    for nm, k in (("stockCpu", "stock_vs_patched_cpu_keep1"), ("stockMetal", "stock_vs_patched_metal_keep1")):
        macro(nm + "PrefillDiff", signed(_bd[k]["prefill_patched_over_stock_minus_1_pct"]), FIN_SRC, f"builds.{k}.prefill_patched_over_stock_minus_1_pct")
        macro(nm + "EncShorter", f1(_bd[k]["encoder_stock_shorter_pct"]), FIN_SRC, f"builds.{k}.encoder_stock_shorter_pct")
    macro("oldNewTtftMax", f1(max(abs(_bd[k]["ttft_new_over_old_minus_1_pct"]) for k in ("old_vs_new_metal_keep1", "old_vs_new_metal_keep0.05"))),
          FIN_SRC, "builds.old_vs_new_metal_* max |ttft_new_over_old_minus_1_pct|")
else:
    for nm in ("stockCpuPrefillDiff", "stockCpuEncShorter", "stockMetalPrefillDiff", "stockMetalEncShorter", "oldNewTtftMax"):
        pend(nm)
if _e2:
    _lines = []
    _wk = {r["keep"]: r for r in _e2["warm_client"]["metal_sync"]}
    _wn = {r["keep"]: r for r in _e2["warm_client"]["metal_nosync"]}
    for x in _e2["fresh_per_keep"]:
        k = x["keep"]
        _lines.append(" & ".join([f"{k:g}", str(x["K"]), f1(x["encoder_logged_sync_ms"]), f1(x["encoder_logged_nosync_ms"]),
                                  f1(x["encoder_alone_first_ms"]), f0(x["ttft_sync_ms"]), f0(x["ttft_nosync_ms"]),
                                  f1(_wk[k]["encode_ms_mean"]), f1(_wn[k]["encode_ms_mean"]), f1(_wk[k]["encoder_alone_later_ms"]),
                                  f0(_wk[k]["client_minus_server_prompt_ms_mean"])]) + " \\\\")
    (OUT / "tab_sync.tex").write_text("\n".join(_lines) + "\n")
    PROV.append(("tab_sync.tex", "table", FIN_SRC, "e2.fresh_per_keep; e2.warm_client.metal_sync/metal_nosync"))
else:
    (OUT / "tab_sync.tex").write_text("\\multicolumn{11}{c}{\\pending} \\\\\n")
if _e1 and _e1.get("textvqa_ocr") and _e1.get("pope") and _e1.get("textvqa_no_ocr_seed1"):
    _tv = {r["keep"]: r for r in _e1["textvqa_ocr"]}
    _no = {r["keep"]: r for r in _e1["textvqa_no_ocr_seed1"]}
    _po = {r["keep"]: r for r in _e1["pope"]}
    _d = [r["cls_minus_random_pp"] for r in _tv.values()]
    macro("eoneTvLo", f1(min(_d)), FIN_SRC, "e1.textvqa_ocr min cls_minus_random_pp")
    macro("eoneTvHi", f1(max(_d)), FIN_SRC, "e1.textvqa_ocr max cls_minus_random_pp")
    _lo = min(r["ci95_pp_image_clustered"][0] for r in _tv.values()); _hi = max(r["ci95_pp_image_clustered"][1] for r in _tv.values())
    macro("eoneTvCiLo", f1(_lo), FIN_SRC, "e1.textvqa_ocr min of image-clustered CI lower ends")
    macro("eoneTvCiHi", f1(_hi), FIN_SRC, "e1.textvqa_ocr max of image-clustered CI upper ends")
    _dn = [r["cls_minus_random_pp"] for r in _no.values()]
    macro("eoneNoocrLo", f0(min(_dn)), FIN_SRC, "e1.textvqa_no_ocr_seed1 min cls_minus_random_pp")
    macro("eoneNoocrHi", f0(max(_dn)), FIN_SRC, "e1.textvqa_no_ocr_seed1 max cls_minus_random_pp")
    _tvbase = FA["textvqa"]["textvqa1000"]["baseline_acc_mean"] * 100
    macro("eoneRandLossQuarter", f1(_tvbase - _tv[0.25]["acc_random_mean_pct"]), FIN_SRC,
          "textvqa p7 baseline - e1.textvqa_ocr[keep=0.25].acc_random_mean_pct")
    macro("eoneSeedSpreadMax", f1(max(r["seed_spread_pp"] for r in _tv.values())), FIN_SRC, "e1.textvqa_ocr max seed_spread_pp")
    for nm, k in (("Quarter", 0.25), ("Tenth", 0.1), ("Twentieth", 0.05)):
        a_ = _po[k]["accuracy"]
        macro("eonePopeAcc" + nm, signed(a_["cls_minus_random_pp"]), FIN_SRC, f"e1.pope[keep={k}].accuracy.cls_minus_random_pp")
        macro("eonePopeAccCi" + nm, ci(*a_["ci95_pp_image_clustered"]), FIN_SRC, f"e1.pope[keep={k}].accuracy.ci95_pp_image_clustered")
    _lines = []
    for k in (0.25, 0.1, 0.05):
        t_, n_, q_ = _tv[k], _no[k], _po[k]
        _lines.append(" & ".join([f"{k:.2f}", str(t_["K"]), f"{t_['acc_cls_pct']:.2f}", f"{t_['acc_random_mean_pct']:.2f}",
                                  signed(t_["cls_minus_random_pp"], 2), ci(*t_["ci95_pp_image_clustered"], 2),
                                  signed(n_["cls_minus_random_pp"], 1), ci(*n_["ci95_pp_image_clustered"], 1),
                                  signed(q_["accuracy"]["cls_minus_random_pp"]), ci(*q_["accuracy"]["ci95_pp_image_clustered"]),
                                  signed(q_["f1"]["cls_minus_random_pp"]), ci(*q_["f1"]["ci95_pp_image_clustered"])]) + " \\\\")
    (OUT / "tab_random.tex").write_text("\n".join(_lines) + "\n")
    PROV.append(("tab_random.tex", "table", FIN_SRC, "e1.textvqa_ocr, e1.textvqa_no_ocr_seed1, e1.pope"))
else:
    for nm in ("eoneTvLo", "eoneTvHi", "eoneTvCiLo", "eoneTvCiHi", "eoneNoocrLo", "eoneNoocrHi", "eoneRandLossQuarter",
               "eoneSeedSpreadMax", "eonePopeAccQuarter", "eonePopeAccTenth", "eonePopeAccTwentieth",
               "eonePopeAccCiQuarter", "eonePopeAccCiTenth", "eonePopeAccCiTwentieth"):
        pend(nm)
    (OUT / "tab_random.tex").write_text("\\multicolumn{12}{c}{\\pending} \\\\\n")
def _fmt_meas(v):
    if isinstance(v, list):
        vals = [x for x in v if isinstance(x, (int, float))]
        if len(vals) == len(v) and vals:
            return f"{min(vals):g} to {max(vals):g}" if len(vals) > 2 else ", ".join(f"{x:g}" for x in vals)
        return "; ".join(str(x) for x in v)
    if isinstance(v, dict):
        return "; ".join(f"{k}: {_fmt_meas(x)}" for k, x in v.items())
    return f"{v:g}" if isinstance(v, float) else str(v)

_pl = []
for p_ in FIN.get("predictions", []):
    txt = p_["prediction"].replace("%", "\\%").replace("_", "\\_").replace("<", "$<$").replace(">", "$>$").replace("+-", "$\\pm$")
    meas = _fmt_meas(p_["measured"]).replace("%", "\\%").replace("_", "\\_")
    _pl.append(f"{p_['id'].replace('_', '-')} & {txt} & {meas} & {p_['verdict'] or 'neither'} \\\\")
(OUT / "tab_predictions.tex").write_text("\n".join(_pl) + "\n" if _pl else "\\multicolumn{4}{c}{\\pending} \\\\\n")
PROV.append(("tab_predictions.tex", "table", FIN_SRC, "predictions"))
_e2b, _e7 = FIN.get("e2_p18"), FIN.get("e7")
if _e2b:
    macro("pEightSyncShare", pct(_e2b["fresh"]["sync"]["fit_vs_prompt_tokens"]["prefill"]["C_share_of_unpruned"]), FIN_SRC,
          "e2_p18.fresh.sync.fit_vs_prompt_tokens.prefill.C_share_of_unpruned")
    _g = [x["encoder_sync_minus_alone_first_ms"] for x in _e2b["fresh_per_keep"]]
    macro("pEightGapLo", f0(min(_g)), FIN_SRC, "e2_p18 min encoder_sync_minus_alone_first_ms")
    macro("pEightGapHi", f0(max(_g)), FIN_SRC, "e2_p18 max encoder_sync_minus_alone_first_ms")
    macro("pEightWarmSyncShare", pct(_e2b["warm_fits"]["metal_sync"]["fit_prefill_vs_tokens"]["C_share_of_unpruned"]), FIN_SRC,
          "e2_p18.warm_fits.metal_sync")
else:
    for nm in ("pEightSyncShare", "pEightGapLo", "pEightGapHi", "pEightWarmSyncShare"):
        pend(nm)
if _e7 and _e7.get("master_cpu_first_call", {}).get("first_call_ms_run_range") and _e7.get("master_bench_m5metal"):
    lo, hi = _e7["master_cpu_first_call"]["first_call_ms_run_range"]
    macro("masterFirstCallLo", f0(lo), FIN_SRC, "e7.master_cpu_first_call.first_call_ms_run_range[0]")
    macro("masterFirstCallHi", f0(hi), FIN_SRC, "e7.master_cpu_first_call.first_call_ms_run_range[1]")
    _mb = {int(k): v for k, v in _e7["master_bench_m5metal"]["rows"].items()}
    macro("masterStep", f0(_mb[129] - _mb[128]), FIN_SRC, "e7.master_bench_m5metal rows[129] - rows[128]")
    macro("masterNineTok", f0(_mb[9]), FIN_SRC, "e7.master_bench_m5metal rows[9]")
    macro("masterMetalPrefill", f0(_e7["master_metal_keep1"]["prefill_ms_mean"]), FIN_SRC, "e7.master_metal_keep1.prefill_ms_mean")
    macro("masterCpuPrefill", f0(_e7["master_m5cpu_keep1"]["prefill_ms_mean"]), FIN_SRC, "e7.master_m5cpu_keep1.prefill_ms_mean")
    macro("masterCpuEnc", f0(_e7["master_m5cpu_keep1"]["encode_ms_mean"]), FIN_SRC, "e7.master_m5cpu_keep1.encode_ms_mean")
else:
    for nm in ("masterFirstCallLo", "masterFirstCallHi", "masterStep", "masterNineTok", "masterMetalPrefill",
               "masterCpuPrefill", "masterCpuEnc"):
        pend(nm)
macro("metalEncRise", f1(-float(MACROS["metalEncDrop"])), FA_SRC, "minus metalEncDrop (the Metal encoder time rises)")
_pv = {p_["id"]: p_ for p_ in FIN.get("predictions", [])}
macro("finNpred", str(len(_pv)), FIN_SRC, "number of scored predictions")
macro("finNmet", str(sum(1 for p_ in _pv.values() if p_["verdict"] == "met")), FIN_SRC, "predictions met")

# ------------------------------------------------------------------- write
body = ["% GENERATED by paper/gen_numbers.py -- do not edit by hand.",
        f"% source analysis file: {FA_SRC}",
        "\\providecommand{\\pending}{\\textbf{[pending]}}"]
body += [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in MACROS.items()]
(OUT / "numbers.tex").write_text("\n".join(body) + "\n")
(OUT / "PROVENANCE.tsv").write_text("item\tvalue\tsource_file\tfield\n" + "".join("\t".join(r) + "\n" for r in PROV))
n_pend = sum(1 for v in MACROS.values() if v == r"\pending")
print(f"wrote {len(MACROS)} macros ({n_pend} pending) and tables to {OUT.relative_to(REPO)} from {FA_SRC}")
