#!/usr/bin/env python3
"""Analysis of the 2026-11-15 follow-up experiments (NOTES.md, "Follow-up
experiments, design fixed before running"), plus two re-analyses of the July
data that need no new run.

Reads only files under results/ and assets/; writes one timestamped JSON
(results/<ts>_followup_analysis.json) and prints the tables. Sections are
skipped, with a note in the output, when their input cells do not exist yet.

Sections
  cold_latency      keep sweeps run as fresh CLI processes (July: M4, x86, P100;
                    November: M5 CPU at Q2_K/Q4_K_M/Q8_0, M5 Metal). Same
                    quantities as sweep_analysis.py, plus the fixed-cost fit
                    T(N) = F + c*N over the six cells of each sweep.
  warm_latency      E7 cells (bench_server_warm.py): the same request repeated in
                    one warm llama-server.
  h3_latency        decision rule E2: ceiling fraction of Q2_K and Q8_0 within
                    10 percentage points of Q4_K_M at every pruned ratio.
  h1_m5             E4: CPU vs Metal on one machine, cold and warm.
  textvqa           paired bootstrap vs keep=1.0 (same method and seed as
                    textvqa_paired_bootstrap.py) for any tag prefix given.
  h3_accuracy       E3: interaction (delta_q - delta_Q4KM) with paired bootstrap.
  pope              accuracy / precision / recall / yes-rate per ratio, with a
                    cluster bootstrap over IMAGES (questions about one image are
                    not independent) for the difference to keep=1.0. Also run
                    on the July POPE-300 predictions.

Definitions (corrected 2026-11-15, see NOTES.md "Amendments"):
    TTFT     = llama.cpp "prompt eval time" in llama-mtmd-cli. The window runs from the
               first text-chunk decode to the first logits fetch, so it CONTAINS the
               vision encoder. (The July files call this TTFT_llm.) Model load and image
               preprocessing are outside it.
    prefill  = TTFT - encoder time, per run: text tokens + image tokens through the LLM.
    realized fraction of the linear reduction, for either quantity T:
               frac(r) = (1 - T(r)/T(1)) / (1 - N(r)/N(1)),  N = prompt tokens processed.
               If T(N) = C + a*N exactly, frac = 1 - C/T(1) at every ratio, so the
               per-backend intercept C and slope a carry the same information; both
               are reported. A linear reference is not an upper bound: values above
               100% occur when the keep=1.0 cell is slow or prefill is superlinear.
"""

import argparse
import datetime
import glob
import json
import re
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
RES = REPO_ROOT / "results"
RESAMPLES, SEED = 10000, 42


def rel(p) -> str:
    return str(Path(p).relative_to(REPO_ROOT))


# ----------------------------------------------------------------- latency
# two-sided 95% points of Student's t for small degrees of freedom (no scipy dependency)
T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228}


def ols(x, y):
    """Least-squares line y = F + c*x through the cell means. With more than two points it also gives
    the residual-based standard error of the intercept, its 95% t interval (n - 2 degrees of freedom),
    the residuals, and the range of the intercept when one point is left out."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    c, f = np.polyfit(x, y, 1)
    pred = f + c * x
    ss_res, ss_tot = float(((y - pred) ** 2).sum()), float(((y - y.mean()) ** 2).sum())
    out = {"F_intercept_ms": float(f), "c_ms_per_token": float(c),
           "r2": (1 - ss_res / ss_tot) if ss_tot else None,
           "F_in_token_equivalents": float(f / c) if c else None,
           "residuals_ms": [float(v) for v in (y - pred)]}
    n = x.size
    if n > 2:
        sxx = float(((x - x.mean()) ** 2).sum())
        s2 = ss_res / (n - 2)
        se_f = float(np.sqrt(s2 * (1.0 / n + x.mean() ** 2 / sxx)))
        t = T975.get(n - 2, 1.96)
        out.update({"F_intercept_se_ms": se_f, "F_intercept_ci95_ms": [float(f - t * se_f), float(f + t * se_f)],
                    "c_se_ms_per_token": float(np.sqrt(s2 / sxx)), "residual_rms_ms": float(np.sqrt(ss_res / n)),
                    "ci_method": f"residual-based standard error of the fit through {n} cell means, "
                                 f"t distribution with {n - 2} degrees of freedom"})
    if n > 3:
        loo = [float(np.polyfit(np.delete(x, i), np.delete(y, i), 1)[1]) for i in range(n)]
        out["F_intercept_leave_one_out_range_ms"] = [min(loo), max(loo)]
    return out


def frac(t_r, t_1, n_r, n_1):
    theo = 1 - n_r / n_1
    return (1 - t_r / t_1) / theo if theo > 0 else None


def run_boot_frac(tb_runs, tr_runs, n_r, n_1, rng):
    """Run-to-run uncertainty: resample the timed runs of both cells (separate processes)."""
    tb_runs, tr_runs = np.asarray(tb_runs, float), np.asarray(tr_runs, float)
    tb = tb_runs[rng.integers(0, tb_runs.size, (RESAMPLES, tb_runs.size))].mean(1)
    tr = tr_runs[rng.integers(0, tr_runs.size, (RESAMPLES, tr_runs.size))].mean(1)
    lo, hi = np.percentile((1 - tr / tb) / (1 - n_r / n_1), [2.5, 97.5])
    return [float(lo), float(hi)]


def load_cells(prefix, keeps):
    cells = {}
    for f in glob.glob(str(RES / f"*_{prefix}_keep*.json")):
        m = re.search(rf"_{re.escape(prefix)}_keep([0-9.]+)\.json$", f)
        if m and float(m.group(1)) in keeps:
            cells[float(m.group(1))] = (f, json.loads(Path(f).read_text()))
    return cells


def cell_row(f, d, keep, enc_alone=None):
    """One cell of a fresh-process sweep. With enc_alone (ms), prefill is TTFT minus that encoder
    time, measured with no language-model decode queued (NOTES.md amendment 14), instead of TTFT
    minus the encoder time logged in the same run; the logged value is kept beside it."""
    runs = d["runs"]
    ttft = [x["prompt_eval_ms"] for x in runs]
    enc_logged = [x["encode_ms"] for x in runs]
    enc = enc_logged if enc_alone is None else [enc_alone] * len(runs)
    pre = [t - e for t, e in zip(ttft, enc)]
    img = [x["image_decode_ms"] for x in runs]
    return {
        "encoder_time_source": "logged in the same run" if enc_alone is None else "measured alone (amendment 14)",
        "encode_ms_logged_mean": float(np.mean(enc_logged)),
        "keep": keep, "K": max(1, round(576 * keep)),
        "n_prompt_tokens": int(round(np.mean([x["n_prompt_tokens"] for x in runs]))),
        "n_runs": len(runs),
        "ttft_ms_mean": float(np.mean(ttft)), "ttft_ms_std": float(np.std(ttft, ddof=1)), "ttft_ms_runs": ttft,
        "encode_ms_mean": float(np.mean(enc)),
        "encode_ms_std": float(np.std(enc, ddof=1)) if enc_alone is None else 0.0,
        "prefill_ms_mean": float(np.mean(pre)), "prefill_ms_std": float(np.std(pre, ddof=1)), "prefill_ms_runs": pre,
        "image_decode_ms_mean": float(np.mean(img)),
        "text_and_other_ms_mean": float(np.mean(pre) - np.mean(img)),
        "encoder_share_of_ttft": float(np.mean(enc) / np.mean(ttft)),
        "load_ms_mean": d["aggregate"].get("load_ms", {}).get("mean"),
        "wall_s_process_mean": d["aggregate"].get("wall_s_process", {}).get("mean"),
        "max_rss_mib_mean": d["aggregate"].get("max_rss_mib", {}).get("mean"),
        "decode_tok_per_s_mean": d["aggregate"]["decode_tok_per_s"]["mean"],
        "identical_output": d["determinism"]["identical_output_across_timed_runs"],
        "generated_text": d["determinism"]["generated_text_first_run"],
        "threads": d["config"].get("threads"),
        "load_avg_start": d["environment"].get("load_avg_1_5_15_at_start"),
        "power": d["environment"].get("power"),
        "timestamp": d.get("timestamp"), "source": rel(f),
    }


def cold_sweep(prefix, keeps, enc_alone=None):
    """enc_alone: {keep ratio: encoder ms measured alone}; see cell_row()."""
    cells = load_cells(prefix, keeps)
    if 1.0 not in cells or (enc_alone is not None and any(r not in enc_alone for r in cells)):
        return None
    rows = [cell_row(*cells[r], r, None if enc_alone is None else enc_alone[r]) for r in sorted(cells, reverse=True)]
    base = rows[0]
    rng = np.random.default_rng(SEED)
    for row in rows:
        if base.get("wall_s_process_mean") and row.get("wall_s_process_mean"):
            # whole invocation: process start, model load, image preprocessing, encoder,
            # prefill and 32 generated tokens
            row["speedup_wall_process"] = base["wall_s_process_mean"] / row["wall_s_process_mean"]
        for q in ("ttft", "prefill"):
            row[f"speedup_{q}"] = base[f"{q}_ms_mean"] / row[f"{q}_ms_mean"]
            if row["keep"] < 1:
                row[f"fraction_{q}"] = frac(row[f"{q}_ms_mean"], base[f"{q}_ms_mean"],
                                            row["n_prompt_tokens"], base["n_prompt_tokens"])
                row[f"fraction_{q}_ci95"] = run_boot_frac(base[f"{q}_ms_runs"], row[f"{q}_ms_runs"],
                                                          row["n_prompt_tokens"], base["n_prompt_tokens"], rng)
    fits = {}
    for q in ("ttft", "prefill"):
        fit = ols([r["n_prompt_tokens"] for r in rows], [r[f"{q}_ms_mean"] for r in rows])
        fit["C_share_of_unpruned"] = fit["F_intercept_ms"] / base[f"{q}_ms_mean"]
        for src_key, dst_key in (("F_intercept_ci95_ms", "C_share_ci95"),
                                 ("F_intercept_leave_one_out_range_ms", "C_share_leave_one_out_range")):
            if src_key in fit:   # the unpruned cell is taken as given; its own noise is not propagated
                fit[dst_key] = [v / base[f"{q}_ms_mean"] for v in fit[src_key]]
        fit["within_cell_std_max_ms"] = float(max(r[f"{q}_ms_std"] for r in rows))
        fits[q] = fit
    d0 = cells[1.0][1]
    env = d0["environment"]
    return {"prefix": prefix, "platform_tag": d0.get("platform_tag"),
            "model_sha256": d0["files"]["model"]["sha256"], "build": env.get("build"),
            "threads": d0["config"].get("threads"),
            "cpu": env.get("cpu"), "p_cores": env.get("p_cores"), "n_cores": env.get("n_cores"),
            "gpu_name": env.get("gpu_name"), "gpu_compute_capability": env.get("gpu_compute_capability"),
            "rows": rows, "fit_vs_prompt_tokens": fits,
            "decode_gain_keep1_to_min_pct": 100 * (rows[-1]["decode_tok_per_s_mean"] / base["decode_tok_per_s_mean"] - 1)}


def cold_cells_plain(prefix, keeps):
    """Cells of a sweep that has no keep=1.0 cell: per-cell means only, no fractions."""
    cells = load_cells(prefix, keeps)
    if len(cells) != len(keeps):
        return None
    rows = []
    for k in sorted(cells, reverse=True):
        f, d = cells[k]
        r = cell_row(f, d, k)
        rows.append({x: r[x] for x in ("keep", "K", "n_prompt_tokens", "n_runs", "ttft_ms_mean", "ttft_ms_std",
                                       "encode_ms_mean", "prefill_ms_mean", "prefill_ms_std",
                                       "image_decode_ms_mean", "text_and_other_ms_mean", "threads",
                                       "load_avg_start", "power", "timestamp", "source")})
        rows[-1]["image_batch_ms_per_token"] = r["image_decode_ms_mean"] / r["K"]
    return {"prefix": prefix, "platform_tag": cells[max(cells)][1].get("platform_tag"), "rows": rows}


# The prompt "USER: <image>Describe the image in detail.\nASSISTANT:" is evaluated in three decode
# steps: a first text chunk of 5 tokens (<s>, " US", "ER", ":", " "), the image batch of K tokens,
# and a second text chunk of 12 tokens. Token counts from the model's tokenizer.
N_FIRST_TEXT, N_SECOND_TEXT = 5, 12
_LOG_TS = re.compile(r"^(\d+)\.(\d+)\.(\d+)\.(\d+) ")


def _log_ts(line):
    """llama.cpp log prefix 'M.SS.mmm.uuu ' -> seconds since process start."""
    m = _LOG_TS.match(line)
    if not m:
        return None
    mi, s, ms, us = map(int, m.groups())
    return mi * 60 + s + ms / 1e3 + us / 1e6


def first_call_run(log_path):
    """One run log of a fresh llama-mtmd-cli process (CPU build) -> time of the first decode call
    (the 5-token text chunk), of the second text chunk, of the load-time warm-up decode, and the
    memory counters the log carries. None when the log lacks the needed lines."""
    lines = Path(log_path).read_text(errors="replace").splitlines()
    o, t_warm = {}, None
    for i, line in enumerate(lines):
        if "encoding mtmd batch, n_chunks" in line and "first_call_ms" not in o:
            j = i - 1
            while j >= 0 and _log_ts(lines[j]) is None:
                j -= 1
            if j >= 0:
                # last tokenizer line -> "encoding mtmd batch (done = 1 ...)": the first text chunk
                o["first_call_ms"] = (_log_ts(line) - _log_ts(lines[j])) * 1e3
        elif "warming up the model" in line:
            t_warm = _log_ts(line)
        elif "chat template example" in line and t_warm is not None and "warmup_ms" not in o:
            o["warmup_ms"] = (_log_ts(line) - t_warm) * 1e3
        for key, pat, conv in (
                ("repack_mib", r"CPU_REPACK model buffer size =\s+([\d.]+) MiB", float),
                ("mapped_mib", r"CPU_Mapped model buffer size =\s+([\d.]+) MiB", float),
                ("major_faults", r"^\s*(\d+)\s+page faults", int),
                ("minor_faults", r"^\s*(\d+)\s+page reclaims", int),
                ("peak_footprint_mib", r"^\s*(\d+)\s+peak memory footprint", lambda x: int(x) / 2 ** 20),
                ("prompt_eval_ms", r"prompt eval time =\s+([\d.]+) ms", float),
                ("encode_ms", r"batch encoding done in (\d+) ms", float),
                ("image_decode_ms", r"image decoded \(batch 1/1\) in (\d+) ms", float),
                ("graph_splits", r"sched_reserve: graph splits = (\d+)", int)):
            m = re.search(pat, line)
            if m:
                o[key] = conv(m.group(1))   # the real load follows a dry run, so the last match wins
    if not all(k in o for k in ("first_call_ms", "prompt_eval_ms", "encode_ms", "image_decode_ms")):
        return None
    o["second_text_ms"] = o["prompt_eval_ms"] - o["encode_ms"] - o["image_decode_ms"] - o["first_call_ms"]
    # what the first call takes beyond 5 tokens at the per-token rate of the second text chunk
    o["first_call_excess_ms"] = o["first_call_ms"] - N_FIRST_TEXT * o["second_text_ms"] / N_SECOND_TEXT
    return o


def first_call_from_tokenizer_ms(log_path):
    """Time from the last tokenizer line ('add_text:') to the line that announces the encoder
    ('encoding mtmd batch'), in ms: the first decode call as Appendix D.6 defines it. On Metal the
    backend prints kernel-compile lines inside that call, so the previous timestamped line (which
    first_call_run uses, and which is the tokenizer line on CPU builds and on CUDA) is not the
    start of the call there. Found by the eighth internal review."""
    lines = Path(log_path).read_text(errors="replace").splitlines()
    for i, line in enumerate(lines):
        if "encoding mtmd batch, n_chunks" in line:
            for j in range(i - 1, -1, -1):
                if "add_text:" in lines[j] and _log_ts(lines[j]) is not None:
                    return (_log_ts(line) - _log_ts(lines[j])) * 1e3
            return None
    return None


def first_call_section(prefix, keeps):
    """Per cell of a fresh-process CPU sweep: means over the timed runs of first_call_run()."""
    rows, all_runs = [], []
    for k, (f, d) in sorted(load_cells(prefix, keeps).items(), reverse=True):
        logs = sorted(glob.glob(str(RES / "raw" / Path(f).stem / "run*.log")))
        runs = [x for x in (first_call_run(p) for p in logs) if x]
        if not runs or len(runs) != len(d["runs"]):
            continue
        all_runs += runs
        row = {"keep": k, "K": max(1, round(576 * k)), "n_runs": len(runs),
               "raw_logs": rel(RES / "raw" / Path(f).stem), "timestamp": d.get("timestamp")}
        for key in ("first_call_ms", "second_text_ms", "first_call_excess_ms", "warmup_ms", "major_faults",
                    "minor_faults", "peak_footprint_mib", "repack_mib", "mapped_mib"):
            v = [r[key] for r in runs if key in r]
            if len(v) == len(runs):
                row[f"{key}_mean"] = float(np.mean(v))
                if key in ("first_call_ms", "second_text_ms", "first_call_excess_ms"):
                    row[f"{key}_std"] = float(np.std(v, ddof=1)) if len(v) > 1 else 0.0
        rows.append(row)
    if not rows:
        return None
    out = {"prefix": prefix, "rows": rows, "n_runs_total": len(all_runs)}
    # run level: range of the first call over all timed runs, and whether it tracks the fault count
    fc_runs = [r["first_call_ms"] for r in all_runs]
    out["first_call_ms_run_range"] = [float(min(fc_runs)), float(max(fc_runs))]
    if all("major_faults" in r for r in all_runs):
        mf_runs = [r["major_faults"] for r in all_runs]
        out["major_faults_run_range"] = [int(min(mf_runs)), int(max(mf_runs))]
        if len(set(mf_runs)) > 1 and len(set(fc_runs)) > 1:
            out["corr_first_call_vs_major_faults_over_runs"] = float(np.corrcoef(fc_runs, mf_runs)[0, 1])
        lo = min(all_runs, key=lambda r: r["major_faults"])
        out["run_with_fewest_major_faults"] = {"major_faults": int(lo["major_faults"]),
                                               "first_call_ms": float(lo["first_call_ms"])}
    splits = sorted({r["graph_splits"] for r in all_runs if "graph_splits" in r})
    if splits:
        out["graph_splits_values"] = splits
    for key in ("first_call_ms", "second_text_ms", "first_call_excess_ms", "warmup_ms", "major_faults", "peak_footprint_mib"):
        v = [r[f"{key}_mean"] for r in rows if f"{key}_mean" in r]
        if v:
            out[f"{key}_range"] = [float(min(v)), float(max(v))]
            out[f"{key}_mean_over_cells"] = float(np.mean(v))
    for key in ("repack_mib", "mapped_mib"):
        v = {round(r[f"{key}_mean"], 1) for r in rows if f"{key}_mean" in r}
        if len(v) == 1:
            out[key] = v.pop()
    return out


VM_COLS = ("dcomprs", "comprs", "pageins", "swapins", "swapouts")


def load_vm_stat_samples(path):
    """`vm_stat 1` output with an epoch timestamp in front of every line (NOTES.md amendment 10b) ->
    list of (epoch, {column: pages in that second}). The line of totals since boot is dropped."""
    mult = {"K": 1e3, "M": 1e6, "G": 1e9}
    cols, samples = None, []
    for line in Path(path).read_text(errors="replace").splitlines():
        parts = line.split()
        if len(parts) < 4:
            continue
        try:
            t = float(parts[0])
        except ValueError:
            continue
        rest = parts[1:]
        if rest[0] == "free":
            cols = rest
            continue
        if cols is None or not re.fullmatch(r"[\d.]+[KMG]?", rest[0]):
            continue
        try:
            vals = [float(x[:-1]) * mult[x[-1]] if x[-1] in mult else float(x) for x in rest[:len(cols)]]
        except ValueError:
            continue
        d = dict(zip(cols, vals))
        if d.get("faults", 0) > 5e7:      # totals since boot, printed once after the header
            continue
        samples.append((t, d))
    return samples


def vm_stat_for_sweep(prefix, samples, keeps):
    """System-wide compressor / paging activity during each timed process of a sweep: pages summed
    over the one-second samples inside the process's lifetime (start from process_start_epoch)."""
    rows = []
    for k, (f, d) in sorted(load_cells(prefix, keeps).items(), reverse=True):
        per_run = []
        for r in d["runs"]:
            t0 = r.get("process_start_epoch")
            if t0 is None:
                continue
            t1 = t0 + r["wall_s_process"]
            sel = [v for t, v in samples if t0 < t <= t1 + 1.0]
            if sel:
                per_run.append({c: float(sum(v.get(c, 0.0) for v in sel)) for c in VM_COLS})
        if per_run:
            rows.append({"keep": k, "n_runs": len(per_run),
                         **{f"{c}_pages_mean_per_run": float(np.mean([x[c] for x in per_run])) for c in VM_COLS}})
    if not rows:
        return None
    return {"prefix": prefix, "rows": rows,
            **{f"{c}_pages_mean_per_run_over_cells": float(np.mean([r[f"{c}_pages_mean_per_run"] for r in rows]))
               for c in VM_COLS}}


PHASES = ("load", "warmup", "clip_load", "first_call", "image_encode", "image_batch", "rest")


def run_phase_bounds(log_path):
    """Phase boundaries of one fresh llama-mtmd-cli run, in seconds since the log's time zero:
    load (to the warm-up line), warm-up decode, loading the vision model, the first decode call
    (5-token text chunk), the image encoder, the image batch, and the rest (second text chunk and
    generation). None when a boundary line is missing."""
    lines = Path(log_path).read_text(errors="replace").splitlines()
    t = {}
    for i, line in enumerate(lines):
        ts = _log_ts(line)
        if ts is None:
            continue
        if "warming up the model" in line:
            t["warm0"] = ts
        elif "chat template example" in line and "warm0" in t and "warm1" not in t:
            t["warm1"] = ts
        elif "encoding mtmd batch, n_chunks" in line and "fc1" not in t:
            j = i - 1
            while j >= 0 and _log_ts(lines[j]) is None:
                j -= 1
            if j >= 0:
                t["fc0"], t["fc1"] = _log_ts(lines[j]), ts
        elif "mtmd batch encoding done" in line and "enc1" not in t:
            t["enc1"] = ts
        elif "image decoded (batch 1/1)" in line and "img1" not in t:
            t["img1"] = ts
        elif "llama_perf_context_print:" in line and "end" not in t:
            t["end"] = ts
    need = ("warm0", "warm1", "fc0", "fc1", "enc1", "img1", "end")
    if not all(k in t for k in need):
        return None
    edges = [0.0] + [t[k] for k in need]
    return dict(zip(PHASES, zip(edges[:-1], edges[1:])))


def _nnls(A, y, iters=200):
    """Non-negative least squares by an active-set loop on numpy's lstsq (small problems only)."""
    n = A.shape[1]
    active = np.ones(n, dtype=bool)
    x = np.zeros(n)
    for _ in range(iters):
        if not active.any():
            break
        sol = np.linalg.lstsq(A[:, active], y, rcond=None)[0]
        if (sol >= 0).all():
            x[:] = 0.0
            x[active] = sol
            break
        idx = np.where(active)[0]
        active[idx[np.argmin(sol)]] = False
    return x


def _phase_rates_least_squares(ls_rows):
    """Rates (pages per second) per phase, plus one for time outside the run, from the equations
    collected in vm_phase_for_sweep(). None when there are too few equations."""
    if len(ls_rows) < 3 * (len(PHASES) + 1):
        return None
    A = np.array([r[0] for r in ls_rows])
    return {c: [float(v) for v in _nnls(A, np.array([r[1][c] for r in ls_rows]))]
            for c in ("dcomprs", "comprs", "pageins")}


def vm_phase_for_sweep(prefix, samples, keeps):
    """Exploratory: split the system-wide `vm_stat 1` counters of each timed run over the run's
    phases. A sample stamped T counts the second (T-1, T]; its pages go to the phases in proportion
    to the overlap. With one sample per second and phases shorter than a second, a single run is
    blurred; the mean over runs (whose starts fall at arbitrary offsets to the sampler) is what is
    reported. Rates are GiB per second of phase time (16 KiB pages)."""
    per_run, ls_rows = [], []
    for k, (f, d) in sorted(load_cells(prefix, keeps).items(), reverse=True):
        logs = sorted(glob.glob(str(RES / "raw" / Path(f).stem / "run*.log")))
        timed = [r for r in d["runs"] if r.get("process_start_epoch") is not None]
        if len(logs) != len(timed):
            continue
        for log, r in zip(logs, timed):
            ph = run_phase_bounds(log)
            if ph is None:
                continue
            t0 = r["process_start_epoch"]
            acc = {p: {c: 0.0 for c in ("dcomprs", "comprs", "pageins")} for p in PHASES}
            for T, v in samples:
                a, b = T - 1.0 - t0, T - t0
                if b <= 0 or a >= ph["rest"][1]:
                    continue
                for p, (lo, hi) in ph.items():
                    ov = max(0.0, min(b, hi) - max(a, lo))
                    if ov > 0:
                        for c in acc[p]:
                            acc[p][c] += v.get(c, 0.0) * ov
            per_run.append({"keep": k, "dur": {p: hi - lo for p, (lo, hi) in ph.items()}, "pages": acc})
            end = ph["rest"][1]
            for T, v in samples:
                a, b = T - 1.0 - t0, T - t0
                if b <= 0 or a >= end:
                    continue
                ov = [max(0.0, min(b, hi) - max(a, lo)) for lo, hi in ph.values()]
                ls_rows.append((ov + [1.0 - sum(ov)], {c: v.get(c, 0.0) for c in ("dcomprs", "comprs", "pageins")},
                                len(per_run) - 1))
    if not per_run:
        return None
    gib = 16384 / 2 ** 30
    out = {"prefix": prefix, "n_runs": len(per_run), "phases": {}}
    # Second estimate, by least squares: every sample second that touches a run is one equation,
    # pages = sum over phases of rate[phase] * seconds of overlap (+ a rate for the time outside
    # the run). Splitting a sample in proportion to overlap smears a burst over the neighbouring
    # phases; the fit assumes a constant rate inside each phase instead and does not smear.
    ls = _phase_rates_least_squares(ls_rows)
    for p in PHASES:
        dur = float(np.mean([x["dur"][p] for x in per_run]))
        row = {"seconds_mean": dur}
        for c in ("dcomprs", "comprs", "pageins"):
            pages = float(np.mean([x["pages"][p][c] for x in per_run]))
            row[f"{c}_gib_mean_per_run"] = pages * gib
            row[f"{c}_gib_per_s"] = pages * gib / dur if dur > 0 else None
            if ls:
                rate = ls[c][PHASES.index(p)]
                row[f"{c}_gib_per_s_ls"] = rate * gib
                row[f"{c}_gib_ls"] = rate * gib * dur
        out["phases"][p] = row
    if ls:
        out["least_squares"] = {"n_equations": len(ls_rows),
                                "outside_run_gib_per_s": {c: ls[c][-1] * gib for c in ls},
                                "note": "non-negative least squares, constant rate per phase"}
        # bootstrap over runs (all equations of a drawn run go in together), 500 resamples
        rng = np.random.default_rng(20261116)
        by_run = {}
        for r in ls_rows:
            by_run.setdefault(r[2], []).append(r)
        ids = sorted(by_run)
        fc_i, wu_i = PHASES.index("first_call"), PHASES.index("warmup")
        d_fc = float(np.mean([x["dur"]["first_call"] for x in per_run]))
        d_wu = float(np.mean([x["dur"]["warmup"] for x in per_run]))
        boot_fc, boot_wu = [], []
        for _ in range(500):
            rows_b = [r for i in rng.choice(ids, size=len(ids), replace=True) for r in by_run[i]]
            A = np.array([r[0] for r in rows_b])
            x = _nnls(A, np.array([r[1]["dcomprs"] for r in rows_b]))
            boot_fc.append(x[fc_i] * gib * d_fc)
            boot_wu.append(x[wu_i] * gib * d_wu)
        out["least_squares"]["first_call_dcomprs_gib_ci95"] = [float(np.percentile(boot_fc, 2.5)), float(np.percentile(boot_fc, 97.5))]
        out["least_squares"]["warmup_dcomprs_gib_ci95"] = [float(np.percentile(boot_wu, 2.5)), float(np.percentile(boot_wu, 97.5))]
    tot = sum(out["phases"][p]["dcomprs_gib_mean_per_run"] for p in PHASES)
    out["dcomprs_gib_total_mean_per_run"] = tot
    out["dcomprs_share_in_warmup_and_first_call"] = (
        (out["phases"]["warmup"]["dcomprs_gib_mean_per_run"]
         + out["phases"]["first_call"]["dcomprs_gib_mean_per_run"]) / tot if tot > 0 else None)
    return out


def baseline_sensitivity(sweep, alt_files):
    """Recompute the fractions of a sweep against other keep=1.0 cells of the same machine and
    build family (the sweep's own keep=1.0 cell is one sample of a session-dependent quantity)."""
    out = []
    for f in alt_files:
        path = RES / f
        if not path.exists():
            continue
        b = cell_row(str(path), json.loads(path.read_text()), 1.0)
        rows = []
        for r in sweep["rows"]:
            if r["keep"] < 1:
                rows.append({"keep": r["keep"],
                             "fraction_ttft": frac(r["ttft_ms_mean"], b["ttft_ms_mean"],
                                                   r["n_prompt_tokens"], b["n_prompt_tokens"]),
                             "fraction_prefill": frac(r["prefill_ms_mean"], b["prefill_ms_mean"],
                                                      r["n_prompt_tokens"], b["n_prompt_tokens"])})
        out.append({"baseline_cell": f, "n_runs": b["n_runs"], "ttft_ms_mean": b["ttft_ms_mean"],
                    "prefill_ms_mean": b["prefill_ms_mean"], "encode_ms_mean": b["encode_ms_mean"],
                    "rows": rows})
    return out


def scaling_section(tag):
    hits = sorted(glob.glob(str(RES / f"*_{tag}.json")))
    if not hits:
        return None
    d = json.loads(Path(hits[0]).read_text())
    rows = sorted(d["rows"], key=lambda r: -r["n_prompt"])
    base = rows[0]
    for r in rows:
        r["speedup"] = base["prefill_ms_mean"] / r["prefill_ms_mean"]
        if r["n_prompt"] < base["n_prompt"]:
            r["fraction"] = frac(r["prefill_ms_mean"], base["prefill_ms_mean"], r["n_prompt"], base["n_prompt"])
    fit = ols([r["n_prompt"] for r in rows], [r["prefill_ms_mean"] for r in rows])
    fit["C_share_of_longest"] = fit["F_intercept_ms"] / base["prefill_ms_mean"]
    return {"tag": tag, "platform_tag": d.get("platform_tag"), "source": rel(hits[0]),
            "power": d.get("environment", {}).get("power"),
            "load_avg_start": d.get("environment", {}).get("load_avg_1_5_15_at_start"),
            "rows": [{k: v for k, v in r.items() if k != "prefill_ms_samples"} for r in rows], "fit": fit}


def threshold_section(tag):
    """Exploratory llama-bench runs around the 32-token BLAS threshold (NOTES.md, amendments 7 and 8).

    Reports the mean time per prompt length, the per-token cost below 32 tokens (least squares
    through the lengths below 32, when there are at least two) and the step from 31 to 32 and
    from 31 to 33 tokens, each compared with what that per-token cost predicts."""
    hits = sorted(glob.glob(str(RES / f"*_{tag}.json")))
    if not hits:
        return None
    d = json.loads(Path(hits[0]).read_text())
    rows = sorted(d["rows"], key=lambda r: r["n_prompt"])
    by_n = {r["n_prompt"]: r for r in rows}
    out = {"tag": tag, "platform_tag": d.get("platform_tag"), "source": rel(hits[0]),
           "power": d.get("environment", {}).get("power"),
           "load_avg_start": d.get("environment", {}).get("load_avg_1_5_15_at_start"),
           "rows": [{"n_prompt": r["n_prompt"], "prefill_ms_mean": r["prefill_ms_mean"],
                     "prefill_ms_std": r["prefill_ms_std"], "n_runs": len(r.get("prefill_ms_samples", [])),
                     "ms_per_token": r["prefill_ms_mean"] / r["n_prompt"]} for r in rows]}
    below = [r for r in rows if r["n_prompt"] < 32]
    if len(below) >= 2:
        out["fit_below_32"] = ols([r["n_prompt"] for r in below], [r["prefill_ms_mean"] for r in below])
    if 31 in by_n:
        per_tok = by_n[31]["prefill_ms_mean"] / 31
        out["ms_per_token_at_31"] = per_tok
        for n in (32, 33, 46):
            if n in by_n:
                out[f"step_31_to_{n}_ms"] = by_n[n]["prefill_ms_mean"] - by_n[31]["prefill_ms_mean"]
                out[f"excess_over_linear_at_{n}_ms"] = by_n[n]["prefill_ms_mean"] - per_tok * n
    return out


def warm_sweep(prefix, keeps, enc_alone=None):
    """enc_alone: {keep ratio: encoder ms measured alone}; then prefill is the server's prompt time
    minus that value instead of minus the encoder time the server logged (amendment 14)."""
    cells = {}
    for f in glob.glob(str(RES / f"*_{prefix}_keep*.json")):
        m = re.search(rf"_{re.escape(prefix)}_keep([0-9.]+)\.json$", f)
        if m and float(m.group(1)) in keeps:
            cells[float(m.group(1))] = (f, json.loads(Path(f).read_text()))
    if 1.0 not in cells or (enc_alone is not None and any(r not in enc_alone for r in cells)):
        return None
    rows = []
    for r in sorted(cells, reverse=True):
        f, d = cells[r]
        a = d["aggregate"]
        n = int(round(np.mean([x["prompt_n"] for x in d["runs"]])))
        if enc_alone is not None:
            a = dict(a)
            a["encode_ms_logged"] = a.get("encode_ms")
            a["encode_ms"] = {"mean": enc_alone[r]}
            a["prefill_ms"] = {"mean": a["prompt_ms"]["mean"] - enc_alone[r], "std": a["prompt_ms"]["std"]}
        rows.append({
            "encoder_time_source": "logged by the server" if enc_alone is None else "measured alone (amendment 14)",
            "encode_ms_logged_mean": (a.get("encode_ms_logged") or a.get("encode_ms") or {}).get("mean"),
            "keep": r, "K": d["config"]["k_image_tokens"], "prompt_n": n, "n_runs": len(d["runs"]),
            "cache_n_values": sorted({x.get("cache_n") for x in d["runs"]}, key=lambda v: (v is None, v)),
            "prompt_ms_mean": a["prompt_ms"]["mean"], "prompt_ms_std": a["prompt_ms"]["std"],
            "encode_ms_mean": a.get("encode_ms", {}).get("mean"),
            "prefill_ms_mean": a.get("prefill_ms", {}).get("mean"),
            "prefill_ms_std": a.get("prefill_ms", {}).get("std"),
            "decode_tok_per_s_mean": a["decode_tok_per_s"]["mean"],
            "identical_output": d["determinism"]["identical_output_across_timed_runs"],
            "power": d.get("environment", {}).get("power"),
            "load_avg_start": d.get("environment", {}).get("load_avg_1_5_15_at_start"),
            "source": rel(f),
        })
    base = rows[0]
    for row in rows:
        if row["keep"] < 1:
            row["speedup_prefill"] = base["prefill_ms_mean"] / row["prefill_ms_mean"]
            row["ceiling_fraction_prefill"] = frac(row["prefill_ms_mean"], base["prefill_ms_mean"],
                                                   row["prompt_n"], base["prompt_n"])
            row["speedup_prompt_ms"] = base["prompt_ms_mean"] / row["prompt_ms_mean"]
            row["ceiling_fraction_prompt_ms"] = frac(row["prompt_ms_mean"], base["prompt_ms_mean"],
                                                     row["prompt_n"], base["prompt_n"])
    fit = ols([r["prompt_n"] for r in rows], [r["prefill_ms_mean"] for r in rows])
    fit["C_share_of_unpruned"] = fit["F_intercept_ms"] / base["prefill_ms_mean"]
    return {"prefix": prefix, "platform_tag": cells[1.0][1].get("platform_tag"), "rows": rows,
            "fit_prefill_vs_tokens": fit}


# ---------------------------------------------------------------- accuracy
def load_textvqa(prefix, keep, limit=None):
    path = RES / "raw" / f"{prefix}_keep{keep:g}.preds.jsonl"
    if not path.exists():
        return None, None
    by_i = {}
    for line in path.read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            by_i[r["i"]] = r
    idx = sorted(by_i)
    if limit:
        idx = [i for i in idx if i < limit]
    if any("acc" not in by_i[i] for i in idx):
        raise SystemExit(f"{path}: failed samples present, refusing to score a partial cell")
    return path, {i: by_i[i]["acc"] for i in idx}


def paired_boot(d):
    """Same procedure as textvqa_paired_bootstrap.py: percentile bootstrap of the mean of the
    per-sample difference vector, numpy default_rng(seed), one draw of n indices per resample."""
    rng = np.random.default_rng(SEED)
    n = d.size
    boots = np.array([d[rng.integers(0, n, n)].mean() for _ in range(RESAMPLES)])
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return float(lo), float(hi)


def image_groups():
    """sample index -> image group id, from assets/phase1/textvqa1000_image_groups.json
    (several TextVQA questions share an image)."""
    p = REPO_ROOT / "assets/phase1/textvqa1000_image_groups.json"
    return json.loads(p.read_text())["group_of_sample"] if p.exists() else None


def cluster_boot(d, groups):
    """Percentile bootstrap of the mean difference, resampling IMAGES with all their samples."""
    rng = np.random.default_rng(SEED)
    g = np.asarray(groups)
    ids = np.unique(g)
    sums = np.array([d[g == i].sum() for i in ids])
    cnts = np.array([(g == i).sum() for i in ids])
    pick = rng.integers(0, ids.size, (RESAMPLES, ids.size))
    boots = sums[pick].sum(1) / cnts[pick].sum(1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return float(lo), float(hi), int(ids.size)


def textvqa_section(prefix, keeps, limit=None, expect_n=None):
    base_path, base = load_textvqa(prefix, 1.0, limit)
    if base is None:
        return None
    idx = sorted(base)
    if expect_n and len(idx) != expect_n:
        return {"prefix": prefix, "incomplete": f"keep=1.0 has {len(idx)} of {expect_n} samples"}
    b = np.array([base[i] for i in idx])
    groups = image_groups()
    rows, src = [], {"keep1": rel(base_path)}
    for keep in sorted([k for k in keeps if k != 1.0], reverse=True):
        path, s = load_textvqa(prefix, keep, limit)
        if s is None or sorted(s) != idx:
            rows.append({"keep": keep, "incomplete": True})
            continue
        src[f"keep{keep:g}"] = rel(path)
        v = np.array([s[i] for i in idx])
        d = v - b
        lo, hi = paired_boot(d)
        row_extra = {}
        if groups is not None:
            clo, chi, n_img = cluster_boot(d, [groups[i] for i in idx])
            row_extra = {"ci95_pp_image_clustered": [clo * 100, chi * 100],
                         "ci_image_clustered_excludes_zero": not (clo <= 0 <= chi), "n_images": n_img}
        rows.append({"keep": keep, "acc_mean": float(v.mean()), "mean_diff_pp": float(d.mean() * 100),
                     **row_extra,
                     "ci95_pp": [lo * 100, hi * 100], "ci_excludes_zero": not (lo <= 0 <= hi),
                     "wins": int((d > 0).sum()), "losses": int((d < 0).sum()), "ties": int((d == 0).sum()),
                     "paired_se_pp": float(d.std(ddof=1) / np.sqrt(d.size) * 100)})
    return {"prefix": prefix, "n_samples": len(idx), "limit": limit,
            "n_unique_images": (len({groups[i] for i in idx}) if groups is not None else None),
            "baseline_acc_mean": float(b.mean()),
            "baseline_per_sample_std": float(b.std()), "source_preds": src, "per_ratio": rows,
            "method": f"paired per-sample soft-VQA difference vs keep=1.0; percentile bootstrap, "
                      f"{RESAMPLES} resamples, seed {SEED}"}


def h3_accuracy_section(prefixes, keeps, limit):
    """prefixes: {quant: tag_prefix}; reference quant is Q4_K_M."""
    data = {}
    for q, pre in prefixes.items():
        per = {}
        for k in keeps:
            _, s = load_textvqa(pre, k, limit)
            if s is None or len(s) != limit:
                return {"incomplete": f"{pre} keep={k:g}: {0 if s is None else len(s)} of {limit}"}
            per[k] = np.array([s[i] for i in range(limit)])
        data[q] = per
    out = {"n_samples": limit, "reference": "Q4_K_M", "per_quant": {}, "interaction": []}
    for q, per in data.items():
        out["per_quant"][q] = {f"keep{k:g}": {"acc_mean": float(per[k].mean()),
                                               "delta_vs_keep1_pp": float((per[k] - per[1.0]).mean() * 100)}
                               for k in keeps}
    all_include_zero = True
    for q in data:
        if q == "Q4_K_M":
            continue
        for k in keeps:
            if k == 1.0:
                continue
            i_vec = (data[q][k] - data[q][1.0]) - (data["Q4_K_M"][k] - data["Q4_K_M"][1.0])
            lo, hi = paired_boot(i_vec)
            inc = lo <= 0 <= hi
            all_include_zero &= inc
            out["interaction"].append({"quant": q, "keep": k, "interaction_pp": float(i_vec.mean() * 100),
                                       "ci95_pp": [lo * 100, hi * 100], "ci_includes_zero": inc,
                                       "paired_se_pp": float(i_vec.std(ddof=1) / np.sqrt(i_vec.size) * 100)})
    out["decision_rule"] = "no detectable interaction if every CI includes 0 (E3, fixed before the runs)"
    out["verdict"] = "no detectable interaction at this n" if all_include_zero else "interaction detected"
    return out


def pope_metrics(tp, fp, fn, tn):
    n = tp + fp + fn + tn
    with np.errstate(divide="ignore", invalid="ignore"):
        return {"accuracy": (tp + tn) / n, "precision": tp / (tp + fp), "recall": tp / (tp + fn),
                "yes_rate": (tp + fp) / n, "f1": 2 * tp / (2 * tp + fp + fn)}


def pope_section(prefix, keeps, manifest, unique_pairs=False):
    """unique_pairs=True counts each (image, question) pair once (first occurrence in the
    predictions file); the default counts every row of the manifest as run."""
    man = {(m["id"], m["question_id"]): m for m in
           (json.loads(l) for l in Path(manifest).read_text().splitlines() if l.strip())}
    n_unique = len({(m["image_source"], m["question"]) for m in man.values()})
    images = sorted({m["image_source"] for m in man.values()})
    img_ix = {s: i for i, s in enumerate(images)}

    has_roles = all("role" in m for m in man.values())
    preds = {}

    def counts(keep, category=None):
        path = RES / "raw" / f"{prefix}_keep{keep:g}.preds.jsonl"
        if not path.exists():
            return None, None
        preds.setdefault(keep, {})
        c = np.zeros((len(images), 4))  # tp, fp, fn, tn per image
        seen = 0
        seen_pairs = set()
        for line in path.read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if "pred_yn" not in r:
                raise SystemExit(f"{path}: failed question present")
            m = man[(r["id"], r["question_id"])]
            if category and m["category"] != category:
                continue
            if unique_pairs:
                pair = (m["image_source"], m["question"])
                if pair in seen_pairs:
                    continue
                seen_pairs.add(pair)
            preds[keep][(r["id"], r["question_id"])] = r["pred_yn"]
            g, p = r["gold"] == "yes", r["pred_yn"] == "yes"
            c[img_ix[m["image_source"]], 0 if (g and p) else 1 if (p and not g) else 2 if (g and not p) else 3] += 1
            seen += 1
        if unique_pairs:
            return path, (c if (category is None and seen == n_unique) else None)
        return path, (c if seen == (len(man) if not category else sum(1 for m in man.values() if m["category"] == category)) else None)

    base_path, c1 = counts(1.0)
    if c1 is None:
        return None
    rng = np.random.default_rng(SEED)
    boot_ix = rng.integers(0, len(images), size=(RESAMPLES, len(images)))
    rows = []
    for keep in sorted(keeps, reverse=True):
        path, c = counts(keep)
        if c is None:
            rows.append({"keep": keep, "incomplete": True})
            continue
        m = pope_metrics(*c.sum(0))
        row = {"keep": keep, **{k: float(v) for k, v in m.items()}, "source": rel(path)}
        row.update({k: int(v) for k, v in zip(("tp", "fp", "fn", "tn"), c.sum(0))})
        per_cat = {}
        for cat in (() if unique_pairs else ("adversarial", "popular", "random")):
            _, cc = counts(keep, cat)
            if cc is not None:
                tp, fp, fn, tn = cc.sum(0)
                if has_roles:
                    # unique-pair manifest: positives are shared by all categories, so only the
                    # negatives are category-specific -> report the false-positive rate
                    negs = [m for m in man.values() if m["category"] == cat and m["role"] == "negative"]
                    fp_n = sum(1 for m in negs if preds[keep].get((m["id"], m["question_id"])) == "yes")
                    per_cat[cat] = {"n_negatives": len(negs), "false_positive_rate": fp_n / len(negs)}
                else:
                    per_cat[cat] = {k: float(v) for k, v in pope_metrics(tp, fp, fn, tn).items()}
        row["per_category"] = per_cat
        if keep != 1.0:
            br = pope_metrics(*[c[boot_ix].sum(1)[:, j] for j in range(4)])
            b1 = pope_metrics(*[c1[boot_ix].sum(1)[:, j] for j in range(4)])
            m1 = pope_metrics(*c1.sum(0))
            row["diff_vs_keep1"] = {}
            for k in ("accuracy", "precision", "recall", "yes_rate", "f1"):
                dvec = (br[k] - b1[k]) * 100
                dvec = dvec[np.isfinite(dvec)]
                lo, hi = np.percentile(dvec, [2.5, 97.5])
                row["diff_vs_keep1"][k] = {"diff_pp": float((m[k] - m1[k]) * 100),
                                           "ci95_pp": [float(lo), float(hi)],
                                           "ci_excludes_zero": not (lo <= 0 <= hi)}
        rows.append(row)
    return {"prefix": prefix, "manifest": rel(manifest), "n_questions": len(man),
            "counted": "each (image, question) pair once" if unique_pairs else "every manifest row as run",
            "n_counted": n_unique if unique_pairs else len(man),
            "n_unique_pairs": len({(m["image_source"], m["question"]) for m in man.values()}),
            "n_unique_positive_pairs": len({(m["image_source"], m["question"]) for m in man.values() if m["answer"] == "yes"}),
            "n_unique_images": len(images), "per_ratio": rows,
            "n_positive_counted": int(c1.sum(0)[0] + c1.sum(0)[2]), "n_negative_counted": int(c1.sum(0)[1] + c1.sum(0)[3]),
            "method": f"cluster bootstrap over images ({RESAMPLES} resamples, seed {SEED}): images are "
                      f"resampled with replacement together with all their questions; percentile CI "
                      f"of the paired difference to keep=1.0"}


# -------------------------------------------------------------------- main
def pct(x):
    return "-" if x is None else f"{100 * x:.1f}%"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--accuracy-backend", default="m5metal",
                    help="backend token used in the accuracy tag prefixes (p5_h3_textvqa_<b>_<q>, "
                         "p7_textvqa1000_<b>, p7_pope_<b>)")
    ap.add_argument("--out-dir", default=None,
                    help="write the JSON here instead of results/ (use for interim analyses of "
                         "partial data, e.g. scratch/analysis)")
    ap.add_argument("--no-write", action="store_true",
                    help="print the tables only; do not write a results file (for partial data)")
    args = ap.parse_args()
    b = args.accuracy_backend
    six = [1.0, 0.75, 0.5, 0.25, 0.1, 0.05]
    four = [1.0, 0.25, 0.1, 0.05]
    out = {"tag": "followup_analysis", "timestamp": datetime.datetime.now().strftime("%Y%m%d-%H%M%S"),
           "definitions": {
               "ttft": "prompt_eval_ms of llama-mtmd-cli: vision encoder + LLM prefill (load excluded)",
               "prefill": "prompt_eval_ms - encode_ms per run",
               "fraction": "(1 - T(r)/T(1)) / (1 - N(r)/N(1)), N = prompt tokens processed",
           },
           "skipped": []}

    # ---- cold latency
    cold = {}
    for name, prefix, need in [
            ("july_m4_cpu", "p2_sweep", 6), ("july_x86_cpu", "p2_sweep_x86", 6),
            ("july_p100_cuda", "p2_sweep_kaggle_gpu", 6),
            ("m5_cpu_Q4_K_M", "p5_h3_m5cpu_Q4_K_M", 6), ("m5_cpu_Q4_K_M_rep2", "p5_h3_m5cpu_Q4_K_M_rep2", 6),
            ("m5_cpu_Q8_0", "p5_h3_m5cpu_Q8_0", 6), ("m5_cpu_Q2_K", "p5_h3_m5cpu_Q2_K", 6),
            ("m5_metal_Q4_K_M", "p6_metal", 6), ("m5_cpu_Q4_K_M_t4", "p5_m5cpu_t4", 3),
            # quiet-session reruns (NOTES.md amendment 9)
            ("m5_cpu_Q4_K_M_rep3", "p5_h3_m5cpu_Q4_K_M_rep3", 6),
            ("m5_cpu_Q8_0_rep2", "p5_h3_m5cpu_Q8_0_rep2", 6), ("m5_cpu_Q2_K_rep2", "p5_h3_m5cpu_Q2_K_rep2", 6),
            # replication session with randomized cell order (NOTES.md amendment 11)
            ("m5_cpu_Q4_K_M_p11", "p11_m5cpu_Q4_K_M", 6), ("m5_metal_Q4_K_M_p11", "p11_metal", 6)]:
        s = cold_sweep(prefix, six)
        if s and len(s["rows"]) == need:
            cold[name] = s
        else:
            out["skipped"].append(f"cold_latency:{name} ({0 if not s else len(s['rows'])} of {need} cells)")
    # ---- NOTES.md amendment 14: the encoder timed alone. On Metal the encoder time logged in the
    #      pipeline contains part of the 5-token text chunk decoded just before it, so the Metal
    #      sweeps are also computed with prefill = TTFT - encoder time measured alone.
    enc_alone, ea = {}, {}
    for name, tag_ in (("m5_metal", "p15_encoder_alone_m5metal"), ("m5_cpu", "p15_encoder_alone_m5cpu")):
        hits = sorted(glob.glob(str(RES / f"*_{tag_}.json")))
        if hits:
            d_ = json.loads(Path(hits[0]).read_text())
            enc_alone[name] = {r["keep"]: r["encode_ms_mean"] for r in d_["rows"]}
            ea[name] = {"source": rel(hits[0]), "power": d_["environment"].get("power"),
                        "rows": [{k: r[k] for k in ("keep", "K", "n_runs", "encode_ms_mean", "encode_ms_std")}
                                 for r in d_["rows"]]}
    for name, logged_key, rule in (("m5_metal", "m5_metal_Q4_K_M_p11", "PE1"), ("m5_cpu", "m5_cpu_Q4_K_M_p11", "PE2")):
        if name in ea and logged_key in cold:
            logged = {r["keep"]: r["encode_ms_mean"] for r in cold[logged_key]["rows"]}
            cmp_ = [{"keep": k, "alone_ms": enc_alone[name][k], "logged_ms": logged[k],
                     "logged_minus_alone_ms": logged[k] - enc_alone[name][k],
                     "alone_over_logged": enc_alone[name][k] / logged[k]} for k in six if k in enc_alone[name]]
            ea[name]["vs_logged_fourth_session"] = cmp_
            if rule == "PE1":   # Metal: alone at least 40 ms below logged at every sweep ratio
                ea[name]["pe1_met"] = bool(all(c["logged_minus_alone_ms"] >= 40 for c in cmp_))
            else:               # CPU control: within 10% at every ratio
                ea[name]["pe2_met"] = bool(all(abs(c["alone_over_logged"] - 1) <= 0.10 for c in cmp_))
    # Amendment 14b: the first encode of a fresh process (what llama-mtmd-cli performs) and the later
    # encodes (what a warm server performs), five fresh processes per keep ratio. When this run exists,
    # fresh-process Metal cells use the first-encode time and warm-server cells the later-encode time.
    enc_first = {}
    for name, tag_ in (("m5_metal", "p16_encoder_alone_m5metal"), ("m5_cpu", "p16_encoder_alone_m5cpu")):
        hits = sorted(glob.glob(str(RES / f"*_{tag_}.json")))
        if not hits:
            continue
        d_ = json.loads(Path(hits[0]).read_text())
        enc_first[name] = {r["keep"]: r["first_encode_ms_mean"] for r in d_["rows"]}
        later = {r["keep"]: r["encode_ms_mean"] for r in d_["rows"]}
        e = {"source": rel(hits[0]), "power": d_["environment"].get("power"),
             "load_avg_start": d_["environment"].get("load_avg_1_5_15_at_start"),
             "rows": [{k: r[k] for k in ("keep", "K", "n_processes", "n_runs", "first_encode_ms_mean",
                                         "first_encode_ms_std", "encode_ms_mean", "encode_ms_std")}
                      for r in d_["rows"]]}
        logged_key = "m5_metal_Q4_K_M_p11" if name == "m5_metal" else "m5_cpu_Q4_K_M_p11"
        if logged_key in cold:
            logged = {r["keep"]: r["encode_ms_mean"] for r in cold[logged_key]["rows"]}
            e["vs_logged_fourth_session"] = [
                {"keep": k, "first_ms": enc_first[name][k], "later_ms": later[k], "logged_ms": logged[k],
                 "first_minus_later_ms": enc_first[name][k] - later[k],
                 "logged_minus_first_ms": logged[k] - enc_first[name][k],
                 "first_over_logged": enc_first[name][k] / logged[k]} for k in six if k in later]
        if name in enc_alone:   # agreement of the later encodes with amendment 14
            e["later_minus_amendment_14_ms"] = [{"keep": k, "diff_ms": later[k] - enc_alone[name][k]}
                                                for k in sorted(later, reverse=True) if k in enc_alone[name]]
        ea[name + "_first_encode"] = e
        if name == "m5_metal":
            enc_alone["m5_metal_warm"] = later
    if ea:
        out["encoder_alone"] = ea
    else:
        out["skipped"].append("encoder_alone")
    # encoder time used for fresh-process Metal cells / for warm-server Metal cells
    enc_metal_fresh = enc_first.get("m5_metal") or enc_alone.get("m5_metal")
    enc_metal_warm = enc_alone.get("m5_metal_warm") or enc_alone.get("m5_metal")
    if enc_metal_fresh:
        for name, prefix in (("m5_metal_Q4_K_M_p11_encalone", "p11_metal"), ("m5_metal_Q4_K_M_encalone", "p6_metal")):
            s = cold_sweep(prefix, six, enc_metal_fresh)
            if s and len(s["rows"]) == 6:
                s["encoder_time_used"] = ("first encode of a fresh process, measured alone (amendment 14b)"
                                          if "m5_metal" in enc_first else "later encodes, measured alone (amendment 14)")
                cold[name] = s
    # sensitivity of the correction: the fourth-session sweep with the later-encode time of the
    # first alone-run (amendment 14), which the first-encode time of amendment 14b replaced
    if "m5_metal" in enc_first and "m5_metal" in enc_alone:
        s = cold_sweep("p11_metal", six, enc_alone["m5_metal"])
        if s and len(s["rows"]) == 6:
            s["encoder_time_used"] = "later encodes of the first alone-run (amendment 14); sensitivity only"
            cold["m5_metal_Q4_K_M_p11_encalone_a14"] = s
    # runs of the fourth-session Metal sweep with extra time inside the logged encoder window:
    # a run counts as slow when its logged encoder time is more than 30 ms above the cell's minimum
    slow = []
    for hit in sorted(glob.glob(str(RES / "*_p11_metal_keep*.json"))):
        d_ = json.loads(Path(hit).read_text())
        enc_ = [r["encode_ms"] for r in d_["runs"]]
        ttft_ = [r["prompt_eval_ms"] for r in d_["runs"]]
        is_slow = [e_ - min(enc_) > 30 for e_ in enc_]
        fast_t = [t_ for t_, s_ in zip(ttft_, is_slow) if not s_]
        slow_t = [t_ for t_, s_ in zip(ttft_, is_slow) if s_]
        slow.append({"source": rel(hit), "keep": float(d_["tag"].rsplit("_keep", 1)[1]),
                     "n_runs": len(enc_), "n_slow_runs": int(sum(is_slow)),
                     "logged_encode_ms_runs": enc_, "ttft_ms_runs": ttft_,
                     "ttft_fast_runs_mean": float(np.mean(fast_t)),
                     "ttft_slow_minus_fast_ms": (float(np.mean(slow_t) - np.mean(fast_t)) if slow_t else None),
                     "encode_slow_minus_fast_ms": (float(np.mean([e_ for e_, s_ in zip(enc_, is_slow) if s_])
                                                         - np.mean([e_ for e_, s_ in zip(enc_, is_slow) if not s_]))
                                                   if slow_t else None)})
    if slow:
        slow.sort(key=lambda s_: -s_["keep"])
        out["m5_metal_p11_slow_runs_exploratory"] = slow
    # the same look at the first-session Metal sweep (referee round 9): runs whose logged encoder
    # time is more than 10 ms above the minimum of their cell
    spikes = []
    for hit in sorted(glob.glob(str(RES / "*_p6_metal_keep*.json"))):
        d_ = json.loads(Path(hit).read_text())
        enc_ = [r["encode_ms"] for r in d_["runs"]]
        sp_ = [e_ for e_ in enc_ if e_ - min(enc_) > 10]
        spikes.append({"source": rel(hit), "keep": float(d_["tag"].rsplit("_keep", 1)[1]), "n_runs": len(enc_),
                       "logged_encode_ms_runs": enc_, "cell_min_ms": min(enc_), "n_spike_runs": len(sp_),
                       "spike_values_ms": sp_})
    if spikes:
        spikes.sort(key=lambda s_: -s_["keep"])
        allsp = [v for s_ in spikes for v in s_["spike_values_ms"]]
        out["m5_metal_p6_logged_encoder_spikes_exploratory"] = {
            "rule": "logged encoder time more than 10 ms above the minimum of the cell",
            "cells": spikes, "n_runs_total": int(sum(s_["n_runs"] for s_ in spikes)),
            "n_spike_runs_total": len(allsp), "n_cells_with_spikes": int(sum(1 for s_ in spikes if s_["n_spike_runs"])),
            "spike_ms_range": [min(allsp), max(allsp)] if allsp else None,
            "cell_min_ms_range": [min(s_["cell_min_ms"] for s_ in spikes), max(s_["cell_min_ms"] for s_ in spikes)]}
    out["cold_latency"] = cold

    # ---- image batch on CPU builds. llama-mtmd-cli decodes the K image tokens as one batch and the
    #      text in separate batches; ggml's BLAS backend takes a matrix product only when the batch
    #      has >= 32 tokens. image_decode_ms is a valid timer on CPU builds (not on CUDA/Metal).
    ib = {}
    for name, s_ in cold.items():
        if "metal" in name or "cuda" in name or "p100" in name:
            continue
        rows_ = [{"keep": r["keep"], "K": r["K"], "image_batch_ms": r["image_decode_ms_mean"],
                  "image_batch_ms_per_token": r["image_decode_ms_mean"] / r["K"],
                  "text_and_other_ms": r["text_and_other_ms_mean"],
                  "text_and_other_ms_per_text_token": r["text_and_other_ms_mean"] / (r["n_prompt_tokens"] - r["K"])}
                 for r in s_["rows"]]
        big = [r for r in rows_ if r["K"] >= 32]
        ib[name] = {"rows": rows_}
        if len(big) >= 3:
            ib[name]["fit_image_batch_K_ge_32"] = ols([r["K"] for r in big], [r["image_batch_ms"] for r in big])
    out["image_batch_cpu"] = ib
    nb = cold_cells_plain("p9d_noblas_m5cpu_Q2_K", [0.1, 0.05])
    if nb:
        out["noblas_multimodal_Q2_K"] = nb
    else:
        out["skipped"].append("noblas_multimodal_Q2_K")

    # ---- first decode call of each fresh process, read from the raw run logs (CPU builds only: on
    #      Metal/CUDA a decode call returns before the work is done). Exploratory; NOTES.md,
    #      "Observation from the existing logs: the first decode call", and amendment 10.
    fc = {}
    for name, prefix, keeps_ in [
            ("july_m4_cpu", "p2_sweep", six), ("july_m4_cpu_extension", "p2_sweep", [0.03, 0.02, 0.015, 0.01]),
            ("july_x86_cpu", "p2_sweep_x86", six),
            ("m5_cpu_Q4_K_M", "p5_h3_m5cpu_Q4_K_M", six), ("m5_cpu_Q4_K_M_rep2", "p5_h3_m5cpu_Q4_K_M_rep2", six),
            ("m5_cpu_Q4_K_M_rep3", "p5_h3_m5cpu_Q4_K_M_rep3", six),
            ("m5_cpu_Q8_0", "p5_h3_m5cpu_Q8_0", six), ("m5_cpu_Q8_0_rep2", "p5_h3_m5cpu_Q8_0_rep2", six),
            ("m5_cpu_Q2_K", "p5_h3_m5cpu_Q2_K", six), ("m5_cpu_Q2_K_rep2", "p5_h3_m5cpu_Q2_K_rep2", six),
            ("m5_cpu_Q4_K_M_t4", "p5_m5cpu_t4", six),
            # amendment 10: default vs --no-repack in one session
            ("p10_repack_noblas_Q4_K_M", "p10_repack_noblas_m5cpu_Q4_K_M", six),
            ("p10_norepack_noblas_Q4_K_M", "p10_norepack_noblas_m5cpu_Q4_K_M", six),
            ("p10_repack_noblas_Q8_0", "p10_repack_noblas_m5cpu_Q8_0", six),
            ("p10_norepack_noblas_Q8_0", "p10_norepack_noblas_m5cpu_Q8_0", six),
            ("p10_norepack_blas_Q4_K_M", "p10_norepack_blas_m5cpu_Q4_K_M", six),
            ("p10r2_repack_noblas_Q4_K_M", "p10r2_repack_noblas_m5cpu_Q4_K_M", six),
            ("p10r2_norepack_noblas_Q4_K_M", "p10r2_norepack_noblas_m5cpu_Q4_K_M", six),
            ("p11_m5cpu_Q4_K_M", "p11_m5cpu_Q4_K_M", six),
            ("p9d_noblas_Q2_K", "p9d_noblas_m5cpu_Q2_K", six)]:
        s = first_call_section(prefix, keeps_)
        if s:
            fc[name] = s
    if fc:
        out["first_decode_call"] = {
            "definition": "first_call_ms: gap between the last tokenizer log line and the line 'encoding mtmd "
                          "batch (done = 1, total = 3)', i.e. the decode of the 5-token first text chunk. "
                          "second_text_ms: prompt_eval_ms - encode_ms - image_decode_ms - first_call_ms (12 tokens). "
                          "first_call_excess_ms: first_call_ms - 5 * second_text_ms / 12. major_faults / "
                          "minor_faults / peak_footprint: '/usr/bin/time -l' of the same process (macOS only). "
                          "warmup_ms: gap between llama.cpp's 'warming up the model' line and the next log line "
                          "of the CLI (the load-time warm-up decode plus sampler and template set-up). "
                          "graph_splits_values: 'sched_reserve: graph splits = N' (1 = whole graph on the CPU backend). "
                          "repack_mib / mapped_mib: llama.cpp's 'CPU_REPACK' / 'CPU_Mapped model buffer size'.",
            **fc}
    p10 = {}
    for name, prefix in [("repack_noblas_Q4_K_M", "p10_repack_noblas_m5cpu_Q4_K_M"),
                         ("norepack_noblas_Q4_K_M", "p10_norepack_noblas_m5cpu_Q4_K_M"),
                         ("repack_noblas_Q8_0", "p10_repack_noblas_m5cpu_Q8_0"),
                         ("norepack_noblas_Q8_0", "p10_norepack_noblas_m5cpu_Q8_0"),
                         ("norepack_blas_Q4_K_M", "p10_norepack_blas_m5cpu_Q4_K_M"),
                         ("repack_noblas_Q4_K_M_round2", "p10r2_repack_noblas_m5cpu_Q4_K_M"),
                         ("norepack_noblas_Q4_K_M_round2", "p10r2_norepack_noblas_m5cpu_Q4_K_M")]:
        s = cold_sweep(prefix, [1.0, 0.25, 0.05])
        if s and len(s["rows"]) == 2 and "Q8_0" in name:
            p10[name] = s          # two cells (keep 1.0 and 0.05): no fit is evaluated for Q8_0
        elif s and len(s["rows"]) == 3:
            # image batch: the line through K = 144 and K = 576 (both above the 32-token BLAS threshold)
            by = {r["keep"]: r for r in s["rows"]}
            a_ = (by[1.0]["image_decode_ms_mean"] - by[0.25]["image_decode_ms_mean"]) / (576 - 144)
            s["image_batch_line_K144_K576"] = {"c_ms_per_token": float(a_),
                                               "F_intercept_ms": float(by[1.0]["image_decode_ms_mean"] - a_ * 576)}
            s["image_batch_ms_per_token"] = {str(r["keep"]): r["image_decode_ms_mean"] / r["K"] for r in s["rows"]}
            p10[name] = s
    if p10:
        out["repack_test_p10"] = p10
        vm_files = sorted(glob.glob(str(RES / "*_vm_stat_1s.txt")))
        if vm_files:
            samples = sorted((x for f in vm_files for x in load_vm_stat_samples(f)), key=lambda x: x[0])
            vm = {}
            for name, s in p10.items():
                v = vm_stat_for_sweep(s["prefix"], samples, [1.0, 0.25, 0.05])
                if v:
                    vm[name] = v
            ph = {}
            for name, prefix, kk in ([(n, s["prefix"], [1.0, 0.25, 0.05]) for n, s in p10.items()]
                                     + [("m5_cpu_Q4_K_M_p11", "p11_m5cpu_Q4_K_M", six)]):
                v = vm_phase_for_sweep(prefix, samples, kk)
                if v:
                    ph[name] = v
            if ph:
                out["first_call_vm_stat_phases_exploratory"] = {
                    "files": [rel(f) for f in vm_files],
                    "note": "not planned in advance. System-wide vm_stat counters split over the phases of "
                            "each run by overlap in time; see vm_phase_for_sweep().",
                    **ph}
            out["repack_test_p10_vm_stat"] = {
                "file": rel(vm_files[-1]), "files": [rel(f) for f in vm_files], "n_samples": len(samples),
                "note": "system-wide counters of `vm_stat 1` (pages of 16 KiB per second), summed over each timed "
                        "process's lifetime; not per-process values. dcomprs = pages decompressed, comprs = pages "
                        "compressed, pageins = pages read from files, swapins/swapouts = pages moved from/to swap.",
                **vm}
    else:
        out["skipped"].append("repack_test_p10")

    # July sub-5% extension cells: machine-state indicators only (load time, RSS, text residual)
    ext = {}
    for name, prefix in [("july_m4_cpu", "p2_sweep"), ("july_p100_cuda", "p2_sweep_kaggle_gpu")]:
        s = cold_sweep(prefix, six + [0.03, 0.02, 0.015, 0.01])
        if s and len(s["rows"]) == 10:
            ext[name] = [{k: r[k] for k in ("keep", "K", "timestamp", "ttft_ms_mean", "ttft_ms_std",
                                             "prefill_ms_mean", "prefill_ms_std", "encode_ms_mean",
                                             "image_decode_ms_mean", "text_and_other_ms_mean",
                                             "load_ms_mean", "max_rss_mib_mean")} for r in s["rows"]]
    out["july_extension_cells_machine_state"] = ext

    if "july_m4_cpu" in cold:
        out["july_m4_baseline_sensitivity"] = baseline_sensitivity(cold["july_m4_cpu"], [
            "20260717-235645_g2_baseline_fixed_cooled.json",
            "20260718-024601_gate1_timing_build_both_pristine.json",
            "20260718-024934_gate1_timing_build_prune_keep1.json"])

    # ---- warm latency (E7) and llama-bench scaling (E8)
    warm = {}
    for name, prefix in [("m5_cpu_Q4_K_M", "p6_warm_m5cpu"), ("m5_metal_Q4_K_M", "p6_warm_m5metal"),
                         ("m5_cpu_Q4_K_M_p11", "p11_warm_m5cpu"), ("m5_metal_Q4_K_M_p11", "p11_warm_m5metal")]:
        s = warm_sweep(prefix, six)
        if s and len(s["rows"]) == 6:
            warm[name] = s
        else:
            out["skipped"].append(f"warm_latency:{name}")
    if enc_metal_warm:
        for name, prefix in (("m5_metal_Q4_K_M_p11_encalone", "p11_warm_m5metal"),
                             ("m5_metal_Q4_K_M_encalone", "p6_warm_m5metal")):
            s = warm_sweep(prefix, six, enc_metal_warm)
            if s and len(s["rows"]) == 6:
                warm[name] = s
    out["warm_latency"] = warm
    scaling = {}
    for name, tag in [("m5_cpu_Q4_K_M", "p8_scaling_m5cpu"), ("m5_metal_Q4_K_M", "p8_scaling_m5metal"),
                      ("m5_cpu_Q8_0", "p8_scaling_m5cpu_Q8_0"), ("m5_cpu_Q2_K", "p8_scaling_m5cpu_Q2_K"),
                      ("m5_cpu_Q4_K_M_p11", "p11_scaling_m5cpu"), ("m5_metal_Q4_K_M_p11", "p11_scaling_m5metal")]:
        s = scaling_section(tag)
        if s:
            scaling[name] = s
        else:
            out["skipped"].append(f"scaling:{name}")
    out["llama_bench_scaling"] = scaling
    thr = {}
    for q in ("Q2_K", "Q4_K_M", "Q8_0"):
        for name, tag in [(f"blas_{q}", f"p9b_blas_threshold_m5cpu_{q}"), (f"noblas_{q}", f"p9c_noblas_m5cpu_{q}")]:
            t = threshold_section(tag)
            if t:
                thr[name] = t
    if thr:
        for q in ("Q2_K", "Q4_K_M", "Q8_0"):
            e8 = scaling.get(f"m5_cpu_{q}" if q != "Q4_K_M" else "m5_cpu_Q4_K_M")
            nb = thr.get(f"noblas_{q}")
            if e8 and nb:
                e8_by = {r["n_prompt"]: r["prefill_ms_mean"] for r in e8["rows"]}
                nb_by = {r["n_prompt"]: r["prefill_ms_mean"] for r in nb["rows"]}
                nb["noblas_over_blas_e8"] = {str(n): nb_by[n] / e8_by[n] for n in (46, 161, 593)
                                             if n in e8_by and n in nb_by}
        out["blas_threshold_exploratory"] = thr

    # ---- cost of a decode call (exploratory; NOTES.md amendment 11): llama-bench with one call at
    #      small prompt lengths, and 593 tokens split into several calls by the batch size
    dc = {}
    for name in ("m5metal", "m5cpu"):
        entry = {}
        hits = sorted(glob.glob(str(RES / f"*_p11_small_{name}.json")))
        if hits:
            d_ = json.loads(Path(hits[0]).read_text())
            entry["single_call"] = {"source": rel(hits[0]), "rows": [
                {"n_prompt": r["n_prompt"], "prefill_ms_mean": r["prefill_ms_mean"], "prefill_ms_std": r["prefill_ms_std"]}
                for r in sorted(d_["rows"], key=lambda r: r["n_prompt"])]}
        split = []
        for f_ in sorted(glob.glob(str(RES / f"*_p11_split_{name}_b*.json"))):
            d_ = json.loads(Path(f_).read_text())
            nb = d_["config"]["batch"]
            for r in d_["rows"]:
                split.append({"n_prompt": r["n_prompt"], "n_batch": nb, "decode_calls": -(-r["n_prompt"] // nb),
                              "prefill_ms_mean": r["prefill_ms_mean"], "prefill_ms_std": r["prefill_ms_std"],
                              "source": rel(f_)})
        if split:
            split.sort(key=lambda r: r["decode_calls"])
            entry["split_593"] = {"rows": split}
            if len(split) >= 3:
                fit = ols([r["decode_calls"] for r in split], [r["prefill_ms_mean"] for r in split])
                entry["split_593"]["fit_time_vs_calls"] = {
                    "ms_per_extra_call": fit["c_ms_per_token"], "ms_per_extra_call_se": fit.get("c_se_ms_per_token"),
                    "ms_at_zero_calls": fit["F_intercept_ms"], "r2": fit["r2"]}
        wkey = "m5_metal_Q4_K_M_p11" if name == "m5metal" else "m5_cpu_Q4_K_M_p11"
        if "single_call" in entry and wkey in warm:
            t = {r["n_prompt"]: r["prefill_ms_mean"] for r in entry["single_call"]["rows"]}
            wrows = {r["keep"]: r for r in warm[wkey]["rows"]}
            pred = []
            for keep, k_img in ((0.05, 29), (0.1, 58)):
                if all(n in t for n in (N_FIRST_TEXT, k_img, N_SECOND_TEXT)) and keep in wrows:
                    s3 = t[N_FIRST_TEXT] + t[k_img] + t[N_SECOND_TEXT]
                    pred.append({"keep": keep, "K": k_img, "sum_of_three_single_calls_ms": s3,
                                 "single_call_of_all_tokens_ms": t.get(k_img + 17),
                                 "warm_server_prefill_ms": wrows[keep]["prefill_ms_mean"],
                                 "ratio_sum_over_warm": s3 / wrows[keep]["prefill_ms_mean"]})
                    wk2 = wkey + "_encalone"
                    if wk2 in warm:   # amendment 14: prefill from the encoder time measured alone
                        w2 = {r["keep"]: r for r in warm[wk2]["rows"]}[keep]["prefill_ms_mean"]
                        pred[-1]["warm_server_prefill_enc_alone_ms"] = w2
                        pred[-1]["ratio_sum_over_warm_enc_alone"] = s3 / w2
            if pred:
                entry["three_calls_vs_warm_server"] = pred
        if entry:
            dc[name] = entry
    if dc:
        out["decode_call_cost_exploratory"] = dc
    else:
        out["skipped"].append("decode_call_cost_exploratory")

    # ---- NOTES.md amendment 12 (exploratory): shape of the Metal curve at small batches.
    #      C1: llama-bench, one decode call of N tokens. C2: fresh processes at finer keep ratios.
    #      Predictions PD1-PD3 were written into NOTES.md before the runs.
    fine = {}
    hits = sorted(glob.glob(str(RES / "*_p13_fine_m5metal.json")))
    if hits:
        d_ = json.loads(Path(hits[0]).read_text())
        rows = sorted(({"n_prompt": r["n_prompt"], "prefill_ms_mean": r["prefill_ms_mean"],
                        "prefill_ms_std": r["prefill_ms_std"]} for r in d_["rows"]), key=lambda r: r["n_prompt"])
        t = {r["n_prompt"]: r["prefill_ms_mean"] for r in rows}
        e = {"source": rel(hits[0]), "power": d_.get("environment", {}).get("power"),
             "delay_s_between_tests": d_.get("config", {}).get("delay_s_between_tests"), "rows": rows}
        ns = sorted(t)
        e["steps"] = [{"from": a, "to": b, "delta_ms": t[b] - t[a], "ms_per_added_token": (t[b] - t[a]) / (b - a)}
                      for a, b in zip(ns[:-1], ns[1:])]
        if 8 in t and 9 in t:
            e["pd1_step_8_to_9_ms"] = t[9] - t[8]
            e["pd1_met"] = bool(t[9] - t[8] >= 30)
        floor = [t[n] for n in ns if 9 <= n <= 120]
        if floor:
            e["pd2_range_9_to_120_ms"] = [min(floor), max(floor)]
            e["pd2_met"] = bool(min(floor) >= 150 and max(floor) <= 200)
        if 120 in t and 144 in t:
            inner = [x for x in e["steps"] if x["from"] >= 120 and x["to"] <= 144]
            big = max(inner, key=lambda x: x["delta_ms"])
            e["pd3_rise_120_to_144_ms"] = t[144] - t[120]
            e["pd3_largest_single_step"] = big
            e["pd3_met"] = bool(big["delta_ms"] > 80)
        # the same N in the session of amendment 11 (30 s between tests there)
        prev = {}
        for tag_ in ("p11_small_m5metal", "p11_scaling_m5metal"):
            for f_ in sorted(glob.glob(str(RES / f"*_{tag_}.json"))):
                for r in json.loads(Path(f_).read_text())["rows"]:
                    prev[r["n_prompt"]] = r["prefill_ms_mean"]
        e["anchors_vs_amendment_11"] = [{"n_prompt": n, "this_ms": t[n], "amendment_11_ms": prev[n],
                                         "ratio": t[n] / prev[n]} for n in ns if n in prev]
        fine["llama_bench_single_call"] = e
    fine_keeps = [0.45, 0.3, 0.25, 0.225, 0.22, 0.2, 0.15, 0.05, 0.03, 0.016, 0.014]
    cells = load_cells("p13_metal", fine_keeps)
    if cells:
        rows = []
        for k in sorted(cells, reverse=True):
            f_, d_ = cells[k]
            r = cell_row(f_, d_, k)
            rows.append({x: r[x] for x in ("keep", "K", "n_prompt_tokens", "n_runs", "ttft_ms_mean", "ttft_ms_std",
                                           "encode_ms_mean", "prefill_ms_mean", "prefill_ms_std", "power",
                                           "timestamp", "source")})
        if enc_metal_fresh:
            for r in rows:
                if r["keep"] in enc_metal_fresh:
                    r["encode_alone_ms"] = enc_metal_fresh[r["keep"]]
                    r["prefill_enc_alone_ms_mean"] = r["ttft_ms_mean"] - r["encode_alone_ms"]
        tk = {r["K"]: r["prefill_ms_mean"] for r in rows}
        e = {"prefix": "p13_metal", "rows": rows, "complete": len(cells) == len(fine_keeps)}
        if all("prefill_enc_alone_ms_mean" in r for r in rows):
            tke = {r["K"]: r["prefill_enc_alone_ms_mean"] for r in rows}
            e["enc_alone"] = {"step_K8_to_K9_ms": tke[9] - tke[8] if 8 in tke and 9 in tke else None,
                              "band_K17_to_K115_ms": [min(tke[k_] for k_ in (17, 29, 86, 115)),
                                                      max(tke[k_] for k_ in (17, 29, 86, 115))]
                              if all(k_ in tke for k_ in (17, 29, 86, 115)) else None,
                              "step_K127_to_K130_ms": tke[130] - tke[127] if 127 in tke and 130 in tke else None}
        if 8 in tk and 9 in tk:
            e["pd1_step_K8_to_K9_ms"] = tk[9] - tk[8]
            e["pd1_met"] = bool(tk[9] - tk[8] >= 30)
        band = [tk[k_] for k_ in (17, 29, 86, 115) if k_ in tk]
        if len(band) == 4:
            e["pd2_band_K17_to_K115_ms"] = [min(band), max(band)]
            e["pd2_met"] = bool(max(band) - min(band) <= 40)
        m11 = cold.get("m5_metal_Q4_K_M_p11")
        if m11:
            prev = {r["K"]: r["prefill_ms_mean"] for r in m11["rows"]}
            e["anchors_vs_amendment_11"] = [{"K": k_, "this_ms": tk[k_], "amendment_11_ms": prev[k_],
                                             "ratio": tk[k_] / prev[k_]} for k_ in sorted(tk) if k_ in prev]
            # the same cells on time to first token, which needs no encoder time
            prev_t = {r["K"]: r["ttft_ms_mean"] for r in m11["rows"]}
            this_t = {r["K"]: r["ttft_ms_mean"] for r in e["rows"]}
            e["ttft_anchors_vs_amendment_11"] = [{"K": k_, "this_ms": this_t[k_], "amendment_11_ms": prev_t[k_],
                                                  "ratio": this_t[k_] / prev_t[k_]}
                                                 for k_ in sorted(this_t) if k_ in prev_t]
        fine["fresh_process"] = e
    if fine:
        out["metal_small_batches_exploratory"] = fine
    else:
        out["skipped"].append("metal_small_batches_exploratory")

    # ---- what the raw logs of the two GPU backends show about calls that return early (referee
    #      round 6): the 5-token text call before the encoder, and the timer around the image batch,
    #      next to prefill of the same cell (TTFT minus logged encoder time, itself a lower bound)
    ga = {}
    for name, prefix in (("july_p100_cuda", "p2_sweep_kaggle_gpu"), ("m5_metal_p11", "p11_metal")):
        s_ = first_call_section(prefix, six)
        if not s_:
            continue
        # from the last tokenizer line, per run (see first_call_from_tokenizer_ms)
        ft = [first_call_from_tokenizer_ms(lg) for lg in sorted(glob.glob(str(RES / "raw" / f"*_{prefix}_keep*" / "run*.log")))
              if any(f"_keep{k:g}/" in lg.replace("\\", "/") for k in six)]
        ft = [v for v in ft if v is not None]
        e = {"prefix": prefix, "n_runs_total": s_["n_runs_total"],
             "first_text_call_ms_run_range": [min(ft), max(ft)] if ft else None,
             "first_text_call_n_logs": len(ft),
             "from_previous_log_line_ms_run_range": s_["first_call_ms_run_range"],
             "definition": "last tokenizer line (add_text) -> 'encoding mtmd batch'; the second range is from the "
                           "previous timestamped log line, which on Metal is a kernel-compile line inside the call"}
        hit = sorted(glob.glob(str(RES / f"*_{prefix}_keep1.json")))
        if hit:
            d_ = json.loads(Path(hit[0]).read_text())
            img = [r["image_decode_ms"] for r in d_["runs"] if r.get("image_decode_ms") is not None]
            if img:
                e["keep1_image_decode_timer_ms_mean"] = float(np.mean(img))
            e["keep1_prefill_logged_ms_mean"] = float(np.mean([r["prompt_eval_ms"] - r["encode_ms"] for r in d_["runs"]]))
            e["keep1_source"] = rel(hit[0])
        # the timer around the image batch at every keep ratio (extension cells included): on these
        # backends it measures the time until the call returns, not the work
        by_keep = []
        for hit_ in sorted(glob.glob(str(RES / f"*_{prefix}_keep*.json"))):
            dk = json.loads(Path(hit_).read_text())
            img_ = [r["image_decode_ms"] for r in dk["runs"] if r.get("image_decode_ms") is not None]
            if img_:
                by_keep.append({"keep": float(dk["tag"].rsplit("_keep", 1)[1]), "source": rel(hit_),
                                "image_decode_timer_ms_mean": float(np.mean(img_))})
        if by_keep:
            e["image_decode_timer_by_keep"] = sorted(by_keep, key=lambda r: -r["keep"])
        ga[name] = e
    if ga:
        out["gpu_early_return_evidence"] = ga

    # ---- the two GPU sweeps without the assumption that the excess of the logged encoder time is the
    #      same in every cell: each cell's true prefill lies between TTFT minus the logged time and TTFT,
    #      so the fitted share and the speedup at keep 0.05 are evaluated at all 2^6 corners of that box
    #      (both are ratios of linear functions of the cell values, so their extremes are at corners)
    free = {}
    for name in ("july_p100_cuda", "m5_metal_Q4_K_M_p11"):
        s_ = cold.get(name)
        if not s_:
            continue
        rows_ = sorted(s_["rows"], key=lambda r: -r["keep"])
        n_tok = [r["n_prompt_tokens"] for r in rows_]
        lo_ = [r["ttft_ms_mean"] - r.get("encode_ms_logged_mean", r["encode_ms_mean"]) for r in rows_]
        hi_ = [r["ttft_ms_mean"] for r in rows_]
        shares, speeds = [], []
        for mask in range(2 ** len(rows_)):
            y = [hi_[i] if (mask >> i) & 1 else lo_[i] for i in range(len(rows_))]
            f_ = ols(n_tok, y)
            shares.append(f_["F_intercept_ms"] / y[0])
            speeds.append(y[0] / y[-1])
        free[name] = {"n_corners": 2 ** len(rows_), "share_min": min(shares), "share_max": max(shares),
                      "speedup_keep005_min": min(speeds), "speedup_keep005_max": max(speeds),
                      "note": "prefill of each cell anywhere between TTFT minus the logged encoder time and TTFT"}
    if free:
        out["gpu_share_range_free_excess"] = free
    # the fourth-session Metal sweep without its slow runs (see m5_metal_p11_slow_runs_exploratory)
    if "m5_metal" in enc_first and slow:
        rows_ = []
        for s_ in slow:
            k_ = s_["keep"]
            fast = [t_ for t_, e_ in zip(s_["ttft_ms_runs"], s_["logged_encode_ms_runs"])
                    if e_ - min(s_["logged_encode_ms_runs"]) <= 30]
            src_row = next(r for r in cold["m5_metal_Q4_K_M_p11_encalone"]["rows"] if r["keep"] == k_)
            rows_.append({"keep": k_, "K": src_row["K"], "n_prompt_tokens": src_row["n_prompt_tokens"],
                          "n_runs_used": len(fast), "ttft_ms_mean": float(np.mean(fast)),
                          "prefill_ms_mean": float(np.mean(fast)) - enc_first["m5_metal"][k_]})
        rows_.sort(key=lambda r: -r["keep"])
        f_ = ols([r["n_prompt_tokens"] for r in rows_], [r["prefill_ms_mean"] for r in rows_])
        base_ = rows_[0]
        for r in rows_[1:]:
            r["fraction_prefill"] = (1 - r["prefill_ms_mean"] / base_["prefill_ms_mean"]) / (1 - r["n_prompt_tokens"] / base_["n_prompt_tokens"])
            r["fraction_ttft"] = (1 - r["ttft_ms_mean"] / base_["ttft_ms_mean"]) / (1 - r["n_prompt_tokens"] / base_["n_prompt_tokens"])
        out["m5_metal_p11_without_slow_runs_exploratory"] = {
            "rows": rows_, "F_intercept_ms": f_["F_intercept_ms"], "c_ms_per_token": f_["c_ms_per_token"],
            "C_share_of_unpruned": f_["F_intercept_ms"] / base_["prefill_ms_mean"],
            "C_share_ci95": [v / base_["prefill_ms_mean"] for v in f_["F_intercept_ci95_ms"]],
            "speedup_prefill_keep005": base_["prefill_ms_mean"] / rows_[-1]["prefill_ms_mean"],
            "n_runs_dropped": int(sum(s_["n_slow_runs"] for s_ in slow)),
            "note": "sensitivity only; the paper's tables use all runs"}

    # ---- the sum of three single llama-bench calls against FRESH-PROCESS Metal cells (referee round 6;
    #      the comparison above uses the warm server only). Prefill is TTFT minus the first-encode time
    #      measured alone. "implied_encoder_ms" = TTFT minus the sum: the time the encoder would have had
    #      inside the pipeline if the sum of single calls were the true prefill.
    dm = dc.get("m5metal", {})
    mcold = cold.get("m5_metal_Q4_K_M_p11_encalone")
    if "single_call" in dm and mcold and "m5_metal" in enc_first:
        t3 = {r["n_prompt"]: r["prefill_ms_mean"] for r in dm["single_call"]["rows"]}
        cells = [("fourth-session sweep", r) for r in mcold["rows"] if r["keep"] in (0.05, 0.1)]
        cells += [("re-measured cell of the staircase run (amendment 12)", r)
                  for r in fine.get("fresh_process", {}).get("rows", []) if r["K"] == 29
                  and r.get("prefill_enc_alone_ms_mean") is not None]
        pred = []
        for label, r in cells:
            k_img = r["K"]
            if not all(n in t3 for n in (N_FIRST_TEXT, k_img, N_SECOND_TEXT)):
                continue
            s3 = t3[N_FIRST_TEXT] + t3[k_img] + t3[N_SECOND_TEXT]
            pre = r.get("prefill_enc_alone_ms_mean", r["prefill_ms_mean"])
            pred.append({"cell": label, "keep": r["keep"], "K": k_img, "sum_of_three_single_calls_ms": s3,
                         "fresh_prefill_enc_alone_ms": pre, "ttft_ms": r["ttft_ms_mean"],
                         "sum_minus_fresh_ms": s3 - pre, "ratio_sum_over_fresh": s3 / pre,
                         "implied_encoder_ms": r["ttft_ms_mean"] - s3,
                         "encoder_alone_first_ms": enc_first["m5_metal"].get(r["keep"])})
        if pred:
            dm["three_calls_vs_fresh_process"] = sorted(pred, key=lambda x: (x["K"], x["cell"]))

    # ---- NOTES.md amendment 13: context size (key-value cache allocation) and the first decode call.
    #      Same build, weights and prompt; only -c changes. Predictions PM1-PM3 written before the runs.
    ctx = {}
    vm_files = sorted(glob.glob(str(RES / "*_vm_stat_1s.txt")))
    vm_samples = sorted((x for f in vm_files for x in load_vm_stat_samples(f)), key=lambda x: x[0]) if vm_files else []
    for rnd, pre in (("round1", "p14"), ("round2", "p14r2")):
        cells = {}
        for label, kv_mib in (("default", 2048), ("2048", 1024), ("1024", 512)):
            prefix = f"{pre}_ctx{label}_m5cpu_Q4_K_M"
            fc = first_call_section(prefix, [0.05])
            if not fc:
                continue
            r = fc["rows"][0]
            c = {"prefix": prefix, "context_tokens": 4096 if label == "default" else int(label),
                 "kv_cache_mib": kv_mib, "n_runs": r["n_runs"], "timestamp": r["timestamp"],
                 **{k: r[k] for k in ("first_call_ms_mean", "first_call_ms_std", "first_call_excess_ms_mean",
                                      "second_text_ms_mean", "warmup_ms_mean", "major_faults_mean",
                                      "peak_footprint_mib_mean") if k in r},
                 "first_call_ms_run_range": fc["first_call_ms_run_range"]}
            cell = load_cells(prefix, [0.05]).get(0.05)
            if cell:
                cr = cell_row(cell[0], cell[1], 0.05)
                c.update({"prefill_ms_mean": cr["prefill_ms_mean"], "prefill_ms_std": cr["prefill_ms_std"],
                          "image_decode_ms_mean": cr["image_decode_ms_mean"], "power": cr["power"]})
            ph = vm_phase_for_sweep(prefix, vm_samples, [0.05]) if vm_samples else None
            if ph:
                c["first_call_dcomprs_gib"] = ph["phases"]["first_call"]["dcomprs_gib_mean_per_run"]
                c["first_call_dcomprs_gib_ls"] = ph["phases"]["first_call"].get("dcomprs_gib_ls")
                c["warmup_dcomprs_gib"] = ph["phases"]["warmup"]["dcomprs_gib_mean_per_run"]
                c["run_dcomprs_gib"] = ph["dcomprs_gib_total_mean_per_run"]
                c["run_comprs_gib"] = sum(v["comprs_gib_mean_per_run"] for v in ph["phases"].values())
            cells[label] = c
        if len(cells) == 3:
            d_, a_, b_ = cells["default"], cells["2048"], cells["1024"]
            cells["pm1_default_minus_1024_ms"] = d_["first_call_ms_mean"] - b_["first_call_ms_mean"]
            cells["pm1_met"] = bool(cells["pm1_default_minus_1024_ms"] >= 150)
            if all("first_call_dcomprs_gib" in x for x in (d_, b_)):
                cells["pm2_met"] = bool(b_["first_call_dcomprs_gib"] < d_["first_call_dcomprs_gib"])
            cells["pm3_met"] = bool(d_["first_call_ms_mean"] > a_["first_call_ms_mean"] > b_["first_call_ms_mean"])
            cells["within_50ms"] = bool(abs(cells["pm1_default_minus_1024_ms"]) <= 50)
        if cells:
            ctx[rnd] = cells
    if ctx:
        out["context_size_test_p14"] = ctx
    else:
        out["skipped"].append("context_size_test_p14")

    # ---- power source per timing sweep (every result file records it)
    def _src(p):
        return (p or {}).get("source", "unknown")
    power = {}
    for name, s_ in cold.items():
        power[f"cold:{name}"] = sorted({_src(r.get("power")) for r in s_["rows"]})
    for name, s_ in warm.items():
        power[f"warm:{name}"] = {str(r["keep"]): _src(r.get("power")) for r in s_["rows"]}
    for name, s_ in scaling.items():
        power[f"llama_bench:{name}"] = _src(s_.get("power"))
    for name, s_ in thr.items():
        power[f"threshold:{name}"] = _src(s_.get("power"))
    out["power_source_by_sweep"] = power

    # ---- H3 latency decision (rule fixed before the runs: 10 pp; evaluated on both definitions
    #      and against both Q4_K_M sweeps when the repeat exists)
    h3 = {}
    for ref_name, quant_names, label in [
            ("m5_cpu_Q4_K_M", ("m5_cpu_Q8_0", "m5_cpu_Q2_K"), "m5_cpu_Q4_K_M"),
            ("m5_cpu_Q4_K_M_rep2", ("m5_cpu_Q8_0", "m5_cpu_Q2_K"), "m5_cpu_Q4_K_M_rep2"),
            ("m5_cpu_Q4_K_M_rep3", ("m5_cpu_Q8_0_rep2", "m5_cpu_Q2_K_rep2"), "quiet_session")]:
        if not all(k in cold for k in (ref_name, *quant_names)):
            continue
        for q in ("ttft", "prefill"):
            ref = {r["keep"]: r for r in cold[ref_name]["rows"] if r["keep"] < 1}
            rows, ok = [], True
            for name in quant_names:
                for r in cold[name]["rows"]:
                    if r["keep"] < 1:
                        gap = (r[f"fraction_{q}"] - ref[r["keep"]][f"fraction_{q}"]) * 100
                        ok &= abs(gap) <= 10
                        rows.append({"quant": name, "keep": r["keep"], "fraction": r[f"fraction_{q}"],
                                     "fraction_ci95": r[f"fraction_{q}_ci95"],
                                     "reference_fraction": ref[r["keep"]][f"fraction_{q}"],
                                     "reference_fraction_ci95": ref[r["keep"]][f"fraction_{q}_ci95"],
                                     "gap_pp": gap, "within_10pp": abs(gap) <= 10})
            h3[f"{q}__vs__{label}"] = {"rows": rows, "verdict": "holds" if ok else "does not hold",
                                         "reference": ref_name, "quants": list(quant_names)}
    if h3:
        out["h3_latency"] = {"rule": "holds if every |gap| <= 10 pp (E2, fixed before the runs)", **h3}
    else:
        out["skipped"].append("h3_latency")

    # ---- H1 on the M5: CPU vs Metal, cold (both definitions), warm, llama-bench
    h1 = {}
    for cpu_name in ("m5_cpu_Q4_K_M", "m5_cpu_Q4_K_M_rep2", "m5_cpu_Q4_K_M_rep3"):
        if cpu_name in cold and "m5_metal_Q4_K_M" in cold:
            cpu = {r["keep"]: r for r in cold[cpu_name]["rows"]}
            for q in ("ttft", "prefill"):
                rows = [{"keep": r["keep"], "cpu": cpu[r["keep"]][f"fraction_{q}"],
                         "cpu_ci95": cpu[r["keep"]][f"fraction_{q}_ci95"],
                         "metal": r[f"fraction_{q}"], "metal_ci95": r[f"fraction_{q}_ci95"],
                         "metal_below_cpu": r[f"fraction_{q}"] < cpu[r["keep"]][f"fraction_{q}"]}
                        for r in cold["m5_metal_Q4_K_M"]["rows"] if r["keep"] < 1]
                h1[f"cold_{q}__cpu={cpu_name}"] = {"rows": rows,
                                                   "metal_below_cpu_at_every_ratio": all(x["metal_below_cpu"] for x in rows)}
    if "m5_cpu_Q4_K_M_p11" in cold and "m5_metal_Q4_K_M_p11" in cold:
        cpu = {r["keep"]: r for r in cold["m5_cpu_Q4_K_M_p11"]["rows"]}
        for q in ("ttft", "prefill"):
            rows = [{"keep": r["keep"], "cpu": cpu[r["keep"]][f"fraction_{q}"],
                     "cpu_ci95": cpu[r["keep"]][f"fraction_{q}_ci95"],
                     "metal": r[f"fraction_{q}"], "metal_ci95": r[f"fraction_{q}_ci95"],
                     "metal_below_cpu": r[f"fraction_{q}"] < cpu[r["keep"]][f"fraction_{q}"]}
                    for r in cold["m5_metal_Q4_K_M_p11"]["rows"] if r["keep"] < 1]
            h1[f"cold_{q}__p11"] = {"rows": rows,
                                    "metal_below_cpu_at_every_ratio": all(x["metal_below_cpu"] for x in rows)}
    for wkey, cpu_w, metal_w in (("warm_prefill", "m5_cpu_Q4_K_M", "m5_metal_Q4_K_M"),
                                 ("warm_prefill__p11", "m5_cpu_Q4_K_M_p11", "m5_metal_Q4_K_M_p11")):
        if cpu_w in warm and metal_w in warm:
            wc = {r["keep"]: r for r in warm[cpu_w]["rows"]}
            rows = [{"keep": r["keep"], "cpu": wc[r["keep"]]["ceiling_fraction_prefill"],
                     "metal": r["ceiling_fraction_prefill"],
                     "metal_below_cpu": r["ceiling_fraction_prefill"] < wc[r["keep"]]["ceiling_fraction_prefill"]}
                    for r in warm[metal_w]["rows"] if r["keep"] < 1]
            h1[wkey] = {"rows": rows, "metal_below_cpu_at_every_ratio": all(x["metal_below_cpu"] for x in rows)}
    # the same comparisons with Metal prefill computed from the encoder time measured alone
    for label, cpu_name, metal_name in (("p11_encalone", "m5_cpu_Q4_K_M_p11", "m5_metal_Q4_K_M_p11_encalone"),
                                        ("encalone__cpu=m5_cpu_Q4_K_M", "m5_cpu_Q4_K_M", "m5_metal_Q4_K_M_encalone"),
                                        ("encalone__cpu=m5_cpu_Q4_K_M_rep2", "m5_cpu_Q4_K_M_rep2", "m5_metal_Q4_K_M_encalone"),
                                        ("encalone__cpu=m5_cpu_Q4_K_M_rep3", "m5_cpu_Q4_K_M_rep3", "m5_metal_Q4_K_M_encalone")):
        if cpu_name in cold and metal_name in cold:
            cpu = {r["keep"]: r for r in cold[cpu_name]["rows"]}
            rows = [{"keep": r["keep"], "cpu": cpu[r["keep"]]["fraction_prefill"],
                     "cpu_ci95": cpu[r["keep"]]["fraction_prefill_ci95"],
                     "metal": r["fraction_prefill"], "metal_ci95": r["fraction_prefill_ci95"],
                     "metal_below_cpu": r["fraction_prefill"] < cpu[r["keep"]]["fraction_prefill"]}
                    for r in cold[metal_name]["rows"] if r["keep"] < 1]
            h1[f"cold_prefill__{label}"] = {"rows": rows,
                                            "metal_below_cpu_at_every_ratio": all(x["metal_below_cpu"] for x in rows)}
    for wkey, cpu_w, metal_w in (("warm_prefill__encalone", "m5_cpu_Q4_K_M", "m5_metal_Q4_K_M_encalone"),
                                 ("warm_prefill__p11_encalone", "m5_cpu_Q4_K_M_p11", "m5_metal_Q4_K_M_p11_encalone")):
        if cpu_w in warm and metal_w in warm:
            wc = {r["keep"]: r for r in warm[cpu_w]["rows"]}
            rows = [{"keep": r["keep"], "cpu": wc[r["keep"]]["ceiling_fraction_prefill"],
                     "metal": r["ceiling_fraction_prefill"],
                     "metal_below_cpu": r["ceiling_fraction_prefill"] < wc[r["keep"]]["ceiling_fraction_prefill"]}
                    for r in warm[metal_w]["rows"] if r["keep"] < 1]
            h1[wkey] = {"rows": rows, "metal_below_cpu_at_every_ratio": all(x["metal_below_cpu"] for x in rows)}
    # spread of the realized fraction across the sweeps of each build (TTFT; prefill with the corrected
    # Metal sweeps), next to the gap between the two builds in the fourth session
    cpu_sw = [n for n in ("m5_cpu_Q4_K_M", "m5_cpu_Q4_K_M_rep2", "m5_cpu_Q4_K_M_rep3", "m5_cpu_Q4_K_M_p11") if n in cold]
    for q, metal_sw in (("ttft", [n for n in ("m5_metal_Q4_K_M", "m5_metal_Q4_K_M_p11") if n in cold]),
                        ("prefill", [n for n in ("m5_metal_Q4_K_M_encalone", "m5_metal_Q4_K_M_p11_encalone") if n in cold])):
        if len(cpu_sw) < 2 or len(metal_sw) < 2:
            continue
        rows = []
        for k in [k for k in six if k < 1]:
            c_ = [next(r[f"fraction_{q}"] for r in cold[n]["rows"] if r["keep"] == k) for n in cpu_sw]
            m_ = [next(r[f"fraction_{q}"] for r in cold[n]["rows"] if r["keep"] == k) for n in metal_sw]
            rows.append({"keep": k, "cpu_min": min(c_), "cpu_max": max(c_), "cpu_spread": max(c_) - min(c_),
                         "metal_min": min(m_), "metal_max": max(m_), "metal_spread": max(m_) - min(m_),
                         "gap_fourth_session_cpu_minus_metal": c_[-1] - m_[-1]})
        h1[f"spread_across_sweeps__{q}"] = {"cpu_sweeps": cpu_sw, "metal_sweeps": metal_sw, "rows": rows}
    if h1:
        out["h1_m5_cpu_vs_metal"] = h1
    else:
        out["skipped"].append("h1_m5_cpu_vs_metal")

    # ---- TextVQA
    tv = {}
    s = textvqa_section(f"p7_textvqa1000_{b}", four, expect_n=1000)
    if s and "incomplete" not in s:
        tv["textvqa1000"] = s
        tv["textvqa1000_first200"] = textvqa_section(f"p7_textvqa1000_{b}", four, limit=200)
    else:
        out["skipped"].append(f"textvqa1000 ({s.get('incomplete') if s else 'no data'})")
    # E9 (NOTES.md): the same 1,000 samples without the reference OCR tokens in the prompt
    s = textvqa_section("p12_textvqa1000_noocr_m5metal", four, expect_n=1000)
    if s and "incomplete" not in s:
        tv["textvqa1000_noocr"] = s
        # Not planned: is the loss under pruning different with and without OCR tokens? Paired on the
        # same samples: (no-OCR change against keep 1.0) minus (with-OCR change against keep 1.0).
        contrast = []
        groups = image_groups()
        for keep in (0.25, 0.1, 0.05):
            cells = [load_textvqa(pre, k)[1] for pre in ("p12_textvqa1000_noocr_m5metal", f"p7_textvqa1000_{b}")
                     for k in (keep, 1.0)]
            if any(c is None for c in cells) or len({tuple(sorted(c)) for c in cells}) != 1:
                continue
            idx = sorted(cells[0])
            d = (np.array([cells[0][i] - cells[1][i] for i in idx])
                 - np.array([cells[2][i] - cells[3][i] for i in idx])) * 100
            lo, hi = paired_boot(d)
            row = {"keep": keep, "n": len(idx), "diff_of_changes_pp": float(d.mean()), "ci95_pp": [lo, hi]}
            if groups is not None and len(groups) >= len(idx):
                glo, ghi, _ = cluster_boot(d, [groups[i] for i in idx])
                row["ci95_pp_image_clustered"] = [glo, ghi]
            contrast.append(row)
        if contrast:
            tv["noocr_minus_ocr_change_unplanned"] = contrast
    elif s:
        out["skipped"].append(f"textvqa1000_noocr ({s.get('incomplete')})")
    out["textvqa"] = tv

    h3p = {"Q4_K_M": f"p7_textvqa1000_{b}", "Q8_0": f"p5_h3_textvqa_{b}_Q8_0", "Q2_K": f"p5_h3_textvqa_{b}_Q2_K"}
    if all((RES / "raw" / f"{pre}_keep1.preds.jsonl").exists() for pre in h3p.values()):
        out["h3_accuracy"] = h3_accuracy_section(h3p, four, 200)
    else:
        out["skipped"].append("h3_accuracy")

    # ---- POPE
    pope = {}
    s = pope_section("p4_pope_kaggle_gpu", six, REPO_ROOT / "assets/phase1/pope300_manifest.jsonl")
    if s:
        pope["july_pope300_p100"] = s
        su = pope_section("p4_pope_kaggle_gpu", six, REPO_ROOT / "assets/phase1/pope300_manifest.jsonl", unique_pairs=True)
        if su:
            pope["july_pope300_p100_unique_pairs"] = su
    for mf in sorted(glob.glob(str(REPO_ROOT / "assets/phase1/pope*_unique_manifest.jsonl"))):
        s = pope_section(f"p7_pope_{b}", four, mf)
        if s:
            pope["pope_unique_pairs"] = s
    if "pope_unique_pairs" not in pope:
        out["skipped"].append("pope (new manifest)")
    out["pope"] = pope

    out_dir = Path(args.out_dir) if args.out_dir else RES
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{out['timestamp']}_followup_analysis.json"
    if args.no_write:
        print(f"(--no-write: nothing written)\nskipped: {out['skipped']}\n")
    else:
        if path.exists():
            raise SystemExit(f"{path} exists; refusing to overwrite")
        path.write_text(json.dumps(out, indent=1) + "\n")
        print(f"wrote {path}\nskipped: {out['skipped']}\n")

    # ---- console tables
    for name, s in cold.items():
        ft, fp = s["fit_vs_prompt_tokens"]["ttft"], s["fit_vs_prompt_tokens"]["prefill"]
        print(f"[cold] {name}  (threads={s['threads']}, {s.get('gpu_name') or s.get('cpu')})")
        print(f"   fit TTFT    = {ft['F_intercept_ms']:7.0f} + {ft['c_ms_per_token']:.2f}*N  R2={ft['r2']:.4f}  C/T(1)={pct(ft['C_share_of_unpruned'])}")
        print(f"   fit prefill = {fp['F_intercept_ms']:7.0f} + {fp['c_ms_per_token']:.2f}*N  R2={fp['r2']:.4f}  C/T(1)={pct(fp['C_share_of_unpruned'])}  "
              f"(C = {fp['F_in_token_equivalents']:.0f} token-equivalents)")
        for r in s["rows"]:
            ci_t = r.get("fraction_ttft_ci95")
            ci_p = r.get("fraction_prefill_ci95")
            print(f"   keep={r['keep']:<5g} K={r['K']:<4} TTFT={r['ttft_ms_mean']:8.1f}±{r['ttft_ms_std']:<6.1f} enc={r['encode_ms_mean']:7.1f} "
                  f"prefill={r['prefill_ms_mean']:8.1f}±{r['prefill_ms_std']:<6.1f} "
                  f"x_ttft={r['speedup_ttft']:5.2f} x_pre={r['speedup_prefill']:5.2f} "
                  f"f_ttft={pct(r.get('fraction_ttft')):>6}{'' if not ci_t else f' [{100*ci_t[0]:.0f},{100*ci_t[1]:.0f}]'} "
                  f"f_pre={pct(r.get('fraction_prefill')):>6}{'' if not ci_p else f' [{100*ci_p[0]:.0f},{100*ci_p[1]:.0f}]'} "
                  f"dec={r['decode_tok_per_s_mean']:.2f} load1={r['load_avg_start'][0] if r['load_avg_start'] else None:.1f}")
    for name, rows in ext.items():
        print(f"[july extension cells] {name}")
        for r in rows:
            print(f"   keep={r['keep']:<5g} ts={r['timestamp']} load_ms={r['load_ms_mean']:.0f} rss={r['max_rss_mib_mean']} "
                  f"prefill={r['prefill_ms_mean']:.1f}±{r['prefill_ms_std']:.1f} img={r['image_decode_ms_mean']:.1f} text+other={r['text_and_other_ms_mean']:.1f}")
    for srow in out.get("july_m4_baseline_sensitivity", []):
        print(f"[m4 baseline sensitivity] {srow['baseline_cell']}: TTFT(1.0)={srow['ttft_ms_mean']:.1f} prefill(1.0)={srow['prefill_ms_mean']:.1f}  "
              + "  ".join(f"{r['keep']:g}:{pct(r['fraction_ttft'])}/{pct(r['fraction_prefill'])}" for r in srow["rows"]))
    for name, s in warm.items():
        f = s["fit_prefill_vs_tokens"]
        print(f"[warm] {name}: prefill = {f['F_intercept_ms']:.0f} + {f['c_ms_per_token']:.2f}*N  R2={f['r2']:.4f}  C/T(1)={pct(f['C_share_of_unpruned'])}")
        for r in s["rows"]:
            print(f"   keep={r['keep']:<5g} K={r['K']:<4} prompt_n={r['prompt_n']} cache_n={r['cache_n_values']} "
                  f"prompt={r['prompt_ms_mean']:8.1f} enc={r['encode_ms_mean']} prefill={r['prefill_ms_mean']:8.1f}"
                  f"±{r['prefill_ms_std']:.1f} x_pre={r.get('speedup_prefill', 1):.2f} f_pre={pct(r.get('ceiling_fraction_prefill'))}")
    for name, s in scaling.items():
        f = s["fit"]
        print(f"[llama-bench] {name}: prefill = {f['F_intercept_ms']:.0f} + {f['c_ms_per_token']:.2f}*N  R2={f['r2']:.4f}  C/T(593)={pct(f['C_share_of_longest'])}")
        for r in s["rows"]:
            print(f"   N={r['n_prompt']:<4} {r['prefill_ms_mean']:8.1f}±{r['prefill_ms_std']:.1f} ms  x={r['speedup']:.2f}  f={pct(r.get('fraction'))}")
    for name, t in out.get("blas_threshold_exploratory", {}).items():
        print(f"[threshold] {name}: " + "  ".join(f"{r['n_prompt']}:{r['prefill_ms_mean']:.0f}" for r in t["rows"])
              + f"  | ms/token@31={t.get('ms_per_token_at_31', float('nan')):.1f}"
              + f"  step31->32={t.get('step_31_to_32_ms', float('nan')):+.0f}  step31->33={t.get('step_31_to_33_ms', float('nan')):+.0f}"
              + (f"  noblas/blas(E8)={ {k: round(v, 2) for k, v in t['noblas_over_blas_e8'].items()} }" if 'noblas_over_blas_e8' in t else ""))
    for name, s in out.get("first_decode_call", {}).items():
        if not isinstance(s, dict):
            continue
        def _rng(key, fmt="{:.0f}"):
            v = s.get(f"{key}_range")
            return "-" if not v else f"{fmt.format(v[0])}..{fmt.format(v[1])}"
        print(f"[first call] {name}: first={_rng('first_call_ms')} ms  second_text={_rng('second_text_ms')} ms  "
              f"excess={_rng('first_call_excess_ms')} ms  major_faults={_rng('major_faults')}  "
              f"footprint={_rng('peak_footprint_mib')} MiB  repack={s.get('repack_mib')} MiB")
    for name, s in out.get("repack_test_p10", {}).items():
        fp = s["fit_vs_prompt_tokens"]["prefill"]
        print(f"[p10] {name}: prefill = {fp['F_intercept_ms']:.0f} + {fp['c_ms_per_token']:.2f}*N  R2={fp['r2']:.4f}  "
              f"C/T(1)={pct(fp['C_share_of_unpruned'])}  " + "  ".join(
                  f"keep={r['keep']:g}:{r['prefill_ms_mean']:.0f}±{r['prefill_ms_std']:.0f}" for r in s["rows"]))
    print("[power] " + json.dumps(out.get("power_source_by_sweep")))
    for k in ("h3_latency", "h1_m5_cpu_vs_metal", "h3_accuracy"):
        if k in out:
            print(f"[{k}]")
            for kk, vv in out[k].items():
                if isinstance(vv, dict) and "rows" in vv:
                    print(f"   {kk}: {vv.get('verdict', vv.get('metal_below_cpu_at_every_ratio'))}")
                    for r in vv["rows"]:
                        print("      " + "  ".join(f"{a}={pct(v) if isinstance(v, float) and abs(v) < 5 and a not in ('keep', 'gap_pp') else v}"
                                                   for a, v in r.items() if not a.endswith('ci95')))
                elif kk in ("per_quant", "interaction", "verdict", "rule"):
                    print(f"   {kk}: {json.dumps(vv)[:1500]}")
    for name, s in tv.items():
        if not s or not isinstance(s, dict):
            continue
        print(f"[textvqa] {name}: n={s.get('n_samples')} base={100 * s['baseline_acc_mean']:.2f}")
        for r in s.get("per_ratio", []):
            if "mean_diff_pp" in r:
                print(f"   keep={r['keep']:<5g} acc={100 * r['acc_mean']:.2f} diff={r['mean_diff_pp']:+.2f}pp "
                      f"CI[{r['ci95_pp'][0]:+.2f},{r['ci95_pp'][1]:+.2f}] "
                      f"imgCI[{r.get('ci95_pp_image_clustered', [float('nan')] * 2)[0]:+.2f},{r.get('ci95_pp_image_clustered', [float('nan')] * 2)[1]:+.2f}] "
                      f"SE={r['paired_se_pp']:.2f} W/L/T={r['wins']}/{r['losses']}/{r['ties']}")
    for name, s in pope.items():
        print(f"[pope] {name}: {s['n_questions']} questions ({s.get('n_unique_pairs')} unique pairs), {s['n_unique_images']} images")
        for r in s["per_ratio"]:
            if "accuracy" in r:
                d = r.get("diff_vs_keep1", {})
                extra = "  ".join(f"d{k[:4]}={v['diff_pp']:+.1f}[{v['ci95_pp'][0]:+.1f},{v['ci95_pp'][1]:+.1f}]"
                                  for k, v in d.items())
                print(f"   keep={r['keep']:<5g} acc={100 * r['accuracy']:.1f} P={100 * r['precision']:.1f} "
                      f"R={100 * r['recall']:.1f} yes={100 * r['yes_rate']:.1f}  {extra}")


if __name__ == "__main__":
    main()
