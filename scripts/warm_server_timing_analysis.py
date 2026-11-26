#!/usr/bin/env python3
"""Warm-process prefill timing, recovered from archived llama-server logs.

Why this exists
---------------
The latency sweeps (bench_baseline.py / sweep_prune.py) launch a fresh
llama-mtmd-cli process per run, so their TTFT_llm (= llama.cpp's "prompt
eval time") contains whatever the FIRST llama_decode call of a process
costs once: backend initialisation, page-faulting the mmapped weights,
thread-pool start. The ceiling-fraction metric is algebraically
1 - F/T(1.0) when T(r) = F + c*N(r), so any fixed cost F inside the
timed window lowers it. Whether F is a one-time process start-up cost or
is paid again on every request decides what the metric means in a
long-running server.

The accuracy sweeps (textvqa_keep_sweep.py, pope_keep_sweep.py) ran in
server mode: one llama-server per keep ratio, 200 (TextVQA) or 300
(POPE) sequential requests each. The server prints, for every request,

    prompt eval time = <ms> / <n> tokens

and that window runs from the start of prompt processing to the first
generated token, i.e. it covers the image encoder plus LLM prefill
(tools/server/server-context.cpp: t_prompt_processing). Those logs are
committed under results/raw/*_server.log. This script parses them and
reports the same quantities as the cold-process sweep, but for a warm
process, without running anything new.

Caveats (stated in the output JSON too)
---------------------------------------
- These were accuracy runs, not timing runs: no cooldown between
  requests, no control of background load, and (M4) no check for thermal
  drift. Treat the numbers as a consistency check on the cold-process
  sweep, not as a replacement for it.
- The server keeps a prompt cache. A request whose image is the same as
  the previous request's can reuse the cached image tokens, in which case
  the encoder and the image prefill are skipped. Such requests are
  detected from the token counts and reported separately; the pruning
  comparison uses only request pairs where the image was processed at
  both ratios.
- The window includes the vision encoder, so it corresponds to TTFT_vlm,
  not TTFT_llm. The encoder's own time does not depend on the keep
  ratio, so it acts as an additional fixed cost here; ceiling fractions
  from this script are therefore expected to be LOWER than TTFT_llm-based
  ones for the same backend. An encoder-subtracted variant is reported
  using the encoder mean from the cold-process sweep of the same
  platform (a cross-run correction, flagged as such).

Outputs results/<timestamp>_warm_server_timing_<set>.json. Never
modifies an existing file.
"""

import argparse
import datetime
import glob
import hashlib
import json
import re
import statistics
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent

RE_LAUNCH = re.compile(r"slot launch_slot_: id\s+(\d+) \| task (\d+) \| processing task")
RE_PROMPT = re.compile(r"task (\d+) \| prompt eval time =\s+([\d.]+) ms /\s+(\d+) tokens")
RE_EVAL = re.compile(r"task (\d+) \|\s+eval time =\s+([\d.]+) ms /\s+(\d+) tokens")
RE_RELEASE = re.compile(r"task (\d+) \| stop processing: n_tokens = (\d+)")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_log(path: Path) -> list:
    """One record per request, in launch order."""
    order, recs = [], {}
    for line in path.read_text(errors="replace").splitlines():
        m = RE_LAUNCH.search(line)
        if m:
            task = int(m.group(2))
            order.append(task)
            recs[task] = {"task": task, "slot": int(m.group(1))}
            continue
        m = RE_PROMPT.search(line)
        if m and int(m.group(1)) in recs:
            recs[int(m.group(1))].update(prompt_ms=float(m.group(2)), n_prompt=int(m.group(3)))
            continue
        m = RE_EVAL.search(line)
        if m and int(m.group(1)) in recs:
            recs[int(m.group(1))].update(eval_ms=float(m.group(2)), n_eval=int(m.group(3)))
            continue
        m = RE_RELEASE.search(line)
        if m and int(m.group(1)) in recs:
            recs[int(m.group(1))].update(n_tokens_total=int(m.group(2)))
    out = []
    for i, task in enumerate(order):
        r = recs[task]
        r["request_index"] = i
        out.append(r)
    return out


def classify(rec: dict, k_image: int, prefix_tokens: int) -> str:
    """full = image encoded and prefilled in this request; cached = image tokens reused
    from the server's prompt cache; unknown = fields missing or ambiguous.

    The server reuses the longest common prefix with a cached slot when the similarity
    passes its threshold. Every request starts with the same system prompt
    (prefix_tokens tokens, before the image), so three cases occur:
      reused == 0                       nothing reused, image processed       -> full
      reused == prefix_tokens           only the system prompt reused         -> full
      reused >= prefix_tokens + K       system prompt + the whole image reused -> cached
    Anything else is reported as unknown and excluded.
    """
    need = ("prompt_ms", "n_prompt", "n_eval", "n_tokens_total")
    if any(k not in rec for k in need):
        return "unknown"
    # n_tokens_total at release does not count the last sampled token, hence the +1
    reused = rec["n_tokens_total"] - rec["n_prompt"] - rec["n_eval"] + 1
    rec["n_reused"] = reused
    if reused in (0, prefix_tokens):
        return "full"
    if reused >= prefix_tokens + k_image:
        return "cached"
    return "unknown"


def boot_ci(values, stat=np.median, n=10000, seed=42):
    rng = np.random.default_rng(seed)
    v = np.asarray(values, dtype=float)
    idx = rng.integers(0, len(v), size=(n, len(v)))
    s = stat(v[idx], axis=1)
    return [float(np.percentile(s, 2.5)), float(np.percentile(s, 97.5))]


def ols(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    a = np.vstack([np.ones_like(x), x]).T
    coef, *_ = np.linalg.lstsq(a, y, rcond=None)
    pred = a @ coef
    ss_res = float(((y - pred) ** 2).sum())
    ss_tot = float(((y - y.mean()) ** 2).sum())
    return {"intercept_ms": float(coef[0]), "slope_ms_per_token": float(coef[1]),
            "r2": 1 - ss_res / ss_tot if ss_tot else None, "n": int(len(x))}


def cold_encoder_ms(cold_prefix: str) -> dict:
    """Mean encoder time per keep ratio from the cold-process sweep of the same platform."""
    out = {}
    for f in glob.glob(str(REPO_ROOT / "results" / f"*_{cold_prefix}_keep*.json")):
        m = re.search(r"_keep([0-9.]+)\.json$", f)
        if m:
            d = json.loads(Path(f).read_text())
            out[float(m.group(1))] = {"encode_ms_mean": d["aggregate"]["encode_ms"]["mean"],
                                      "source": str(Path(f).relative_to(REPO_ROOT))}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--log-prefix", required=True,
                    help="server-log tag prefix, e.g. p3_textvqa_kaggle_gpu "
                         "(reads results/raw/<prefix>_keep<r>_server.log)")
    ap.add_argument("--cold-prefix", default=None,
                    help="cold-process sweep tag prefix of the same platform, for the "
                         "encoder-subtracted variant (e.g. p2_sweep_kaggle_gpu)")
    ap.add_argument("--keeps", type=float, nargs="+", default=[1.0, 0.75, 0.5, 0.25, 0.1, 0.05])
    ap.add_argument("--set-name", default=None, help="suffix for the output file tag")
    ap.add_argument("--prefix-tokens", type=int, default=34,
                    help="tokens before the image that every request shares (the system prompt "
                         "of the vicuna_v1 template: 34); used to tell 'system prompt reused' "
                         "from 'image reused'")
    args = ap.parse_args()

    per_keep, sources = {}, {}
    for r in args.keeps:
        path = REPO_ROOT / "results" / "raw" / f"{args.log_prefix}_keep{r:g}_server.log"
        if not path.exists():
            raise SystemExit(f"missing {path}")
        k_image = max(1, round(576 * r))
        recs = parse_log(path)
        for rec in recs:
            rec["class"] = classify(rec, k_image, args.prefix_tokens)
        per_keep[r] = {"k_image": k_image, "recs": recs}
        sources[f"{r:g}"] = {"path": str(path.relative_to(REPO_ROOT)), "sha256": sha256(path),
                             "n_requests": len(recs)}

    enc = cold_encoder_ms(args.cold_prefix) if args.cold_prefix else {}
    base = per_keep[1.0]
    base_by_i = {x["request_index"]: x for x in base["recs"]}

    table = []
    for r in args.keeps:
        cell = per_keep[r]
        recs = cell["recs"]
        counts = {c: sum(1 for x in recs if x["class"] == c) for c in ("full", "cached", "unknown")}
        full = [x for x in recs if x["class"] == "full"]
        cached = [x for x in recs if x["class"] == "cached"]
        row = {
            "keep": r, "k_image": cell["k_image"], "n_requests": len(recs), "class_counts": counts,
            "full_image_requests": {
                "prompt_ms_median": statistics.median(x["prompt_ms"] for x in full) if full else None,
                "prompt_ms_mean": statistics.fmean(x["prompt_ms"] for x in full) if full else None,
                "n_prompt_tokens_median": statistics.median(x["n_prompt"] for x in full) if full else None,
                "fit_prompt_ms_vs_tokens": ols([x["n_prompt"] for x in full],
                                               [x["prompt_ms"] for x in full]) if len(full) > 5 else None,
            },
            "cached_image_requests": {
                "prompt_ms_median": statistics.median(x["prompt_ms"] for x in cached) if cached else None,
                "n_prompt_tokens_median": statistics.median(x["n_prompt"] for x in cached) if cached else None,
                "fit_prompt_ms_vs_tokens": ols([x["n_prompt"] for x in cached],
                                               [x["prompt_ms"] for x in cached]) if len(cached) > 5 else None,
            },
        }
        if r != 1.0:
            # paired on request index: the same sample, same prompt text, image processed at
            # both ratios. Text length varies by sample, so each pair has its own theoretical
            # reduction 1 - N_r / N_1 computed from the tokens actually processed.
            pairs = []
            for x in full:
                b = base_by_i.get(x["request_index"])
                if b is None or b["class"] != "full":
                    continue
                theo = 1 - x["n_prompt"] / b["n_prompt"]
                if theo <= 0:
                    continue
                realized = 1 - x["prompt_ms"] / b["prompt_ms"]
                p = {"i": x["request_index"], "speedup": b["prompt_ms"] / x["prompt_ms"],
                     "frac": realized / theo}
                e_r, e_1 = enc.get(r), enc.get(1.0)
                if e_r and e_1:
                    t_r = x["prompt_ms"] - e_r["encode_ms_mean"]
                    t_1 = b["prompt_ms"] - e_1["encode_ms_mean"]
                    if t_r > 0 and t_1 > 0:
                        p["speedup_enc_subtracted"] = t_1 / t_r
                        p["frac_enc_subtracted"] = (1 - t_r / t_1) / theo
                pairs.append(p)
            if pairs:
                sp = [p["speedup"] for p in pairs]
                fr = [p["frac"] for p in pairs]
                row["paired_vs_keep1"] = {
                    "n_pairs": len(pairs),
                    "speedup_median": statistics.median(sp), "speedup_median_ci95": boot_ci(sp),
                    "ceiling_fraction_median": statistics.median(fr),
                    "ceiling_fraction_median_ci95": boot_ci(fr),
                    "ceiling_fraction_p10_p90": [float(np.percentile(fr, 10)), float(np.percentile(fr, 90))],
                }
                sub = [p for p in pairs if "frac_enc_subtracted" in p]
                if sub:
                    fs = [p["frac_enc_subtracted"] for p in sub]
                    ss = [p["speedup_enc_subtracted"] for p in sub]
                    row["paired_vs_keep1"]["encoder_subtracted"] = {
                        "n_pairs": len(sub),
                        "speedup_median": statistics.median(ss), "speedup_median_ci95": boot_ci(ss),
                        "ceiling_fraction_median": statistics.median(fs),
                        "ceiling_fraction_median_ci95": boot_ci(fs),
                        "encoder_ms_used": {"keep": enc[r], "keep1": enc[1.0]},
                    }
        table.append(row)

    # pooled fit over every full-image request at every ratio: prompt_ms = F + c * N.
    # F here is the per-request fixed cost of a WARM process, encoder included.
    pooled_full = [(x["n_prompt"], x["prompt_ms"]) for r in args.keeps
                   for x in per_keep[r]["recs"] if x["class"] == "full"]
    pooled_cached = [(x["n_prompt"], x["prompt_ms"]) for r in args.keeps
                     for x in per_keep[r]["recs"] if x["class"] == "cached"]
    pooled = {
        "full_image_requests": ols(*zip(*pooled_full)) if len(pooled_full) > 5 else None,
        "cached_image_requests": ols(*zip(*pooled_cached)) if len(pooled_cached) > 5 else None,
    }

    ts = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    set_name = args.set_name or args.log_prefix
    tag = f"warm_server_timing_{set_name}"
    out = {
        "tag": tag, "timestamp": ts,
        "purpose": "per-request (warm-process) prompt-processing time recovered from archived "
                   "llama-server logs of the accuracy sweeps; checks whether the fixed cost that "
                   "drives the cold-process ceiling fraction is also paid per request",
        "window": "server 'prompt eval time': start of prompt processing to first generated "
                  "token = vision encoder + LLM prefill of the tokens not served from the prompt cache",
        "caveats": [
            "accuracy runs, not timing runs: no cooldown, background load not controlled",
            "window includes the vision encoder (keep-independent), unlike TTFT_llm",
            "encoder-subtracted variant uses the encoder mean of a different (cold-process) run",
            "requests whose image was served from the prompt cache are excluded from the paired comparison",
        ],
        "log_prefix": args.log_prefix, "cold_prefix": args.cold_prefix,
        "prefix_tokens": args.prefix_tokens,
        "sources": sources, "table": table, "pooled_fits": pooled,
    }
    out_path = REPO_ROOT / "results" / f"{ts}_{tag}.json"
    if out_path.exists():
        raise SystemExit(f"{out_path} exists; refusing to overwrite")
    out_path.write_text(json.dumps(out, indent=1) + "\n")
    print(f"wrote {out_path.relative_to(REPO_ROOT)}")
    print(f"{'keep':>5} {'K':>4} {'full':>5} {'cached':>6} {'unk':>4} {'med ms (full)':>14} "
          f"{'speedup':>8} {'frac':>7} {'frac enc-sub':>13}")
    for row in table:
        p = row.get("paired_vs_keep1", {})
        es = p.get("encoder_subtracted", {})
        c = row["class_counts"]
        med = row["full_image_requests"]["prompt_ms_median"]
        print(f"{row['keep']:>5g} {row['k_image']:>4} {c['full']:>5} {c['cached']:>6} {c['unknown']:>4} "
              f"{(f'{med:.1f}' if med else '-'):>14} "
              f"{(format(p['speedup_median'], '.2f') + 'x') if p else '-':>8} "
              f"{(format(100 * p['ceiling_fraction_median'], '.1f') + '%') if p else '-':>7} "
              f"{(format(100 * es['ceiling_fraction_median'], '.1f') + '%') if es else '-':>13}")
    print("pooled fits:", json.dumps(pooled))


if __name__ == "__main__":
    main()
