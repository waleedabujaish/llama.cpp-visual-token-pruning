#!/usr/bin/env python3
"""Analysis of the runs designed in NOTES.md Amendments 15-19 (November 26-27, 2026).

Reads only result files; writes results/<timestamp>_finalization_analysis.json (never overwrites).
Sections, each None when its result files are not there yet:
  gates        Amendment 15: old vs new build, server reproduction, random-selection determinism
  e2           Amendment 16: encoder sync on/off on Metal (fresh and warm), client-side TTFT
  e5           Amendment 16: the 99-text-token prompt against the 17-token prompt
  builds       Amendment 16: stock upstream and the old build against the new build
  e1           Amendment 17: random selection against [CLS] selection (TextVQA with/without OCR, POPE)
  predictions  each written prediction of Amendments 16 and 17, with the measured value and a verdict
Helpers (fits, bootstraps, cell parsing) are imported from followup_analysis.py, so the methods
are those of the paper's existing tables.

    .venv/bin/python scripts/finalization_analysis.py
"""
import datetime
import glob
import json
import re
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))
import followup_analysis as FA  # noqa: E402

RES = REPO_ROOT / "results"
KEEPS = [1.0, 0.75, 0.5, 0.25, 0.1, 0.05]
POPE_MANIFEST = REPO_ROOT / "assets/phase1/pope3043_unique_manifest.jsonl"


def latest(pattern):
    fs = sorted(glob.glob(str(RES / pattern)))
    return fs[-1] if fs else None


def enc_alone(name):
    """Amendment 14b: encoder alone on the M5, per keep: first encode of a fresh process, later encodes."""
    f = latest(f"*_p16_encoder_alone_{name}.json")
    d = json.loads(Path(f).read_text())
    return ({r["keep"]: r["first_encode_ms_mean"] for r in d["rows"]},
            {r["keep"]: r["encode_ms_mean"] for r in d["rows"]}, FA.rel(f))


def cell(prefix, keep):
    f = latest(f"*_{prefix}_keep{keep:g}.json")
    if f is None:
        return None
    return FA.cell_row(f, json.loads(Path(f).read_text()), keep)


def warm_client(prefix_base, keeps):
    rows = []
    for k in keeps:
        f = latest(f"*_{prefix_base}_keep{k:g}.json")
        if f is None:
            return None
        d = json.loads(Path(f).read_text())
        a = d["aggregate"]
        runs = d["runs"]
        diff = [r["client_ttft_ms"] - r["prompt_ms"] for r in runs if r.get("client_ttft_ms") is not None]
        rows.append({"keep": k, "K": d["config"]["k_image_tokens"],
                     "prompt_ms_mean": a["prompt_ms"]["mean"], "encode_ms_mean": a["encode_ms"]["mean"],
                     "prefill_ms_mean": a["prefill_ms"]["mean"],
                     "client_ttft_ms_mean": a.get("client_ttft_ms", {}).get("mean"),
                     "client_first_event_ms_mean": a.get("client_first_event_ms", {}).get("mean"),
                     "client_minus_server_prompt_ms_mean": float(np.mean(diff)) if diff else None,
                     "client_minus_server_prompt_ms_runs": diff,
                     "env_sync": d["config"].get("env_VTP_SYNC_BEFORE_ENCODE"), "source": FA.rel(f)})
    base = rows[0]
    for r in rows[1:]:
        r["speedup_prompt_ms"] = base["prompt_ms_mean"] / r["prompt_ms_mean"]
        if r["client_ttft_ms_mean"] and base["client_ttft_ms_mean"]:
            r["speedup_client_ttft"] = base["client_ttft_ms_mean"] / r["client_ttft_ms_mean"]
    return rows


def fit_rows(rows, key):
    base = rows[0]
    fit = FA.ols([r["n_prompt_tokens"] for r in rows], [r[key] for r in rows])
    fit["C_share_of_unpruned"] = fit["F_intercept_ms"] / base[key]
    if "F_intercept_ci95_ms" in fit:
        fit["C_share_ci95"] = [v / base[key] for v in fit["F_intercept_ci95_ms"]]
    return fit


# ------------------------------------------------------------------ gates
def gates():
    out = {}
    for keep in ("1.0", "0.1"):
        t = {}
        for k in ("old_cpu", "new_cpu", "old_metal", "new_metal", "new_metal_sync"):
            f = latest(f"*_p17gate_cli_{k}_keep{keep}.json")
            if f is None:
                return None
            t[k] = json.loads(Path(f).read_text())["determinism"]["generated_text_first_run"]
        out[f"cli_keep{keep}"] = {"cpu_old_eq_new": t["old_cpu"] == t["new_cpu"],
                                  "metal_old_eq_new": t["old_metal"] == t["new_metal"],
                                  "metal_new_eq_sync": t["new_metal"] == t["new_metal_sync"]}
    for keep in (1.0, 0.1):
        _, new = FA.load_textvqa("p17gate_textvqa50_cls_newbin", keep)
        ref = {json.loads(l)["i"]: json.loads(l)["pred"] for l in
               (RES / "raw" / f"p7_textvqa1000_m5metal_keep{keep:g}.preds.jsonl").read_text().splitlines() if l.strip()}
        newp = {json.loads(l)["i"]: json.loads(l)["pred"] for l in
                (RES / "raw" / f"p17gate_textvqa50_cls_newbin_keep{keep:g}.preds.jsonl").read_text().splitlines() if l.strip()}
        out[f"server_textvqa50_keep{keep:g}"] = {"identical": sum(newp[i] == ref[i] for i in newp), "n": len(newp)}
    pr = {t: [json.loads(l)["pred"] for l in (RES / "raw" / f"p17gate_textvqa20_random_{t}_keep0.1.preds.jsonl")
              .read_text().splitlines() if l.strip()] for t in ("s1a", "s1b", "s2")}
    out["random_server_predictions"] = {"seed1_twice_identical": sum(a == b for a, b in zip(pr["s1a"], pr["s1b"])),
                                        "seed1_vs_seed2_identical": sum(a == b for a, b in zip(pr["s1a"], pr["s2"])),
                                        "n": len(pr["s1a"])}
    R = re.compile(r"K=(\d+) of (\d+), seed=(\d+), image hash=([0-9a-f]+), kept-index hash=([0-9a-f]+)")
    hashes = {}
    for f in sorted(glob.glob(str(RES / "raw" / "*_p17gate_cli_random_hashes" / "*.log"))):
        m = R.search(Path(f).read_text(errors="replace"))
        if m:
            hashes[Path(f).stem] = {"K": int(m.group(1)), "seed": int(m.group(3)), "image_hash": m.group(4),
                                   "kept_index_hash": m.group(5)}
    out["random_cli_kept_index_hashes"] = hashes
    return out


# --------------------------------------------------------------------- E2
def e2(P="p17"):
    first, later, src = enc_alone("m5metal")
    sync = FA.cold_sweep(f"{P}_metal_sync", KEEPS)
    nos = FA.cold_sweep(f"{P}_metal_nosync", KEEPS)
    nos_corr = FA.cold_sweep(f"{P}_metal_nosync", KEEPS, enc_alone=first)
    if not (sync and nos and nos_corr):
        return None
    per_keep = []
    for rs, rn, rc in zip(sync["rows"], nos["rows"], nos_corr["rows"]):
        k = rs["keep"]
        per_keep.append({"keep": k, "K": rs["K"],
                         "encoder_logged_sync_ms": rs["encode_ms_mean"], "encoder_logged_nosync_ms": rn["encode_ms_mean"],
                         "encoder_alone_first_ms": first[k], "encoder_sync_minus_alone_first_ms": rs["encode_ms_mean"] - first[k],
                         "ttft_sync_ms": rs["ttft_ms_mean"], "ttft_nosync_ms": rn["ttft_ms_mean"],
                         "ttft_sync_over_nosync_minus_1_pct": 100 * (rs["ttft_ms_mean"] / rn["ttft_ms_mean"] - 1),
                         "prefill_sync_ms": rs["prefill_ms_mean"], "prefill_nosync_corrected_ms": rc["prefill_ms_mean"],
                         "prefill_nosync_logged_ms": rn["prefill_ms_mean"],
                         "prefill_sync_minus_corrected_ms": rs["prefill_ms_mean"] - rc["prefill_ms_mean"],
                         "speedup_prefill_sync": rs["speedup_prefill"], "speedup_ttft_sync": rs["speedup_ttft"]})
    warm = {"metal_sync": warm_client(f"{P}_warm_metal_sync", KEEPS),
            "metal_nosync": warm_client(f"{P}_warm_metal_nosync", KEEPS),
            "cpu_nosync": warm_client(f"{P}_warm_m5cpu", [1.0, 0.25, 0.05])}
    warm_fits = {}
    for name, pre in (("metal_sync", f"{P}_warm_metal_sync"), ("metal_nosync", f"{P}_warm_metal_nosync"),
                      ("metal_nosync_corrected", f"{P}_warm_metal_nosync")):
        ws = FA.warm_sweep(pre, KEEPS, enc_alone=later if name.endswith("corrected") else None)
        warm_fits[name] = ws
    for r in warm["metal_sync"] or []:
        r["encoder_alone_later_ms"] = later[r["keep"]]
        r["encoder_sync_minus_alone_later_ms"] = r["encode_ms_mean"] - later[r["keep"]]
    return {"encoder_alone_source": src, "fresh": {"sync": sync, "nosync": nos, "nosync_corrected": nos_corr},
            "fresh_per_keep": per_keep, "warm_client": warm, "warm_fits": warm_fits}


# --------------------------------------------------------------------- E5
def e5():
    out = {}
    for name, long_p, short_p, short_keeps in (("cpu", "p17_m5cpu_long", "p17_m5cpu_short", [1.0, 0.25, 0.05]),
                                               ("metal_sync", "p17_metal_long_sync", "p17_metal_sync", KEEPS)):
        lg = FA.cold_sweep(long_p, KEEPS)
        sh = FA.cold_sweep(short_p, short_keeps)
        if not (lg and sh):
            return None
        sk = {r["keep"]: r for r in sh["rows"]}
        diffs = [{"keep": r["keep"], "K": r["K"], "n_prompt_long": r["n_prompt_tokens"],
                  "n_prompt_short": sk[r["keep"]]["n_prompt_tokens"],
                  "prefill_long_ms": r["prefill_ms_mean"], "prefill_short_ms": sk[r["keep"]]["prefill_ms_mean"],
                  "prefill_long_minus_short_ms": r["prefill_ms_mean"] - sk[r["keep"]]["prefill_ms_mean"],
                  "ttft_long_minus_short_ms": r["ttft_ms_mean"] - sk[r["keep"]]["ttft_ms_mean"]}
                 for r in lg["rows"] if r["keep"] in sk]
        out[name] = {"long": lg, "short": sh, "same_session_differences": diffs,
                     "mean_prefill_difference_ms": float(np.mean([d["prefill_long_minus_short_ms"] for d in diffs])),
                     "speedup_prefill_keep005_long": lg["rows"][-1]["speedup_prefill"],
                     "speedup_ttft_keep005_long": lg["rows"][-1]["speedup_ttft"]}
    for name in ("m5cpu", "m5metal"):
        f = latest(f"*_p17_textcalls_{name}.json")
        if f:
            d = json.loads(Path(f).read_text())
            out[f"llama_bench_{name}"] = {"rows": {r["n_prompt"]: r["prefill_ms_mean"] for r in d["rows"]},
                                          "source": FA.rel(f)}
    return out


# ----------------------------------------------------------------- builds
def builds():
    out = {}
    for name, stock_tag, new_prefix in (("cpu", "p17_stock_m5cpu", "p17_m5cpu_short"),
                                        ("metal", "p17_stock_metal", "p17_metal_nosync")):
        s, n = cell(stock_tag, 1.0), cell(new_prefix, 1.0)
        if not (s and n):
            return None
        out[f"stock_vs_patched_{name}_keep1"] = {
            "ttft_stock_ms": s["ttft_ms_mean"], "ttft_patched_ms": n["ttft_ms_mean"],
            "encoder_stock_ms": s["encode_ms_mean"], "encoder_patched_ms": n["encode_ms_mean"],
            "prefill_stock_ms": s["prefill_ms_mean"], "prefill_patched_ms": n["prefill_ms_mean"],
            "prefill_patched_over_stock_minus_1_pct": 100 * (n["prefill_ms_mean"] / s["prefill_ms_mean"] - 1),
            "ttft_patched_over_stock_minus_1_pct": 100 * (n["ttft_ms_mean"] / s["ttft_ms_mean"] - 1),
            "encoder_stock_shorter_pct": 100 * (1 - s["encode_ms_mean"] / n["encode_ms_mean"]),
            "same_text": s["generated_text"] == n["generated_text"],
            "text_stock": s["generated_text"], "text_patched": n["generated_text"],
            "sources": [s["source"], n["source"]]}
    for k in (1.0, 0.05):
        o, n = cell("p17_oldbuild_metal", k), cell("p17_metal_nosync", k)
        if not (o and n):
            return None
        out[f"old_vs_new_metal_keep{k:g}"] = {"ttft_old_ms": o["ttft_ms_mean"], "ttft_new_ms": n["ttft_ms_mean"],
                                              "ttft_new_over_old_minus_1_pct": 100 * (n["ttft_ms_mean"] / o["ttft_ms_mean"] - 1),
                                              "same_text": o["generated_text"] == n["generated_text"],
                                              "sources": [o["source"], n["source"]]}
    return out


# --------------------------------------------------------------------- E1
def textvqa_vs_random(cls_prefix, rand_prefixes, keeps):
    groups = FA.image_groups()
    rows = []
    for k in keeps:
        _, c = FA.load_textvqa(cls_prefix, k)
        rs = [FA.load_textvqa(p, k)[1] for p in rand_prefixes]
        if c is None or any(r is None for r in rs):
            return None
        idx = sorted(c)
        if any(sorted(r) != idx for r in rs):
            return {"error": f"sample sets differ at keep {k}"}
        cv = np.array([c[i] for i in idx])
        rv = np.array([[r[i] for i in idx] for r in rs])
        d = cv - rv.mean(0)
        lo, hi = FA.paired_boot(d)
        glo, ghi, n_img = FA.cluster_boot(d, [groups[i] for i in idx])
        rows.append({"keep": k, "K": max(1, round(576 * k)), "n": len(idx),
                     "acc_cls_pct": 100 * cv.mean(), "acc_random_per_seed_pct": [100 * float(x) for x in rv.mean(1)],
                     "acc_random_mean_pct": 100 * float(rv.mean()),
                     "cls_minus_random_pp": 100 * float(d.mean()),
                     "ci95_pp_questions": [100 * lo, 100 * hi], "ci95_pp_image_clustered": [100 * glo, 100 * ghi],
                     "n_images": n_img, "seed_spread_pp": 100 * float(rv.mean(1).max() - rv.mean(1).min())})
    return rows


def pope_counts(prefix, keep, man, img_ix):
    path = RES / "raw" / f"{prefix}_keep{keep:g}.preds.jsonl"
    if not path.exists():
        return None
    c = np.zeros((len(img_ix), 4))
    n = 0
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        m = man[(r["id"], r["question_id"])]
        g, p = r["gold"] == "yes", r["pred_yn"] == "yes"
        c[img_ix[m["image_source"]], 0 if (g and p) else 1 if (p and not g) else 2 if (g and not p) else 3] += 1
        n += 1
    return c if n == len(man) else None


def pope_vs_random(cls_prefix, rand_prefixes, keeps):
    man = {(m["id"], m["question_id"]): m for m in
           (json.loads(l) for l in POPE_MANIFEST.read_text().splitlines() if l.strip())}
    images = sorted({m["image_source"] for m in man.values()})
    img_ix = {s: i for i, s in enumerate(images)}
    rng = np.random.default_rng(FA.SEED)
    boot = rng.integers(0, len(images), size=(FA.RESAMPLES, len(images)))
    rows = []
    for k in keeps:
        cc = pope_counts(cls_prefix, k, man, img_ix)
        rr = [pope_counts(p, k, man, img_ix) for p in rand_prefixes]
        if cc is None or any(r is None for r in rr):
            return None
        mc = FA.pope_metrics(*cc.sum(0))
        mr = [FA.pope_metrics(*r.sum(0)) for r in rr]
        bc = FA.pope_metrics(*[cc[boot].sum(1)[:, j] for j in range(4)])
        br = [FA.pope_metrics(*[r[boot].sum(1)[:, j] for j in range(4)]) for r in rr]
        row = {"keep": k, "K": max(1, round(576 * k))}
        for key in ("accuracy", "f1", "precision", "recall", "yes_rate"):
            dvec = 100 * (bc[key] - np.mean([b[key] for b in br], axis=0))
            dvec = dvec[np.isfinite(dvec)]
            lo, hi = np.percentile(dvec, [2.5, 97.5])
            row[key] = {"cls_pct": 100 * float(mc[key]), "random_per_seed_pct": [100 * float(m[key]) for m in mr],
                        "random_mean_pct": 100 * float(np.mean([m[key] for m in mr])),
                        "cls_minus_random_pp": 100 * float(mc[key] - np.mean([m[key] for m in mr])),
                        "ci95_pp_image_clustered": [float(lo), float(hi)]}
        rows.append(row)
    return rows


def e1():
    seeds = [1, 2, 3]
    tv = textvqa_vs_random("p7_textvqa1000_m5metal", [f"p19_textvqa1000_random_s{s}_m5metal" for s in seeds],
                           [0.25, 0.1, 0.05])
    po = pope_vs_random("p7_pope_m5metal", [f"p19_pope_random_s{s}_m5metal" for s in seeds], [0.25, 0.1, 0.05])
    no = textvqa_vs_random("p12_textvqa1000_noocr_m5metal", ["p19_textvqa1000_noocr_random_s1_m5metal"],
                           [0.25, 0.1, 0.05])
    if tv is None and po is None and no is None:
        return None
    return {"seeds": seeds, "textvqa_ocr": tv, "pope": po, "textvqa_no_ocr_seed1": no,
            "method": f"paired per-sample difference [CLS] minus random (mean over seeds); percentile bootstrap "
                      f"({FA.RESAMPLES} resamples, seed {FA.SEED}) over questions and over images"}


# --------------------------------------------------------------------- E7
def e7():
    out = {}
    for name in ("m5cpu", "metal"):
        c = cell(f"p18_master_{name}", 1.0)
        if c is None:
            return None
        out[f"master_{name}_keep1"] = c
    # first decode call of each timed run: last tokenizer line to "encoding mtmd batch" (the CPU decodes
    # synchronously, so this is the call itself); first_call_run() does not parse the master log format
    f = latest("*_p18_master_m5cpu_keep1.json")
    logs = sorted(glob.glob(str(RES / "raw" / Path(f).stem / "run*.log")))
    fc = [FA.first_call_from_tokenizer_ms(x) for x in logs]
    out["master_cpu_first_call"] = {"first_call_ms_run_range": [min(fc), max(fc)] if fc and None not in fc else None,
                                    "first_call_ms_runs": fc, "method": "last 'add_text:' line to 'encoding mtmd batch'",
                                    "raw_logs": FA.rel(RES / "raw" / Path(f).stem)}
    for name in ("m5cpu", "m5metal"):
        f = latest(f"*_p18_master_bench_{name}.json")
        if f:
            d = json.loads(Path(f).read_text())
            out[f"master_bench_{name}"] = {"rows": {r["n_prompt"]: r["prefill_ms_mean"] for r in d["rows"]}, "source": FA.rel(f)}
    p11 = {"cpu": FA.cold_sweep("p11_m5cpu_Q4_K_M", KEEPS), "metal": FA.cold_sweep("p11_metal", KEEPS)}
    out["pinned_fourth_session_keep1"] = {k: {"ttft_ms": v["rows"][0]["ttft_ms_mean"], "prefill_ms": v["rows"][0]["prefill_ms_mean"],
                                              "encode_ms": v["rows"][0]["encode_ms_mean"]} for k, v in p11.items() if v}
    return out


# ------------------------------------------------------------ predictions
def verdicts(res):
    v = []

    def add(pid, text, value, ok):
        v.append({"id": pid, "prediction": text, "measured": value,
                  "verdict": None if ok is None else ("met" if ok else "not met")})

    e2r = res.get("e2")
    if e2r:
        pk = e2r["fresh_per_keep"]
        add("E2-1", "fresh Metal, sync on: logged encoder within 10 ms of first-encode-alone at every keep",
            [round(p["encoder_sync_minus_alone_first_ms"], 1) for p in pk],
            all(abs(p["encoder_sync_minus_alone_first_ms"]) <= 10 for p in pk))
        add("E2-1b", "fresh Metal, sync off: logged encoder 110-160 ms",
            [round(p["encoder_logged_nosync_ms"], 1) for p in pk],
            all(110 <= p["encoder_logged_nosync_ms"] <= 160 for p in pk))
        add("E2-2", "TTFT sync on vs off within 3% at every keep",
            [round(p["ttft_sync_over_nosync_minus_1_pct"], 2) for p in pk],
            all(abs(p["ttft_sync_over_nosync_minus_1_pct"]) <= 3 for p in pk))
        add("E2-3a", "prefill sync on vs corrected sync-off prefill within 20 ms at every keep",
            [round(p["prefill_sync_minus_corrected_ms"], 1) for p in pk],
            all(abs(p["prefill_sync_minus_corrected_ms"]) <= 20 for p in pk))
        share = e2r["fresh"]["sync"]["fit_vs_prompt_tokens"]["prefill"]["C_share_of_unpruned"] * 100
        add("E2-3b", "fixed share of the sync-on fit within [14.3, 21.8]% and within 3 points of 17.4%",
            round(share, 2), 14.3 <= share <= 21.8 and abs(share - 17.4) <= 3)
        ws = e2r["warm_client"]["metal_sync"]
        if ws:
            add("E2-4", "warm Metal, sync on: encoder window within 10 ms of later-encode-alone",
                [round(r["encoder_sync_minus_alone_later_ms"], 1) for r in ws],
                all(abs(r["encoder_sync_minus_alone_later_ms"]) <= 10 for r in ws))
        for arm in ("metal_sync", "metal_nosync", "cpu_nosync"):
            rows = e2r["warm_client"][arm]
            if rows and all(r["client_minus_server_prompt_ms_mean"] is not None for r in rows):
                vals = [r["client_minus_server_prompt_ms_mean"] for r in rows]
                add(f"E2-5 {arm}", "client TTFT minus server prompt_ms varies by < 10 ms across keeps",
                    [round(x, 1) for x in vals], max(vals) - min(vals) < 10)
                last = rows[-1]
                if last.get("speedup_client_ttft"):
                    rel_ = last["speedup_client_ttft"] / last["speedup_prompt_ms"] - 1
                    add(f"E2-6 {arm}", "client-TTFT speedup at the lowest keep within 5% of the prompt_ms speedup",
                        round(100 * rel_, 2), abs(rel_) <= 0.05)
    e5r = res.get("e5")
    if e5r:
        cd = [d["prefill_long_minus_short_ms"] for d in e5r["cpu"]["same_session_differences"]]
        add("E5-1 CPU", "prefill(99-token) - prefill(17-token) within 780-1,080 ms at every keep (same session)",
            [round(x) for x in cd], all(780 <= x <= 1080 for x in cd))
        md_ = e5r["metal_sync"]["mean_prefill_difference_ms"]
        add("E5-1 Metal", "mean difference < 60 ms supports the staircase; > 100 ms supports the line",
            round(md_, 1), True if md_ < 60 else (False if md_ > 100 else None))
        sc = e5r["cpu"]["speedup_prefill_keep005_long"]
        add("E5-2 CPU", "prefill speedup at 5% keep with the long prompt 3.5-4.3x", round(sc, 2), 3.5 <= sc <= 4.3)
        sm = e5r["metal_sync"]["speedup_prefill_keep005_long"]
        add("E5-2 Metal", "prefill speedup at 5% keep with the long prompt 3.4-4.0x (if staircase)", round(sm, 2),
            3.4 <= sm <= 4.0)
    b = res.get("builds")
    if b:
        for name in ("cpu", "metal"):
            x = b[f"stock_vs_patched_{name}_keep1"]
            add(f"stock-prefill {name}", "prefill within 3% (stock vs patched, keep 1.0)",
                round(x["prefill_patched_over_stock_minus_1_pct"], 2), abs(x["prefill_patched_over_stock_minus_1_pct"]) <= 3)
            add(f"stock-encoder {name}", "encoder 2-8% shorter in the stock build", round(x["encoder_stock_shorter_pct"], 2),
                2 <= x["encoder_stock_shorter_pct"] <= 8)
        for k in ("1", "0.05"):
            x = b[f"old_vs_new_metal_keep{k}"]
            add(f"old-vs-new keep{k}", "TTFT within 3% (old vs new build, Metal, no sync)",
                round(x["ttft_new_over_old_minus_1_pct"], 2), abs(x["ttft_new_over_old_minus_1_pct"]) <= 3)
    e2b = res.get("e2_p18")
    if e2b:
        pk = e2b["fresh_per_keep"]
        add("P18 E2-1", "fresh Metal, sync on: logged encoder within 10 ms of first-encode-alone at every keep",
            [round(p["encoder_sync_minus_alone_first_ms"], 1) for p in pk],
            all(abs(p["encoder_sync_minus_alone_first_ms"]) <= 10 for p in pk))
        add("P18 E2-2", "TTFT sync on vs off within 3% at every keep",
            [round(p["ttft_sync_over_nosync_minus_1_pct"], 2) for p in pk],
            all(abs(p["ttft_sync_over_nosync_minus_1_pct"]) <= 3 for p in pk))
        add("P18 E2-3a", "prefill sync on vs corrected sync-off prefill within 20 ms at every keep",
            [round(p["prefill_sync_minus_corrected_ms"], 1) for p in pk],
            all(abs(p["prefill_sync_minus_corrected_ms"]) <= 20 for p in pk))
        ws = e2b["warm_client"]["metal_sync"]
        if ws:
            add("P18 E2-4", "warm Metal, sync on: encoder window within 10 ms of later-encode-alone",
                [round(r["encoder_sync_minus_alone_later_ms"], 1) for r in ws],
                all(abs(r["encoder_sync_minus_alone_later_ms"]) <= 10 for r in ws))
        for arm in ("metal_sync", "metal_nosync"):
            rows = e2b["warm_client"][arm]
            if rows and all(r["client_minus_server_prompt_ms_mean"] is not None for r in rows):
                vals = [r["client_minus_server_prompt_ms_mean"] for r in rows]
                add(f"P18 E2-5 {arm}", "client TTFT minus server prompt_ms varies by < 10 ms across keeps",
                    [round(x, 1) for x in vals], max(vals) - min(vals) < 10)
        if e2r:
            s17 = e2r["fresh"]["sync"]["fit_vs_prompt_tokens"]["prefill"]["C_share_of_unpruned"] * 100
            s18 = e2b["fresh"]["sync"]["fit_vs_prompt_tokens"]["prefill"]["C_share_of_unpruned"] * 100
            add("P18 rep", "sync-on fixed share of P18 within 3 points of P17", [round(s17, 2), round(s18, 2)], abs(s18 - s17) <= 3)
    e7r = res.get("e7")
    if e7r:
        fc = (e7r.get("master_cpu_first_call") or {}).get("first_call_ms_run_range")
        if fc:
            add("M1", "current master, M5 CPU: first decode call above 400 ms in the cell", [round(x) for x in fc], min(fc) > 400)
        mb = (e7r.get("master_bench_m5metal") or {}).get("rows")
        if mb and 128 in mb and 129 in mb:
            add("M2", "current master, Metal llama-bench: step from 128 to 129 tokens above 50 ms",
                round(mb[129] - mb[128], 1), mb[129] - mb[128] > 50)
    e1r = res.get("e1")
    if e1r and e1r.get("textvqa_ocr"):
        rows = {r["keep"]: r for r in e1r["textvqa_ocr"]}
        ok = all(rows[k]["cls_minus_random_pp"] >= 2 and rows[k]["ci95_pp_image_clustered"][0] > 0 for k in (0.1, 0.05))
        add("R1", "TextVQA (OCR): [CLS] - random >= 2 points with image-clustered CI above 0 at keep 0.1 and 0.05",
            {k: [round(rows[k]["cls_minus_random_pp"], 2), [round(x, 2) for x in rows[k]["ci95_pp_image_clustered"]]]
             for k in rows}, ok)
        add("R1b", "TextVQA (OCR): [CLS] - random >= 0 at keep 0.25", round(rows[0.25]["cls_minus_random_pp"], 2),
            rows[0.25]["cls_minus_random_pp"] >= 0)
        add("R4", "seeds differ by < 1.5 points on TextVQA at each keep",
            {k: round(rows[k]["seed_spread_pp"], 2) for k in rows}, all(rows[k]["seed_spread_pp"] < 1.5 for k in rows))
    if e1r and e1r.get("pope"):
        vals = {r["keep"]: (round(r["accuracy"]["cls_minus_random_pp"], 2), round(r["f1"]["cls_minus_random_pp"], 2))
                for r in e1r["pope"]}
        add("R2", "POPE: [CLS] - random in accuracy and F1 within +-2 points at every keep", vals,
            all(abs(a) <= 2 and abs(f) <= 2 for a, f in vals.values()))
    if e1r and e1r.get("textvqa_no_ocr_seed1") and e1r.get("textvqa_ocr"):
        no = {r["keep"]: r["cls_minus_random_pp"] for r in e1r["textvqa_no_ocr_seed1"]}
        oc = {r["keep"]: r["cls_minus_random_pp"] for r in e1r["textvqa_ocr"]}
        add("R3", "the [CLS] - random gap without OCR exceeds the gap with OCR at keep 0.1 and 0.05",
            {k: [round(no[k], 2), round(oc[k], 2)] for k in (0.1, 0.05)}, all(no[k] > oc[k] for k in (0.1, 0.05)))
    return v


def main():
    res = {"tag": "finalization_analysis", "timestamp": datetime.datetime.now().strftime("%Y%m%d-%H%M%S"),
           "design": "NOTES.md Amendments 15-19"}
    for name, fn in (("gates", gates), ("e2", e2), ("e2_p18", lambda: e2("p18")), ("e5", e5), ("builds", builds),
                     ("e1", e1), ("e7", e7)):
        try:
            res[name] = fn()
        except FileNotFoundError as e:
            res[name] = None
            res.setdefault("missing", []).append(f"{name}: {e}")
    res["predictions"] = verdicts(res)
    out = RES / f"{res['timestamp']}_finalization_analysis.json"
    out.write_text(json.dumps(res, indent=1, default=float))
    print("wrote", FA.rel(out))
    for p in res["predictions"]:
        print(f"  {p['id']:22s} {str(p['verdict']):8s} {p['measured']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
