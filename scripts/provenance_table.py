#!/usr/bin/env python3
"""Row / session / encoder-time provenance of every latency cell used in the analysis.

For each cell of each fresh-process sweep and warm-server sweep in the latest
results/*_followup_analysis.json and results/*_finalization_analysis.json it lists: the
configuration key, keep ratio, K, the cell's result file, its start time, the session it belongs
to, its position in a randomized session (where a session file records the order), the encoder
time used for prefill, the power source, the number of timed runs, and where the paper uses it.
Writes results/<timestamp>_provenance_table.csv and .md (never overwrites). Reads only.

    .venv/bin/python scripts/provenance_table.py
"""
import csv
import datetime
import glob
import json
import re
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
RES = REPO / "results"

# where the paper uses each configuration key (cold_latency / warm_latency keys and new prefixes)
PAPER_USE = {
    "july_m4_cpu": "Table 2 (M4 Pro CPU); Table 15",
    "july_x86_cpu": "Table 2 (x86 CPU); Table 15",
    "july_p100_cuda": "Table 2 (P100); Table 15",
    "m5_cpu_Q4_K_M_p11": "Table 2 and Table 3 (M5 CPU); Table 16",
    "m5_metal_Q4_K_M_p11": "Table 2 and Table 3 (M5 GPU, Metal; logged encoder time, validated by P17)",
    "m5_metal_Q4_K_M_p11_encalone": "Appendix (withdrawn correction: encoder time measured alone)",
    "m5_cpu_Q8_0_rep2": "Table 2 and Table 3 (Q8_0)", "m5_cpu_Q2_K_rep2": "Table 2 and Table 3 (Q2_K)",
    "m5_cpu_Q4_K_M": "Table 17 (first session)", "m5_metal_Q4_K_M": "Table 17 (first session)",
    "m5_cpu_Q4_K_M_rep2": "Table 17 (second session, battery)", "m5_cpu_Q4_K_M_rep3": "Table 17 (third session)",
    "m5_cpu_Q8_0": "Table 17", "m5_cpu_Q2_K": "Table 17", "m5_cpu_Q4_K_M_t4": "Appendix (threads = 4)",
    "p17_metal_sync": "timer validation (P17): fresh, sync on", "p17_metal_nosync": "timer validation (P17): fresh, sync off",
    "p17_m5cpu_long": "second prompt length (P17), CPU", "p17_metal_long_sync": "second prompt length (P17), Metal",
    "p17_m5cpu_short": "second prompt length (P17), same-session CPU reference",
    "p18_metal_sync": "timer validation repeat (P18): fresh, sync on", "p18_metal_nosync": "timer validation repeat (P18): fresh, sync off",
}
PAPER_USE_WARM = {
    "m5_cpu_Q4_K_M_p11": "Table 3 (warm server, M5 CPU)",
    "m5_metal_Q4_K_M_p11": "Table 3 (warm server, Metal; logged window, too long: see P17)",
    "m5_metal_Q4_K_M_p11_encalone": "Table 3 (warm server, Metal; encoder time measured alone, validated by P17)",
    "m5_cpu_Q4_K_M": "Table 13 (first session)", "m5_metal_Q4_K_M": "Table 13 (first session)",
    "m5_metal_Q4_K_M_encalone": "Table 13 (first session, encoder time measured alone)",
}
# M5 sessions of 2026-11-15/16 by start time of the cell (local time stamps in the file names)
M5_WINDOWS = [("20261115-121300", "20261115-143300", "M5 S1"), ("20261115-143400", "20261115-153400", "M5 S2"),
              ("20261115-181900", "20261115-193200", "M5 S3"), ("20261115-230100", "20261116-015400", "M5 S4")]


def latest(pattern):
    fs = sorted(glob.glob(str(RES / pattern)))
    return fs[-1] if fs else None


def session_orders():
    order = {}
    for sf in sorted(glob.glob(str(RES / "*_session.json"))):
        s = json.loads(Path(sf).read_text())
        for i, inv in enumerate(s.get("invocations", []) or [], 1):
            if isinstance(inv, dict) and "tag" in inv:
                order[inv["tag"]] = (s.get("tag", Path(sf).stem), Path(sf).name, i, s.get("seed"),
                                     inv.get("env") or {})
    return order


def session_label(ts, key, prefix):
    if ts.startswith("202607"):
        return f"July 2026 ({key.replace('july_', '')})"
    for lo, hi, name in M5_WINDOWS:
        if lo <= ts <= hi:
            return name
    m = re.match(r"(p1[78])_", prefix)
    return f"session {m.group(1).upper()}" if m else f"outside the named sessions ({ts[:8]})"


def power_of(kind, key, r, power):
    v = power.get(f"{'warm' if kind == 'warm' else 'cold'}:{key}")
    if isinstance(v, dict):
        return v.get(f"{r['keep']:g}") or v.get(str(r["keep"])) or ""
    if isinstance(v, list) and v:
        return "; ".join(v)
    p = r.get("power")
    return p.get("source", "") if isinstance(p, dict) else (p or "")


def main():
    fa = json.loads(Path(latest("*_followup_analysis.json")).read_text())
    fin_path = latest("*_finalization_analysis.json")
    fin = json.loads(Path(fin_path).read_text()) if fin_path else {}
    order = session_orders()
    power = fa.get("power_source_by_sweep", {})
    rows = []

    def add(key, kind, cfg, enc_label):
        prefix = cfg["prefix"]
        for r in cfg["rows"]:
            src = r.get("source", "")
            m = re.search(r"(\d{8}-\d{6})_", src)
            ts = m.group(1) if m else ""
            tag = f"{prefix}_keep{r['keep']:g}" if kind == "fresh" else Path(src).stem.split("_", 1)[1]
            sess = order.get(tag)
            rows.append({
                "configuration_key": key, "regime": kind, "keep": r["keep"], "K": r["K"],
                "result_file": src, "cell_start_local": ts,
                "session": session_label(ts, key, prefix),
                "randomized_session_file": sess[1] if sess else "",
                "position_in_session": sess[2] if sess else "",
                "session_seed": sess[3] if sess else "",
                "env_switches": ";".join(f"{k}={v}" for k, v in (sess[4] if sess else {}).items()),
                "encoder_time_used": r.get("encoder_time_source", enc_label),
                "power": power_of(kind, key, r, power),
                "timed_runs": r.get("n_runs", ""),
                "paper_use": (PAPER_USE_WARM if kind == "warm" else PAPER_USE).get(key, "not used in a table"),
            })

    for key, cfg in fa["cold_latency"].items():
        add(key, "fresh", cfg, "logged in the same run")
    for key, cfg in (fa.get("warm_latency") or {}).items():
        if isinstance(cfg, dict) and cfg.get("rows"):
            add(key, "warm", cfg, "logged by the server")
    e2 = (fin.get("e2") or {}).get("fresh") or {}
    for arm, key in (("sync", "p17_metal_sync"), ("nosync", "p17_metal_nosync")):
        if e2.get(arm):
            add(key, "fresh", e2[arm], "logged in the same run")
    e2b = (fin.get("e2_p18") or {}).get("fresh") or {}
    for arm, key in (("sync", "p18_metal_sync"), ("nosync", "p18_metal_nosync")):
        if e2b.get(arm):
            add(key, "fresh", e2b[arm], "logged in the same run")
    e5 = fin.get("e5") or {}
    for name, key in (("cpu", "p17_m5cpu_long"), ("metal_sync", "p17_metal_long_sync")):
        if e5.get(name):
            add(key, "fresh", e5[name]["long"], "logged in the same run")
    if e5.get("cpu"):
        add("p17_m5cpu_short", "fresh", e5["cpu"]["short"], "logged in the same run")

    ts = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    out = RES / f"{ts}_provenance_table.csv"
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    md = RES / f"{ts}_provenance_table.md"
    cols = ["configuration_key", "regime", "keep", "K", "session", "position_in_session", "encoder_time_used",
            "power", "timed_runs", "paper_use", "result_file"]
    lines = ["# Provenance of every latency cell", "",
             f"Generated {ts} by `scripts/provenance_table.py` from `{Path(latest('*_followup_analysis.json')).name}`"
             + (f" and `{Path(fin_path).name}`" if fin_path else "") + ".", "",
             "| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in rows:
        lines.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
    md.write_text("\n".join(lines) + "\n")
    print(f"wrote {out.relative_to(REPO)} and {md.name}: {len(rows)} rows, "
          f"{sum(1 for r in rows if r['position_in_session'] != '')} with a recorded position in a randomized session")


if __name__ == "__main__":
    main()
