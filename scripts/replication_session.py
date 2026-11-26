#!/usr/bin/env python3
"""One timing session on one machine, with the cells in an order fixed by a seed.

Block A (tags p11_*): a replication of the M5 comparison. Fresh-process sweeps on the CPU and the
Metal build, warm-server cells on both, llama-bench on both, and a few exploratory llama-bench
runs about the cost of a decode call. All invocations run in ONE random permutation, so CPU and
GPU, fresh and warm are interleaved and drift over the session is not tied to the token count.

Block B (tags p10_*, p10r2_*): the weight-repacking test. Control (default) and treatment
(--no-repack) alternate cell by cell on the build without the BLAS backend; Q4_K_M runs in two
rounds with the order inside each pair reversed in the second round.

Design, predictions and the reasons are in NOTES.md, "Amendment 11 ... and Amendment 10c".

Every cell is run through the existing scripts (sweep_prune.py -> bench_baseline.py,
bench_server_warm.py, bench_prefill_scaling.py) with the frozen flags, so the result files have
the usual format. This driver adds:
  results/<ts>_p11_session.json     schedule, and per invocation: start/end time, exit code,
                                    power source, load, swap and memory pressure before it
  results/<ts>_p11_vm_stat_1s.txt   `vm_stat 1` with an epoch timestamp per line (one light
                                    extra process for the whole session)
It refuses to start a cell when the machine is not on AC power, and stops.

    .venv/bin/python scripts/replication_session.py --dry-run        # print the schedule only
    caffeinate -i .venv/bin/python scripts/replication_session.py    # run both blocks
"""

import argparse
import datetime
import json
import os
import random
import signal
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
PY = sys.executable
KEEPS = ["1.0", "0.75", "0.5", "0.25", "0.1", "0.05"]
SCALING_N = [593, 449, 305, 161, 75, 46]
SMALL_N = [5, 12, 17, 29, 46, 58, 75]
BUILD_FLAGS = {
    "cpu": "cmake -DCMAKE_BUILD_TYPE=Release -DGGML_METAL=OFF (CPU + Accelerate/BLAS)",
    "metal": "cmake -DCMAKE_BUILD_TYPE=Release -DGGML_METAL=ON (Metal, -ngl 99)",
    "noblas": "cmake -DCMAKE_BUILD_TYPE=Release -DGGML_METAL=OFF -DGGML_BLAS=OFF (CPU, no BLAS backend)",
}


def g(keep: str) -> str:
    return f"{float(keep):g}"


def sh(cmd: str) -> str:
    try:
        return subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=30).stdout.strip()
    except Exception as e:  # a missing tool must not stop a session
        return f"(failed: {e})"


def machine_state() -> dict:
    return {"time": datetime.datetime.now().isoformat(timespec="seconds"), "epoch": time.time(),
            "power": sh("pmset -g batt | head -1"), "load_avg_1_5_15": list(os.getloadavg()),
            "swapusage": sh("sysctl -n vm.swapusage"), "memory_pressure": sh("memory_pressure | tail -1"),
            "vm_stat": sh("vm_stat")}


def build_schedule(args):
    rng = random.Random(args.seed)
    L = args.llama_repo
    bins = {"cpu": f"{L}/{args.cpu_build}/bin", "metal": f"{L}/{args.metal_build}/bin",
            "noblas": f"{L}/{args.noblas_build}/bin"}
    ptag = {"cpu": f"{args.machine_tag}-cpu", "metal": f"{args.machine_tag}-metal",
            "noblas": f"{args.machine_tag}-cpu-noblas"}
    desc = {b: f"{BUILD_FLAGS[b]}, {args.build_note}" for b in bins}
    model = {q: str(REPO_ROOT / f"models/llava-v1.5-7b-{q}.gguf") for q in ("Q4_K_M", "Q8_0")}
    gpu = ["--extra-arg=-ngl", "--extra-arg=99"]

    def fresh(build, keep, prefix, quant="Q4_K_M", extra=()):
        return [PY, "scripts/sweep_prune.py", "--bin", f"{bins[build]}/llama-mtmd-cli", "--llama-repo", L,
                "--model", model[quant], "--ratios", keep, "--cooldown-s", str(args.cooldown_s),
                "--tag-prefix", prefix, "--platform-tag", ptag[build], "--build-desc", desc[build], *extra]

    def warm(build, keep, prefix, extra=()):
        return [PY, "scripts/bench_server_warm.py", "--server-bin", f"{bins[build]}/llama-server",
                "--llama-repo", L, "--model", model["Q4_K_M"], "--visual-keep", keep,
                "--cooldown-s", str(args.cooldown_s), "--tag", f"{prefix}_keep{g(keep)}",
                "--platform-tag", ptag[build], "--build-desc", desc[build], *extra]

    def bench(build, n_list, tag, n_batch=2048):
        return [PY, "scripts/bench_prefill_scaling.py", "--bench-bin", f"{bins[build]}/llama-bench",
                "--llama-repo", L, "--model", model["Q4_K_M"], "--n-prompt", ",".join(str(n) for n in n_list),
                "--n-batch", str(n_batch), "--n-gpu-layers", "99" if build == "metal" else "0",
                "--tag", tag, "--platform-tag", ptag[build], "--build-desc", desc[build]]

    a = []
    for keep in KEEPS:
        a.append({"kind": "fresh", "backend": "cpu", "keep": keep, "tag": f"p11_m5cpu_Q4_K_M_keep{g(keep)}",
                  "cmd": fresh("cpu", keep, "p11_m5cpu_Q4_K_M")})
        a.append({"kind": "fresh", "backend": "metal", "keep": keep, "tag": f"p11_metal_keep{g(keep)}",
                  "cmd": fresh("metal", keep, "p11_metal", extra=gpu)})
        a.append({"kind": "warm", "backend": "cpu", "keep": keep, "tag": f"p11_warm_m5cpu_keep{g(keep)}",
                  "cmd": warm("cpu", keep, "p11_warm_m5cpu")})
        a.append({"kind": "warm", "backend": "metal", "keep": keep, "tag": f"p11_warm_m5metal_keep{g(keep)}",
                  "cmd": warm("metal", keep, "p11_warm_m5metal", extra=gpu)})
    for build, name in (("cpu", "m5cpu"), ("metal", "m5metal")):
        ns = SCALING_N[:]
        rng.shuffle(ns)
        a.append({"kind": "llama-bench", "backend": build, "n_prompt": ns, "tag": f"p11_scaling_{name}",
                  "cmd": bench(build, ns, f"p11_scaling_{name}")})
        ns = SMALL_N[:]
        rng.shuffle(ns)
        a.append({"kind": "llama-bench small batches (exploratory)", "backend": build, "n_prompt": ns,
                  "tag": f"p11_small_{name}", "cmd": bench(build, ns, f"p11_small_{name}")})
        for nb in ((2048, 297, 198, 119, 60) if build == "metal" else (2048, 198, 60)):
            a.append({"kind": "llama-bench split into decode calls (exploratory)", "backend": build,
                      "n_prompt": [593], "n_batch": nb, "decode_calls": -(-593 // nb),
                      "tag": f"p11_split_{name}_b{nb}", "cmd": bench(build, [593], f"p11_split_{name}_b{nb}", nb)})
    rng.shuffle(a)
    for c in a:
        c["block"] = "A"

    norepack = ["--extra-arg=--no-repack"]
    b = []

    def pair(prefix_round, quant, keep, treatment_first):
        ctl = {"kind": "fresh", "backend": "noblas", "arm": "control (repacking on)", "quant": quant, "keep": keep,
               "tag": f"{prefix_round}_repack_noblas_m5cpu_{quant}_keep{g(keep)}",
               "cmd": fresh("noblas", keep, f"{prefix_round}_repack_noblas_m5cpu_{quant}", quant)}
        trt = {"kind": "fresh", "backend": "noblas", "arm": "treatment (--no-repack)", "quant": quant, "keep": keep,
               "tag": f"{prefix_round}_norepack_noblas_m5cpu_{quant}_keep{g(keep)}",
               "cmd": fresh("noblas", keep, f"{prefix_round}_norepack_noblas_m5cpu_{quant}", quant, norepack)}
        return [trt, ctl] if treatment_first else [ctl, trt]

    for keep in ("1.0", "0.25", "0.05"):
        b += pair("p10", "Q4_K_M", keep, treatment_first=False)
    for keep in ("1.0", "0.25", "0.05"):
        b += pair("p10r2", "Q4_K_M", keep, treatment_first=True)
    for keep in ("1.0", "0.05"):
        b += pair("p10", "Q8_0", keep, treatment_first=False)
    for keep in ("1.0", "0.25", "0.05"):
        b.append({"kind": "fresh (exploratory)", "backend": "cpu", "arm": "--no-repack on the standard build",
                  "quant": "Q4_K_M", "keep": keep, "tag": f"p10_norepack_blas_m5cpu_Q4_K_M_keep{g(keep)}",
                  "cmd": fresh("cpu", keep, "p10_norepack_blas_m5cpu_Q4_K_M", "Q4_K_M", norepack)})
    for c in b:
        c["block"] = "B"

    sched = [c for c in a + b if c["block"] in args.blocks.split(",")]
    for i, c in enumerate(sched):
        c["index"] = i
    return sched


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--llama-repo", default=os.environ.get("LLAMA_CPP_DIR", "../llama.cpp"))
    ap.add_argument("--cpu-build", default="build-prune")
    ap.add_argument("--metal-build", default="build-prune-metal")
    ap.add_argument("--noblas-build", default="build-prune-noblas")
    ap.add_argument("--machine-tag", default="apple-m5-air")
    ap.add_argument("--build-note", default="fork 82f2ccb5c, Apple M5 MacBook Air")
    ap.add_argument("--seed", type=int, default=20261115)
    ap.add_argument("--blocks", default="A,B")
    ap.add_argument("--cooldown-s", type=float, default=30.0)
    ap.add_argument("--idle-s", type=float, default=600.0, help="idle time before the first cell")
    ap.add_argument("--allow-battery", action="store_true", help="do not stop when the charger is out")
    ap.add_argument("--out-dir", default="results", help="where the session log and the vm_stat file go")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    os.chdir(REPO_ROOT)

    sched = build_schedule(args)
    if args.dry_run:
        for c in sched:
            print(f"{c['index']:2d} {c['block']} {c['tag']:44s} {c['kind']}")
        print(f"{len(sched)} invocations; first command:\n  " + " ".join(sched[0]["cmd"]))
        return

    ts = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    out_dir = REPO_ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / f"{ts}_p11_session.json"
    vm_path = out_dir / f"{ts}_p11_vm_stat_1s.txt"
    session = {"tag": "p11_session", "timestamp": ts, "seed": args.seed, "blocks": args.blocks,
               "design": "NOTES.md, Amendment 11 and Amendment 10c",
               "argv": sys.argv, "idle_s_before_first_cell": args.idle_s,
               "vm_stat_file": str(vm_path.relative_to(REPO_ROOT)),
               "state_at_start": machine_state(), "invocations": []}

    def save():
        tmp = log_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(session, indent=1))
        tmp.replace(log_path)

    save()
    print(f"[session] {len(sched)} invocations, log {log_path.name}; idling {args.idle_s:.0f} s", flush=True)
    time.sleep(args.idle_s)
    vm_path.write_text(f"# vm_stat 1 with an epoch timestamp per line; started {datetime.datetime.now().isoformat()}\n")
    sampler = subprocess.Popen(
        "vm_stat 1 | perl -MTime::HiRes=time -ne 'BEGIN{$|=1} printf \"%.3f %s\", time, $_' >> " + f"'{vm_path}'",
        shell=True, start_new_session=True)
    try:
        for c in sched:
            state = machine_state()
            rec = {**c, "state_before": state}
            if "AC Power" not in state["power"] and not args.allow_battery:
                rec["skipped"] = "not on AC power; session stopped"
                session["invocations"].append(rec)
                session["stopped"] = rec["skipped"]
                save()
                print(f"[session] {c['tag']}: {rec['skipped']}", flush=True)
                return 2
            print(f"[session] {c['index'] + 1}/{len(sched)} {c['tag']} start {state['time']}", flush=True)
            rec["start_epoch"] = time.time()
            out = REPO_ROOT / "scratch" / "logs"
            out.mkdir(parents=True, exist_ok=True)
            with open(out / f"{c['tag']}.log", "a") as fh:
                rec["exit_code"] = subprocess.run(c["cmd"], stdout=fh, stderr=subprocess.STDOUT).returncode
            rec["end_epoch"] = time.time()
            session["invocations"].append(rec)
            save()
            print(f"[session] {c['tag']} exit {rec['exit_code']} after {rec['end_epoch'] - rec['start_epoch']:.0f} s",
                  flush=True)
        session["state_at_end"] = machine_state()
        save()
    finally:
        try:
            os.killpg(sampler.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
