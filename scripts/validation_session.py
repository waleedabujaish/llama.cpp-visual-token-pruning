#!/usr/bin/env python3
"""Timing session P17 (and its replication P18): validation of the GPU encoder timer, a second
prompt length, and two build comparisons, all cells in ONE random order fixed by a seed.

Design, predictions and reasons: NOTES.md, "Amendment 16" (P17) and "Amendment 18" (P18).

Cells (tags p17_* or p18_*):
  E2  Metal, fresh processes: new build with VTP_SYNC_BEFORE_ENCODE=1 and without it, six keeps each.
      Metal and CPU, warm server, streamed responses (client-side TTFT): Metal with and without the
      sync, six keeps each; CPU without it at keep 1.0, 0.25, 0.05.
  E5  the 99-text-token prompt: fresh CPU (six keeps) and fresh Metal with the sync (six keeps);
      fresh CPU with the 17-token prompt at keep 1.0, 0.25, 0.05 (same-session comparison);
      llama-bench single decode calls of 5, 12, 17, 94 and 99 tokens on both backends.
  stock vs patched at keep 1.0, fresh: stock upstream e8f19cc0a (no patches) on CPU and Metal.
  old vs new build, fresh Metal: the build that made the existing data at keep 1.0 and 0.05.

Every cell goes through the existing scripts (sweep_prune.py -> bench_baseline.py,
bench_server_warm.py, bench_prefill_scaling.py), so result files have the usual format. Adds
results/<ts>_<prefix>session.json (schedule, per invocation start/end, exit code, environment
switches, machine state) and results/<ts>_<prefix>vm_stat_1s.txt. Refuses to start a cell off AC.

    .venv/bin/python scripts/validation_session.py --dry-run
    caffeinate -i .venv/bin/python scripts/validation_session.py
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
sys.path.insert(0, str(REPO_ROOT / "scripts"))
from replication_session import g, machine_state  # noqa: E402

PY = sys.executable
KEEPS = ["1.0", "0.75", "0.5", "0.25", "0.1", "0.05"]
LONG_PROMPT = ("Describe the image in detail. Mention every object you can see, its color, its position in "
               "the scene and how it relates to the other objects. Also describe the lighting, the setting and "
               "the mood of the scene, and any text that is visible. Write in full sentences and do not leave out "
               "small details in the background or near the edges of the image. Finally, say what the image is "
               "most likely about.")
BENCH_N = [5, 12, 17, 94, 99]
SYNC = {"VTP_SYNC_BEFORE_ENCODE": "1"}


def build_schedule(args):
    rng = random.Random(args.seed)
    L, LS = args.llama_repo, args.stock_repo
    P = args.prefix
    bins = {"cpu": f"{L}/{args.cpu_build}/bin", "metal": f"{L}/{args.metal_build}/bin",
            "oldmetal": f"{L}/{args.old_metal_build}/bin",
            "stockcpu": f"{LS}/{args.stock_cpu_build}/bin", "stockmetal": f"{LS}/{args.stock_metal_build}/bin"}
    repo = {"cpu": L, "metal": L, "oldmetal": L, "stockcpu": LS, "stockmetal": LS}
    ptag = {"cpu": f"{args.machine_tag}-cpu", "metal": f"{args.machine_tag}-metal",
            "oldmetal": f"{args.machine_tag}-metal", "stockcpu": f"{args.machine_tag}-cpu",
            "stockmetal": f"{args.machine_tag}-metal"}
    desc = {"cpu": "cmake -DCMAKE_BUILD_TYPE=Release -DGGML_METAL=OFF (CPU + Accelerate/BLAS), fork f5ec5cad1",
            "metal": "cmake -DCMAKE_BUILD_TYPE=Release -DGGML_METAL=ON (Metal, -ngl 99), fork f5ec5cad1",
            "oldmetal": "cmake -DCMAKE_BUILD_TYPE=Release -DGGML_METAL=ON (Metal, -ngl 99), fork 82f2ccb5c "
                        "(the build that made the existing data)",
            "stockcpu": "cmake -DCMAKE_BUILD_TYPE=Release -DGGML_METAL=OFF (CPU + Accelerate/BLAS), stock e8f19cc0a, "
                        "no patches",
            "stockmetal": "cmake -DCMAKE_BUILD_TYPE=Release -DGGML_METAL=ON (Metal, -ngl 99), stock e8f19cc0a, "
                          "no patches"}
    gpu = {"cpu": [], "stockcpu": [], "metal": ["--extra-arg=-ngl", "--extra-arg=99"],
           "oldmetal": ["--extra-arg=-ngl", "--extra-arg=99"], "stockmetal": ["--extra-arg=-ngl", "--extra-arg=99"]}
    model = str(REPO_ROOT / "models/llava-v1.5-7b-Q4_K_M.gguf")
    note = f" ({args.machine_note})"

    def fresh(b, keep, prefix, prompt=None):
        cmd = [PY, "scripts/sweep_prune.py", "--bin", f"{bins[b]}/llama-mtmd-cli", "--llama-repo", repo[b],
               "--model", model, "--ratios", keep, "--cooldown-s", str(args.cooldown_s), "--tag-prefix", prefix,
               "--platform-tag", ptag[b], "--build-desc", desc[b] + note, *gpu[b]]
        return cmd + (["--prompt", prompt] if prompt else [])

    def stock_fresh(b, tag):  # stock upstream has no --visual-keep flags: call bench_baseline.py directly
        return [PY, "scripts/bench_baseline.py", "--bin", f"{bins[b]}/llama-mtmd-cli", "--llama-repo", repo[b],
                "--model", model, "--cooldown-s", str(args.cooldown_s), "--warmup", "1", "--runs", "5",
                "--tag", tag, "--platform-tag", ptag[b], "--build-desc", desc[b] + note, *gpu[b]]

    def warm(b, keep, tag):
        return [PY, "scripts/bench_server_warm.py", "--server-bin", f"{bins[b]}/llama-server", "--llama-repo",
                repo[b], "--model", model, "--visual-keep", keep, "--cooldown-s", str(args.cooldown_s), "--stream",
                "--tag", tag, "--platform-tag", ptag[b], "--build-desc", desc[b] + note, *gpu[b]]

    def bench(b, ns, tag):
        return [PY, "scripts/bench_prefill_scaling.py", "--bench-bin", f"{bins[b]}/llama-bench", "--llama-repo",
                repo[b], "--model", model, "--n-prompt", ",".join(str(n) for n in ns), "--n-batch", "2048",
                "--n-gpu-layers", "99" if "metal" in b else "0", "--tag", tag, "--platform-tag", ptag[b],
                "--build-desc", desc[b] + note]

    a = []

    def add(kind, b, tag, cmd, env=None, **kw):
        a.append({"kind": kind, "backend": b, "tag": tag, "cmd": cmd, "env": env or {}, **kw})

    for k in KEEPS:
        add("E2 fresh, sync on", "metal", f"{P}_metal_sync_keep{g(k)}", fresh("metal", k, f"{P}_metal_sync"), SYNC, keep=k)
        add("E2 fresh, sync off", "metal", f"{P}_metal_nosync_keep{g(k)}", fresh("metal", k, f"{P}_metal_nosync"), keep=k)
        add("E2 warm streamed, sync on", "metal", f"{P}_warm_metal_sync_keep{g(k)}",
            warm("metal", k, f"{P}_warm_metal_sync_keep{g(k)}"), SYNC, keep=k)
        add("E2 warm streamed, sync off", "metal", f"{P}_warm_metal_nosync_keep{g(k)}",
            warm("metal", k, f"{P}_warm_metal_nosync_keep{g(k)}"), keep=k)
        if not args.replication:
            add("E5 fresh, 99-token prompt", "cpu", f"{P}_m5cpu_long_keep{g(k)}",
                fresh("cpu", k, f"{P}_m5cpu_long", LONG_PROMPT), keep=k)
            add("E5 fresh, 99-token prompt, sync on", "metal", f"{P}_metal_long_sync_keep{g(k)}",
                fresh("metal", k, f"{P}_metal_long_sync", LONG_PROMPT), SYNC, keep=k)
    if not args.replication:
        for k in ("1.0", "0.25", "0.05"):
            add("E2 warm streamed (CPU)", "cpu", f"{P}_warm_m5cpu_keep{g(k)}", warm("cpu", k, f"{P}_warm_m5cpu_keep{g(k)}"),
                keep=k)
            add("E5 fresh, 17-token prompt (same-session reference)", "cpu", f"{P}_m5cpu_short_keep{g(k)}",
                fresh("cpu", k, f"{P}_m5cpu_short"), keep=k)
        for b, name in (("cpu", "m5cpu"), ("metal", "m5metal")):
            ns = BENCH_N[:]
            rng.shuffle(ns)
            add("E5 llama-bench single decode calls", b, f"{P}_textcalls_{name}", bench(b, ns, f"{P}_textcalls_{name}"),
                n_prompt=ns)
        add("stock upstream, keep 1.0 (no pruning flags)", "stockcpu", f"{P}_stock_m5cpu_keep1",
            stock_fresh("stockcpu", f"{P}_stock_m5cpu_keep1"))
        add("stock upstream, keep 1.0 (no pruning flags)", "stockmetal", f"{P}_stock_metal_keep1",
            stock_fresh("stockmetal", f"{P}_stock_metal_keep1"))
        for k in ("1.0", "0.05"):
            add("old build (82f2ccb5c), fresh", "oldmetal", f"{P}_oldbuild_metal_keep{g(k)}",
                fresh("oldmetal", k, f"{P}_oldbuild_metal"), keep=k)
    if args.replication and args.with_e6:
        bm, bp = str(REPO_ROOT / "models/bakllava/ggml-model-q4_k.gguf"), str(REPO_ROOT / "models/bakllava/mmproj-model-f16.gguf")
        for k in KEEPS:
            for b, name, env in (("cpu", "m5cpu", {}), ("metal", "metal_sync", SYNC)):
                cmd = fresh(b, k, f"{P}_bakllava_{name}")
                cmd[cmd.index("--model") + 1] = bm
                cmd += ["--mmproj", bp]
                add(f"E6 BakLLaVA fresh{', sync on' if env else ''}", b, f"{P}_bakllava_{name}_keep{g(k)}", cmd, env, keep=k)
    if args.replication and args.with_e7:
        LM = args.master_repo
        for b, bdir, gpu_ in (("cpu", "build-master-cpu", []), ("metal", "build-master-metal", ["--extra-arg=-ngl", "--extra-arg=99"])):
            tag = f"{P}_master_{'m5cpu' if b == 'cpu' else 'metal'}_keep1"
            add("E7 current master (fixes only), keep 1.0", b, tag,
                [PY, "scripts/bench_baseline.py", "--bin", f"{LM}/{bdir}/bin/llama-mtmd-cli", "--llama-repo", LM,
                 "--model", model, "--cooldown-s", str(args.cooldown_s), "--warmup", "1", "--runs", "5", "--tag", tag,
                 "--platform-tag", ptag[b], "--build-desc",
                 f"upstream master 9fa7a33cb + the two fixes (no pruning code), {b}{note}", *gpu_])
            ns = [9, 128, 129, 257] if b == "metal" else [5, 12, 94]
            rng.shuffle(ns)
            btag = f"{P}_master_bench_{'m5cpu' if b == 'cpu' else 'm5metal'}"
            add("E7 current master llama-bench", b, btag,
                [PY, "scripts/bench_prefill_scaling.py", "--bench-bin", f"{LM}/{bdir}/bin/llama-bench", "--llama-repo", LM,
                 "--model", model, "--n-prompt", ",".join(map(str, ns)), "--n-batch", "2048",
                 "--n-gpu-layers", "99" if b == "metal" else "0", "--tag", btag, "--platform-tag", ptag[b],
                 "--build-desc", f"upstream master 9fa7a33cb + the two fixes, {b}{note}"], n_prompt=ns)
    rng.shuffle(a)
    for i, c in enumerate(a):
        c["index"] = i
    return a


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--llama-repo", default="../llama.cpp")
    ap.add_argument("--stock-repo", default="../llama.cpp-stock")
    ap.add_argument("--cpu-build", default="build-vtp2-cpu")
    ap.add_argument("--metal-build", default="build-vtp2-metal")
    ap.add_argument("--old-metal-build", default="build-prune-metal")
    ap.add_argument("--stock-cpu-build", default="build-stock-cpu")
    ap.add_argument("--stock-metal-build", default="build-stock-metal")
    ap.add_argument("--machine-tag", default="apple-m5-air")
    ap.add_argument("--machine-note", default="Apple M5 MacBook Air")
    ap.add_argument("--prefix", default="p17")
    ap.add_argument("--replication", action="store_true",
                    help="P18: only the E2 Metal cells (fresh and warm, sync on and off)")
    ap.add_argument("--with-e6", action="store_true", help="P18: add the BakLLaVA cells (Amendment 18)")
    ap.add_argument("--with-e7", action="store_true", help="P18: add the current-master cells (Amendment 18 deviation)")
    ap.add_argument("--master-repo", default="../llama.cpp-master")
    ap.add_argument("--seed", type=int, default=20261127)
    ap.add_argument("--cooldown-s", type=float, default=30.0)
    ap.add_argument("--idle-s", type=float, default=600.0)
    ap.add_argument("--allow-battery", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    os.chdir(REPO_ROOT)

    sched = build_schedule(args)
    if args.dry_run:
        for c in sched:
            print(f"{c['index']:2d} {c['tag']:40s} {c['kind']} {c['env'] or ''}")
        print(f"{len(sched)} invocations")
        return 0

    ts = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    log_path = REPO_ROOT / "results" / f"{ts}_{args.prefix}_session.json"
    vm_path = REPO_ROOT / "results" / f"{ts}_{args.prefix}_vm_stat_1s.txt"
    session = {"tag": f"{args.prefix}_session", "timestamp": ts, "seed": args.seed,
               "design": "NOTES.md, Amendment 16" if not args.replication else "NOTES.md, Amendment 18",
               "argv": sys.argv, "idle_s_before_first_cell": args.idle_s,
               "vm_stat_file": str(vm_path.relative_to(REPO_ROOT)), "long_prompt": LONG_PROMPT,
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
            env = {k: v for k, v in os.environ.items() if k not in ("VTP_SYNC_BEFORE_ENCODE", "VTP_RANDOM_SEED")}
            env.update(c["env"])
            with open(out / f"{c['tag']}.log", "a") as fh:
                rec["exit_code"] = subprocess.run(c["cmd"], stdout=fh, stderr=subprocess.STDOUT, env=env).returncode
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
