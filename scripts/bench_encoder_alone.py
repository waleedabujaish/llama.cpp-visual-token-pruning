#!/usr/bin/env python3
"""Time llama.cpp's vision encoder and projector alone, with no language-model decode queued.

Why (NOTES.md, amendment 14): in llama-mtmd-cli and llama-server the text chunk before the image
is decoded just before the encoder runs. On asynchronous GPU backends (Metal, CUDA) that decode
call returns before its work is finished, so the encoder time those tools log can contain the
rest of it. This script calls the same mtmd entry point through ctypes (the bindings of
scripts/phase1/dump_llamacpp_embd.py) with nothing else queued: mtmd_encode_chunk, then
mtmd_get_output_embd, which reads the output and so forces the backend to finish.

--processes fresh processes per keep ratio (--worker). Each records its first encode (the one a
fresh llama-mtmd-cli process performs) and --runs further encodes (what a warm server performs).
The driver writes results/<timestamp>_<tag>.json and never overwrites an existing file.

  python scripts/bench_encoder_alone.py --lib-dir ../llama.cpp/build-prune-metal/bin \\
      --tag p15_encoder_alone_m5metal --platform-tag apple-m5-air-metal --build-desc "..."
"""

import argparse
import ctypes as C
import datetime
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent / "phase1"))


def worker(args):
    """Encode the image at one keep ratio; print one JSON line with the per-encode times in ms."""
    from PIL import Image
    import dump_llamacpp_embd as D

    img = Image.open(args.image).convert("RGB")
    rgb = np.asarray(img, dtype=np.uint8)
    ggml, llama, mtmd = D.load_libs(args.lib_dir, D.mtmd_context_params_pruned)
    ggml.ggml_backend_load_all()
    llama.llama_backend_init()
    mp = mtmd.mtmd_context_params_default()
    marker = mtmd.mtmd_default_marker()
    # same layout checks as dump_llamacpp_embd.py: a wrong struct layout would corrupt these
    assert mp.use_gpu is True and mp.print_timings is True and mp.n_threads == 4
    assert mp.visual_keep == 1.0 and mp.visual_prune_method == b"none"
    lp = llama.llama_model_default_params()
    assert lp.use_mmap is True and lp.use_mlock is False and lp.check_tensors is False
    lp.n_gpu_layers = args.n_gpu_layers
    model = llama.llama_model_load_from_file(args.model.encode(), lp)
    assert model, "failed to load text model"
    n_embd = llama.llama_model_n_embd_inp(model)
    mp.n_threads = args.threads
    method = b"cls"   # as in the sweeps, which pass --visual-prune-method cls at every keep ratio
    mp.visual_keep = args.worker
    mp.visual_prune_method = method
    ctx = mtmd.mtmd_init_from_file(args.mmproj.encode(), model, mp)
    assert ctx, "mtmd_init_from_file failed"
    bmp = mtmd.mtmd_bitmap_init(img.size[0], img.size[1], rgb.tobytes())
    chunks = mtmd.mtmd_input_chunks_init()
    text = D.mtmd_input_text(text=marker, text_len=len(marker), add_special=False, parse_special=True)
    bitmaps = (C.c_void_p * 1)(bmp)
    assert mtmd.mtmd_tokenize(ctx, chunks, C.byref(text), bitmaps, 1) == 0
    image_chunk, n_tokens = None, None
    for i in range(mtmd.mtmd_input_chunks_size(chunks)):
        ch = mtmd.mtmd_input_chunks_get(chunks, i)
        if mtmd.mtmd_input_chunk_get_type(ch) == D.MTMD_INPUT_CHUNK_TYPE_IMAGE:
            image_chunk, n_tokens = ch, mtmd.mtmd_input_chunk_get_n_tokens(ch)
    assert image_chunk is not None
    times, checksum, first_ms = [], None, None
    for i in range(args.runs + 1):
        t0 = time.perf_counter()
        assert mtmd.mtmd_encode_chunk(ctx, image_chunk) == 0
        ptr = mtmd.mtmd_get_output_embd(ctx)
        first = float(ptr[0])                      # touch the output: the backend must have finished
        dt = (time.perf_counter() - t0) * 1e3
        emb = np.ctypeslib.as_array(ptr, shape=(n_tokens, n_embd))
        s = float(emb.sum())
        if i > 0:
            times.append(dt)
            assert checksum == s, "encoder output changed between repetitions"
        else:
            first_ms = dt
        checksum = s
    print("ENCODER_ALONE " + json.dumps({"keep": args.worker, "K": int(n_tokens), "encode_ms": times,
                                         "first_encode_ms": first_ms,
                                         "embedding_sum": checksum, "first_value": first}), flush=True)
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)   # skip C++ static destructors (the Metal backend aborts in them; see dump_llamacpp_embd.py)


def main():
    llama_cpp_dir = os.environ.get("LLAMA_CPP_DIR", str(REPO_ROOT.parent / "llama.cpp"))
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lib-dir", required=True, help="bin directory of the llama.cpp build (holds libmtmd)")
    ap.add_argument("--llama-repo", default=llama_cpp_dir)
    ap.add_argument("--model", default=str(REPO_ROOT / "models/llava-v1.5-7b-Q4_K_M.gguf"))
    ap.add_argument("--mmproj", default=str(REPO_ROOT / "models/llava-v1.5-7b-mmproj-model-f16.gguf"))
    ap.add_argument("--image", default=str(REPO_ROOT / "assets/coco_val2017_000000039769.jpg"))
    ap.add_argument("--ratios", default="1.0,0.75,0.5,0.25,0.1,0.05")
    ap.add_argument("--runs", type=int, default=5, help="encodes per process after the first one")
    ap.add_argument("--processes", type=int, default=1, help="fresh processes per keep ratio")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--n-gpu-layers", type=int, default=-1,
                    help="-1 offloads every layer the backend supports (no effect on a CPU build)")
    ap.add_argument("--tag")
    ap.add_argument("--platform-tag")
    ap.add_argument("--build-desc")
    ap.add_argument("--worker", type=float, default=None, help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.worker is not None:
        return worker(args)
    if not (args.tag and args.platform_tag and args.build_desc):
        ap.error("--tag, --platform-tag and --build-desc are required")

    from bench_baseline import cpu_env_info, gpu_env_info, power_info, sha256
    from llama_provenance import resolve_build_provenance

    ts = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    out = REPO_ROOT / "results" / f"{ts}_{args.tag}.json"
    if out.exists():
        raise SystemExit(f"{out} exists")
    raw_dir = REPO_ROOT / "results" / "raw" / f"{ts}_{args.tag}"
    raw_dir.mkdir(parents=True)
    load_start = list(os.getloadavg())
    rows = []
    for r in [float(x) for x in args.ratios.split(",")]:
        later, firsts, starts, d = [], [], [], None
        for k in range(args.processes):
            cmd = [sys.executable, __file__, "--worker", str(r), "--lib-dir", args.lib_dir, "--model", args.model,
                   "--mmproj", args.mmproj, "--image", args.image, "--runs", str(args.runs),
                   "--threads", str(args.threads), "--n-gpu-layers", str(args.n_gpu_layers)]
            t0 = time.time()
            p = subprocess.run(cmd, capture_output=True, text=True)
            (raw_dir / f"keep{r:g}_process{k + 1}.log").write_text(
                f"# argv: {' '.join(cmd)}\n# exit: {p.returncode}\n# start_epoch: {t0:.3f}\n"
                f"# --- stdout ---\n{p.stdout}\n# --- stderr ---\n{p.stderr}")
            line = next((x for x in p.stdout.splitlines() if x.startswith("ENCODER_ALONE ")), None)
            if line is None:
                raise SystemExit(f"keep {r}: no result line (exit {p.returncode}); see {raw_dir}")
            d = json.loads(line[len("ENCODER_ALONE "):])
            later += d["encode_ms"]
            firsts.append(d["first_encode_ms"])
            starts.append(t0)
        rows.append({"keep": d["keep"], "K": d["K"], "n_processes": args.processes, "n_runs": len(later),
                     "encode_ms": later, "encode_ms_mean": float(np.mean(later)),
                     "encode_ms_std": float(np.std(later, ddof=1)),
                     "first_encode_ms": firsts, "first_encode_ms_mean": float(np.mean(firsts)),
                     "first_encode_ms_std": float(np.std(firsts, ddof=1)) if len(firsts) > 1 else 0.0,
                     "embedding_sum": d["embedding_sum"], "process_start_epochs": starts})
        print(f"[encoder-alone] keep={r:g} K={d['K']} first {np.mean(firsts):.1f} ms, "
              f"later {np.mean(later):.1f} ± {np.std(later, ddof=1):.1f} ms", flush=True)
    bin_path = str(Path(args.lib_dir) / "llama-mtmd-cli")
    result = {
        "tag": args.tag, "timestamp": ts,
        "kind": "vision encoder + projector alone (mtmd_encode_chunk + output read, ctypes), no LLM decode queued",
        "command": " ".join(sys.argv),
        "config": {"ratios": [r["keep"] for r in rows], "runs": args.runs, "processes": args.processes,
                   "threads": args.threads, "n_gpu_layers": args.n_gpu_layers, "visual_prune_method": "cls",
                   "first_encode_recorded_separately": True},
        "platform_tag": args.platform_tag,
        "environment": {
            "llama_cpp_build": resolve_build_provenance(bin_path, args.llama_repo),
            "build": args.build_desc, **cpu_env_info(), **gpu_env_info(),
            "os": f"{platform.system()} {platform.release()} ({platform.machine()})",
            "load_avg_1_5_15_at_start": load_start, "load_avg_1_5_15_at_end": list(os.getloadavg()),
            "power": power_info(),
        },
        "files": {"model": {"path": args.model, "sha256": sha256(Path(args.model))},
                  "mmproj": {"path": args.mmproj, "sha256": sha256(Path(args.mmproj))},
                  "image": {"path": args.image, "sha256": sha256(Path(args.image))}},
        "rows": rows, "raw_logs_dir": str(raw_dir.relative_to(REPO_ROOT)),
    }
    out.write_text(json.dumps(result, indent=1))
    print(f"[encoder-alone] wrote {out.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
