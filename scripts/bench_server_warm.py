#!/usr/bin/env python3
"""Warm-process latency cell: one llama-server, the same request repeated.

bench_baseline.py starts a fresh llama-mtmd-cli process for every timed
run, so its TTFT_llm includes whatever the first llama_decode of a
process costs once (backend initialisation, first touch of the mmapped
weights). This script measures the same image and prompt in a process
that is already warm: it starts llama-server once per keep ratio, sends
one discarded warm-up request, then N timed requests with
`cache_prompt: false` so that every request re-encodes the image and
prefills every token again.

Per request it records the server's own `timings` object
(prompt_ms = start of prompt processing to first generated token, i.e.
vision encoder + LLM prefill; prompt_n = tokens processed) and, from the
timestamps of the server log, the vision-encoder time of that request, so
that
    prefill_ms = prompt_ms - encode_ms
is the warm counterpart of the cold-process TTFT_llm.

Same frozen flags as the fresh-process protocol where they apply
(-t 8 -tb 8 -b 2048 -ub 1024, temp 0, seed 42, 32 predicted tokens,
vicuna chat template, cooldown between requests). One server slot
(-np 1) so slot selection cannot vary between requests.

Writes results/<timestamp>_<tag>.json; never overwrites.
"""

import argparse
import base64
import datetime
import json
import os
import platform
import re
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))
from bench_baseline import cpu_env_info, gpu_env_info, mean_std, power_info, sha256  # noqa: E402
from llama_provenance import resolve_build_provenance  # noqa: E402

JINJA_TEMPLATE = (REPO_ROOT / "scripts" / "phase1" / "vicuna_v1_llava.jinja").read_text()
# The server calls the encoder itself and prints no "encoded in N ms" line (that line belongs
# to the command-line tool). The encoder time of a request is taken from the timestamps of
# the two log lines around it: "encoding mtmd batch ..." and "decoding image batch 1/n ...".
RE_TS = re.compile(r"^(\d+)\.(\d+)\.(\d+)\.(\d+) ")
RE_ENC_START = re.compile(r"encoding mtmd batch")
RE_ENC_END = re.compile(r"decoding image batch 1/")


def log_ts_ms(line: str):
    m = RE_TS.match(line)
    if not m:
        return None
    mnt, sec, ms, us = (int(x) for x in m.groups())
    return (mnt * 60 + sec) * 1000 + ms + us / 1000.0


def encode_ms_from_log(chunk: str):
    """Sum over images of (first 'decoding image batch 1/' timestamp) - ('encoding mtmd batch' timestamp)."""
    total, start = 0.0, None
    found = False
    for line in chunk.splitlines():
        if RE_ENC_START.search(line):
            start = log_ts_ms(line)
        elif RE_ENC_END.search(line) and start is not None:
            end = log_ts_ms(line)
            if end is not None:
                total += end - start
                found = True
            start = None
    return total if found else None
RE_IMGDEC = re.compile(r"decoded \(batch \d+/\d+\) in (\d+) ms")


def post_json(url, payload, timeout):
    req = urllib.request.Request(url, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode())


def post_stream(url, payload, timeout):
    """Streaming request (server-sent events). Returns (response-like dict, client timing dict):
    client_first_event_ms = request sent -> first 'data:' event; client_ttft_ms = request sent ->
    first event carrying generated text; the server's timings come from the event that has them."""
    t_req = time.time()
    req = urllib.request.Request(url, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"}, method="POST")
    first_event = first_content = None
    text, timings = [], {}
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw in resp:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            now = time.time()
            if first_event is None:
                first_event = now
            data = line[5:].strip()
            if data == "[DONE]":
                break
            ev = json.loads(data)
            if "timings" in ev:
                timings = ev["timings"]
            for ch in ev.get("choices", []):
                piece = (ch.get("delta") or {}).get("content")
                if piece:
                    if first_content is None:
                        first_content = now
                    text.append(piece)
    t_end = time.time()
    resp_like = {"timings": timings, "choices": [{"message": {"content": "".join(text)}}]}
    client = {"client_first_event_ms": (first_event - t_req) * 1000 if first_event else None,
              "client_ttft_ms": (first_content - t_req) * 1000 if first_content else None,
              "client_total_ms": (t_end - t_req) * 1000}
    return resp_like, client


def healthy(url):
    try:
        with urllib.request.urlopen(url, timeout=3) as resp:
            return resp.status == 200
    except Exception:
        return False


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    llama_cpp_dir = os.environ.get("LLAMA_CPP_DIR", str(REPO_ROOT.parent / "llama.cpp"))
    ap.add_argument("--server-bin", default=llama_cpp_dir + "/build-prune/bin/llama-server")
    ap.add_argument("--llama-repo", default=llama_cpp_dir)
    ap.add_argument("--model", default=str(REPO_ROOT / "models/llava-v1.5-7b-Q4_K_M.gguf"))
    ap.add_argument("--mmproj", default=str(REPO_ROOT / "models/llava-v1.5-7b-mmproj-model-f16.gguf"))
    ap.add_argument("--image", default=str(REPO_ROOT / "assets/coco_val2017_000000039769.jpg"))
    ap.add_argument("--prompt", default="Describe the image in detail.")
    ap.add_argument("--visual-keep", type=float, required=True)
    ap.add_argument("--visual-prune-method", default="cls")
    ap.add_argument("--n-predict", type=int, default=32)
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--cooldown-s", type=float, default=30.0)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--platform-tag", required=True)
    ap.add_argument("--build-desc", required=True)
    ap.add_argument("--extra-arg", action="append", default=[],
                    help="extra llama-server flag, repeatable (e.g. --extra-arg=-ngl --extra-arg=99)")
    ap.add_argument("--stream", action="store_true",
                    help="stream the response and record client-side times to the first event and the "
                         "first generated text (client TTFT); default off (frozen protocol: non-streaming)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8821)
    args = ap.parse_args()

    results_dir = REPO_ROOT / "results"
    existing = list(results_dir.glob(f"*_{args.tag}.json"))
    if existing:
        print(f"[warm] {args.tag}: already done ({existing[0].name}), skipping")
        return

    ts = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    raw_dir = results_dir / "raw" / f"{ts}_{args.tag}"
    raw_dir.mkdir(parents=True)
    log_path = raw_dir / "server.log"

    cmd = [
        args.server_bin, "-m", args.model, "--mmproj", args.mmproj,
        "-t", "8", "-tb", "8", "-b", "2048", "-ub", "1024", "-np", "1",
        # same template file and --jinja path as the accuracy harness (known to work with image
        # input on the server); the request below carries no system message
        "--jinja", "--chat-template", JINJA_TEMPLATE,
        # verbosity 4: llama.cpp maps library INFO lines (among them the encoder timing line this
        # script parses) to its "trace" level, which the default verbosity 3 hides
        "-lv", "4",
        "--visual-keep", f"{args.visual_keep}", "--visual-prune-method", args.visual_prune_method,
        "--host", args.host, "--port", str(args.port),
    ] + args.extra_arg
    print(f"[warm] command: {' '.join(cmd)}", flush=True)
    load_start = list(os.getloadavg())
    log_f = open(log_path, "w")
    proc = subprocess.Popen(cmd, stdout=log_f, stderr=subprocess.STDOUT, text=True)
    try:
        t0 = time.time()
        while not healthy(f"http://{args.host}:{args.port}/health"):
            if proc.poll() is not None or time.time() - t0 > 300:
                raise SystemExit(f"[warm] server did not come up (see {log_path})")
            time.sleep(1)

        b64 = base64.b64encode(Path(args.image).read_bytes()).decode()
        mime = "image/png" if args.image.lower().endswith(".png") else "image/jpeg"
        payload = {
            "messages": [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}},
                {"type": "text", "text": args.prompt},
            ]}],
            "temperature": 0, "seed": 42, "max_tokens": args.n_predict, "stream": bool(args.stream),
            "cache_prompt": False,
        }

        runs, texts = [], []
        for i in range(args.warmup + args.runs):
            is_warmup = i < args.warmup
            log_pos = log_path.stat().st_size
            t_req = time.time()
            client = {}
            if args.stream:
                resp, client = post_stream(f"http://{args.host}:{args.port}/v1/chat/completions", payload, timeout=600)
            else:
                resp = post_json(f"http://{args.host}:{args.port}/v1/chat/completions", payload, timeout=600)
            wall_ms = (time.time() - t_req) * 1000
            log_f.flush()
            with open(log_path, "r", errors="replace") as lf:
                lf.seek(log_pos)
                chunk = lf.read()
            enc_ms = encode_ms_from_log(chunk)
            imgdec = [int(x) for x in RE_IMGDEC.findall(chunk)]
            t = resp.get("timings", {})
            text = resp["choices"][0]["message"]["content"]
            if enc_ms is None or t.get("prompt_ms") is None:
                raise SystemExit(f"[warm] no encoder timing line or no timings object for request {i} "
                                 f"(see {log_path}); refusing to record a cell without them")
            rec = {
                "prompt_ms": t.get("prompt_ms"), "prompt_n": t.get("prompt_n"),
                "cache_n": t.get("cache_n"),
                "predicted_ms": t.get("predicted_ms"), "predicted_n": t.get("predicted_n"),
                "decode_tok_per_s": t.get("predicted_per_second"),
                "encode_ms": enc_ms,
                "image_decode_ms": sum(imgdec) if imgdec else None,
                "prefill_ms": t["prompt_ms"] - enc_ms,
                "wall_ms_client": wall_ms,
                **client,
            }
            label = "warmup" if is_warmup else f"run{i - args.warmup + 1}"
            print(f"[warm] {label}: prompt={rec['prompt_ms']:.0f}ms ({rec['prompt_n']} tok, "
                  f"cache_n={rec['cache_n']}) encode={rec['encode_ms']:.0f}ms "
                  f"prefill={rec['prefill_ms']:.0f}ms decode={rec['decode_tok_per_s']:.2f} tok/s", flush=True)
            (raw_dir / f"{label}.json").write_text(json.dumps({"timings": t, "text": text, **rec}, indent=1))
            if not is_warmup:
                runs.append(rec)
                texts.append(text)
            if i < args.warmup + args.runs - 1 and args.cooldown_s > 0:
                time.sleep(args.cooldown_s)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            proc.kill()
        log_f.close()

    agg = {}
    for k in ("prompt_ms", "encode_ms", "prefill_ms", "image_decode_ms", "decode_tok_per_s", "predicted_ms",
              "client_ttft_ms", "client_first_event_ms", "client_total_ms"):
        vals = [r[k] for r in runs if r.get(k) is not None]
        if vals:
            agg[k] = mean_std(vals)

    result = {
        "tag": args.tag, "timestamp": ts,
        "kind": "warm-process latency cell (llama-server, cache_prompt=false, same request repeated)",
        "command": cmd, "prompt": args.prompt,
        "config": {
            "visual_keep": args.visual_keep, "visual_prune_method": args.visual_prune_method,
            "k_image_tokens": max(1, round(576 * args.visual_keep)),
            "n_predict": args.n_predict, "threads": 8, "batch": 2048, "ubatch": 1024,
            "n_parallel": 1, "temp": 0.0, "seed": 42, "cache_prompt": False, "stream": bool(args.stream),
            "env_VTP_SYNC_BEFORE_ENCODE": os.environ.get("VTP_SYNC_BEFORE_ENCODE"),
            "chat_template": "scripts/phase1/vicuna_v1_llava.jinja via --jinja, user message only",
            "server_verbosity": 4,
            "warmup_discarded": args.warmup, "timed_runs": args.runs,
            "cooldown_s_between_requests": args.cooldown_s, "extra_args": args.extra_arg,
        },
        "definitions": {
            "prompt_ms": "server timings.prompt_ms: start of prompt processing to first generated "
                         "token = vision encoder + LLM prefill (warm TTFT_vlm)",
            "encode_ms": "from server-log timestamps of this request: 'decoding image batch 1/n' minus "
                         "'encoding mtmd batch' (the server prints no encoder timing line)",
            "prefill_ms": "prompt_ms - encode_ms (warm counterpart of the cold-process TTFT_llm)",
            "image_decode_ms": "sum of 'image decoded (batch i/n) in N ms' lines; on asynchronous "
                               "GPU backends this can under-report (work is finished in a later call)",
        },
        "platform_tag": args.platform_tag,
        "environment": {
            "llama_cpp_build": resolve_build_provenance(args.server_bin, args.llama_repo),
            "build": args.build_desc, **cpu_env_info(), **gpu_env_info(),
            "os": f"{platform.system()} {platform.release()} ({platform.machine()})",
            "load_avg_1_5_15_at_start": load_start,
            "load_avg_1_5_15_at_end": list(os.getloadavg()),
            "power": power_info(),
        },
        "files": {
            "model": {"path": args.model, "sha256": sha256(Path(args.model))},
            "mmproj": {"path": args.mmproj, "sha256": sha256(Path(args.mmproj))},
            "image": {"path": args.image, "sha256": sha256(Path(args.image))},
        },
        "runs": runs, "aggregate": agg,
        "determinism": {
            "identical_output_across_timed_runs": len(set(texts)) == 1,
            "generated_text_first_run": texts[0] if texts else None,
        },
        "raw_logs_dir": str(raw_dir.relative_to(REPO_ROOT)),
    }
    out = results_dir / f"{ts}_{args.tag}.json"
    out.write_text(json.dumps(result, indent=2))
    print(f"[warm] wrote {out}", flush=True)


if __name__ == "__main__":
    main()
