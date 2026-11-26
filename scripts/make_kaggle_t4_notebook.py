#!/usr/bin/env python3
"""Write notebooks/kaggle_t4_validation.ipynb (E3, NOTES.md Amendment 19) and the bundle it needs.

The notebook runs on a Kaggle notebook with the "GPU T4 x2" accelerator (one T4 used) and internet
on. It needs a private Kaggle dataset holding the zip that this script writes to
scratch/kaggle_e3_bundle.zip (this repository's scripts and assets, and the four patches), because
the fork branch with the random/sync changes is not pushed. Nothing here contacts Kaggle.

    .venv/bin/python scripts/make_kaggle_t4_notebook.py
"""
import json
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
NB = REPO / "notebooks" / "kaggle_t4_validation.ipynb"
BUNDLE = REPO / "scratch" / "kaggle_e3_bundle.zip"
UPSTREAM_SHA = "e8f19cc0ad70a243c8012bf17b4be601abfc8ea2"
EXPECTED_TREE = "26c819eb3eed411577866f021636e9dbf2f28305"  # tree of fork commit f5ec5cad1

cells = []


def md(s):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(keepends=True)})


def code(s):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                  "source": s.strip("\n").splitlines(keepends=True)})


md("""
# E3: visual token pruning on a Tesla T4 (CUDA), with CUDA graphs on and off

Design, predictions and reasons: `NOTES.md`, *Amendment 19* (written before any run).

What it measures, all on ONE T4 and in ONE random order fixed by `ORDER_SEED`:
- fresh `llama-mtmd-cli` processes, six keep ratios, three arms: CUDA graphs on + encoder sync
  (`VTP_SYNC_BEFORE_ENCODE=1`), CUDA graphs off (`GGML_CUDA_DISABLE_GRAPHS=1`) + sync, graphs on
  without the sync;
- warm `llama-server` cells with streamed responses (client-side time to first token), six keeps,
  graphs on with and without the sync, and graphs off with the sync;
- the vision encoder timed alone (`bench_encoder_alone.py`), six keeps;
- `llama-bench` single decode calls of 5 to 593 tokens, graphs on and off (is there a staircase?).

Before running: Settings -> Accelerator "GPU T4 x2"; Internet on; Add Input -> your private dataset
holding `kaggle_e3_bundle.zip` (made by `scripts/make_kaggle_t4_notebook.py`). Then Run All.
At the end, download `/kaggle/working/e3_results.zip` and unpack it into the repository's `results/`.
""")

code(f"""
ORDER_SEED = 20261128          # fixed in NOTES.md Amendment 19; do not change after seeing data
PREFIX = "p21_t4"
KEEPS = ["1.0", "0.75", "0.5", "0.25", "0.1", "0.05"]
RUNS, WARMUP, COOLDOWN_S = 5, 1, 10
BENCH_N = [5, 12, 17, 29, 46, 58, 75, 128, 129, 161, 256, 257, 305, 449, 593]
UPSTREAM_SHA = "{UPSTREAM_SHA}"
EXPECTED_TREE = "{EXPECTED_TREE}"   # tree of fork commit f5ec5cad1 = upstream + 4 patches
MODEL_URL = "https://huggingface.co/second-state/Llava-v1.5-7B-GGUF/resolve/main/llava-v1.5-7b-Q4_K_M.gguf"
MMPROJ_URL = "https://huggingface.co/second-state/Llava-v1.5-7B-GGUF/resolve/main/llava-v1.5-7b-mmproj-model-f16.gguf"
MODEL_SHA256 = "2687b20ac8b7a23f6c70296d5b1e7f908fef2ce4769ecdebd1bb9503528a75bf"
MMPROJ_SHA256 = "50da4e5b0a011615f77686f9b02613571e65d23083c225e107c08c3b1775d9b1"
HF_UI_VERSION = "b10059"       # a web-UI asset release that exists; only needed to link llama-server
""")

code("""
import glob, hashlib, json, os, random, shutil, subprocess, sys, time, zipfile
from pathlib import Path
WORK = Path("/kaggle/working"); WORK.mkdir(exist_ok=True)
os.environ["CUDA_VISIBLE_DEVICES"] = "0"   # one GPU, the same one for every cell

def run(cmd, cwd=None, env=None, check=True):
    print("$", " ".join(str(c) for c in cmd), flush=True)
    r = subprocess.run([str(c) for c in cmd], cwd=cwd, env={**os.environ, **(env or {})})
    if check and r.returncode != 0:
        raise RuntimeError(f"exit {r.returncode}: {cmd}")
    return r.returncode

def out(cmd):
    return subprocess.run(cmd, shell=True, capture_output=True, text=True).stdout.strip()

def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()

gpu = out("nvidia-smi --query-gpu=name,compute_cap,driver_version,memory.total --format=csv,noheader | head -1")
print("GPU:", gpu)
if "T4" not in gpu:
    raise SystemExit("This notebook is written for a Tesla T4 (accelerator 'GPU T4 x2'); got: " + gpu)
print(out("nvcc --version | tail -2"))
""")

code("""
bundles = glob.glob("/kaggle/input/**/kaggle_e3_bundle.zip", recursive=True)
if not bundles:
    raise SystemExit("attach the private dataset that holds kaggle_e3_bundle.zip (Add Input)")
VT = WORK / "vt"
if not VT.exists():
    with zipfile.ZipFile(bundles[0]) as z:
        z.extractall(VT)
print(sorted(p.name for p in VT.iterdir()))
print((VT / "BUNDLE_MANIFEST.txt").read_text()[:2000])
""")

code("""
L = WORK / "llama.cpp"
if not L.exists():
    run(["git", "clone", "--filter=blob:none", "https://github.com/ggml-org/llama.cpp", str(L)])
    run(["git", "checkout", "--detach", UPSTREAM_SHA], cwd=L)
    for p in ("fix-a-cls-order.patch", "fix-b-layer-count.patch", "visual-token-pruning.patch",
              "vtp-baselines-sync.patch"):
        run(["git", "apply", "--index", str(VT / "patches" / p)], cwd=L)
tree = out(f"git -C {L} write-tree")
print("source tree:", tree)
if tree != EXPECTED_TREE:
    raise SystemExit(f"patched tree {tree} != expected {EXPECTED_TREE}; stop")
""")

code("""
# CUDA build (same fallbacks as the July notebook: libcuda.so link stub, then GGML_CUDA_NO_VMM)
B = L / "build-cuda"
NO_VMM = False
def configure(extra):
    if B.exists():
        shutil.rmtree(B)
    return run(["cmake", "-S", L, "-B", B, "-DCMAKE_BUILD_TYPE=Release", "-DGGML_CUDA=ON",
                "-DCUDAToolkit_ROOT=/usr/local/cuda", *extra],
               env={"CUDACXX": "/usr/local/cuda/bin/nvcc", "HF_UI_VERSION": HF_UI_VERSION}, check=False)
stubs = [p for p in glob.glob("/usr/local/cuda/lib64/stubs/libcuda.so")]
extra = [f"-DCMAKE_LIBRARY_PATH={Path(stubs[0]).parent}"] if stubs else []
if configure(extra) != 0:
    NO_VMM = True
    if configure(extra + ["-DGGML_CUDA_NO_VMM=ON"]) != 0:
        raise SystemExit("cmake configure failed twice")
run(["cmake", "--build", B, "-j", str(os.cpu_count()), "--target", "llama-mtmd-cli", "llama-bench", "llama-server"],
    check=False)
BIN = B / "bin"
for t in ("llama-mtmd-cli", "llama-bench"):
    if not (BIN / t).exists():
        raise SystemExit(f"missing {t}")
HAVE_SERVER = (BIN / "llama-server").exists()
print("version:", out(f"{BIN}/llama-mtmd-cli --version 2>&1 | head -1"), "| server built:", HAVE_SERVER, "| NO_VMM:", NO_VMM)
DESC = (f"cmake -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON{' -DGGML_CUDA_NO_VMM=ON' if NO_VMM else ''} "
        f"(-ngl 99), upstream {UPSTREAM_SHA[:9]} + patches 1-4 (= fork f5ec5cad1), Kaggle {gpu}")
""")

code("""
(VT / "models").mkdir(exist_ok=True)
for url, name, want in ((MODEL_URL, "llava-v1.5-7b-Q4_K_M.gguf", MODEL_SHA256),
                        (MMPROJ_URL, "llava-v1.5-7b-mmproj-model-f16.gguf", MMPROJ_SHA256)):
    p = VT / "models" / name
    if not (p.exists() and sha256(p) == want):
        run(["curl", "-L", "--fail", "--retry", "3", "-o", p, url])
    if sha256(p) != want:
        raise SystemExit(f"checksum mismatch: {name}")
print("models OK")
run([sys.executable, "-m", "pip", "install", "-q", "numpy", "pillow"])
""")

code("""
# Gate: identical generated text across the arms at keep 1.0 and 0.05 (graphs and the sync change timing, not output)
def cli(keep, env):
    r = subprocess.run([str(BIN / "llama-mtmd-cli"), "-m", VT / "models/llava-v1.5-7b-Q4_K_M.gguf",
                        "--mmproj", VT / "models/llava-v1.5-7b-mmproj-model-f16.gguf",
                        "--image", VT / "assets/coco_val2017_000000039769.jpg", "-p", "Describe the image in detail.",
                        "-n", "32", "--temp", "0", "--seed", "42", "-t", "8", "-tb", "8", "-b", "2048", "-ub", "1024",
                        "--chat-template", "vicuna", "-ngl", "99", "--visual-keep", keep, "--visual-prune-method", "cls"],
                       capture_output=True, text=True, env={**os.environ, **env})
    return r.stdout.strip()
ARMS = {"graphs_on_sync": {"VTP_SYNC_BEFORE_ENCODE": "1"},
        "graphs_off_sync": {"VTP_SYNC_BEFORE_ENCODE": "1", "GGML_CUDA_DISABLE_GRAPHS": "1"},
        "graphs_on_nosync": {}}
gate = {k: {a: cli(k, e) for a, e in ARMS.items()} for k in ("1.0", "0.05")}
for k, d in gate.items():
    print(k, "identical across arms:", len(set(d.values())) == 1)
(VT / "results").mkdir(exist_ok=True)
(VT / "results" / f"{time.strftime('%Y%m%d-%H%M%S')}_{PREFIX}_gate_text.json").write_text(json.dumps(gate, indent=1))
""")

code("""
# Schedule: every cell in one random order fixed by ORDER_SEED
PY = sys.executable
PLAT = "kaggle-gpu-tesla-t4"
model = str(VT / "models/llava-v1.5-7b-Q4_K_M.gguf")
def fresh(keep, prefix):
    return [PY, "scripts/sweep_prune.py", "--bin", BIN / "llama-mtmd-cli", "--llama-repo", L, "--model", model,
            "--ratios", keep, "--runs", RUNS, "--warmup", WARMUP, "--cooldown-s", COOLDOWN_S, "--tag-prefix", prefix,
            "--platform-tag", PLAT, "--build-desc", DESC, "--extra-arg=-ngl", "--extra-arg=99"]
def warm(keep, tag):
    return [PY, "scripts/bench_server_warm.py", "--server-bin", BIN / "llama-server", "--llama-repo", L,
            "--model", model, "--visual-keep", keep, "--cooldown-s", COOLDOWN_S, "--stream", "--tag", tag,
            "--platform-tag", PLAT, "--build-desc", DESC, "--extra-arg=-ngl", "--extra-arg=99"]
def bench(tag, ns):
    return [PY, "scripts/bench_prefill_scaling.py", "--bench-bin", BIN / "llama-bench", "--llama-repo", L,
            "--model", model, "--n-prompt", ",".join(map(str, ns)), "--n-batch", "2048", "--n-gpu-layers", "99",
            "--delay-s", "5", "--tag", tag, "--platform-tag", PLAT, "--build-desc", DESC]
sched = []
for k in KEEPS:
    g = f"{float(k):g}"
    for arm, env in ARMS.items():
        sched.append({"tag": f"{PREFIX}_{arm}_keep{g}", "cmd": fresh(k, f"{PREFIX}_{arm}"), "env": env})
    if HAVE_SERVER:
        for arm in ("graphs_on_sync", "graphs_on_nosync", "graphs_off_sync"):
            sched.append({"tag": f"{PREFIX}_warm_{arm}_keep{g}", "cmd": warm(k, f"{PREFIX}_warm_{arm}_keep{g}"),
                          "env": ARMS[arm]})
rng = random.Random(ORDER_SEED)
for arm, env in (("graphs_on", {}), ("graphs_off", {"GGML_CUDA_DISABLE_GRAPHS": "1"})):
    ns = BENCH_N[:]; rng.shuffle(ns)
    sched.append({"tag": f"{PREFIX}_bench_{arm}", "cmd": bench(f"{PREFIX}_bench_{arm}", ns), "env": env})
sched.append({"tag": f"{PREFIX}_encoder_alone", "env": {},
              "cmd": [PY, "scripts/bench_encoder_alone.py", "--lib-dir", BIN, "--llama-repo", L, "--model", model,
                      "--processes", "5", "--n-gpu-layers", "99", "--tag", f"{PREFIX}_encoder_alone",
                      "--platform-tag", PLAT, "--build-desc", DESC]})
rng.shuffle(sched)
print(len(sched), "cells; first:", [c["tag"] for c in sched[:5]])
""")

code("""
session = {"tag": f"{PREFIX}_session", "order_seed": ORDER_SEED, "gpu": gpu, "build": DESC, "invocations": []}
for i, c in enumerate(sched):
    t0 = time.time()
    rc = run([str(x) for x in c["cmd"]], cwd=VT, env=c["env"], check=False)
    session["invocations"].append({"index": i, "tag": c["tag"], "env": c["env"], "start_epoch": t0,
                                   "end_epoch": time.time(), "exit_code": rc,
                                   "gpu_state_after": out("nvidia-smi --query-gpu=temperature.gpu,clocks.sm,power.draw --format=csv,noheader")})
    print(f"[{i+1}/{len(sched)}] {c['tag']} exit {rc} in {time.time()-t0:.0f} s", flush=True)
(VT / "results" / f"{time.strftime('%Y%m%d-%H%M%S')}_{PREFIX}_session.json").write_text(json.dumps(session, indent=1))
""")

code("""
z = WORK / "e3_results.zip"
with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as zf:
    for p in sorted((VT / "results").rglob("*")):
        if p.is_file() and PREFIX in p.name or (p.is_file() and PREFIX in str(p.parent)):
            zf.write(p, p.relative_to(VT))
print(z, f"{z.stat().st_size/1e6:.1f} MB -- download it from the Output panel")
""")

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                   "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
NB.write_text(json.dumps(nb, indent=1))

# the bundle: scripts, the timing image, the patches, and a manifest with file hashes
BUNDLE.parent.mkdir(parents=True, exist_ok=True)
files = sorted([p for p in (REPO / "scripts").rglob("*") if p.is_file() and "__pycache__" not in p.parts]
               + [REPO / "assets" / "coco_val2017_000000039769.jpg"]
               + sorted((REPO / "patches").glob("*.patch")))
manifest = []
with zipfile.ZipFile(BUNDLE, "w", zipfile.ZIP_DEFLATED) as zf:
    for p in files:
        rel = p.relative_to(REPO)
        zf.write(p, rel)
        manifest.append(f"{__import__('hashlib').sha256(p.read_bytes()).hexdigest()}  {rel}")
    zf.writestr("BUNDLE_MANIFEST.txt", "\n".join(manifest) + "\n")
print(f"wrote {NB.relative_to(REPO)} ({len(cells)} cells) and {BUNDLE.relative_to(REPO)} ({len(files)} files)")
