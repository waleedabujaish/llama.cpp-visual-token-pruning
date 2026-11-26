#!/usr/bin/env python3
"""Agreement of the keep=1.0 encoder+projector output across backends, same image.

The reference check (llama.cpp vs HuggingFace) was made on one machine. This
script compares the archived projector outputs of the fixed, unpruned build for
assets/phase1/cat_336.png between every pair of backends that has an archived
dump, token by token (cosine similarity), and relates low-agreement tokens to
token norm. Reads only archived .npy files; writes
results/<timestamp>_cross_backend_embedding_agreement.json.
"""

import datetime
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
DUMPS = {
    "m4_cpu": "results/raw/20260720-214857_gate1_bitwise_cpu/pristine_run1.npy",
    "p100_cuda": "results/raw/kaggle_gpu_gate_checks/pristine_keep1.npy",
    "m5_cpu": "results/raw/20261115-114055_gate1_bitwise_m5_cpu/pristine_run1.npy",
    "m5_metal": "results/raw/20261115-114209_gate1_bitwise_m5_metal/pristine_run1.npy",
}


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    arrs, files = {}, {}
    for name, rel in DUMPS.items():
        p = REPO_ROOT / rel
        if p.exists():
            arrs[name] = np.load(p).astype(np.float64)
            files[name] = {"path": rel, "sha256": sha256(p), "shape": list(arrs[name].shape)}
    pairs = []
    for a, b in itertools.combinations(arrs, 2):
        x, y = arrs[a], arrs[b]
        if x.shape != y.shape:
            pairs.append({"a": a, "b": b, "error": "shape mismatch"})
            continue
        cos = (x * y).sum(1) / (np.linalg.norm(x, axis=1) * np.linalg.norm(y, axis=1))
        norm = np.linalg.norm(x, axis=1)
        low = np.where(cos < 0.99)[0]
        # where do the low-agreement tokens sit in the norm ranking of backend a? (1.0 = largest norm)
        norm_pct = (norm.argsort().argsort() + 1) / norm.size
        pairs.append({
            "a": a, "b": b, "bitwise_equal": bool(np.array_equal(np.load(REPO_ROOT / DUMPS[a]), np.load(REPO_ROOT / DUMPS[b]))),
            "cos_mean": float(cos.mean()), "cos_median": float(np.median(cos)), "cos_min": float(cos.min()),
            "n_tokens": int(cos.size), "n_below_0.999": int((cos < 0.999).sum()),
            "n_below_0.99": int(low.size), "n_below_0.98": int((cos < 0.98).sum()),
            "n_below_0.5": int((cos < 0.5).sum()),
            "low_tokens_index": [int(i) for i in low],
            "low_tokens_norm_percentile_in_a": [round(float(norm_pct[i]), 3) for i in low],
            "median_norm_percentile_of_low_tokens": float(np.median(norm_pct[low])) if low.size else None,
        })
    ts = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    out = {"tag": "cross_backend_embedding_agreement", "timestamp": ts,
           "what": "per-token cosine between keep=1.0 projector outputs (576 x 4096) of the fixed, "
                   "unpruned build on different backends, image assets/phase1/cat_336.png",
           "files": files, "pairs": pairs}
    path = REPO_ROOT / "results" / f"{ts}_cross_backend_embedding_agreement.json"
    path.write_text(json.dumps(out, indent=1) + "\n")
    print(f"wrote {path.relative_to(REPO_ROOT)}")
    for p in pairs:
        if "error" in p:
            print(p)
            continue
        print(f"  {p['a']:9s} vs {p['b']:9s} bitwise={p['bitwise_equal']!s:5} mean={p['cos_mean']:.5f} "
              f"median={p['cos_median']:.5f} min={p['cos_min']:.3f} <0.99:{p['n_below_0.99']} <0.5:{p['n_below_0.5']} "
              f"norm-pct(low)={p['median_norm_percentile_of_low_tokens']}")


if __name__ == "__main__":
    main()
