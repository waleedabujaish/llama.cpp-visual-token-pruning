#!/usr/bin/env python3
"""Pin the first N samples of lmms-lab/textvqa (validation, streaming order)
as assets/phase1/textvqa<N>_manifest.jsonl.

Same convention as the original 200-sample pin
(assets/phase1/textvqa200_manifest.jsonl): "first N in streaming order", so
a larger pin is a strict superset of a smaller one. This script refuses to
write a manifest whose first 200 rows differ from the committed 200-sample
pin (question, answers and OCR tokens are compared field by field), so the
larger evaluation set cannot silently drift away from the one the original
measurements were scored against.

Optionally materializes the images in the same streaming pass
(--materialize-out), writing NNN.png + meta.jsonl in the layout
textvqa_keep_sweep.py --data expects. Otherwise use
materialize_textvqa_images.py --manifest <this manifest> afterwards.

Needs the `datasets` package and network access.
"""

import argparse
import json
import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
PIN_200 = REPO_ROOT / "assets/phase1/textvqa200_manifest.jsonl"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, required=True, help="number of samples to pin")
    ap.add_argument("--out", default=None,
                    help="default: assets/phase1/textvqa<N>_manifest.jsonl")
    ap.add_argument("--materialize-out", default=None,
                    help="optional dir: also save NNN.png + meta.jsonl in the same pass")
    args = ap.parse_args()

    out_path = Path(args.out) if args.out else (
        REPO_ROOT / "assets" / "phase1" / f"textvqa{args.n}_manifest.jsonl")
    if out_path.exists():
        raise SystemExit(f"{out_path} already exists -- refusing to overwrite a pinned manifest")

    pin200 = [json.loads(l) for l in PIN_200.read_text().splitlines() if l.strip()]

    mat = Path(args.materialize_out) if args.materialize_out else None
    if mat:
        mat.mkdir(parents=True, exist_ok=True)

    from datasets import load_dataset
    print(f"[pin] streaming lmms-lab/textvqa validation, first {args.n} samples ...", flush=True)
    ds = load_dataset("lmms-lab/textvqa", split="validation", streaming=True)

    rows = []
    for i, sample in enumerate(ds):
        if i >= args.n:
            break
        row = {"i": i, "question": sample["question"], "answers": list(sample["answers"]),
               "ocr_tokens": list(sample.get("ocr_tokens") or [])}
        if i < len(pin200):
            for k in ("question", "answers", "ocr_tokens"):
                if row[k] != pin200[i][k]:
                    raise SystemExit(
                        f"row {i} field {k!r} differs from the committed 200-sample pin -- "
                        f"the dataset snapshot or streaming order has drifted; refusing to "
                        f"write a manifest that is not a superset of the original pin.")
        rows.append(row)
        if mat:
            sample["image"].convert("RGB").save(mat / f"{i:03d}.png")
        if (i + 1) % 100 == 0:
            print(f"[pin] {i + 1}/{args.n}", flush=True)

    if len(rows) != args.n:
        raise SystemExit(f"stream ended after {len(rows)} rows (< requested {args.n})")

    out_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    if mat:
        (mat / "meta.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    n_ocr = sum(1 for r in rows if r["ocr_tokens"])
    print(f"[pin] wrote {len(rows)} rows to {out_path} "
          f"({n_ocr} with OCR tokens; first {min(len(pin200), args.n)} rows verified identical "
          f"to the 200-sample pin)", flush=True)


if __name__ == "__main__":
    main()
    # same interpreter-shutdown race workaround as materialize_textvqa_images.py
    os._exit(0)
