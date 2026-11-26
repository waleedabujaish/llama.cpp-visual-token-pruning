#!/usr/bin/env python3
"""One-time: pin a deterministic, stratified subset of lmms-lab/POPE as
assets/phase1/pope<N>_manifest.jsonl, mirroring the TextVQA manifest's
role (metadata pin, images re-derived later by a separate materialize
script that cross-checks against this pin).

POPE's 9000-row test split (500 unique COCO images x 3 probe categories
x ~6 questions/category/image: random, popular, adversarial -- see
https://huggingface.co/datasets/lmms-lab/POPE) is too large to run a
full 6-ratio sweep against in one Kaggle session at TextVQA-comparable
per-sample cost (would be ~45x TextVQA's 200-sample scope). The three
categories probe different failure modes (adversarial specifically tests
whether the model hallucinates objects that are STATISTICALLY likely
given what else is in the image, not just any random absent object) --
collapsing to an unstratified first-N slice would risk badly
under/over-representing the hardest category depending on how the
dataset happens to be ordered, so this scripts explicitly reads each
row's `category` field and stops each category independently at
N_PER_CATEGORY, rather than assuming any particular row ordering.

Determinism: first N_PER_CATEGORY rows of each category encountered in
streaming order -- same "first N in streaming order" convention already
used for the TextVQA pin, same rationale (reproducible without needing
to fix a random seed against a dataset that streams in a fixed order).

No images are saved here -- see materialize_pope_images.py.
"""

import argparse
import datetime
import json
from collections import defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent


def pin_unique_per_image(args):
    """See --unique-per-image. Deterministic: streaming order, no random seed."""
    from datasets import load_dataset
    print("[pin] streaming lmms-lab/POPE test split (all rows, images not decoded) ...", flush=True)
    ds = load_dataset("lmms-lab/POPE", split="test", streaming=True)
    ds = ds.select_columns(["id", "question_id", "question", "answer", "image_source", "category"])
    by_image, order, n_rows = {}, [], 0
    for row in ds:
        n_rows += 1
        img = row["image_source"]
        if img not in by_image:
            by_image[img] = []
            order.append(img)
        by_image[img].append({
            "id": row["id"], "question_id": row["question_id"], "question": row["question"],
            "answer": row["answer"].strip().lower(), "image_source": img, "category": row["category"],
        })
    if args.max_images:
        order = order[: args.max_images]
    out_rows, n_pos, n_neg, short = [], 0, 0, 0
    for img in order:
        rows, taken = by_image[img], set()
        for r in rows:                                   # distinct positives, first-seen order
            if r["answer"] == "yes" and r["question"] not in taken:
                taken.add(r["question"])
                out_rows.append({**r, "role": "positive"})
                n_pos += 1
        got = 0
        for cat in ("random", "popular", "adversarial"):  # one distinct negative per category
            for r in rows:
                if r["category"] == cat and r["answer"] == "no" and r["question"] not in taken:
                    taken.add(r["question"])
                    out_rows.append({**r, "role": "negative"})
                    n_neg += 1
                    got += 1
                    break
        short += got < 3
    pairs = {(r["image_source"], r["question"]) for r in out_rows}
    assert len(pairs) == len(out_rows), "duplicate (image, question) pair"
    out_path = Path(args.out) if args.out else (
        REPO_ROOT / "assets" / "phase1" / f"pope{len(out_rows)}_unique_manifest.jsonl")
    if out_path.exists():
        raise SystemExit(f"{out_path} already exists -- refusing to overwrite a pinned manifest")
    out_path.write_text("\n".join(json.dumps(r) for r in out_rows) + "\n")
    print(json.dumps({
        "source": "lmms-lab/POPE, test split, streaming order", "rows_streamed": n_rows,
        "pinned": datetime.datetime.now().strftime("%Y-%m-%d"), "images": len(order),
        "n_total": len(out_rows), "positives": n_pos, "negatives": n_neg,
        "images_with_fewer_than_3_negatives": short,
        "selection": "per image: distinct positive questions + one distinct negative per category",
    }, indent=2))
    print(f"[pin] wrote {len(out_rows)} rows to {out_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-per-category", type=int, default=100,
                    help="rows to keep per category (random/popular/adversarial); "
                         "default 100 x 3 = 300 total, same order of magnitude as "
                         "TextVQA's 200-sample pin")
    ap.add_argument("--out", default=None,
                    help="default: assets/phase1/pope<n-per-category*3>_manifest.jsonl "
                         "(pope<N>_imgbalanced_manifest.jsonl with --balanced-per-image)")
    ap.add_argument("--balanced-per-image", action="store_true",
                    help="image-diverse selection: within each category keep only the FIRST "
                         "'yes' and the FIRST 'no' question of each image (streaming order) "
                         "until n-per-category rows are collected, instead of the first N rows "
                         "outright. The first-N rule yields only ~17 unique images at N=100 "
                         "because each image carries ~6 questions per category; this rule "
                         "yields N/2 unique images per category and an exact 50/50 yes/no "
                         "split. Still deterministic, no random seed.")
    ap.add_argument("--unique-per-image", action="store_true",
                    help="unique-question selection over ALL images of the split: per image, its "
                         "distinct positive questions (POPE repeats the same positives in all three "
                         "categories; they are kept once) plus one negative question from each "
                         "category (random, popular, adversarial; the first one not already taken). "
                         "Rows are written grouped by image. Every (image, question) pair appears "
                         "once. Ignores --n-per-category; use --max-images to limit.")
    ap.add_argument("--max-images", type=int, default=0, help="with --unique-per-image: 0 = all images")
    args = ap.parse_args()

    if args.unique_per_image:
        return pin_unique_per_image(args)

    default_name = (f"pope{args.n_per_category * 3}_imgbalanced_manifest.jsonl"
                    if args.balanced_per_image else f"pope{args.n_per_category * 3}_manifest.jsonl")
    out_path = Path(args.out) if args.out else (REPO_ROOT / "assets" / "phase1" / default_name)
    if out_path.exists():
        raise SystemExit(f"{out_path} already exists -- refusing to overwrite a pinned manifest")

    from datasets import load_dataset
    print("[pin] streaming lmms-lab/POPE test split ...", flush=True)
    ds = load_dataset("lmms-lab/POPE", split="test", streaming=True)

    kept = defaultdict(list)
    seen_categories = set()
    seen_img_answer = set()   # (category, image_source, answer), --balanced-per-image only
    for row in ds:
        cat = row["category"]
        seen_categories.add(cat)
        if len(kept[cat]) >= args.n_per_category:
            if all(len(kept[c]) >= args.n_per_category for c in seen_categories) and len(seen_categories) >= 3:
                break
            continue
        if args.balanced_per_image:
            key = (cat, row["image_source"], row["answer"].strip().lower())
            if key in seen_img_answer:
                continue
            seen_img_answer.add(key)
        kept[cat].append({
            "id": row["id"], "question_id": row["question_id"],
            "question": row["question"], "answer": row["answer"].strip().lower(),
            "image_source": row["image_source"], "category": cat,
        })

    counts = {c: len(v) for c, v in kept.items()}
    print(f"[pin] categories found: {sorted(seen_categories)}, counts: {counts}", flush=True)
    for c, v in kept.items():
        if len(v) < args.n_per_category:
            print(f"[pin] WARNING: category {c!r} only had {len(v)} rows available "
                  f"(< requested {args.n_per_category}) before the stream was exhausted "
                  f"or another stop condition hit -- check counts above are as expected", flush=True)

    all_rows = [r for cat_rows in kept.values() for r in cat_rows]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(json.dumps(r) for r in all_rows) + "\n")

    manifest_meta = {
        "source": "lmms-lab/POPE, test split, streaming order",
        "pinned": datetime.datetime.now().strftime("%Y-%m-%d"),
        "n_per_category": args.n_per_category,
        "n_total": len(all_rows),
        "categories": sorted(kept.keys()),
        "counts": counts,
        "selection": ("first 'yes' and first 'no' question per image within each category, "
                      "streaming order, until N_PER_CATEGORY rows"
                      if args.balanced_per_image else
                      "first N_PER_CATEGORY rows of each category in streaming order"),
        "unique_images": len({r["image_source"] for r in all_rows}),
        "answer_counts": {a: sum(1 for r in all_rows if r["answer"] == a) for a in ("yes", "no")},
    }
    print(f"[pin] wrote {len(all_rows)} rows to {out_path}")
    print(json.dumps(manifest_meta, indent=2))


if __name__ == "__main__":
    main()
