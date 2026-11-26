#!/usr/bin/env python3
"""List the metadata keys and tensor names of a GGUF file and archive the answer
to two questions the write-up relies on:

  1. does the vision tower carry a class-embedding ([CLS]) tensor?
     (the pruning criterion needs one; SigLIP-based encoders have none)
  2. what does the file say its vision block count is?
     (Bug B: the legacy LLaVA converter stores n-1 = 23 for a 24-layer CLIP ViT-L)

Reads only the GGUF header (metadata + tensor directory), not the weights.
Accepts a local path or an https URL; for a URL it fetches a prefix of the
file with an HTTP Range request and extends the prefix if the header is longer.

Dependency-free (no `gguf` package needed). Writes
results/<timestamp>_gguf_tensor_scan_<label>.json; never overwrites.
"""

import argparse
import datetime
import hashlib
import json
import struct
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

SCALARS = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}


class NeedMore(Exception):
    pass


class Reader:
    def __init__(self, buf: bytes):
        self.buf, self.pos = buf, 0

    def take(self, n: int) -> bytes:
        if self.pos + n > len(self.buf):
            raise NeedMore()
        b = self.buf[self.pos:self.pos + n]
        self.pos += n
        return b

    def scalar(self, t: int):
        fmt = SCALARS[t]
        return struct.unpack(fmt, self.take(struct.calcsize(fmt)))[0]

    def string(self) -> str:
        n = struct.unpack("<Q", self.take(8))[0]
        return self.take(n).decode("utf-8", errors="replace")

    def value(self, t: int):
        if t == 8:
            return self.string()
        if t == 9:
            et = struct.unpack("<I", self.take(4))[0]
            n = struct.unpack("<Q", self.take(8))[0]
            vals = [self.value(et) for _ in range(n)]
            return vals if n <= 32 else {"array_len": n, "first": vals[:8]}
        return self.scalar(t)


def parse_header(buf: bytes) -> dict:
    r = Reader(buf)
    if r.take(4) != b"GGUF":
        raise SystemExit("not a GGUF file")
    version = struct.unpack("<I", r.take(4))[0]
    n_tensors, n_kv = struct.unpack("<QQ", r.take(16))
    meta = {}
    for _ in range(n_kv):
        key = r.string()
        t = struct.unpack("<I", r.take(4))[0]
        meta[key] = r.value(t)
    tensors = []
    for _ in range(n_tensors):
        name = r.string()
        n_dims = struct.unpack("<I", r.take(4))[0]
        dims = list(struct.unpack(f"<{n_dims}Q", r.take(8 * n_dims)))
        ttype, _offset = struct.unpack("<IQ", r.take(12))
        tensors.append({"name": name, "dims": dims, "ggml_type": ttype})
    return {"version": version, "n_tensors": n_tensors, "n_kv": n_kv, "metadata": meta,
            "tensors": tensors, "header_bytes": r.pos}


def fetch_prefix(url: str, n: int) -> bytes:
    req = urllib.request.Request(url, headers={"Range": f"bytes=0-{n - 1}"})
    with urllib.request.urlopen(req, timeout=120) as resp:
        return resp.read()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("source", help="local GGUF path or https URL")
    ap.add_argument("--label", required=True, help="short label for the output file name")
    args = ap.parse_args()

    is_url = args.source.startswith("http")
    file_sha = None
    if is_url:
        n = 4 << 20
        while True:
            buf = fetch_prefix(args.source, n)
            try:
                hdr = parse_header(buf)
                break
            except NeedMore:
                if n > (256 << 20):
                    raise SystemExit("header longer than 256 MiB, giving up")
                n *= 2
    else:
        p = Path(args.source)
        size = p.stat().st_size
        n = 4 << 20
        while True:
            with open(p, "rb") as f:
                buf = f.read(min(n, size))
            try:
                hdr = parse_header(buf)
                break
            except NeedMore:
                if n >= size:
                    raise SystemExit("truncated GGUF header")
                n *= 2
        h = hashlib.sha256()
        with open(p, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        file_sha = h.hexdigest()

    names = [t["name"] for t in hdr["tensors"]]
    cls_like = [x for x in names if "class_emb" in x or "cls" in x.lower()]
    blk_ids = sorted({int(x.split(".")[2]) for x in names
                      if x.startswith("v.blk.") and x.split(".")[2].isdigit()})
    meta = hdr["metadata"]
    out = {
        "tag": f"gguf_tensor_scan_{args.label}",
        "timestamp": datetime.datetime.now().strftime("%Y%m%d-%H%M%S"),
        "source": args.source, "read": "header only (metadata + tensor directory)",
        "file_sha256": file_sha,
        "header_sha256_of_parsed_bytes": hashlib.sha256(buf[:hdr["header_bytes"]]).hexdigest(),
        "header_bytes": hdr["header_bytes"], "gguf_version": hdr["version"],
        "n_tensors": hdr["n_tensors"],
        "answers": {
            "class_embedding_tensors": cls_like,
            "has_class_embedding": bool(cls_like),
            "clip.vision.block_count": meta.get("clip.vision.block_count"),
            "vision_block_indices_present": [blk_ids[0], blk_ids[-1]] if blk_ids else None,
            "n_vision_blocks_stored": len(blk_ids),
            "clip.projector_type": meta.get("clip.projector_type"),
            "clip.vision.feature_layer": meta.get("clip.vision.feature_layer"),
        },
        "metadata": {k: v for k, v in meta.items() if not k.startswith("tokenizer.")},
        "tensor_names": names,
    }
    path = REPO_ROOT / "results" / f"{out['timestamp']}_{out['tag']}.json"
    if path.exists():
        raise SystemExit(f"{path} exists; refusing to overwrite")
    path.write_text(json.dumps(out, indent=1) + "\n")
    print(f"wrote {path.relative_to(REPO_ROOT)}")
    print(json.dumps(out["answers"], indent=1))


if __name__ == "__main__":
    main()
