"""Build a tensor manifest from the header of a GGUF file on the Hugging Face Hub.

    python tools/fetch_gguf_manifest.py --all data/models.yaml
    python tools/fetch_gguf_manifest.py --repo prism-ml/Ternary-Bonsai-2.5-27B-GGUF \
        --revision <commit> --file Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf --out-dir data/bonsai25_27b

Only the header is downloaded (HTTP range requests, about 11 MB per file), never the weights.
Three files are written per GGUF: <stem>.tensors.csv (one row per tensor), <stem>.meta.json
(the key-value metadata; the tokenizer arrays and the chat template are replaced by their
length and hash) and <stem>.source.json (where the header came from).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import pathlib
import struct
import urllib.request

CHUNK = 8 << 20

# GGUF metadata value types -> struct format
SCALAR = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}
STRING, ARRAY = 8, 9

# ggml tensor types used by the Bonsai files: id -> (name, bytes per block, weights per block).
# 142 and 143 are PrismML's group-128 ternary types (block layouts: ggml-org/llama.cpp issue 29058).
GGML = {
    0: ("F32", 4, 1), 1: ("F16", 2, 1), 2: ("Q4_0", 18, 32), 8: ("Q8_0", 34, 32), 30: ("BF16", 2, 1),
    34: ("TQ1_0", 54, 256), 35: ("TQ2_0", 66, 256), 41: ("Q1_0", 10, 64), 42: ("Q2_0", 18, 64),
    142: ("PQ2_0", 34, 128), 143: ("PTQ1_0", 28, 128),
}


class NeedMore(Exception):
    pass


class Reader:
    def __init__(self, buf: bytes):
        self.buf, self.pos = buf, 0

    def take(self, n: int) -> bytes:
        if self.pos + n > len(self.buf):
            raise NeedMore
        out = self.buf[self.pos:self.pos + n]
        self.pos += n
        return out

    def scalar(self, fmt: str):
        return struct.unpack(fmt, self.take(struct.calcsize(fmt)))[0]

    def string(self) -> str:
        return self.take(self.scalar("<Q")).decode("utf-8", errors="replace")

    def value(self, vtype: int):
        if vtype in SCALAR:
            return self.scalar(SCALAR[vtype])
        if vtype == STRING:
            return self.string()
        if vtype == ARRAY:
            etype, n = self.scalar("<I"), self.scalar("<Q")
            if etype in SCALAR and etype != 7:  # fixed-width numbers: read the whole array at once
                fmt = SCALAR[etype][1]
                return list(struct.unpack(f"<{n}{fmt}", self.take(n * struct.calcsize(fmt))))
            return [self.value(etype) for _ in range(n)]
        raise ValueError(f"unknown GGUF value type {vtype}")


def parse_header(buf: bytes) -> dict:
    """Metadata and tensor table of a GGUF file. Raises NeedMore if `buf` ends inside the header."""
    r = Reader(buf)
    if r.take(4) != b"GGUF":
        raise ValueError("not a GGUF file")
    version, n_tensors, n_kv = r.scalar("<I"), r.scalar("<Q"), r.scalar("<Q")
    meta = {}
    for _ in range(n_kv):
        key = r.string()
        meta[key] = r.value(r.scalar("<I"))
    tensors = []
    for _ in range(n_tensors):
        name = r.string()
        dims = [r.scalar("<Q") for _ in range(r.scalar("<I"))]
        tensors.append({"name": name, "dims": dims, "type": r.scalar("<I"), "offset": r.scalar("<Q")})
    align = int(meta.get("general.alignment", 32))
    data_start = (r.pos + align - 1) // align * align
    return {"version": version, "meta": meta, "tensors": tensors, "header_bytes": r.pos, "data_start": data_start, "alignment": align}


def n_elements(dims: list[int]) -> int:
    n = 1
    for d in dims:
        n *= d
    return n


def type_bytes(ttype: int, dims: list[int]) -> int | None:
    """Stored bytes of a tensor from its type, or None for a type this table does not know.
    Quantized types pack each row (GGUF's first dimension) separately."""
    if ttype not in GGML:
        return None
    _, block_bytes, block_elems = GGML[ttype]
    row = dims[0] if dims else 1
    rows = n_elements(dims[1:]) if len(dims) > 1 else 1
    return rows * ((row + block_elems - 1) // block_elems) * block_bytes


def fetch_range(url: str, start: int, end: int) -> tuple[bytes, int]:
    """Bytes [start, end] of `url` and the total size of the file."""
    req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}", "User-Agent": "gguf-manifest"})
    with urllib.request.urlopen(req, timeout=120) as resp:
        total = int(resp.headers["Content-Range"].rsplit("/", 1)[1])
        return resp.read(), total


def fetch_header(url: str, cache: pathlib.Path | None = None) -> tuple[dict, bytes, int]:
    buf, total = b"", None
    if cache and cache.exists():
        buf = cache.read_bytes()
    while True:
        if buf:
            try:
                head = parse_header(buf)
                if total is None:
                    _, total = fetch_range(url, 0, 3)
                break
            except NeedMore:
                pass
        more, total = fetch_range(url, len(buf), len(buf) + CHUNK - 1)
        if not more:
            raise RuntimeError("file ended inside the GGUF header")
        buf += more
    if cache:
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_bytes(buf)
    return head, buf[:head["header_bytes"]], total


def summarize(value):
    """Keep short metadata values; replace long arrays and long strings by their length and a hash."""
    if isinstance(value, list) and len(value) > 512:
        digest = hashlib.sha256(json.dumps(value, ensure_ascii=False).encode()).hexdigest()
        kind = type(value[0]).__name__ if value else "empty"
        return {"array_of": kind, "count": len(value), "sha256": digest}
    if isinstance(value, str) and len(value) > 512:
        return {"string_chars": len(value), "sha256": hashlib.sha256(value.encode()).hexdigest()}
    return value


def write_manifest(head: dict, header: bytes, total: int, out_dir: pathlib.Path, stem: str, source: dict) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    tensors = sorted(head["tensors"], key=lambda t: t["offset"])
    data_bytes = total - head["data_start"]
    rows = []
    for i, t in enumerate(tensors):
        nxt = tensors[i + 1]["offset"] if i + 1 < len(tensors) else data_bytes
        name = GGML.get(t["type"], (f"type{t['type']}",))[0]
        rows.append([t["name"], t["type"], name, "x".join(str(d) for d in t["dims"]), n_elements(t["dims"]),
                     t["offset"], type_bytes(t["type"], t["dims"]), nxt - t["offset"]])
    with open(out_dir / f"{stem}.tensors.csv", "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["name", "ggml_type", "type_name", "dims", "n_elements", "offset", "type_bytes", "span_bytes"])
        w.writerows(rows)
    meta = {k: summarize(v) for k, v in head["meta"].items()}
    # The Hadamard sign vectors are part of the arithmetic, so keep them whole, as a +/- string.
    signs = head["meta"].get("prism.hadamard.sign_values")
    if isinstance(signs, list):
        meta["prism.hadamard.sign_values"] = "".join("+" if s > 0 else "-" for s in signs)
    (out_dir / f"{stem}.meta.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False, sort_keys=True) + "\n")
    info = dict(source, file_bytes=total, gguf_version=head["version"], header_bytes=head["header_bytes"],
                data_start=head["data_start"], alignment=head["alignment"], n_tensors=len(tensors),
                header_sha256=hashlib.sha256(header).hexdigest())
    (out_dir / f"{stem}.source.json").write_text(json.dumps(info, indent=1) + "\n")
    return info


def fetch_one(repo: str, revision: str, name: str, out_dir: pathlib.Path, cache_dir: pathlib.Path) -> None:
    url = f"https://huggingface.co/{repo}/resolve/{revision}/{name}"
    stem = name.removesuffix(".gguf")
    head, header, total = fetch_header(url, cache_dir / f"{repo.replace('/', '__')}__{revision[:12]}__{stem}.header")
    info = write_manifest(head, header, total, out_dir, stem, {"repo": repo, "revision": revision, "file": name})
    print(f"{name}: {info['n_tensors']} tensors, header {info['header_bytes']:,} B, file {total:,} B")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--all", type=pathlib.Path, help="YAML list of pinned models (data/models.yaml); replaces the four options below")
    ap.add_argument("--repo")
    ap.add_argument("--revision", help="commit hash on the Hub, so the manifest is pinned")
    ap.add_argument("--file", action="append", help="GGUF file name in the repo (repeatable)")
    ap.add_argument("--out-dir", type=pathlib.Path)
    ap.add_argument("--cache-dir", type=pathlib.Path, default=pathlib.Path("data/cache"))
    args = ap.parse_args()
    if args.all:
        import yaml
        for key, m in yaml.safe_load(args.all.read_text()).items():
            for name in m["files"]:
                fetch_one(m["repo"], m["revision"], name, args.all.parent / key, args.cache_dir)
        return
    if not (args.repo and args.revision and args.file and args.out_dir):
        ap.error("give --all, or all of --repo --revision --file --out-dir")
    for name in args.file:
        fetch_one(args.repo, args.revision, name, args.out_dir, args.cache_dir)


if __name__ == "__main__":
    main()
