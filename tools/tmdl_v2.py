#!/usr/bin/env python3
"""TMDL v2: lossless sparse/compressed transcoding of TMDL v1.

The Kotlin loader (ModelFormat.kt) reads v1 and v2 (all encodings;
sparse-deflate via java.util.zip.Inflater) and decodes v2 to the
identical dense weights. See docs/TMDL-V2.md for ship status.

Why: shipped int8 heads are 74-89% zeros, and non-zero patterns correlate
strongly across classes for the same feature (column). V2 therefore stores
both heads as one feature-major sparse matrix (intent rows first, then
category rows): a per-feature bitmap of which rows are non-zero, plus the
non-zero int8 values in (feature, row) order. Each stream is zlib-deflated
separately. Measured on the shipped weights this beats whole-file deflate
by ~38% (see docs/TMDL-V2.md). The encoder still picks raw/sparse-raw if
they would be smaller (e.g. a future dense model), so v2 never expands a
model by more than the 24-byte section header + 4-byte CRC.

Lossless contract: decode_v2(encode_v1(blob)) == blob, byte for byte.
The v1 header (except version), compat bitmap, scales and biases are
copied verbatim -- never re-serialised -- so float bit patterns, flags and
even the reserved header byte survive. The section header also records the
original v1 length and body CRC32; the decoder refuses to return bytes
that do not reproduce them. No weight is pruned, requantised or reordered
in value: this cannot change accuracy (transaction gate), only storage size.

V2 layout (all little-endian):
  header   28 B, identical to v1 struct <4sHBBIHHffI except version u16=2
           (magic "TMDL", mode, reserved, dim, n_intents, n_categories,
           alpha, temperature, flags -- all copied from the v1 file)
  compat   n_intents * ceil(n_categories/8) B, verbatim from v1
  scales/biases  f32[2*n_intents + 2*n_categories], verbatim from v1
  section  struct <B3sIIIII (24 B):
             encoding u8 (0=raw, 1=sparse-raw, 2=sparse-deflate)
             reserved 3 B, must be zero
             nnz u32            non-zero weights across both heads
             stream1_len u32
             stream2_len u32
             orig_len u32       byte length of the original v1 file
             orig_crc32 u32     v1 body CRC32 (its trailing u32)
  stream1, stream2  per encoding:
             0 raw:           stream1 = intent_Q then cat_Q (v1 order),
                              stream2 empty
             1 sparse-raw:    stream1 = bitmap, stream2 = values
             2 sparse-deflate: stream1 = zlib(bitmap), stream2 = zlib(values)
           bitmap: dim * ceil((n_intents+n_categories)/8) B; for feature j,
             byte j*row_bytes + r//8, bit r%8 (LSB first) = row r non-zero,
             rows 0..n_intents-1 intent, then category rows; padding bits
             beyond the last row must be zero.
           values: nnz int8 bytes, feature-major (j ascending, then r).
  crc32    u32, zlib.crc32 of every preceding v2 byte (as in v1)

Stdlib only. CLI:
  tmdl_v2.py encode IN.bin OUT.tmdl2 [--encoding auto|raw|sparse-raw|sparse-deflate]
  tmdl_v2.py decode IN.tmdl2 OUT.bin
  tmdl_v2.py verify IN.bin [IN.tmdl2]   # round-trip + sha256 comparison
  tmdl_v2.py measure [--json]           # shipped weights + asset projection
"""
import argparse
import hashlib
import json
import os
import struct
import sys
import zlib

HEADER = struct.Struct("<4sHBBIHHffI")          # 28 B, as v1
SECTION = struct.Struct("<B3sIIIII")            # 24 B, v2 only
ENC_RAW, ENC_SPARSE_RAW, ENC_SPARSE_DEFLATE = 0, 1, 2
ENC_NAMES = {0: "raw", 1: "sparse-raw", 2: "sparse-deflate"}
# Decoder sanity cap: refuse headers claiming absurd models before
# inflating anything (zip-bomb guard). Shipped files are ~2.7 MB.
MAX_ORIG_LEN = 64 * 1024 * 1024
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class TmdlError(ValueError):
    pass


def _parse_header(blob, want_version):
    if len(blob) < HEADER.size + 4:
        raise TmdlError(f"file too small: {len(blob)} B")
    magic, version, mode, _res, dim, ni, nc, _a, _t, _f = \
        HEADER.unpack_from(blob)
    if magic != b"TMDL":
        raise TmdlError("bad magic, not a TMDL file")
    if version != want_version:
        raise TmdlError(f"unsupported TMDL version {version} "
                        f"(expected {want_version})")
    if mode not in (0, 1):
        raise TmdlError(f"unknown mode code {mode}")
    if dim <= 0 or ni <= 0 or nc <= 0:
        raise TmdlError(f"bad dims dim={dim} intents={ni} categories={nc}")
    meta_end = HEADER.size + ni * ((nc + 7) // 8) + 4 * (2 * ni + 2 * nc)
    return {"mode": mode, "dim": dim, "n_intents": ni, "n_categories": nc,
            "rows": ni + nc, "meta_end": meta_end}


def parse_v1(blob):
    """Validate a v1 file structurally; return header info + slices."""
    info = _parse_header(blob, 1)
    weights_len = info["rows"] * info["dim"]
    expect = info["meta_end"] + weights_len + 4
    if len(blob) != expect:
        raise TmdlError(f"v1 length {len(blob)} != expected {expect} "
                        "(truncated or trailing bytes)")
    body_crc = struct.unpack_from("<I", blob, len(blob) - 4)[0]
    if zlib.crc32(blob[:-4]) & 0xFFFFFFFF != body_crc:
        raise TmdlError("v1 CRC32 mismatch (corrupt/truncated file)")
    info.update(weights=blob[info["meta_end"]:info["meta_end"] + weights_len],
                body_crc32=body_crc)
    return info


def _sparse_streams(weights, rows, dim):
    """Dense row-major weights -> (bitmap, values) feature-major."""
    row_bytes = (rows + 7) // 8
    bitmap = bytearray(dim * row_bytes)
    values = bytearray()
    offsets = [r * dim for r in range(rows)]
    for j in range(dim):
        base = j * row_bytes
        for r in range(rows):
            v = weights[offsets[r] + j]
            if v:
                bitmap[base + (r >> 3)] |= 1 << (r & 7)
                values.append(v)
    return bytes(bitmap), bytes(values)


def _dense_from_sparse(bitmap, values, rows, dim):
    row_bytes = (rows + 7) // 8
    if len(bitmap) != dim * row_bytes:
        raise TmdlError(f"bitmap length {len(bitmap)} != {dim * row_bytes}")
    if rows % 8:  # padding bits beyond last row must be zero
        pad_mask = 0xFF << (rows % 8)
        for j in range(dim):
            if bitmap[j * row_bytes + row_bytes - 1] & pad_mask:
                raise TmdlError("non-zero padding bit in bitmap")
    popcount = sum(bin(b).count("1") for b in bitmap)
    if popcount != len(values):
        raise TmdlError(f"bitmap popcount {popcount} != values {len(values)}")
    weights = bytearray(rows * dim)
    offsets = [r * dim for r in range(rows)]
    vi = 0
    for j in range(dim):
        base = j * row_bytes
        for r in range(rows):
            if bitmap[base + (r >> 3)] >> (r & 7) & 1:
                weights[offsets[r] + j] = values[vi]
                vi += 1
    return bytes(weights)


def encode_v1(blob, encoding="auto"):
    """Transcode a TMDL v1 file (bytes) to TMDL v2 (bytes), losslessly."""
    info = parse_v1(blob)
    weights, rows, dim = info["weights"], info["rows"], info["dim"]
    bitmap, values = _sparse_streams(weights, rows, dim)
    nnz = len(values)
    candidates = {  # encoding -> (stream1, stream2); preference = id order
        ENC_RAW: (weights, b""),
        ENC_SPARSE_RAW: (bitmap, values),
        ENC_SPARSE_DEFLATE: (zlib.compress(bitmap, 9),
                             zlib.compress(values, 9)),
    }
    if encoding == "auto":
        enc = min(candidates,
                  key=lambda e: (len(candidates[e][0]) + len(candidates[e][1]), e))
    else:
        enc = {v: k for k, v in ENC_NAMES.items()}[encoding]
    s1, s2 = candidates[enc]
    header = bytearray(blob[:HEADER.size])
    struct.pack_into("<H", header, 4, 2)        # version 1 -> 2, rest verbatim
    body = b"".join([
        bytes(header),
        blob[HEADER.size:info["meta_end"]],     # compat + scales/biases verbatim
        SECTION.pack(enc, b"\0\0\0", nnz, len(s1), len(s2),
                     len(blob), info["body_crc32"]),
        s1, s2,
    ])
    return body + struct.pack("<I", zlib.crc32(body) & 0xFFFFFFFF)


def _inflate(data, expected_len, what):
    d = zlib.decompressobj()
    out = d.decompress(data, expected_len + 1)  # bounded: zip-bomb guard
    if len(out) != expected_len or not d.eof or d.unused_data \
            or d.unconsumed_tail:
        raise TmdlError(f"{what} stream does not inflate to exactly "
                        f"{expected_len} B")
    return out


def decode_v2(blob):
    """Decode TMDL v2 (bytes) back to the exact original v1 bytes."""
    info = _parse_header(blob, 2)
    rows, dim, meta_end = info["rows"], info["dim"], info["meta_end"]
    if len(blob) < meta_end + SECTION.size + 4:
        raise TmdlError("v2 file too small for section header")
    enc, reserved, nnz, s1_len, s2_len, orig_len, orig_crc = \
        SECTION.unpack_from(blob, meta_end)
    if reserved != b"\0\0\0":
        raise TmdlError("section reserved bytes must be zero")
    if enc not in ENC_NAMES:
        raise TmdlError(f"unknown v2 encoding {enc}")
    if orig_len > MAX_ORIG_LEN:
        raise TmdlError(f"orig_len {orig_len} over sanity cap {MAX_ORIG_LEN}")
    expect_orig = meta_end + rows * dim + 4
    if orig_len != expect_orig:
        raise TmdlError(f"orig_len {orig_len} != expected {expect_orig} "
                        "for header dims")
    if nnz > rows * dim:
        raise TmdlError(f"nnz {nnz} exceeds weight count {rows * dim}")
    start = meta_end + SECTION.size
    if len(blob) != start + s1_len + s2_len + 4:
        raise TmdlError("v2 length does not match section stream lengths "
                        "(truncated or trailing bytes)")
    stored_crc = struct.unpack_from("<I", blob, len(blob) - 4)[0]
    if zlib.crc32(blob[:-4]) & 0xFFFFFFFF != stored_crc:
        raise TmdlError("v2 CRC32 mismatch (corrupt/truncated file)")
    s1 = blob[start:start + s1_len]
    s2 = blob[start + s1_len:start + s1_len + s2_len]
    if enc == ENC_RAW:
        if s2_len != 0 or s1_len != rows * dim:
            raise TmdlError("raw encoding stream lengths wrong")
        weights = s1
        if sum(1 for b in weights if b) != nnz:
            raise TmdlError("nnz does not match raw weights")
    else:
        bitmap_len = dim * ((rows + 7) // 8)
        if enc == ENC_SPARSE_RAW:
            bitmap, values = s1, s2
        else:
            bitmap = _inflate(s1, bitmap_len, "bitmap")
            values = _inflate(s2, nnz, "values")
        if len(values) != nnz:
            raise TmdlError(f"values length {len(values)} != nnz {nnz}")
        weights = _dense_from_sparse(bitmap, values, rows, dim)
    header = bytearray(blob[:HEADER.size])
    struct.pack_into("<H", header, 4, 1)        # version 2 -> 1
    rebuilt = b"".join([bytes(header), blob[HEADER.size:meta_end],
                        weights, struct.pack("<I", orig_crc)])
    if len(rebuilt) != orig_len or \
            zlib.crc32(rebuilt[:-4]) & 0xFFFFFFFF != orig_crc:
        raise TmdlError("rebuilt v1 does not reproduce orig_len/orig_crc32")
    return rebuilt


def inspect_v2(blob):
    """Section metadata of a v2 file, without decoding weights."""
    info = _parse_header(blob, 2)
    enc, _r, nnz, s1, s2, orig_len, orig_crc = \
        SECTION.unpack_from(blob, info["meta_end"])
    return {"encoding": ENC_NAMES.get(enc, f"unknown({enc})"), "nnz": nnz,
            "stream1_bytes": s1, "stream2_bytes": s2,
            "orig_len": orig_len, "orig_crc32": orig_crc,
            "v2_bytes": len(blob), "dim": info["dim"], "rows": info["rows"]}


def measure(paths=None, baselines=True):
    """Encode the shipped weights; sizes vs v1 and whole-file deflate.

    baselines=False skips the slow whole-file zlib9 comparison
    (whole_file_zlib9_bytes=None); used by tests.
    """
    if paths is None:
        paths = [os.path.join(ROOT, "kotlin/assets/model/personal_v5.bin"),
                 os.path.join(ROOT, "kotlin/assets/model/store_v3.bin")]
    rows = []
    for path in paths:
        with open(path, "rb") as f:
            blob = f.read()
        v2 = encode_v1(blob)
        back = decode_v2(v2)
        info, meta = parse_v1(blob), inspect_v2(v2)
        rows.append({
            "file": os.path.relpath(path, ROOT),
            "v1_bytes": len(blob), "v2_bytes": len(v2),
            "encoding": meta["encoding"], "nnz": meta["nnz"],
            "weights": info["rows"] * info["dim"],
            "zero_fraction": 1 - meta["nnz"] / (info["rows"] * info["dim"]),
            "whole_file_zlib9_bytes": (len(zlib.compress(blob, 9))
                                       if baselines else None),
            # meta + section + bitmap + values + crc, no re-encode needed
            "sparse_raw_bytes": info["meta_end"] + SECTION.size
            + info["dim"] * ((info["rows"] + 7) // 8) + meta["nnz"] + 4,
            "roundtrip_byte_identical": back == blob,
            "v1_sha256": hashlib.sha256(blob).hexdigest(),
            "decoded_sha256": hashlib.sha256(back).hexdigest(),
        })
    other = ["kotlin/assets/model/labels.json", "lexicon/lexicon.json",
             "taxonomy/taxonomy.json", "spelling/misspell_map.json"]
    other_bytes = sum(os.path.getsize(os.path.join(ROOT, p)) for p in other)
    v1_total = sum(r["v1_bytes"] for r in rows) + other_bytes
    v2_total = sum(r["v2_bytes"] for r in rows) + other_bytes
    return {"models": rows, "other_assets_bytes": other_bytes,
            "complete_assets_v1_bytes": v1_total,
            "complete_assets_v2_projected_bytes": v2_total,
            "budget_bytes": 5_000_000,
            "headroom_v1_bytes": 5_000_000 - v1_total,
            "headroom_v2_projected_bytes": 5_000_000 - v2_total,
            "note": "Projection only: v2 is not shipped; decoder code size "
                    "not counted (compiled Kotlin/DEX unknown, as in "
                    "size_manifest.py)."}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("encode"); e.add_argument("inp"); e.add_argument("out")
    e.add_argument("--encoding", default="auto",
                   choices=["auto"] + list(ENC_NAMES.values()))
    d = sub.add_parser("decode"); d.add_argument("inp"); d.add_argument("out")
    v = sub.add_parser("verify"); v.add_argument("inp")
    v.add_argument("v2", nargs="?")
    m = sub.add_parser("measure"); m.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)
    try:
        if args.cmd == "encode":
            with open(args.inp, "rb") as f:
                blob = f.read()
            out = encode_v1(blob, args.encoding)
            with open(args.out, "wb") as f:
                f.write(out)
            print(f"{args.inp}: {len(blob):,} B v1 -> {len(out):,} B v2 "
                  f"({inspect_v2(out)['encoding']}) -> {args.out}")
        elif args.cmd == "decode":
            with open(args.inp, "rb") as f:
                blob = f.read()
            out = decode_v2(blob)
            with open(args.out, "wb") as f:
                f.write(out)
            print(f"{args.inp}: {len(blob):,} B v2 -> {len(out):,} B v1 "
                  f"sha256={hashlib.sha256(out).hexdigest()} -> {args.out}")
        elif args.cmd == "verify":
            with open(args.inp, "rb") as f:
                blob = f.read()
            if args.v2:
                with open(args.v2, "rb") as f:
                    v2 = f.read()
            else:
                v2 = encode_v1(blob)
            back = decode_v2(v2)
            ok = back == blob
            print(f"{args.inp}: v1={len(blob):,} B v2={len(v2):,} B "
                  f"({inspect_v2(v2)['encoding']}) roundtrip_identical={ok} "
                  f"sha256={hashlib.sha256(blob).hexdigest()}")
            return 0 if ok else 1
        elif args.cmd == "measure":
            r = measure()
            if args.json:
                print(json.dumps(r, indent=1))
            else:
                for x in r["models"]:
                    print(f"{x['file']}: v1 {x['v1_bytes']:,} B -> "
                          f"v2 {x['v2_bytes']:,} B ({x['encoding']}, "
                          f"nnz {x['nnz']:,}/{x['weights']:,}, "
                          f"zeros {x['zero_fraction']:.1%}); "
                          f"whole-file zlib9 {x['whole_file_zlib9_bytes']:,} B; "
                          f"sparse-raw {x['sparse_raw_bytes']:,} B; "
                          f"roundtrip_identical={x['roundtrip_byte_identical']}")
                print(f"complete assets: v1 {r['complete_assets_v1_bytes']:,} B "
                      f"(headroom {r['headroom_v1_bytes']:,} B) -> "
                      f"v2 projected {r['complete_assets_v2_projected_bytes']:,} B "
                      f"(headroom {r['headroom_v2_projected_bytes']:,} B) "
                      f"of {r['budget_bytes']:,} B budget; "
                      f"other assets {r['other_assets_bytes']:,} B unchanged. "
                      "Prototype only, not shipped.")
    except (TmdlError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
