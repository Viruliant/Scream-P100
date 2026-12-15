#!/usr/bin/env python3
"""M0 identity check: is the on-disk IQ4_NL PLE table the same weights as
ISTA's BF16 table?

per_layer_token_embd.weight is [128, 160003584]; q4e reads it as 160,003,584
rows of 128 elements (GTensor::row_bytes = ne0/block*bytes -> 72 B per IQ4_NL
row, 256 B per BF16 row; the forward pass indexes rows by hashed token
context: row = mixed % ple_voc[h] + ple_off[h], q4e.cu ~4138-4145).

So: sample seeded-random rows (and the edge rows), dequantize both sides with
q4e's own row semantics -- IQ4_NL as 18-byte blocks (f16 scale + 16 code
bytes, grid {-127..113}, low nibble -> first 16, high nibble -> next 16,
mirroring iq4nl_row in q4e.cu) and BF16 as uint16 << 16 -- and compare.

Pass = quantization noise only: pooled Pearson r > 0.99 and median
relative error < 0.10. If it fails, shard 2 must be ISTA's Q8_0 table.

Usage: table_identity.py [--rows N] [--seed S] [bf16.gguf iq4nl.gguf]
"""
import argparse
import struct
import sys

import numpy as np

IQ4NL_GRID = np.array(
    [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113],
    dtype=np.float32,
)
PLE = "per_layer_token_embd.weight"
BF16_DEFAULT = "/home/5dd578ff/shared/models/gsq-rco/ngram/Qwen4-35B-A3B-ngram-BF16.gguf"
IQ4NL_DEFAULT = "/home/5dd578ff/shared/models/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf"


def parse_header(path):
    """Parse a GGUF header; return (tensors, ver) with tensors mapping
    name -> (dims, type, absolute data offset).

    GGUF stores per-tensor offsets relative to the start of the data section,
    which begins at align_up(header_size, general.alignment or 32) -- the same
    rule as GgufMin in engine-q4e/src/gguf_min.cpp (data0 + offs[k]).
    """
    with open(path, "rb") as f:
        def rd(n):
            b = f.read(n)
            if len(b) != n:
                raise SystemExit(f"{path}: truncated header")
            return b

        def val(t):
            fmt = {
                0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i",
                6: "<f", 7: "<B", 10: "<Q", 11: "<q", 12: "<d",
            }[t]
            return struct.unpack(fmt, rd(struct.calcsize(fmt)))[0]

        def skip(t):
            if t == 8:
                n = struct.unpack("<Q", rd(8))[0]
                rd(n)
            elif t == 9:
                et, n = struct.unpack("<IQ", rd(12))
                for _ in range(n):
                    skip(et)
            else:
                val(t)

        magic, ver, nt, nkv = struct.unpack("<IIQQ", rd(24))
        if magic != 0x46554747:
            raise SystemExit(f"{path}: not a GGUF (magic {magic:#x})")
        alignment = 32
        for _ in range(nkv):
            n = struct.unpack("<Q", rd(8))[0]
            key = rd(n).decode("utf-8", "replace")
            t = struct.unpack("<I", rd(4))[0]
            if key == "general.alignment" and t in (0, 1, 2, 3, 4, 5, 7, 10, 11):
                alignment = val(t)
            else:
                skip(t)
        tensors = {}
        for _ in range(nt):
            n = struct.unpack("<Q", rd(8))[0]
            name = rd(n).decode("utf-8", "replace")
            nd = struct.unpack("<I", rd(4))[0]
            dims = [struct.unpack("<Q", rd(8))[0] for _ in range(nd)]
            ty, off = struct.unpack("<IQ", rd(12))
            tensors[name] = (dims, ty, off)
        hdr = f.tell()
    data0 = (hdr + alignment - 1) // alignment * alignment
    return {k: (d, t, data0 + o) for k, (d, t, o) in tensors.items()}, ver


def iq4nl_rows(raw):
    """Dequantize IQ4_NL rows: raw is (R, 18*B) -> (R, 32*B) float32.
    Mirrors iq4nl_row in q4e.cu: f16 scale, low nibble -> first 16,
    high nibble -> next 16 of each 32-element block."""
    R, W = raw.shape
    b = W // 18
    m = raw.reshape(R, b, 18)
    scale = m[:, :, :2].copy().view(np.float16).reshape(R, b).astype(np.float32)  # (R, b)
    codes = m[:, :, 2:].astype(np.int32)  # (R, b, 16)
    lo = codes & 0xF
    hi = codes >> 4
    out = np.empty((R, b, 32), dtype=np.float32)
    out[:, :, :16] = scale[:, :, None] * IQ4NL_GRID[lo]
    out[:, :, 16:] = scale[:, :, None] * IQ4NL_GRID[hi]
    return out.reshape(R, -1)


def bf16_rows(raw):
    """BF16 rows (uint16 LE) -> float32."""
    u = np.frombuffer(raw, dtype="<u2").reshape(raw.shape[0], -1)
    return (u.astype(np.uint32) << 16).view(np.float32)


def read_rows(path, base, row_bytes, rows):
    """Read the given row indices (into the tensor at byte offset base) as
    (R, row_bytes) uint8, in contiguous chunks."""
    order = np.argsort(rows)
    out = np.empty((len(rows), row_bytes), dtype=np.uint8)
    with open(path, "rb") as f:
        i = 0
        while i < len(order):
            j = i
            while j + 1 < len(order) and rows[order[j + 1]] == rows[order[j]] + 1:
                j += 1
            idx = order[i:j + 1]
            f.seek(base + int(rows[idx[0]]) * row_bytes)
            n = (j - i + 1) * row_bytes
            buf = f.read(n)
            if len(buf) != n:
                raise SystemExit(f"{path}: short read at row {rows[idx[0]]}")
            out[idx] = np.frombuffer(buf, dtype=np.uint8).reshape(len(idx), row_bytes)
            i = j + 1
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, default=65536, help="random rows to compare")
    ap.add_argument("--seed", type=int, default=20261215)
    ap.add_argument("bf16", nargs="?", default=BF16_DEFAULT)
    ap.add_argument("iq4nl", nargs="?", default=IQ4NL_DEFAULT)
    a = ap.parse_args()

    tb, vb = parse_header(a.bf16)
    ti, vi = parse_header(a.iq4nl)
    if PLE not in tb or PLE not in ti:
        raise SystemExit(f"PLE tensor missing (bf16: {PLE in tb}, iq4nl: {PLE in ti})")
    db, tyb, ob = tb[PLE]
    di, tyi, oi = ti[PLE]
    print(f"BF16  {a.bf16}\n      {PLE} dims={db} type={tyb} (30=BF16) offset={ob} ver={vb}")
    print(f"IQ4NL {a.iq4nl}\n      {PLE} dims={di} type={tyi} (20=IQ4_NL) offset={oi} ver={vi}")
    if db != di or len(db) != 2:
        raise SystemExit(f"unexpected/differing dims: {db} vs {di}")
    if tyb != 30 or tyi != 20:
        raise SystemExit(f"unexpected types: {tyb}, {tyi}")
    nrow, nrows = db[0], db[1]          # q4e row = ne0 elements; ne1 rows
    if nrow % 32:
        raise SystemExit(f"row width {nrow} not a multiple of 32")
    row_bf, row_iq = nrow * 2, nrow // 32 * 18
    import os
    for pth, off, rb in ((a.bf16, ob, row_bf), (a.iq4nl, oi, row_iq)):
        if off + nrows * rb > os.path.getsize(pth):
            raise SystemExit(f"{pth}: tensor runs past EOF (offset {off}, {nrows}x{rb} B)")
    print(f"q4e row semantics: {nrows} rows x {nrow} elems; BF16 row {row_bf} B, IQ4_NL row {row_iq} B")

    rng = np.random.default_rng(a.seed)
    rows = np.unique(
        np.concatenate([
            rng.integers(0, nrows, size=a.rows),
            [0, 1, nrows // 2, nrows - 2, nrows - 1],  # edge rows
        ])
    )
    print(f"comparing {len(rows)} seeded rows (seed={a.seed})")

    raw_b = read_rows(a.bf16, ob, row_bf, rows)
    raw_i = read_rows(a.iq4nl, oi, row_iq, rows)

    yb = bf16_rows(raw_b).astype(np.float64)
    yi = iq4nl_rows(raw_i).astype(np.float64)
    assert yb.shape == yi.shape == (len(rows), nrow), (yb.shape, yi.shape)

    A, B = yb.ravel(), yi.ravel()
    R = float(np.corrcoef(A, B)[0, 1])
    rel = np.abs(A - B) / np.maximum(np.abs(A), 1e-6)
    med = float(np.median(rel))
    rms = float(np.sqrt(np.mean((A - B) ** 2)))
    scale = float(np.sqrt(np.mean(A ** 2)))
    # worst rows
    row_r = np.array([np.corrcoef(yb[i], yi[i])[0, 1] for i in range(len(rows))])
    print(f"pooled over {len(rows)}x{nrow} = {A.size} elems:")
    print(f"  pearson r        = {R:.6f}   (pass > 0.99)")
    print(f"  median rel err   = {med:.4f}   (pass < 0.10)")
    print(f"  RMS err          = {rms:.5f}  (BF16 row RMS {scale:.4f}, nRMSE {rms/scale:.4f})")
    print(f"  per-row r: min {row_r.min():.4f}, p1 {np.percentile(row_r,1):.4f}, median {np.median(row_r):.4f}")
    ok = R > 0.99 and med < 0.10
    print("VERDICT: " + ("IDENTICAL WEIGHTS -- IQ4_NL shard-2 symlink is safe"
                          if ok else "DIFFERENT WEIGHTS -- fall back to ISTA Q8_0 table"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
