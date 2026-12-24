#!/usr/bin/env python3
"""T-LIST on a file written here: `q4asm list` against the tensor table gguf-py reads.

Writes two GGUF files (as a split model has) with metadata of every value type, arrays
among them, a `general.alignment` of 64 in one, and tensors of every element type a file
may hold with one to four dimensions; `q4asm list <first> <second>` must print what
gguf-py's reader gives for name, type, dimensions and file offset. The file with
alignment 64 comes first, and both headers end where the two alignments give different
offsets: a reader that ignored the key, or kept it for the next file, prints another
table. No model needed.

Usage: list_check.py <q4asm> [<second q4asm> ...]   (every binary is checked the same way)
"""
import os
import struct
import subprocess
import sys
import tempfile

if os.environ.get("GGUF_PY") and os.path.isdir(os.environ["GGUF_PY"]):
    sys.path.insert(0, os.environ["GGUF_PY"])   # gguf-py of a llama.cpp tree; else an installed gguf
from gguf import GGUFReader

# ggml type -> (elements per block, bytes per block)
BLOCK = {0: (1, 4), 1: (1, 2), 8: (32, 34), 12: (256, 144), 13: (256, 176), 14: (256, 210),
         20: (32, 18), 30: (1, 2)}


def s(text):
    raw = text.encode()
    return struct.pack("<Q", len(raw)) + raw


def kv(key, vtype, payload):
    return s(key) + struct.pack("<I", vtype) + payload


def write(path, kvs, tensors, align):
    """Writes the file so that its header ends 1 to 32 bytes after a multiple of 64 (a
    padding string in the metadata sees to that): the data then starts at another offset
    with alignment 32 than with 64, and a reader that used the wrong one of the two
    prints another table."""
    for pad in range(64):
        body, start = layout(kvs + [kv("a.pad", 8, s("x" * pad))], tensors, align)
        if 1 <= start % 64 <= 32:
            break
    else:
        raise AssertionError("no padding gives the header the length the test needs")
    with open(path, "wb") as f:
        f.write(body)


def layout(kvs, tensors, align):
    infos, data = b"", b""
    for name, ttype, dims in tensors:
        elems, size = BLOCK[ttype]
        count = 1
        for d in dims:
            count *= d
        data += b"\0" * (-len(data) % align)
        infos += s(name) + struct.pack("<I", len(dims)) + b"".join(struct.pack("<Q", d) for d in dims)
        infos += struct.pack("<IQ", ttype, len(data))
        data += bytes(count // elems * size)
    body = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(kvs)) + b"".join(kvs) + infos
    start = len(body)
    return body + b"\0" * (-len(body) % align) + data, start


def reference(paths):
    lines = []
    for path in paths:
        for t in GGUFReader(path).tensors:
            lines.append(f"{t.name}\t{int(t.tensor_type)}\t{','.join(str(int(d)) for d in t.shape)}\t{t.data_offset}")
    return lines


def main():
    binaries = sys.argv[1:]
    if not binaries:
        sys.exit(__doc__)
    scalars = [kv("general.architecture", 8, s("qwen4exp")), kv("a.u8", 0, b"\x07"), kv("a.i8", 1, b"\xf9"),
               kv("a.u16", 2, struct.pack("<H", 513)), kv("a.i16", 3, struct.pack("<h", -2)),
               kv("a.u32", 4, struct.pack("<I", 70000)), kv("a.i32", 5, struct.pack("<i", -3)),
               kv("a.f32", 6, struct.pack("<f", 1.5)), kv("a.bool", 7, b"\x01"),
               kv("a.u64", 10, struct.pack("<Q", 1 << 40)), kv("a.i64", 11, struct.pack("<q", -5)),
               kv("a.f64", 12, struct.pack("<d", 2.5)),
               kv("a.strings", 9, struct.pack("<IQ", 8, 3) + s("one") + s("") + s("three")),
               kv("a.floats", 9, struct.pack("<IQ", 6, 5) + struct.pack("<5f", 1, 2, 3, 4, 5)),
               kv("a.empty", 9, struct.pack("<IQ", 4, 0))]
    first = [("token_embd.weight", 14, [256, 7]), ("blk.0.norm.weight", 0, [64]),
             ("blk.0.ffn_gate_exps.weight", 12, [256, 5, 3]), ("blk.0.q8.weight", 8, [64, 9]),
             ("blk.0.half.weight", 1, [3, 5]), ("blk.0.conv.weight", 0, [2, 3, 4, 5])]
    second = [("blk.1.q5.weight", 13, [512, 3]), ("blk.1.bf16.weight", 30, [10, 4]),
              ("blk.1.iq4.weight", 20, [96, 2]), ("a name with spaces and \u00e7", 0, [1])]
    failures = 0
    with tempfile.TemporaryDirectory() as tmp:
        paths = [os.path.join(tmp, "one.gguf"), os.path.join(tmp, "two.gguf")]
        write(paths[0], [kv("general.alignment", 4, struct.pack("<I", 64))] + scalars[:3], second, 64)
        write(paths[1], scalars, first, 32)
        want = reference(paths)
        assert len(want) == len(first) + len(second)
        for binary in binaries:
            run = subprocess.run([binary, "list", *paths], capture_output=True)
            got = run.stdout.decode(errors="replace").splitlines()
            if run.returncode != 0 or got != want:
                failures += 1
                print(f"T-LIST: {binary}: exit status {run.returncode}, {run.stderr.decode(errors='replace').strip()!r}")
                for a, b in zip(got + [""] * len(want), want):
                    if a != b:
                        print(f"  got  {a!r}\n  want {b!r}")
                        break
            else:
                print(f"T-LIST: {binary}: {len(got)} tensors of two files as gguf-py reads them")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
