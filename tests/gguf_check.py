#!/usr/bin/env python3
"""T-GGUF: damaged and hostile model files. Writes small GGUF files (one large but sparse)
into a scratch directory and expects q4asm to stop on each with its message and exit
status 1, never with a signal. Usage: gguf_check.py <q4asm> <scratch dir> [commands]
With a third argument (commands, comma-separated, e.g. "list") only the files read with
those commands are tried: for a build that does not have the others yet (the AArch64
port); the others are counted as not run."""
import os
import struct
import subprocess
import sys

Q4ASM, TMP = sys.argv[1], sys.argv[2]
ONLY = set(sys.argv[3].split(",")) if len(sys.argv) > 3 else None
os.makedirs(TMP, exist_ok=True)

U8, U32, U64, STR, ARR = 0, 4, 10, 8, 9


def s(b):
    b = b.encode() if isinstance(b, str) else b
    return struct.pack("<Q", len(b)) + b


def kv(key, vtype, payload):
    return s(key) + struct.pack("<I", vtype) + payload


def strarr(items):
    return struct.pack("<IQ", STR, len(items)) + b"".join(s(x) for x in items)


def tinfo(name, dims, ttype, off):
    return (s(name) + struct.pack("<I", len(dims)) + b"".join(struct.pack("<Q", d) for d in dims)
            + struct.pack("<IQ", ttype, off))


def gguf(kvs=(), tensors=(), data=b"", align=32, n_tensors=None, n_kvs=None, size=None):
    head = b"GGUF" + struct.pack("<IQQ", 3, len(tensors) if n_tensors is None else n_tensors,
                                 len(kvs) if n_kvs is None else n_kvs)
    body = head + b"".join(kvs) + b"".join(tensors)
    body += b"\0" * (-len(body) % align) + data
    return body, size


TRUNC = "ends inside its header"
DATA = "the data of a tensor"
TYPE = "has a type this engine does not read"
ALIGN = "general.alignment"
TOKLIM = "larger than the tables"
SHAPE = "does not have the shape this engine is built for"
NDIM = "more than 4 dimensions"

F32_1 = tinfo("a", [8], 0, 0)
cases = []      # (name, command, file bytes or (bytes, sparse size), expected text or None)


def case(name, cmd, f, want):
    cases.append((name, cmd, f, want))


LIST = ["list"]
case("valid file", LIST, gguf(tensors=[F32_1], data=b"\0" * 32), None)
case("ten bytes", LIST, (b"GGUF\3\0\0\0\0\0", None), TRUNC)
case("counts past the end", LIST, gguf(n_kvs=5), TRUNC)
case("key length past the end", LIST,
     (b"GGUF" + struct.pack("<IQQ", 3, 0, 1) + struct.pack("<Q", 1 << 62) + b"x", None), TRUNC)
case("key length wraps", LIST,
     (b"GGUF" + struct.pack("<IQQ", 3, 0, 1) + struct.pack("<Q", (1 << 64) - 4) + b"x" * 16, None), TRUNC)
case("string value past the end", LIST, gguf([kv("k", STR, struct.pack("<Q", 1 << 40))]), TRUNC)
case("u8 array past the end", LIST, gguf([kv("k", ARR, struct.pack("<IQ", U8, 1 << 62))]), TRUNC)
case("u64 array size wraps", LIST, gguf([kv("k", ARR, struct.pack("<IQ", U64, 1 << 62))]), TRUNC)
case("string array past the end", LIST,
     gguf([kv("k", ARR, struct.pack("<IQ", STR, 1 << 40) + s("ab"))]), TRUNC)
case("tensor count past the end", LIST, gguf(tensors=[F32_1], n_tensors=1000), TRUNC)
case("tensor name past the end", LIST, gguf(tensors=[struct.pack("<Q", 1 << 50) + b"ab"]), TRUNC)
case("five dimensions", LIST, gguf(tensors=[tinfo("a", [1, 1, 1, 1, 1], 0, 0)]), NDIM)
case("type Q4_1", LIST, gguf(tensors=[tinfo("a", [32], 3, 0)], data=b"\0" * 64), TYPE)
case("internal type 15", LIST, gguf(tensors=[tinfo("a", [256], 15, 0)], data=b"\0" * 160), TYPE)
case("type 99", LIST, gguf(tensors=[tinfo("a", [32], 99, 0)], data=b"\0" * 64), TYPE)
case("data past the end", LIST, gguf(tensors=[tinfo("a", [64], 0, 0)], data=b"\0" * 32), DATA)
case("offset past the end", LIST, gguf(tensors=[tinfo("a", [8], 0, 1 << 40)], data=b"\0" * 32), DATA)
case("offset wraps", LIST, gguf(tensors=[tinfo("a", [8], 0, (1 << 64) - 32)], data=b"\0" * 32), DATA)
case("size wraps", LIST, gguf(tensors=[tinfo("a", [1 << 32, 1 << 32], 0, 0)], data=b"\0" * 32), DATA)
case("part of a block", LIST, gguf(tensors=[tinfo("a", [48], 8, 0)], data=b"\0" * 96), DATA)
case("offset not aligned", LIST, gguf(tensors=[tinfo("a", [4], 0, 4)], data=b"\0" * 64), DATA)
case("alignment 0", LIST, gguf([kv("general.alignment", U32, struct.pack("<I", 0))]), ALIGN)
case("alignment 48", LIST, gguf([kv("general.alignment", U32, struct.pack("<I", 48))]), ALIGN)
case("alignment as u64", LIST, gguf([kv("general.alignment", U64, struct.pack("<Q", 32))]), ALIGN)

TOK = ["tokenize", "x"]
case("too many tokens", TOK,
     gguf([kv("tokenizer.ggml.tokens", ARR, strarr([b""] * ((1 << 19) + 1)))]), TOKLIM)
case("tokens past the byte pool", TOK,
     gguf([kv("tokenizer.ggml.tokens", ARR, strarr([b"a" * (1 << 20)] * 65))]), TOKLIM)
case("too many merges", TOK,
     gguf([kv("tokenizer.ggml.tokens", ARR, strarr([b"a", b"b"])),
           kv("tokenizer.ggml.merges", ARR, strarr([b"a b"] * ((1 << 19) + 1)))]), TOKLIM)


def model(wrong):
    """The six global tensors with the shapes of the engine, then blk.0.hc_attn_norm; the
    per-layer table is 11.5 GB, so the file is sparse."""
    v = 1024
    q8 = lambda n: n // 32 * 34
    specs = [("token_embd.weight", [2048, v], 8, q8(2048) * v),
             ("output.weight", [2048, v], 8, q8(2048) * v),
             ("output_hc_norm.weight", [8192], 0, 8192 * 4),
             ("output_hc_down.weight", [8192, 256], 0, 8192 * 256 * 4),
             ("output_hc_up.weight", [256, 8192], 0, 256 * 8192 * 4),
             ("per_layer_token_embd.weight", [128, 160003584], 20, 128 // 32 * 18 * 160003584),
             ("blk.0.hc_attn_norm.weight", [8192], 0, 8192 * 4)]
    specs = [(n, wrong[1], t, wrong[1][0] * 4) if n == wrong[0] else (n, d, t, z)
             for n, d, t, z in specs]                # (the wrong ones are f32 vectors)
    off, ti = 0, []
    for name, dims, t, size in specs:
        ti.append(tinfo(name, dims, t, off))
        off += size + (-size % 32)
    body, _ = gguf(tensors=ti)
    return body, len(body) + off


FWD = ["fwd", "-", "1"]
case("global tensor of another shape", FWD, model(("output_hc_norm.weight", [4096])), SHAPE)
case("block tensor of another shape", FWD, model(("blk.0.hc_attn_norm.weight", [4096])), SHAPE)

fails = skipped = 0
for i, (name, cmd, (body, size), want) in enumerate(cases):
    if ONLY is not None and cmd[0] not in ONLY:
        skipped += 1
        continue
    path = os.path.join(TMP, f"g{i}.gguf")
    with open(path, "wb") as f:
        f.write(body)
        if size:
            f.truncate(size)
    try:
        r = subprocess.run([Q4ASM] + cmd + [path], capture_output=True, timeout=120)
        status, err = r.returncode, r.stderr.decode(errors="replace")
    except subprocess.TimeoutExpired:
        status, err = "no end after 120 s", ""
    if want is None:
        ok = status == 0
    else:
        ok = status == 1 and want in err
    if not ok:
        fails += 1
        print(f"FAIL {name}: status {status}, stderr {err.strip()[:200]!r}")
    os.remove(path)
tried = len(cases) - skipped
if not tried:
    sys.exit(f"T-GGUF: no file is read with {sorted(ONLY)}: nothing was tried")
print(f"T-GGUF: {tried - fails}/{tried} files handled as expected"
      + (f"; {skipped} not run (commands other than {', '.join(sorted(ONLY))})" if skipped else ""))
sys.exit(1 if fails else 0)
