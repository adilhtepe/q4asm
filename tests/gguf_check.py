#!/usr/bin/env python3
"""T-GGUF: damaged and hostile model files. Writes small GGUF files (one large but sparse)
into a scratch directory and expects q4asm to stop on each with its message and exit
status 1, never with a signal. Usage: gguf_check.py <q4asm> <scratch dir> [commands]
With a third argument (commands, comma-separated, e.g. "list") only the files read with
those commands are tried: for a build that does not have the others yet (the AArch64
port); the others are counted as not run."""
import atexit
import os
import shutil
import struct
import subprocess
import sys
import tempfile

Q4ASM = sys.argv[1]
ONLY = set(sys.argv[3].split(",")) if len(sys.argv) > 3 else None
os.makedirs(sys.argv[2], exist_ok=True)
TMP = tempfile.mkdtemp(dir=sys.argv[2])     # of this run alone: two may run at a time
atexit.register(shutil.rmtree, TMP, ignore_errors=True)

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

# A dimension of 0: a tensor without elements, whose sizes later code divides by and loops over.
DIM0 = "has a dimension of 0"
case("dimension 0, one dimension", LIST, gguf(tensors=[tinfo("a", [0], 0, 0)], data=b"\0" * 32), DIM0)
case("dimension 0, the second of two", LIST, gguf(tensors=[tinfo("a", [8, 0], 0, 0)], data=b"\0" * 32), DIM0)
case("dimension 0, the first of two", LIST, gguf(tensors=[tinfo("a", [0, 8], 0, 0)], data=b"\0" * 32), DIM0)
case("dimension 0, the third of three", LIST, gguf(tensors=[tinfo("a", [8, 4, 0], 0, 0)], data=b"\0" * 32), DIM0)
case("dimension 0, the fourth of four", LIST, gguf(tensors=[tinfo("a", [2, 2, 2, 0], 0, 0)], data=b"\0" * 32), DIM0)
case("dimension 0 of Q8_0 rows", LIST, gguf(tensors=[tinfo("a", [32, 0], 8, 0)], data=b"\0" * 64), DIM0)
case("dimension 0 beside one of 2^61", LIST, gguf(tensors=[tinfo("a", [1 << 61, 0], 0, 0)], data=b"\0" * 32), DIM0)
case("dimension 0 in the second tensor", LIST,
     gguf(tensors=[F32_1, tinfo("b", [0, 8], 0, 32)], data=b"\0" * 64), DIM0)
# Sizes that wrap where "size wraps" does not reach: in a row, in the third and in the fourth dimension.
case("row size wraps", LIST, gguf(tensors=[tinfo("a", [1 << 62], 0, 0)], data=b"\0" * 32), DATA)
case("size wraps in the third dimension", LIST,
     gguf(tensors=[tinfo("a", [1 << 21, 1 << 21, 1 << 21], 0, 0)], data=b"\0" * 32), DATA)
case("size wraps in the fourth dimension", LIST,
     gguf(tensors=[tinfo("a", [1 << 16] * 4, 0, 0)], data=b"\0" * 32), DATA)
# The tokenizer: an array without elements, and a vocabulary without a token for every byte.
case("no tokens", TOK,
     gguf([kv("tokenizer.ggml.tokens", ARR, strarr([])),
           kv("tokenizer.ggml.merges", ARR, strarr([b"a b"]))]), "tokenizer.ggml.tokens of the model file is empty")
case("no merges", TOK,
     gguf([kv("tokenizer.ggml.tokens", ARR, strarr([b"a", b"b"])),
           kv("tokenizer.ggml.merges", ARR, strarr([]))]), "tokenizer.ggml.merges of the model file is empty")
case("tokens without the bytes", TOK,
     gguf([kv("tokenizer.ggml.tokens", ARR, strarr([b"a", b"b"])),
           kv("tokenizer.ggml.merges", ARR, strarr([b"a b"]))]), "has no token for one of the 256 bytes")
# The engine's numbers against the metadata (src/zhparam.s): the keys of the model file with
# the values the engine is built for, then the same with one value changed at a time.  The
# files have no tensors: the metadata is compared before the first tensor is looked for.
U16, I32, F32, BOOL = 2, 5, 6, 7
FMT = {U8: "<B", U16: "<H", U32: "<I", I32: "<i", F32: "<f", BOOL: "<?", U64: "<Q"}
A = "qwen4exp."
FULL = [i % 4 == 3 or i == 40 for i in range(41)]       # the blocks with full attention
META = [    # (key, type of the value or of the elements of the list, value): as the model file has them
    ("general.architecture", STR, "qwen4exp"),
    (A + "block_count", U32, 41), (A + "nextn_predict_layers", U32, 1),
    (A + "embedding_length", U32, 2048), (A + "embedding_length_per_layer_input", U32, 128),
    (A + "full_attention_interval", U32, 4), (A + "expert_count", U32, 256),
    (A + "expert_used_count", U32, 8), (A + "expert_feed_forward_length", U32, 512),
    (A + "expert_shared_feed_forward_length", U32, 512),
    (A + "attention.head_count", U32, 16), (A + "attention.head_count_kv", U32, 2),
    (A + "attention.key_length", U32, 256), (A + "attention.value_length", U32, 256),
    (A + "attention.layer_norm_rms_epsilon", F32, 1e-6),
    (A + "attention.recurrent_layers", BOOL, [not f for f in FULL]),
    (A + "attention.compress_ratios", I32, [4 * f for f in FULL]),
    (A + "attention.indexer.head_count", U32, 4), (A + "attention.indexer.key_length", U32, 128),
    (A + "attention.indexer.top_k", U32, 2048),
    (A + "rope.dimension_count", U32, 64), (A + "rope.dimension_sections", I32, [11, 11, 10, 0]),
    (A + "rope.freq_base", F32, 1e7),
    (A + "ssm.conv_kernel", U32, 4), (A + "ssm.state_size", U32, 128), (A + "ssm.group_count", U32, 16),
    (A + "ssm.time_step_rank", U32, 32), (A + "ssm.inner_size", U32, 4096),
    (A + "hyper_connection.count", U32, 4), (A + "hyper_connection.low_rank", U32, 256),
    (A + "ple.layers", I32, [1]), (A + "ple.ngram_size", U32, 3), (A + "ple.heads_per_ngram", U32, 8),
    (A + "ple.conv_kernel", U32, 4), (A + "ple.eos_token_id", U32, 248044),
    (A + "ple.layer_multipliers", U64, [23703573157769, 20109073645365, 8052911324071]),
    (A + "ple.head_offsets", U64, [0, 10000019, 20000098, 30000201, 40000322, 50000461, 60000602,
                                   70000771, 80000960, 90001183, 100001412, 110001659, 120001912,
                                   130002173, 140002444, 150002747]),
    (A + "ple.head_vocab_sizes", U64, [10000019, 10000079, 10000103, 10000121, 10000139, 10000141,
                                       10000169, 10000189, 10000223, 10000229, 10000247, 10000253,
                                       10000261, 10000271, 10000303, 10000339])]
REST = [    # the other keys of the model file, which the engine has no number for
    ("general.type", STR, "model"), ("general.sampling.top_k", I32, 20),
    ("general.sampling.top_p", F32, 0.95), ("general.sampling.temp", F32, 1.0),
    ("general.name", STR, "a"), ("general.size_label", STR, "a"), ("general.license", STR, "a"),
    ("general.quantized_by", STR, "a"), ("general.repo_url", STR, "a"), ("general.tags", STR, ["a"]),
    (A + "context_length", U32, 1048576), (A + "ple.image_token_id", U32, 248056),
    ("tokenizer.ggml.model", STR, "gpt2"), ("tokenizer.ggml.pre", STR, "qwen4"),
    ("tokenizer.ggml.tokens", STR, ["a", "b"]), ("tokenizer.ggml.token_type", I32, [1, 1]),
    ("tokenizer.ggml.merges", STR, ["a b"]), ("tokenizer.ggml.eos_token_id", U32, 248046),
    ("tokenizer.ggml.padding_token_id", U32, 248044), ("tokenizer.ggml.add_bos_token", BOOL, False),
    ("tokenizer.ggml.add_eos_token", BOOL, False), ("tokenizer.chat_template", STR, "a"),
    ("tokenizer.ggml.clean_spaces", BOOL, False), ("general.quantization_version", U32, 2),
    ("general.file_type", U32, 15), ("quantize.imatrix.file", STR, "a"),
    ("quantize.imatrix.dataset", STR, "a"), ("quantize.imatrix.entries_count", U32, 632),
    ("quantize.imatrix.chunks_count", U32, 93), ("split.no", U16, 0), ("split.tensors.count", I32, 912),
    ("split.count", U16, 2)]


def value(t, v):
    """A metadata entry's type and bytes: a list is an array with elements of the type t."""
    one = lambda x: s(x) if t == STR else struct.pack(FMT[t], x)
    if isinstance(v, list):
        return ARR, struct.pack("<IQ", t, len(v)) + b"".join(one(x) for x in v)
    return t, one(v)


def meta(key=None, t=None, v=None, more=()):
    """A file with the metadata of the model file, the other keys among the engine's; the
    entry of key left out (t is None) or given the type t and the value v; then the
    entries of more."""
    rows = [(k, t, v) if k == key else (k, a, b) for k, a, b in META[:20] + REST + META[20:]
            if k != key or t is not None]
    return gguf([kv(k, *value(a, b)) for k, a, b in rows + list(more)])


def sci(x):
    """A float32 as the engine writes it: nine digits, then the power of ten."""
    m, e = ("%.8e" % struct.unpack("<f", struct.pack("<f", x))).split("e")
    return f"{m}e{int(e)}"


def has(key, found, built):
    return f"q4asm: the model file has {key} = {found}, this engine is built for {built}\n"


NOTENSOR = "token_embd.weight: q4asm: the model has no such tensor"   # so the metadata passed
BADTYPE = ", a type this engine does not read for it\n"
case("the metadata of the model", FWD, meta(), NOTENSOR)
for key, t, v in META:
    if t == STR:
        case(f"another {key}", FWD, meta(key, t, "llama"), has(key, "llama", v))
    elif t == F32:
        case(f"another {key}", FWD, meta(key, t, v * 1000), has(key, sci(v * 1000), sci(v)))
    elif isinstance(v, list):                           # the last element
        x = int(v[-1]) + 1 if t != BOOL else not v[-1]
        case(f"another {key}", FWD, meta(key, t, v[:-1] + [x]),
             has(f"{key}[{len(v) - 1}]", int(x), int(v[-1])))
    else:
        case(f"another {key}", FWD, meta(key, t, v + 1), has(key, v + 1, v))
    case(f"no {key}", FWD, meta(key), NOTENSOR)
B, R, S, P = A + "block_count", A + "attention.recurrent_layers", A + "rope.dimension_sections", A + "ple."
C, E, G = A + "attention.compress_ratios", A + "attention.layer_norm_rms_epsilon", "general.architecture"
case("a number as u64", FWD, meta(B, U64, 41), NOTENSOR)
case("a number as u8", FWD, meta(A + "ssm.conv_kernel", U8, 4), NOTENSOR)
case("a negative number", FWD, meta(P + "eos_token_id", I32, -1), has(P + "eos_token_id", -1, 248044))
case("a number above 2^63", FWD, meta(P + "layer_multipliers", U64, [(1 << 64) - 1, 2, 3]),
     has(P + "layer_multipliers[0]", (1 << 64) - 1, 23703573157769))
case("a key a second time, with another value", FWD, meta(more=[(B, U32, 40)]), has(B, 40, 41))
case("a string for a number", FWD, meta(B, STR, "41"), f"{B} of GGUF type 8{BADTYPE}")
case("an array for a number", FWD, meta(B, U32, [41]), f"{B} of GGUF type 9{BADTYPE}")
case("a number for an array", FWD, meta(P + "layers", I32, 1), f"{P}layers of GGUF type 5{BADTYPE}")
case("an array of floats", FWD, meta(S, F32, [11.0, 11.0, 10.0, 0.0]), f"{S} of GGUF type 6{BADTYPE}")
case("an array of strings", FWD, meta(P + "layers", STR, ["1"]), f"{P}layers of GGUF type 8{BADTYPE}")
case("a number for a float", FWD, meta(A + "rope.freq_base", U32, 10000000),
     f"{A}rope.freq_base of GGUF type 4{BADTYPE}")
case("a number for the architecture", FWD, meta(G, U32, 1), f"{G} of GGUF type 4{BADTYPE}")
case("an array that is shorter", FWD, meta(S, I32, [11, 11, 10]),
     f"{S} with 3 values, this engine is built for 4\n")
case("an array that is longer", FWD, meta(R, BOOL, [not f for f in FULL] + [True]),
     f"{R} with 42 values, this engine is built for 41\n")
case("an empty array", FWD, meta(P + "layers", I32, []),
     f"{P}layers with 0 values, this engine is built for 1\n")
case("block 0 with full attention", FWD, meta(R, BOOL, [False] + [not f for f in FULL[1:]]),
     has(R + "[0]", 0, 1))
case("block 3 with linear attention", FWD, meta(R, BOOL, [True] * 4 + [not f for f in FULL[4:]]),
     has(R + "[3]", 1, 0))
case("block 39 not compressed", FWD, meta(C, I32, [4 * f for f in FULL[:39]] + [0, 4]), has(C + "[39]", 0, 4))
case("a float of 0", FWD, meta(E, F32, 0.0), has(E, 0, sci(1e-6)))
case("a negative float", FWD, meta(E, F32, -1e-6), has(E, "-" + sci(1e-6), sci(1e-6)))
case("a float that is no number", FWD, meta(E, F32, float("nan")), has(E, "no finite number", sci(1e-6)))
case("the smallest float", FWD, meta(E, F32, 1e-45), has(E, sci(1e-45), sci(1e-6)))
case("the largest float", FWD, meta(E, F32, 3.4028234e38), has(E, sci(3.4028234e38), sci(1e-6)))
case("a float that rounds up to ten digits", FWD, meta(E, F32, 9.9999999e9),
     has(E, sci(9.9999999e9), sci(1e-6)))
case("an architecture that begins like the engine's", FWD, meta(G, STR, "qwen4"), has(G, "qwen4", "qwen4exp"))
case("an architecture that goes on", FWD, meta(G, STR, "qwen4expert"), has(G, "qwen4expert", "qwen4exp"))
case("an empty architecture", FWD, meta(G, STR, ""), has(G, "", "qwen4exp"))
case("an architecture of 60 bytes, some not printable", FWD,
     meta(G, STR, b"q\0\x1b[2J\xff" + b"x" * 53), has(G, "q??[2J?" + "x" * 41, "qwen4exp"))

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
