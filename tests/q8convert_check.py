#!/usr/bin/env python3
"""T-Q8CONVERT: tools/q8_convert.py on files written here, and the engine on its results.

Writes a model of one file (alignment 64), and the same tensors as a split model of two
files (alignment 32 and 128), with matrices in BF16, F16 and F32 that are to be converted
and tensors that are not (indexer, router, convolution, a stack, rows that are no
multiple of 256, a name the tool does not know, a norm, K blocks, Q8_0). One matrix holds
blocks for the edges of the rule: exact halves of both signs, blocks of zeros, the
largest value negative, scales at both ends of half precision and between two of its
values, magnitudes over the whole range. Then:

- the rule: every converted block has the bytes of a calculation in exact fractions, with
  each step rounded as float32 and half precision define it; and those of gguf-py's
  quantizer;
- the overlay: `list` prints its table and then the model's; `dequant` and `test-linear`
  (as the file lies, and placed as a model run places it) of a converted matrix give with
  the overlay before the model the bytes they give with the whole converted file, the
  values and products NumPy calculates for Q8_0, and not those of the model alone; with
  the overlay behind the model they are the model's; every other tensor gives the model's
  bytes everywhere; what the engine says of the model's metadata is the same with the
  overlay and without, and the draft block of -M takes the place of the overlay's;
- the whole file and the two split files: read with gguf-py, metadata, names, shapes and
  all other data are the model's, the offsets follow each other; a second conversion
  finds nothing to convert;
- the same bytes when the files are read in small pieces;
- `verify` accepts what `write` wrote, and names the fault after one byte is changed in
  the converted data, in other data, in the metadata, in a type, and when a key or a
  tensor is added or missing;
- `write` refuses, with a message and exit status 1 and without leaving a file: values
  that are not finite, scales that are not, an error above the limit, a file that exists,
  a .part that exists, too little disk space, damaged files, a key or a tensor that is
  there twice, one file of a split model or the two in the wrong order, a second file that
  cannot get its name, and a model with nothing to convert.

No model needed.  gguf-py from GGUF_PY or an installed gguf package; without it the
comparisons with it are left out, and the last line says so.

Usage: q8convert_check.py <q4asm> [<q4asm> ...]
"""
import contextlib
import functools
import importlib.util
import io
import os
import struct
import subprocess
import sys
import tempfile
from collections import namedtuple
from fractions import Fraction

for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):   # the matrices are small: more threads only
    os.environ.setdefault(variable, "1")                        # wait for each other
import numpy as np

if os.environ.get("GGUF_PY") and os.path.isdir(os.environ["GGUF_PY"]):
    sys.path.insert(0, os.environ["GGUF_PY"])   # gguf-py of a llama.cpp tree; else an installed gguf
try:
    from gguf import GGMLQuantizationType, GGUFReader
    from gguf.quants import quantize as gguf_quantize
except ImportError:
    GGUFReader = None

sys.dont_write_bytecode = True
TOOL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tools", "q8_convert.py")
spec = importlib.util.spec_from_file_location("q8_convert", TOOL)
tool = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tool)

F32, F16, Q8_0, Q4_K, BF16 = 0, 1, 8, 12, 30
ELEMS = {F32: (1, 4), F16: (1, 2), Q8_0: (32, 34), Q4_K: (256, 144), BF16: (1, 2)}
T = namedtuple("T", "name kind dims raw")
failures = 0


def fault(message):
    global failures
    failures += 1
    print("T-Q8CONVERT: " + message)


# ---- Files

def s(raw):
    raw = raw.encode() if isinstance(raw, str) else raw
    return struct.pack("<Q", len(raw)) + raw


def kv(key, kind, payload):
    return s(key) + struct.pack("<I", kind) + payload


def u16(n):
    return struct.pack("<H", n)


def gguf(path, tensors, keys=(), align=None):
    keys = list(keys) + ([kv("general.alignment", 4, struct.pack("<I", align))] if align else [])
    align = align or 32
    head = struct.pack("<4sIQQ", b"GGUF", 3, len(tensors), len(keys)) + b"".join(keys)
    data = bytearray()
    for t in tensors:
        head += s(t.name) + struct.pack("<I", len(t.dims)) + struct.pack(f"<{len(t.dims)}Q", *t.dims)
        head += struct.pack("<IQ", t.kind, len(data))
        data += t.raw + bytes(-len(t.raw) % align)
    with open(path, "wb") as f:
        f.write(head + bytes(-len(head) % align) + data)
    return path


def to_bf16(x):
    """The BF16 nearest to zero of float32 values, as bytes; exact where 8 bits are enough."""
    return (np.asarray(x, "<f4").view("<u4") >> 16).astype("<u2").tobytes()


def values(t):
    """The values of a tensor in floats, as float32, rows by columns."""
    if t.kind == BF16:
        x = (np.frombuffer(t.raw, "<u2").astype("<u4") << 16).view("<f4")
    else:
        x = np.frombuffer(t.raw, {F16: "<f2", F32: "<f4"}[t.kind]).astype("<f4")
    return x.reshape(-1, t.dims[0])


def edge_rows(rng):
    """Rows of 256 values, eight blocks each, for the edges of the rule."""
    halves = np.arange(32) + 0.5                        # with a largest value of 127 the scale is 1
    blocks = [np.r_[127, halves[:31]], np.r_[-127, -halves[:31]], np.r_[127, -halves[:31]],
              np.r_[127, halves[:31] + 31], np.r_[-127, 63.5, -63.5, 126.5, -126.5, np.zeros(27)],
              np.zeros(32), -np.zeros(32), np.r_[np.zeros(31), -3.0]]
    for scale in (2.0 ** -14, 2.0 ** -15, 2.0 ** -24, 2.0 ** -25, 2.0 ** -26, 1.5 * 2.0 ** -24,
                  2.5 * 2.0 ** -24, 1 + 2.0 ** -11, 1 + 3 * 2.0 ** -11, 65504.0, 2.0 ** -100, 2.0 ** -119):
        x = rng.uniform(-1, 1, 32) * 127 * scale        # the largest: 127 times the scale, as BF16 has it
        x[rng.integers(32)] = 127 * scale * rng.choice([-1, 1])
        blocks.append(x)
    for exponent in range(-60, 23, 2):                  # every magnitude, the sizes in a block far apart
        x = np.ldexp(rng.uniform(1, 2, 32), exponent - rng.integers(0, 12, 32)) * rng.choice([-1, 1], 32)
        blocks.append(x)
    while len(blocks) % 8:
        blocks.append(rng.normal(size=32))
    # few of the 65,536 steps of BF16 give a tie of the scale: these do, or come next to one
    for mantissa in range(128, 256):
        blocks.append(np.r_[mantissa / 128, rng.uniform(-1, 1, 31)])
    return np.array(blocks, dtype=np.float32).reshape(-1, 256)


def tensors():
    """(those converted, those with --floats too, the others), in one order for the files."""
    rng = np.random.default_rng(92)

    def weights(rows, n):
        return (rng.normal(size=(rows, n)) * 0.03).astype(np.float32)

    def make(name, kind, dims, x=None):
        rows = int(np.prod(dims[1:], dtype=int))
        if kind in (Q8_0, Q4_K):
            elems, size = ELEMS[kind]
            raw = rng.integers(0, 256, (rows * dims[0] // elems, size), dtype=np.uint8)
            raw[:, 1] = 0x20                            # a scale of a sensible size, as float16
            raw[:, 3] = 0x20 if kind == Q4_K else raw[:, 3]
            return T(name, kind, dims, raw.tobytes())
        x = weights(rows, dims[0]) if x is None else x
        return T(name, kind, dims, to_bf16(x) if kind == BF16 else x.astype("<f2" if kind == F16 else "<f4").tobytes())
    edges = edge_rows(rng)
    return [make("token_embd.weight", BF16, (256, 6)),
            make("blk.0.hc_attn_norm.weight", F32, (1024,)),
            make("blk.0.hc_attn_down_inject.weight", BF16, (8192, 6, 1, 1)),
            make("blk.0.hc_attn_up.weight", BF16, (256, len(edges)), edges),
            make("blk.0.indexer.q_proj.weight", BF16, (512, 7)),
            make("blk.0.ssm_beta_alpha.weight", BF16, (2048, 5, 1)),
            make("blk.0.ffn_gate_inp.weight", F32, (256, 9, 1, 1)),
            make("blk.0.ffn_gate_exps.weight", BF16, (256, 4, 3)),
            make("blk.0.attn_k.weight", Q8_0, (256, 5)),
            make("blk.1.ple_conv1d.weight", BF16, (4, 96)),
            make("blk.1.attn_q.weight", BF16, (288, 6)),
            make("blk.1.attn_v.weight", F16, (512, 11)),
            make("blk.1.ssm_out.weight", F32, (256, 13)),
            make("blk.1.attn_output.weight", BF16, (768, 3)),
            make("blk.1.unknown.weight", BF16, (256, 3)),
            make("blk.1.ffn_up_shexp.weight", Q4_K, (512, 3)),
            make("blk.40.nextn.hc_head_down.weight", BF16, (1024, 3)),
            make("output_hc_up.weight", BF16, (256, 33)),
            make("output.weight", BF16, (256, 6))]


def matrix(t):
    """Two dimensions, or more of which the others are 1, as some model files are written."""
    return len(t.dims) >= 2 and all(d == 1 for d in t.dims[2:])


CONVERTED = {"blk.0.hc_attn_down_inject.weight", "blk.0.hc_attn_up.weight", "blk.0.ssm_beta_alpha.weight",
             "blk.1.attn_output.weight", "blk.40.nextn.hc_head_down.weight", "output_hc_up.weight"}
FLOATS = CONVERTED | {"blk.1.attn_v.weight", "blk.1.ssm_out.weight"}


def metadata():
    """One value of every kind that model files have."""
    return [kv("general.architecture", 8, s("qwen4exp")), kv("general.name", 8, s("a test, çğı")),
            kv("a.flag", 7, b"\1"), kv("a.float", 6, struct.pack("<f", 0.1)), kv("a.u16", 2, u16(77)),
            kv("a.i64", 11, struct.pack("<q", -5)), kv("a.f64", 12, struct.pack("<d", 0.1)),
            kv("a.words", 9, struct.pack("<IQ", 8, 3) + s("one") + s("") + s("üç")),
            kv("a.numbers", 9, struct.pack("<IQ", 5, 3) + struct.pack("<3i", -1, 0, 1))]


# ---- The rule in exact fractions

def rounded(value, bits, lowest):
    """A fraction rounded to a binary float with `bits` bits, the last of them never below
    2^lowest; halves to the even one."""
    if value == 0:
        return Fraction(0)
    size = abs(value)
    exponent = size.numerator.bit_length() - size.denominator.bit_length()
    if Fraction(2) ** exponent > size:
        exponent -= 1
    step = Fraction(2) ** max(exponent - bits + 1, lowest)
    return round(value / step) * step                   # (Python rounds a fraction's half to even)


def single(value):
    return rounded(value, 24, -149)


def exact_block(x):
    x = [Fraction(float(v)) for v in x]
    d = single(max(map(abs, x)) / 127)
    inverse = single(1 / d) if d else Fraction(0)
    q = []
    for v in x:
        y = single(v * inverse)
        n = (abs(y) + Fraction(1, 2)).__floor__()
        q.append(n if y >= 0 else -n)
    scale = np.float16(float(rounded(d, 11, -24)))      # (exact: it is a half precision value)
    return scale.tobytes() + struct.pack("<32b", *q)


@functools.cache
def expected(t):
    return b"".join(exact_block(b) for b in values(t).reshape(-1, 32))


# ---- Running

Done = namedtuple("Done", "returncode stdout stderr")


def run_tool(*args, process=False):
    """The tool as a process of its own, or its main() in this one, which saves the start."""
    args = list(map(str, args))
    if process:
        r = subprocess.run([sys.executable, "-B", TOOL, *args], capture_output=True, text=True)
        return Done(r.returncode, r.stdout, r.stderr)
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        status = tool.main(args)                        # (an exception ends the check)
    return Done(status, out.getvalue(), err.getvalue())


def good(*args, process=False):
    r = run_tool(*args, process=process)
    if r.returncode:
        fault(f"{' '.join(map(str, args))}: status {r.returncode}: {r.stderr.strip()[-400:]}")
        sys.exit(1)                                     # nothing below can be compared
    return r.stdout


def engine(binary, command, files, localize=False):
    env = {k: v for k, v in os.environ.items() if not k.startswith("Q4ASM_")}
    if localize:
        env["Q4ASM_TEST"] = "localize"
    r = subprocess.run([binary, "-t", "2", *command, *files], capture_output=True, env=env, timeout=300)
    if r.returncode:
        fault(f"{binary} {' '.join(command)}: status {r.returncode}: {r.stderr.decode(errors='replace').strip()[-200:]}")
        return b""
    return r.stdout


def read(path):
    with open(path, "rb") as f:
        return f.read()


Parsed = namedtuple("Parsed", "raw keys metadata align tensors data")


def parse(path):
    """The parts of a file, read without the tool: its bytes, the names of its keys, the
    bytes of the metadata, the alignment, (name, kind, dims, offset) of every tensor and
    where the data begins."""
    raw, at = read(path), 24
    sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}

    def take(form):
        nonlocal at
        values = struct.unpack_from("<" + form, raw, at)
        at += struct.calcsize("<" + form)
        return values if len(values) > 1 else values[0]

    def word():
        nonlocal at
        n = take("Q")
        at += n
        return raw[at - n:at].decode()
    count, n_keys = struct.unpack_from("<QQ", raw, 8)
    keys, align, infos = [], 32, []
    for _ in range(n_keys):
        keys.append(word())
        kind = take("I")
        if keys[-1] == "general.alignment":
            align = struct.unpack_from("<I", raw, at)[0]
        kind, n = take("IQ") if kind == 9 else (kind, 1)
        for _ in range(n):
            if kind == 8:
                word()
            else:
                at += sizes[kind]
    metadata = raw[24:at]
    for _ in range(count):
        name, n = word(), take("I")
        dims = struct.unpack_from(f"<{n}Q", raw, at)
        at += 8 * n
        infos.append((name, take("I"), dims, take("Q")))
    return Parsed(raw, keys, metadata, align, infos, at + -at % align)


def table(path):
    """name -> (kind, dims, bytes) of a file."""
    p, result = parse(path), {}
    for name, kind, dims, offset in p.tensors:
        elems, size = ELEMS[kind]
        start = p.data + offset
        result[name] = kind, dims, p.raw[start:start + int(np.prod(dims, dtype=int)) // elems * size]
    return result


# ---- The parts of the check

def check_rule(model, path, names):
    """The converted tensors of a written file against exact fractions and gguf-py."""
    have, blocks = table(path), 0
    for t in model:
        if t.name not in names:
            continue
        kind, dims, raw = have.get(t.name, (None, None, b""))
        if (kind, dims) != (Q8_0, t.dims):
            fault(f"{os.path.basename(path)}: {t.name} is type {kind}, {dims}")
            continue
        blocks += len(raw) // 34
        want = expected(t)
        if raw != want:
            at = next(i for i in range(0, len(want), 34) if raw[i:i + 34] != want[i:i + 34])
            fault(f"{t.name}, block {at // 34}: {raw[at:at + 34].hex()}, in exact fractions {want[at:at + 34].hex()}")
        if GGUFReader and gguf_quantize(values(t), GGMLQuantizationType.Q8_0).tobytes() != raw:
            fault(f"{t.name}: not the bytes of gguf-py's quantizer")
    return blocks


def activation(n):
    return ((37 * np.arange(n) % 101 - 50) / np.float32(50)).astype(np.float32)


def quantized(x):
    """The activation as the integer kernel multiplies it: one scale for 32 values."""
    x = x.reshape(-1, 32)
    peak = np.abs(x).max(axis=1, keepdims=True)
    q = np.rint(x * np.where(peak > 0, np.float32(127) / peak, np.float32(0)).astype(np.float32))
    return (q * (peak.astype(np.float64) / 127)).reshape(-1)


def q8_values(raw, n):
    b = np.frombuffer(raw, np.uint8).reshape(-1, 34)
    scale = b[:, :2].copy().view("<f2").astype(np.float64)
    return (b[:, 2:].view(np.int8) * scale).reshape(-1, n)


def near(got, w, x, limit):
    """Products within `limit` of the sum of the magnitudes."""
    got = np.frombuffer(got, "<f4")
    if got.size != len(w):
        return False
    return bool((np.abs(got - w @ x) <= limit * (np.abs(w) @ np.abs(x)) + 1e-30).all())


def check_engine(binary, model, plain, overlay, whole):
    listing = engine(binary, ["list"], [overlay, plain])
    if listing != engine(binary, ["list"], [overlay]) + engine(binary, ["list"], [plain]) or not listing:
        fault(f"{binary}: list of the overlay and the model is not the two tables")
    converted = table(overlay)
    if {line.split("\t")[0] for line in engine(binary, ["list"], [overlay]).decode().splitlines()} != set(converted):
        fault(f"{binary}: list of the overlay does not name its {len(converted)} matrices")
    products = 0
    for t in model:
        n, rows = t.dims[0], int(np.prod(t.dims[1:], dtype=int))
        commands = [(["dequant", t.name, str(n * rows)], False)]
        if matrix(t):
            commands += [(["test-linear", t.name], False), (["test-linear", t.name], True)]
        for command, placed in commands:
            label = f"{binary}: {command[0]} {t.name}{', placed' if placed else ''}"
            before = engine(binary, command, [plain], placed)
            after = engine(binary, command, [overlay, plain], placed)
            products += 1
            if after != engine(binary, command, [whole], placed):
                fault(f"{label}: the overlay before the model does not give what the whole file gives")
            if engine(binary, command, [plain, overlay], placed) != before:
                fault(f"{label}: the overlay behind the model changes the result")
            if t.name not in converted:
                if after != before:
                    fault(f"{label}: the overlay changes a tensor it does not hold")
                continue
            if after == before:
                fault(f"{label}: the overlay is not used")
            old, new = values(t).astype(np.float64), q8_values(converted[t.name][2], n)
            if command[0] == "dequant":
                count = n * rows // 256 * 256
                if before != old.reshape(-1)[:count].astype("<f4").tobytes():
                    fault(f"{label}: not the model's values")
                if after != new.reshape(-1)[:count].astype("<f4").tobytes():
                    fault(f"{label}: not the values of the Q8_0 blocks")
                continue
            x = activation(n)
            if not near(before, old, x.astype(np.float64), 1e-5):
                fault(f"{label}: the model's product differs from NumPy's")
            if not near(after, new, quantized(x), 1e-5):
                fault(f"{label}: the converted product differs from NumPy's")
    return products


def check_messages(binary, tmp, model):
    """What the engine says of the model's metadata, and takes from the file of -M, is the
    same with an overlay before the model."""
    path, over = os.path.join(tmp, "said.gguf"), os.path.join(tmp, "said-over.gguf")
    arch = [kv("general.architecture", 8, s("qwen4exp"))]
    small = [t for t in model if t.name in ("output_hc_up.weight", "blk.40.nextn.hc_head_down.weight")]
    for label, keys, word in (
            ("another architecture", [kv("general.architecture", 8, s("llama"))], "general.architecture"),
            ("another number of blocks", arch + [kv("qwen4exp.block_count", 4, struct.pack("<I", 40))], "block_count"),
            ("an empty vocabulary", arch + [kv("tokenizer.ggml.tokens", 9, struct.pack("<IQ", 8, 0)),
                                            kv("tokenizer.ggml.merges", 9, struct.pack("<IQ", 8, 1) + s("a b"))],
             "tokenizer.ggml.tokens"),
            ("a tensor missing", arch, "token_embd.weight")):
        gguf(path, small, keys)
        good("write", over, path)
        command = ["tokenize", "x"] if "vocabulary" in label else ["fwd", "-", "1"]
        runs = [subprocess.run([binary, *command, *files], capture_output=True, timeout=120)
                for files in ([path], [over, path])]
        said = [(r.returncode, r.stderr.decode(errors="replace")) for r in runs]
        if said[0] != said[1] or said[0][0] != 1 or word not in said[0][1]:
            fault(f"{binary}: {label}: the message is {said[0]} without the overlay and {said[1]} with it")
        os.unlink(over)
    name = "blk.40.nextn.hc_head_down.weight"           # the draft block of -M wins over both
    block = [T(t.name, t.kind, t.dims, to_bf16(values(t) * -2)) for t in small if t.name == name]
    draft = gguf(os.path.join(tmp, "draft.gguf"), block, arch)
    gguf(path, small, arch)
    good("write", over, path)
    command = ["dequant", name, str(values(block[0]).size)]
    if engine(binary, ["-M", draft, *command], [over, path]) != values(block[0]).tobytes():
        fault(f"{binary}: with an overlay the draft block is not that of -M")


def check_whole(sources, results, model, names):
    """Whole files against their sources: all but the converted tensors as it was."""
    for source, result in zip(sources, results):
        a, b = table(source), table(result)
        label = os.path.basename(result)
        if list(a) != list(b):
            fault(f"{label}: other tensors, or another order, than the model")
            continue
        for name in a:
            if name not in names and a[name] != b[name]:
                fault(f"{label}: {name} is not the model's")
        new, offset = parse(result), 0
        if parse(source).metadata != new.metadata:
            fault(f"{label}: the metadata is not the model's")
        for name, _, _, at in new.tensors:
            if at != offset:
                fault(f"{label}: {name} at {at}, not {offset}")
            offset += len(b[name][2]) + -len(b[name][2]) % new.align
        if len(new.raw) != new.data + offset:
            fault(f"{label}: {len(new.raw)} bytes, not {new.data + offset}")
        if GGUFReader:
            ra, rb = GGUFReader(source), GGUFReader(result)
            fields = [{k: (f.types, [bytes(p) for p in f.parts[3:]]) for k, f in r.fields.items()
                       if not k.startswith("GGUF.")} for r in (ra, rb)]
            if fields[0] != fields[1]:
                fault(f"{label}: gguf-py reads other metadata than in the model")
            for x, y in zip(ra.tensors, rb.tensors):
                if x.name != y.name or list(x.shape) != list(y.shape):
                    fault(f"{label}: gguf-py reads {y.name} {list(y.shape)} for {x.name} {list(x.shape)}")
                want = b[x.name][2] if x.name in names else a[x.name][2]
                if y.data.tobytes() != want or int(y.tensor_type) != (Q8_0 if x.name in names else a[x.name][0]):
                    fault(f"{label}: gguf-py reads other data or another type for {y.name}")


def check_verify(tmp, plain, overlay, whole):
    """Files with one fault each: verify must name it."""
    def spoiled(source, change, label, args, word):
        raw = bytearray(read(source))
        raw = change(raw) or raw
        path = os.path.join(tmp, "spoiled.gguf")
        with open(path, "wb") as f:
            f.write(raw)
        r = run_tool("verify", *args, path, plain)
        if r.returncode != 1 or word not in r.stderr:
            fault(f"verify of {label}: status {r.returncode}, no word of {word!r}: {(r.stderr or r.stdout).strip()[-200:]}")

    def flip(at):
        def change(raw):
            raw[at] ^= 1
        return change
    m, w = tool.Model(overlay), tool.Model(whole)
    last = m.tensors[-1]
    spoiled(overlay, flip(last.at + last.size - 1), "an overlay with a changed value", (), last.name.decode())
    spoiled(overlay, flip(m.tensors[0].at), "an overlay with a changed scale", (), m.tensors[0].name.decode())
    spoiled(overlay, flip(m.tensors[1].field - 8), "an overlay with another shape", (), m.tensors[1].name.decode())
    spoiled(overlay, lambda raw: raw.replace(b"hc_attn_up", b"hc_attn_uq"), "an overlay with another name", (), "missing")
    spoiled(overlay, lambda raw: raw.replace(b"qwen4exp", b"qwen4exq"), "an overlay of another architecture", (),
            "general.architecture")
    spoiled(overlay, lambda raw: raw.replace(b"general.quantization_version", b"qwen4exp.quantization_versio"),
            "an overlay with a key of the model", (), "qwen4exp.quantization_versio")
    for t in w.tensors:
        spoiled(whole, flip(t.at + t.size // 2), f"a whole file, {t.name.decode()} changed", ("--whole",), t.name.decode())
    spoiled(whole, flip(w.keys[b"a.i64"][1]), "a whole file with changed metadata", ("--whole",), "metadata")
    spoiled(whole, lambda raw: raw + bytes(64), "a whole file with more behind it", ("--whole",), "bytes long")
    spoiled(plain, lambda raw: raw, "the model itself as a whole file", ("--whole",), "not Q8_0")
    spoiled(plain, lambda raw: raw, "the model itself as an overlay", (), "not an overlay")


def check_refusals(tmp, model, plain, split):
    """What write must refuse, without leaving a file."""
    out = os.path.join(tmp, "refused.gguf")

    def refused(label, word, files, *options, target=out):
        there = set(os.listdir(tmp))
        r = run_tool("write", *options, target, *files)
        if r.returncode != 1 or word not in r.stderr:
            fault(f"write, {label}: status {r.returncode}, no word of {word!r}: {(r.stderr or r.stdout).strip()[-200:]}")
        left = set(os.listdir(tmp)) - there
        if left:
            fault(f"write, {label}: left {', '.join(sorted(left))}")
            for name in left:
                os.unlink(os.path.join(tmp, name))

    def one(x, kind=BF16, name="blk.0.hc_ffn_up.weight"):
        x = np.asarray(x, np.float32)
        raw = to_bf16(x) if kind == BF16 else x.astype("<f2" if kind == F16 else "<f4").tobytes()
        return [gguf(os.path.join(tmp, "one.gguf"), [T(name, kind, (256, x.size // 256), raw)])]
    ones = np.ones(1024, np.float32)
    for label, value, word in (("not a number", np.nan, "row 2, values 64 to 95: a value that is not finite"),
                               ("infinite", -np.inf, "a value that is not finite"),
                               ("too large for a half precision scale", 1e7, "no finite scale")):
        x = ones.copy()
        x[2 * 256 + 70] = value
        for options in ((), ("--whole",)):
            refused(label, word, one(x), *options)
        if value != 1e7:
            refused(label + ", F16", word, one(x, F16), "--floats")
        refused(label + ", F32", word, one(x, F32), "--floats")
    x = ones.copy()
    x[32:64] = 1e-38                                    # 1 / scale is beyond float32
    refused("a block of tiny values", "no finite scale", one(x))
    refused("a matrix that Q8_0 loses", "--max-error", one(ones * 1e-9))
    refused("an error above the limit asked for", "--max-error", [plain], "--max-error", "0.001")
    refused("F32 without --floats", "nothing to convert", one(ones, F32))
    refused("an unknown name", "nothing to convert", one(ones, BF16, "blk.0.other.weight"))

    for options, target, files in (((), out, [plain]), (("--whole",), out, [plain]),
                                   (("--whole",), os.path.join(tmp, "two.gguf"), split)):
        named = os.path.join(tmp, "two-00002-of-00002.gguf") if files is split else target
        for path in (named, target + ".part" if files is not split else named + ".part"):
            with open(path, "wb") as f:
                f.write(b"mine")
            refused(f"{os.path.basename(path)} exists", "exists", files, *options, target=target)
            if not os.path.exists(path) or read(path) != b"mine":
                fault(f"write replaced or removed {os.path.basename(path)}, which was there before")
            os.unlink(path)

    raw = read(plain)
    m = tool.Model(plain)
    broken = os.path.join(tmp, "broken.gguf")
    first = m.tensors[0]
    for label, data in (("cut inside the header", raw[:m.header - 5]), ("cut inside the metadata", raw[:60]),
                        ("cut inside the data", raw[:-200]), ("empty", b""), ("no GGUF", b"GGML" + raw[4:]),
                        ("version 2", raw[:4] + b"\2" + raw[5:]),
                        ("a string beyond the end", raw[:24] + b"\xff" * 8 + raw[32:]),
                        ("an unknown type", raw[:first.field] + b"\x1f" + raw[first.field + 1:]),
                        ("an offset not aligned", raw[:first.field + 4] + b"\1" + raw[first.field + 5:]),
                        ("a dimension of 0", raw[:first.field - 8] + bytes(8) + raw[first.field:])):
        with open(broken, "wb") as f:
            f.write(data)
        for options in ((), ("--whole",)):
            refused(label, "broken.gguf", [broken], *options)
    twice = [t for t in model if t.name == "output_hc_up.weight"]
    refused("a name twice", "twice", [gguf(broken, twice * 2)])
    keys = [kv("general.alignment", 4, struct.pack("<I", 32))]  # the data lies as the last one says, and the
    refused("two alignments", "twice", [gguf(broken, twice, keys, 4096)])                  # engine reads it so
    refused("an alignment that is no power of two", "alignment", [gguf(broken, twice, align=48)])
    refused("no such file", "none.gguf", [os.path.join(tmp, "none.gguf")])
    for options in ((), ("--whole",)):
        refused("one file of two", "all are needed", split[:1], *options)
        refused("two files in the wrong order", "all are needed", split[::-1], *options)
    refused("two models as one", "one model", [plain, split[0], split[1]], "--whole")

    link = tool.os.link                                 # the second file of two cannot get its name

    def failing(a, b):
        if "00002-of" in b:
            raise OSError(5, "no link", b)
        link(a, b)
    tool.os.link = failing
    refused("a failure between the names of two files", "no link", split, "--whole")
    tool.os.link = link

    usage = tool.shutil.disk_usage                      # a disk with one byte too few, then enough
    for spare in (-1, 0):
        need = os.path.getsize(plain)
        models, found = tool.open_models([plain], True)
        sizes = tool.whole_header(models[0], set())[1]
        free = tool.whole_header(models[0], set(tool.chosen(found, False)))[1] + spare
        tool.shutil.disk_usage = lambda where: usage(where)._replace(free=free)
        r = run_tool("write", "--whole", out, plain)
        tool.shutil.disk_usage = usage
        if sizes != need:
            fault(f"the size calculated for the model is {sizes}, the file has {need}")
        if (r.returncode, "are needed" in r.stderr, os.path.exists(out)) != ((1, True, False) if spare else (0, False, True)):
            fault(f"write with {spare} bytes to spare on the disk: status {r.returncode}, {r.stderr.strip()[-200:]}")
        if os.path.exists(out):
            os.unlink(out)


def main():
    binaries = sys.argv[1:]
    if not binaries:
        sys.exit(__doc__)
    model = tensors()
    half = 9
    with tempfile.TemporaryDirectory() as tmp:
        def path(name):
            return os.path.join(tmp, name)
        plain = gguf(path("plain.gguf"), model, metadata(), 64)

        def part(i, some, align, keys):
            return gguf(path(f"parts-{i + 1:05d}-of-00002.gguf"), some,
                        keys + [kv("split.no", 2, u16(i)), kv("split.count", 2, u16(2)),
                                kv("split.tensors.count", 5, struct.pack("<i", len(model)))], align)
        split = [part(0, model[:half], None, metadata()), part(1, model[half:], 128, [])]

        # the rule, the overlay and the whole file, of the one file and of the split model
        overlay, whole = path("overlay.gguf"), path("whole.gguf")
        said = good("write", overlay, plain, process=True)
        if f"before the model: {overlay} {plain}" not in said:
            fault("write does not say where the overlay goes")
        good("write", "--whole", whole, plain)
        blocks = check_rule(model, overlay, CONVERTED)
        check_rule(model, whole, CONVERTED)
        if set(table(overlay)) != CONVERTED:
            fault(f"the overlay holds {sorted(set(table(overlay)) ^ CONVERTED)} too much or not")
        if parse(overlay).keys != ["general.architecture", "general.quantization_version", "q4asm.q8.rule",
                                   "q4asm.q8.source.names", "q4asm.q8.source.sizes"]:
            fault(f"the overlay has the keys {parse(overlay).keys}: the engine would take them for the model's")
        check_whole([plain], [whole], model, CONVERTED)
        for name in (overlay, whole):
            if os.stat(name).st_mode & 0o222:
                fault(f"{os.path.basename(name)} can be written to")
        before = os.umask(0o077)
        good("write", path("mine.gguf"), plain)
        os.umask(before)
        if os.stat(path("mine.gguf")).st_mode & 0o777 != 0o400:
            fault("the umask does not hold for the file written")
        good("write", "--whole", path("halves.gguf"), *split)
        halves = [path(f"halves-0000{i}-of-00002.gguf") for i in (1, 2)]
        check_whole(split, halves, model, CONVERTED)
        joined = {**table(halves[0]), **table(halves[1])}
        if joined != table(whole):
            fault("the converted split files do not hold what the converted single file holds")
        good("write", path("of-split.gguf"), *split)
        if table(path("of-split.gguf")) != table(overlay):
            fault("the overlay of the split model does not hold what that of the single file holds")
        good("write", "--floats", path("floats.gguf"), plain)
        good("write", "--floats", "--whole", path("floats-whole.gguf"), plain)
        blocks += check_rule([t for t in model if t.name in FLOATS - CONVERTED], path("floats.gguf"), FLOATS)
        if set(table(path("floats.gguf"))) != FLOATS:
            fault(f"with --floats the overlay holds {sorted(set(table(path('floats.gguf'))) ^ FLOATS)} too much or not")
        check_whole([plain], [path("floats-whole.gguf")], model, FLOATS)

        # verify on its own, plan, and a model that is converted already
        good("verify", overlay, plain, process=True)
        if run_tool("verify", overlay, split[1], process=True).returncode != 1:
            fault("as a process: status 0 for a file that is refused")
        good("verify", "--whole", whole, plain)
        good("verify", "--whole", path("halves.gguf"), *split)
        good("verify", "--floats", path("floats.gguf"), plain)
        there = set(os.listdir(tmp))
        said = good("plan", plain)
        size = os.path.getsize(overlay)
        if set(os.listdir(tmp)) != there:
            fault("plan writes a file")
        yes, no = ({line.split()[0] for line in part.splitlines() if line.startswith("  ")}
                   for part in said.split("Not converted"))
        others = {t.name for t in model if t.name not in CONVERTED and t.kind in (BF16, F16, F32) and len(t.dims) > 1}
        if (yes, no) != (CONVERTED, others) or f"would have {size:,} bytes" not in said:
            fault("plan does not name the matrices and the size of the overlay")
        if f"would have {os.path.getsize(whole):,} bytes" not in good("plan", "--whole", plain):
            fault("plan --whole does not name the size of the whole file")
        for files in ([whole], [overlay, plain]):
            r = run_tool("write", path("again.gguf"), *files)
            if r.returncode != 1 or "nothing to convert" not in r.stderr or os.path.exists(path("again.gguf")):
                fault(f"a second conversion: status {r.returncode}: {(r.stderr or r.stdout).strip()[-200:]}")

        # the same files, read a few rows and a few bytes at a time
        pieces = tool.PIECE
        for tool.PIECE in (1, 1000, 70000):
            for options, first in (([], overlay), (["--whole"], whole)):
                if tool.PIECE == 1 and options:
                    continue                            # (a call of the system for every byte)
                status = run_tool("write", *options, path("pieces.gguf"), plain).returncode
                if status or read(path("pieces.gguf")) != read(first):
                    fault(f"read in pieces of {tool.PIECE} bytes: status {status}, or other bytes")
                if os.path.exists(path("pieces.gguf")):
                    os.unlink(path("pieces.gguf"))
        tool.PIECE = pieces

        check_verify(tmp, plain, overlay, whole)
        check_refusals(tmp, model, plain, split)
        products = 0
        for binary in binaries:
            check_messages(binary, tmp, model)
            products += check_engine(binary, model, plain, overlay, whole)
            products += check_engine(binary, model, plain, path("floats.gguf"), path("floats-whole.gguf"))
            for t in model:                             # the split model with its overlay
                if matrix(t) and engine(binary, ["test-linear", t.name], [path("of-split.gguf"), *split], True) \
                        != engine(binary, ["test-linear", t.name], halves, True):
                    fault(f"{binary}: {t.name}: the overlay before the split files does not give what the converted ones give")
    if failures:
        sys.exit(1)
    print(f"T-Q8CONVERT: {blocks} blocks as in exact fractions{' and as gguf-py has them' if GGUFReader else ''}; "
          f"{products} results of the engine with the overlay before the model as with the whole file, the messages about metadata as without; "
          f"split files, alignments of 32, 64 and 128, damaged and refused files"
          + ("" if GGUFReader else "; NOT compared with gguf-py, which is not here"))


if __name__ == "__main__":
    main()
