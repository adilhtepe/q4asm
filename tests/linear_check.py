#!/usr/bin/env python3
"""T-LINEAR on a file written here: `q4asm test-linear` against NumPy.

Writes one GGUF file with matrices of the types that are multiplied through the float
kernel: F32, F16 and BF16 (rows whose length is not a multiple of 16, rows of a multiple
of 256, which have a kernel for several activations, a matrix large enough for many
chunks, a stack of three) and IQ4_NL, which has no integer kernel. `test-linear` and
`test-linear-at` must write, for every row, its product with the activation as NumPy
computes it in double precision from the weights as gguf-py dequantizes them, within
1e-5 of the sum of the magnitudes of the products; with `-b N` the results of one
product with N activations must equal those of N products with one, bit for bit, and
the engine must say that the rows have no kernel for several activations exactly where
they have none (every row here but the float rows of a multiple of 256). Thread counts
1 to 4; 1, 3 and for the rows of a multiple of 256 also 33 activations.

With several binaries their outputs must be the same bit for bit (the AArch64 port
beside the x86 engine). `--bits <sha256>` asks for the outputs with that checksum, the
one of the x86 engine, where that engine cannot be built (the weights are made without
a random-number library, so the checksum holds on every machine); LINEAR_BITS=1 prints
it. The rows that have integer kernels (Q8_0, Q4_K, Q5_K, Q6_K) are T-KFILE's: there the
activation is quantized, and the reference is another. No model needed.

Usage: linear_check.py [--bits <sha256>] <q4asm> [<q4asm> ...]
"""
import hashlib
import os
import struct
import subprocess
import sys
import tempfile

import numpy as np

if os.environ.get("GGUF_PY") and os.path.isdir(os.environ["GGUF_PY"]):
    sys.path.insert(0, os.environ["GGUF_PY"])   # gguf-py of a llama.cpp tree; else an installed gguf
from gguf import GGMLQuantizationType as T
from gguf.quants import dequantize

args, bits = sys.argv[1:], None
if args[:1] == ["--bits"]:
    bits, args = args[1], args[2:]
binaries = args
if not binaries:
    sys.exit(__doc__)
# kind -> (ggml type, elements per block, bytes per block, where float16 scales lie)
KINDS = {"f32": (0, 1, 4, ()), "f16": (1, 1, 2, ()), "bf16": (30, 1, 2, ()),
         "iq4_nl": (20, 32, 18, (0,))}
# name -> (kind, elements per row, rows, matrices in the stack)
TENSORS = {"f32.mat": ("f32", 300, 37, 1), "f32.big": ("f32", 1024, 4096, 1), "f32.stack": ("f32", 64, 10, 3),
           "f16.mat": ("f16", 264, 21, 1), "f16.wide": ("f16", 512, 11, 1), "bf16.mat": ("bf16", 44, 9, 1),
           "bf16.wide": ("bf16", 256, 7, 2), "iq4_nl.mat": ("iq4_nl", 96, 4, 1), "iq4_nl.wide": ("iq4_nl", 256, 5, 1)}


def integers(count, seed):
    """`count` integers of 64 bits (splitmix64 of the index): the same on every machine and
    version of NumPy."""
    z = (np.arange(count, dtype=np.uint64) + np.uint64(seed)) * np.uint64(0x9E3779B97F4A7C15)
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return z ^ (z >> np.uint64(31))


def floats(count, seed):
    """`count` multiples of 1 / 4096 between -2.5 and 2.5, as float32 (exactly)."""
    return ((integers(count, seed) % np.uint64(20481)).astype(np.int64) - 10240).astype(np.float32) / np.float32(4096)


def string(text):
    raw = text.encode()
    return struct.pack("<Q", len(raw)) + raw


def data_of(kind, n_in, rows, seed):
    code, elems, size, scales = KINDS[kind]
    if kind == "f32":
        w = floats(rows * n_in, seed).reshape(rows, n_in)
        return w.tobytes(), w
    if kind == "f16":
        w = floats(rows * n_in, seed).reshape(rows, n_in).astype(np.float16)
        return w.tobytes(), w.astype(np.float32)
    if kind == "bf16":
        bits16 = (floats(rows * n_in, seed).reshape(rows, n_in).view(np.uint32) >> 16).astype(np.uint16)
        return bits16.tobytes(), (bits16.astype(np.uint32) << 16).view(np.float32)
    blocks = rows * (n_in // elems)
    raw = (integers(blocks * size, seed) >> np.uint64(24)).astype(np.uint8).reshape(rows, n_in // elems, size)
    for at in scales:       # scales between 0.002 and 0.022
        scale = ((integers(blocks, seed + at + 1) % np.uint64(1000)).astype(np.float32) / np.float32(50000) + np.float32(0.002)).astype(np.float16)
        raw[:, :, at:at + 2] = scale.view(np.uint8).reshape(rows, n_in // elems, 2)
    return raw.tobytes(), dequantize(raw.reshape(rows, -1), T(code)).astype(np.float32)


def activation(n_in, k, batch):
    i = np.arange(n_in, dtype=np.int64)
    if batch == 1:
        return ((37 * i) % 101 - 50).astype(np.float32) / np.float32(50)
    return ((37 * i + 11 * k) % 101 - 50).astype(np.float32) / (50 + 10 * ((i // 256 + 3 * k) % 7)).astype(np.float32)


failures, products = 0, 0
with tempfile.TemporaryDirectory() as tmp:
    path = os.path.join(tmp, "linear.gguf")
    header = bytearray(struct.pack("<4sIQQ", b"GGUF", 3, len(TENSORS), 0))
    payload, weights = bytearray(), {}
    for seed, (name, (kind, n_in, rows, depth)) in enumerate(TENSORS.items()):
        raw, weights[name] = data_of(kind, n_in, rows * depth, 1000003 * (seed + 1))
        dims = (n_in, rows) if depth == 1 else (n_in, rows, depth)
        payload += bytes(-len(payload) % 32)
        header += string(name) + struct.pack("<I", len(dims)) + struct.pack("<" + "Q" * len(dims), *dims)
        header += struct.pack("<IQ", KINDS[kind][0], len(payload))
        payload += raw
    with open(path, "wb") as f:
        f.write(bytes(header) + bytes(-len(header) % 32) + bytes(payload))
    outputs = {}
    for binary in binaries:
        bad = 0
        for name, (kind, n_in, rows, depth) in TENSORS.items():
            # a whole matrix, and a part of one: only a part is split between the two halves of
            # the threads here (the split of a whole matrix is model_localize's, which this
            # command does not run), so the parts are what both halves work on
            ranges = [(None, rows), (2, rows - 3)] if depth == 1 else [(e * rows, rows) for e in range(depth)] + [(rows + 2, rows - 3)]
            for first, count in ranges:
                for threads in (1, 2, 3, 4):
                    for batch in (1, 3, 33):
                        if batch == 33 and not name.endswith(".wide"):
                            continue
                        if name.endswith(".big") and (threads, batch) not in ((1, 1), (4, 1), (3, 3), (2, 1)):
                            continue
                        command = [binary, "-t", str(threads)] + (["-b", str(batch)] if batch > 1 else [])
                        command += ["test-linear", name] if first is None else ["test-linear-at", name, str(first), str(count)]
                        products += 1
                        label = f"{binary}: {name} rows {first or 0}+{count} -t {threads} -b {batch}"
                        try:
                            run = subprocess.run(command + [path], capture_output=True, timeout=300)
                        except subprocess.TimeoutExpired:
                            bad += 1
                            print(f"T-LINEAR: {label}: no end after 300 s")
                            continue
                        got = np.frombuffer(run.stdout, dtype="<f4")
                        halves = 1 if batch == 1 else 2
                        if run.returncode != 0 or got.size != halves * batch * count:
                            bad += 1
                            print(f"T-LINEAR: {label}: status {run.returncode}, {got.size} values, {run.stderr[:80]!r}")
                            continue
                        w = weights[name][(first or 0):(first or 0) + count].astype(np.float64)
                        xs = [activation(n_in, k, batch).astype(np.float64) for k in range(batch)]
                        ref = np.concatenate([w @ x for x in xs])
                        bound = np.concatenate([np.abs(w) @ np.abs(x) for x in xs])
                        worst = float(np.max(np.abs(got[:ref.size] - ref) / (bound + 1e-30)))
                        if not worst < 1e-5:
                            bad += 1
                            print(f"T-LINEAR: {label}: differs from NumPy by {worst:.3g} of the sum of magnitudes")
                        # the note of test-linear: the rows have no kernel for several activations
                        multi = kind in ("f32", "f16", "bf16") and n_in % 256 == 0
                        if bool(run.stderr) != (batch > 1 and not multi):
                            bad += 1
                            print(f"T-LINEAR: {label}: {run.stderr.decode(errors='replace').strip() or 'no note that the rows have no kernel for several activations'}")
                        if halves == 2 and got[:ref.size].tobytes() != got[ref.size:].tobytes():
                            bad += 1
                            print(f"T-LINEAR: {label}: the batch differs from single products")
                        key = (name, first, count, batch)
                        if outputs.setdefault(key, run.stdout) != run.stdout:
                            bad += 1
                            print(f"T-LINEAR: {label}: not the bits of the first run of this product (another binary or thread count)")
        failures += bad
        if not bad:
            print(f"T-LINEAR: {binary}: every product within 1e-5 of NumPy, batches as single products")
if not failures:
    print(f"T-LINEAR: {products} products; each has the same bits in every binary and with 1 to 4 threads")
    found = hashlib.sha256(b"".join(outputs.values())).hexdigest()
    if bits and found != bits:
        failures += 1
        print(f"T-LINEAR: not the bits of the x86 engine (sha256 {found})")
    elif bits:
        print("T-LINEAR: the bits of the x86 engine as recorded")
    elif os.environ.get("LINEAR_BITS"):
        print("LINEARBITS", found)
sys.exit(1 if failures else 0)
