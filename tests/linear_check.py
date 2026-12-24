#!/usr/bin/env python3
"""T-LINEAR on a file written here: `q4asm test-linear` against NumPy.

Writes one GGUF file with matrices of the float types (F32, F16, BF16: rows whose length
is not a multiple of 16, a matrix large enough for many chunks, a stack of three) and of
the quantized types (Q8_0, Q4_K, Q5_K, Q6_K, IQ4_NL). `test-linear` and `test-linear-at`
must write, for every row, its product with the activation as NumPy computes it in double
precision from the weights as gguf-py dequantizes them, within 1e-5 of the sum of the
magnitudes of the products; with `-b N` the results of one product with N activations
must equal those of N products with one, bit for bit. Thread counts 1 to 4.

The float types are checked for every binary, and with several binaries their outputs
must be the same bit for bit. The quantized types are checked only for the binaries after
`--float-kernel`: builds that multiply them through the float kernel (the AArch64 port,
which has no integer kernels yet). The x86 engine quantizes the activation for them, so
its results are those of other arithmetic; T-KFILE checks that. No model needed.

Usage: linear_check.py <q4asm> ... [--float-kernel <q4asm> ...]
"""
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

args = sys.argv[1:]
cut = args.index("--float-kernel") if "--float-kernel" in args else len(args)
binaries, fallback = args[:cut], args[cut + 1:]
if not binaries + fallback:
    sys.exit(__doc__)
# kind -> (ggml type, elements per block, bytes per block, where float16 scales lie)
KINDS = {"f32": (0, 1, 4, ()), "f16": (1, 1, 2, ()), "bf16": (30, 1, 2, ()),
         "q8_0": (8, 32, 34, (0,)), "q4_k": (12, 256, 144, (0, 2)), "q5_k": (13, 256, 176, (0, 2)),
         "q6_k": (14, 256, 210, (208,)), "iq4_nl": (20, 32, 18, (0,))}
# name -> (kind, elements per row, rows, matrices in the stack)
TENSORS = {"f32.mat": ("f32", 300, 37, 1), "f32.big": ("f32", 1024, 4096, 1), "f32.stack": ("f32", 64, 10, 3),
           "f16.mat": ("f16", 264, 21, 1), "bf16.mat": ("bf16", 44, 9, 1),
           "q8_0.mat": ("q8_0", 96, 9, 1), "q4_k.mat": ("q4_k", 256, 5, 1), "q5_k.mat": ("q5_k", 512, 4, 1),
           "q6_k.stack": ("q6_k", 256, 6, 2), "iq4_nl.mat": ("iq4_nl", 96, 4, 1)}
rng = np.random.default_rng(1226)


def string(text):
    raw = text.encode()
    return struct.pack("<Q", len(raw)) + raw


def data_of(kind, n_in, rows):
    code, elems, size, scales = KINDS[kind]
    if kind == "f32":
        w = rng.normal(size=(rows, n_in)).astype(np.float32)
        return w.tobytes(), w
    if kind == "f16":
        w = rng.normal(size=(rows, n_in)).astype(np.float16)
        return w.tobytes(), w.astype(np.float32)
    if kind == "bf16":
        bits = (rng.normal(size=(rows, n_in)).astype(np.float32).view(np.uint32) >> 16).astype(np.uint16)
        return bits.tobytes(), (bits.astype(np.uint32) << 16).view(np.float32)
    raw = rng.integers(0, 256, size=(rows, n_in // elems, size), dtype=np.uint8)
    for at in scales:
        raw[:, :, at:at + 2] = rng.uniform(0.002, 0.02, size=raw.shape[:2] + (1,)).astype(np.float16).view(np.uint8).reshape(raw.shape[:2] + (2,))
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
    for name, (kind, n_in, rows, depth) in TENSORS.items():
        raw, weights[name] = data_of(kind, n_in, rows * depth)
        dims = (n_in, rows) if depth == 1 else (n_in, rows, depth)
        payload += bytes(-len(payload) % 32)
        header += string(name) + struct.pack("<I", len(dims)) + struct.pack("<" + "Q" * len(dims), *dims)
        header += struct.pack("<IQ", KINDS[kind][0], len(payload))
        payload += raw
    with open(path, "wb") as f:
        f.write(bytes(header) + bytes(-len(header) % 32) + bytes(payload))
    outputs = {}
    for binary in binaries + fallback:
        bad = 0
        for name, (kind, n_in, rows, depth) in TENSORS.items():
            if kind not in ("f32", "f16", "bf16") and binary not in fallback:
                continue
            # a whole matrix, and a part of one: only a part is split between the two halves of
            # the threads here (the split of a whole matrix is model_localize's, which this
            # command does not run), so the parts are what both halves work on
            ranges = [(None, rows), (2, rows - 3)] if depth == 1 else [(e * rows, rows) for e in range(depth)] + [(rows + 2, rows - 3)]
            for first, count in ranges:
                for threads in (1, 2, 3, 4):
                    for batch in (1, 3):
                        if name.endswith(".big") and (threads, batch) not in ((1, 1), (4, 1), (3, 3), (2, 1)):
                            continue
                        command = [binary, "-t", str(threads)] + (["-b", str(batch)] if batch > 1 else [])
                        command += ["test-linear", name] if first is None else ["test-linear-at", name, str(first), str(count)]
                        run = subprocess.run(command + [path], capture_output=True, timeout=300)
                        products += 1
                        label = f"{binary}: {name} rows {first or 0}+{count} -t {threads} -b {batch}"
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
                        if halves == 2 and got[:ref.size].tobytes() != got[ref.size:].tobytes():
                            bad += 1
                            print(f"T-LINEAR: {label}: the batch differs from single products")
                        if kind in ("f32", "f16", "bf16"):
                            key = (name, first, count, batch)
                            if outputs.setdefault(key, run.stdout) != run.stdout:
                                bad += 1
                                print(f"T-LINEAR: {label}: not the bits of the first run of this product (another binary or thread count)")
        failures += bad
        if not bad:
            print(f"T-LINEAR: {binary}: every product within 1e-5 of NumPy, batches as single products"
                  + (", quantized types through the float kernel too" if binary in fallback else ""))
if not failures:
    print(f"T-LINEAR: {products} products; the float types have the same bits in every binary and with 1 to 4 threads")
sys.exit(1 if failures else 0)
