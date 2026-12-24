#!/usr/bin/env python3
"""T-KFILE: the kernels for K-quant rows read in the form of the model file (src/qdotf.s).

Writes one small GGUF file with Q4_K, Q5_K and Q6_K tensors of random blocks: a matrix, a
matrix large enough to be handed out in chunks, and a stack of three matrices as the
experts have. `q4asm test-linear` does not copy the weights, so the products run on the
file's form. Every result is compared with a NumPy product of the weights as gguf-py
dequantizes them and the activation quantized as act_q8k defines it (d = max|x| / 127
per 256 values, q = round(x / d)); with `-b N` the results of one product with N
activations must also equal those of N products with one activation bit for bit, the
activations then differ in the scales of their blocks, and the engine must not say that
the rows have no kernel for several activations.

Usage: kfile_check.py <q4asm> [thread counts, default 1 2 4]
"""
import os
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

if os.environ.get("GGUF_PY") and os.path.isdir(os.environ["GGUF_PY"]):
    sys.path.insert(0, os.environ["GGUF_PY"])   # gguf-py of a llama.cpp tree; else an installed gguf
from gguf import GGMLQuantizationType
from gguf.quants import dequantize

TYPES = {"q4k": (GGMLQuantizationType.Q4_K, 144), "q5k": (GGMLQuantizationType.Q5_K, 176),
         "q6k": (GGMLQuantizationType.Q6_K, 210)}
# name suffix -> (elements per row, rows, matrices in the stack)
SHAPES = {"mat": (512, 37, 1), "big": (1024, 8192, 1), "stack": (256, 24, 3)}
BATCHES = (1, 2, 3, 5, 32, 33, 40)


def string(value):
    value = value.encode()
    return struct.pack("<Q", len(value)) + value


def blocks(rng, kind, count):
    """`count` random blocks of a K type: every byte random, the float16 scales small."""
    size = TYPES[kind][1]
    data = rng.integers(0, 256, size=(count, size), dtype=np.uint8)
    scale = rng.uniform(0.002, 0.02, size=(count, 2)).astype(np.float16)
    if kind == "q6k":
        data[:, 208:210] = scale[:, :1].view(np.uint8)
    else:
        data[:, 0:4] = scale.view(np.uint8)
    return data


def write(path, tensors):
    header = bytearray(struct.pack("<4sIQQ", b"GGUF", 3, len(tensors), 0))
    data = bytearray()
    for name, kind, (n_in, rows, depth), raw in tensors:
        dims = (n_in, rows) if depth == 1 else (n_in, rows, depth)
        header += string(name) + struct.pack("<I", len(dims))
        header += struct.pack("<" + "Q" * len(dims), *dims)
        header += struct.pack("<IQ", int(TYPES[kind][0]), len(data))
        data += raw.tobytes()
        data += bytes(-len(data) % 32)
    path.write_bytes(header + bytes(-len(header) % 32) + data)


def activation(n_in, k, single):
    """Activation k of test-linear (`single`: the one of a call without -b, whose blocks all
    have the scale 1 / 127), as the values the kernels multiply with."""
    i = np.arange(n_in, dtype=np.int64)
    below = np.float32(50) if single else (50 + 10 * ((i // 256 + 3 * k) % 7)).astype(np.float32)
    x = (((37 * i + 11 * k) % 101 - 50).astype(np.float32) / below).reshape(-1, 256)
    top = np.abs(x).max(axis=1, keepdims=True)
    d = top / np.float32(127)
    inv = np.where(top > 0, np.float32(127) / np.where(top > 0, top, 1), 0).astype(np.float32)
    q = np.rint((inv * x).astype(np.float32))
    return (q.astype(np.float64) * d.astype(np.float64)).reshape(-1)


def expected(weights, n_in, first, count, batch):
    w = weights[first:first + count].astype(np.float64)
    ref, bound = [], []
    for k in range(batch):
        x = activation(n_in, k, batch == 1)
        ref.append(w @ x)
        bound.append(np.abs(w) @ np.abs(x))
    return np.concatenate(ref), np.concatenate(bound)


def main():
    binary = sys.argv[1]
    threads = [int(t) for t in sys.argv[2:]] or [1, 2, 4]
    rng = np.random.default_rng(1211)
    products = failures = 0
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "kfile.gguf"
        tensors, weights = [], {}
        for kind, (qtype, size) in TYPES.items():
            for suffix, (n_in, rows, depth) in SHAPES.items():
                name = f"t.{kind}.{suffix}"
                raw = blocks(rng, kind, rows * depth * (n_in // 256))
                tensors.append((name, kind, (n_in, rows, depth), raw))
                weights[name] = dequantize(raw.reshape(rows * depth, -1), qtype).astype(np.float32)
        write(path, tensors)
        for name, kind, (n_in, rows, depth), _ in tensors:
            # the whole matrix, and for a stack rows 5 .. 21 of its second matrix
            ranges = [(0, rows)] if depth == 1 else [(e * rows, rows) for e in range(depth)] + [(rows + 5, 17)]
            for first, count in ranges:
                for t in threads:
                    for batch in BATCHES:
                        if name.endswith(".big") and batch not in (1, 3, 33):
                            continue
                        command = [binary, "-t", str(t)] + (["-b", str(batch)] if batch > 1 else [])
                        command += ["test-linear-at", name, str(first), str(count), str(path)]
                        run = subprocess.run(command, capture_output=True)
                        label = f"{name} rows {first}+{count} -t {t} -b {batch}"
                        products += 1
                        if run.returncode != 0:
                            print(f"T-KFILE: {label}: exit status {run.returncode} {run.stderr[-200:]!r}")
                            failures += 1
                            continue
                        got = np.frombuffer(run.stdout, dtype="<f4")
                        halves = 1 if batch == 1 else 2
                        if run.stderr:      # the note of test-linear: no kernel for several activations
                            print(f"T-KFILE: {label}: {run.stderr.decode(errors='replace').strip()}")
                            failures += 1
                        if got.size != halves * batch * count:
                            print(f"T-KFILE: {label}: {got.size} values, expected {halves * batch * count}")
                            failures += 1
                            continue
                        ref, bound = expected(weights[name], n_in, first, count, batch)
                        together = got[:batch * count]
                        worst = np.max(np.abs(together - ref) / (bound + 1e-30))
                        if not worst < 2e-5:
                            print(f"T-KFILE: {label}: differs from NumPy by {worst:.3g} of the sum of magnitudes")
                            failures += 1
                        if halves == 2 and together.tobytes() != got[batch * count:].tobytes():
                            apart = int(np.count_nonzero(together.view(np.uint32) != got[batch * count:].view(np.uint32)))
                            print(f"T-KFILE: {label}: {apart} values of the batch differ from single products")
                            failures += 1
    if failures:
        print(f"T-KFILE: {failures} failures in {products} products")
        sys.exit(1)
    print(f"T-KFILE: {products} products of Q4_K, Q5_K and Q6_K rows in the file's form equal NumPy "
          f"and, in a batch, single products bit for bit (threads {threads})")


if __name__ == "__main__":
    main()
