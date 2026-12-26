#!/usr/bin/env python3
"""T-KFILE: the integer kernels for rows read in the form of the model file.

Writes one small GGUF file with Q4_K, Q5_K, Q6_K and Q8_0 tensors of random blocks: a
matrix, a matrix large enough to be handed out in chunks, and a stack of three matrices
as the experts have. The products run on the file's form. The x86 engine chooses its
kernels when it starts (src/zenv.s): it is run with the rows in the file's form
(Q4ASM_MEM=file, placed as a model run places them, Q4ASM_TEST=localize: a stack stays
in the mapped file, a K matrix is copied as it is, a Q8_0 matrix of whole blocks of 256
is rewritten in the form its kernel reads) and the kernels
of every level its processor has (Q4ASM_ISA = avx, avx2, vnni: src/kfile.inc; avx512: src/zk_zen4.s), and
`q4asm env` must name the kernels of the level asked for. A binary without that choice
(the AArch64 port) is run as it is. Every result is compared with a NumPy product of the
weights as gguf-py dequantizes them and the activation quantized as act_q8k and act_q8
define it (d = max|x| / 127 per 256 or 32 values, q = round(x / d)); with `-b N` the
results of one product with N activations must also equal those of N products with one
activation bit for bit, and the activations then differ in the scales of their blocks.
K rows must have a kernel for several activations. Q8_0 rows have none where they are
not placed, and the engine must say so: the x86 engine is also run without a choice,
for the Q8_0 rows alone, which it then multiplies where they lie (kern_q8 of
src/qdot.s). Where it places them it may give them a kernel for several activations (it
does for the large matrix), so there the note is not asked for; those products are
compared with NumPy, with single products and among the levels, but not with other
binaries, since the placed rows are summed in another order.

Every other product must have the same bits with every thread count, with every level,
and with several binaries in every binary (the AArch64 port beside the x86 engine).
`--bits <sha256>` asks for the
outputs with that checksum, the one of the x86 engine, where that engine cannot be built
(the blocks are made without a random-number library, so the checksum holds on every
machine); KFILE_BITS=1 prints it. No model needed.

Usage: kfile_check.py [--bits <sha256>] <q4asm> [<q4asm> ...] [thread counts, default 1 2 4]
"""
import hashlib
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

# kind -> (ggml type, bytes per block, elements per block, where its float16 scales lie)
TYPES = {"q4k": (GGMLQuantizationType.Q4_K, 144, 256, (0, 2)), "q5k": (GGMLQuantizationType.Q5_K, 176, 256, (0, 2)),
         "q6k": (GGMLQuantizationType.Q6_K, 210, 256, (208,)), "q8": (GGMLQuantizationType.Q8_0, 34, 32, (0,))}
# name suffix -> (elements per row, rows, matrices in the stack); the rows of Q8_0 need not
# be multiples of 256
SHAPES = {"mat": (512, 37, 1), "big": (1024, 8192, 1), "stack": (256, 24, 3)}
SHAPES_Q8 = {"mat": (96, 37, 1), "big": (1024, 8192, 1), "stack": (160, 24, 3)}
BATCHES = (1, 2, 3, 5, 32, 33, 40)
BATCHES_Q8 = (1, 2, 5)              # no kernel for several activations: single products


def string(value):
    value = value.encode()
    return struct.pack("<Q", len(value)) + value


def integers(count, seed):
    """`count` integers of 64 bits (splitmix64 of the index): the same on every machine and
    version of NumPy."""
    z = (np.arange(count, dtype=np.uint64) + np.uint64(seed)) * np.uint64(0x9E3779B97F4A7C15)
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return z ^ (z >> np.uint64(31))


def blocks(seed, kind, count):
    """`count` random blocks of a type: every byte random, the float16 scales between
    0.002 and 0.022 in magnitude, of either sign (llama.cpp writes negative ones), and
    one in sixteen zero."""
    _, size, _, scales = TYPES[kind]
    data = (integers(count * size, seed) >> np.uint64(24)).astype(np.uint8).reshape(count, size)
    for at in scales:
        scale = ((integers(count, seed + at + 1) % np.uint64(1000)).astype(np.float32) / np.float32(50000)
                 + np.float32(0.002))
        pick = integers(count, seed + at + 77) >> np.uint64(40)
        scale = np.where(pick % np.uint64(2) == 0, scale, -scale)
        scale = np.where(pick % np.uint64(16) == 5, np.float32(0), scale).astype(np.float16)
        data[:, at:at + 2] = scale.view(np.uint8).reshape(count, 2)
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


def activation(n_in, k, single, block):
    """Activation k of test-linear (`single`: the one of a call without -b), quantized in
    blocks of `block` values, as the values the kernels multiply with."""
    i = np.arange(n_in, dtype=np.int64)
    below = np.float32(50) if single else (50 + 10 * ((i // 256 + 3 * k) % 7)).astype(np.float32)
    x = (((37 * i + 11 * k) % 101 - 50).astype(np.float32) / below).reshape(-1, block)
    top = np.abs(x).max(axis=1, keepdims=True)
    d = top / np.float32(127)
    inv = np.where(top > 0, np.float32(127) / np.where(top > 0, top, 1), 0).astype(np.float32)
    q = np.rint((inv * x).astype(np.float32))
    return (q.astype(np.float64) * d.astype(np.float64)).reshape(-1)


def expected(weights, n_in, first, count, batch, block):
    w = weights[first:first + count].astype(np.float64)
    ref, bound = [], []
    for k in range(batch):
        x = activation(n_in, k, batch == 1, block)
        ref.append(w @ x)
        bound.append(np.abs(w) @ np.abs(x))
    return np.concatenate(ref), np.concatenate(bound)


def choices(binary):
    """What a binary is run with: (a word for the messages, the environment, the kinds of
    rows).  The x86 engine with the rows in the file and the kernels of every level of its
    processor, and as it is for the Q8_0 rows; a binary that does not know `env` (the
    AArch64 port) as it is."""
    clean = {k: v for k, v in os.environ.items() if not k.startswith("Q4ASM_")}
    report = subprocess.run([binary, "env"], capture_output=True, env=clean)
    line = next((l for l in report.stdout.decode(errors="replace").splitlines() if l.startswith("processor:")), None)
    if report.returncode or line is None:
        return [("", clean, tuple(TYPES))]
    found = [("", clean, ("q8",))]
    for level, word in (("avx", ""), ("avx2", "AVX2"), ("vnni", "AVX-VNNI"), ("avx512", "AVX-512")):
        if word not in line:
            continue
        env = {**clean, "Q4ASM_TEST": "localize", "Q4ASM_MEM": "file", "Q4ASM_ISA": level}
        asked = subprocess.run([binary, "env"], capture_output=True, env=env).stdout.decode(errors="replace")
        if not any(l.startswith("kernels:") and l.split()[1:2] == [level] for l in asked.splitlines()):
            sys.exit(f"T-KFILE: {binary}: Q4ASM_ISA={level} does not give the kernels of {level}")
        found.append((f" Q4ASM_ISA={level}", env, tuple(TYPES)))
    return found


def main():
    args, bits = sys.argv[1:], None
    if args[:1] == ["--bits"]:
        bits, args = args[1], args[2:]
    binaries = [a for a in args if not a.isdigit()]
    threads = [int(a) for a in args if a.isdigit()] or [1, 2, 4]
    if not binaries:
        sys.exit(__doc__)
    products = failures = 0
    outputs, runs, order = {}, [], {}
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "kfile.gguf"
        tensors, weights = [], {}
        for kind, (qtype, size, elems, _) in TYPES.items():
            for suffix, (n_in, rows, depth) in (SHAPES_Q8 if kind == "q8" else SHAPES).items():
                name = f"t.{kind}.{suffix}"
                raw = blocks(1000003 * (len(tensors) + 1), kind, rows * depth * (n_in // elems))
                tensors.append((name, kind, (n_in, rows, depth), raw))
                weights[name] = dequantize(raw.reshape(rows * depth, -1), qtype).astype(np.float32)
        write(path, tensors)
        for name, kind, (n_in, rows, depth), _ in tensors:      # the order of the checksum
            for first, count in [(0, rows)] if depth == 1 else [(e * rows, rows) for e in range(depth)] + [(rows + 5, 17)]:
                for batch in (BATCHES_Q8 if kind == "q8" else BATCHES):
                    order[(name, first, count, batch)] = len(order)
        for binary, (chosen, env, kinds) in ((b, c) for b in binaries for c in choices(b)):
            runs.append(binary + chosen)
            for name, kind, (n_in, rows, depth), _ in tensors:
                if kind not in kinds:
                    continue
                placed = bool(chosen) and kind == "q8"
                # the whole matrix, and for a stack rows 5 .. 21 of its second matrix
                ranges = [(0, rows)] if depth == 1 else [(e * rows, rows) for e in range(depth)] + [(rows + 5, 17)]
                for first, count in ranges:
                    for t in threads:
                        for batch in (BATCHES_Q8 if kind == "q8" else BATCHES):
                            if name.endswith(".big") and batch not in (1, 3, 33, 5):
                                continue
                            command = [binary, "-t", str(t)] + (["-b", str(batch)] if batch > 1 else [])
                            command += ["test-linear-at", name, str(first), str(count), str(path)]
                            run = subprocess.run(command, capture_output=True, env=env)
                            label = f"{binary}{chosen}: {name} rows {first}+{count} -t {t} -b {batch}"
                            products += 1
                            if run.returncode != 0:
                                print(f"T-KFILE: {label}: exit status {run.returncode} {run.stderr[-200:]!r}")
                                failures += 1
                                continue
                            got = np.frombuffer(run.stdout, dtype="<f4")
                            halves = 1 if batch == 1 else 2
                            # the note of test-linear: no kernel for several activations
                            # (rows that the engine placed may have one: no note asked for)
                            noted, due = bool(run.stderr), kind == "q8" and batch > 1
                            if noted != due and not (placed and due):
                                print(f"T-KFILE: {label}: {run.stderr.decode(errors='replace').strip() or 'no note that the rows have no kernel for several activations'}")
                                failures += 1
                            if got.size != halves * batch * count:
                                print(f"T-KFILE: {label}: {got.size} values, expected {halves * batch * count}")
                                failures += 1
                                continue
                            ref, bound = expected(weights[name], n_in, first, count, batch, TYPES[kind][2])
                            together = got[:batch * count]
                            worst = np.max(np.abs(together - ref) / (bound + 1e-30))
                            if not worst < 2e-5:
                                print(f"T-KFILE: {label}: differs from NumPy by {worst:.3g} of the sum of magnitudes")
                                failures += 1
                            if halves == 2 and together.tobytes() != got[batch * count:].tobytes():
                                apart = int(np.count_nonzero(together.view(np.uint32) != got[batch * count:].view(np.uint32)))
                                print(f"T-KFILE: {label}: {apart} values of the batch differ from single products")
                                failures += 1
                            if outputs.setdefault((placed, name, first, count, batch), run.stdout) != run.stdout:
                                print(f"T-KFILE: {label}: not the bits of the first run of this product (another binary, level or thread count)")
                                failures += 1
    if failures:
        print(f"T-KFILE: {failures} failures in {products} products")
        sys.exit(1)
    print(f"T-KFILE: {products} products of Q4_K, Q5_K, Q6_K and Q8_0 rows in the file's form equal NumPy "
          f"and, in a batch, single products bit for bit (threads {threads})")
    if len(runs) > 1 or len(threads) > 1:
        print(f"T-KFILE: every product has the same bits in each of its runs ({', '.join(runs)}) and with every thread count")
    # (in the order of the products, whatever the order of the runs; not the placed rows)
    found = hashlib.sha256(b"".join(v for k, v in sorted(outputs.items(), key=lambda kv: order[kv[0][1:]])
                                    if not k[0])).hexdigest()
    if bits and found != bits:
        print(f"T-KFILE: not the bits of the x86 engine (sha256 {found})")
        sys.exit(1)
    if bits:
        print("T-KFILE: the bits of the x86 engine as recorded")
    elif os.environ.get("KFILE_BITS"):
        print("KFILEBITS", found)


if __name__ == "__main__":
    main()
