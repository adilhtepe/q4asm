#!/usr/bin/env python3
"""T-DEQUANT on a file written here: `q4asm dequant` against gguf-py, bit for bit.

Writes one GGUF file with a tensor of every element type a model file may hold (F32, F16,
BF16, Q8_0, Q4_K, Q5_K, Q6_K, IQ4_NL), each of random blocks: every byte random, the
float16 scales any finite value (zero, negative and subnormal among them; an infinite or
NaN scale can give a NaN that an operation makes, whose sign a processor chooses).
`q4asm dequant <tensor> <n>` must
write the values gguf-py's dequantizer gives, and stop at <n> rounded down to whole
blocks of 256, or at the end of the tensor. No model needed.

Usage: dequant_file_check.py <q4asm> [<second q4asm> ...]   (every binary is checked the same way)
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

# name -> (ggml type, elements per block, bytes per block, where the float16 scales lie in a block)
KINDS = {"f32": (0, 1, 4, ()), "f16": (1, 1, 2, (0,)), "bf16": (30, 1, 2, ()),
         "q8_0": (8, 32, 34, (0,)), "q4_k": (12, 256, 144, (0, 2)), "q5_k": (13, 256, 176, (0, 2)),
         "q6_k": (14, 256, 210, (208,)), "iq4_nl": (20, 32, 18, (0,))}
ELEMENTS = 256 * 9


def string(text):
    raw = text.encode()
    return struct.pack("<Q", len(raw)) + raw


def finite_half(rng, count):
    bits = rng.integers(0, 1 << 16, size=count, dtype=np.uint16)
    bits[(bits & 0x7c00) == 0x7c00] &= 0xbfff       # exponent 31 (infinity, NaN) -> 15
    bits[-4:] = (0x0000, 0x8000, 0x0001, 0x83ff)    # zero, minus zero, subnormals: in the
    # last blocks: the first ones, which the runs for a part of a tensor read, have other scales
    return bits


def blocks(rng, kind):
    _, elems, size, scales = KINDS[kind]
    count = ELEMENTS // elems
    data = rng.integers(0, 256, size=(count, size), dtype=np.uint8)
    for at in scales:
        data[:, at:at + 2] = finite_half(rng, count).view(np.uint8).reshape(count, 2)
    return data


def reference(kind, data):
    code = KINDS[kind][0]
    if kind == "f32":
        return data.reshape(-1).view(np.float32)
    if kind == "f16":
        return data.reshape(-1).view(np.float16).astype(np.float32)
    if kind == "bf16":      # the upper half of an f32
        return (data.reshape(-1).view(np.uint16).astype(np.uint32) << 16).view(np.float32)
    return dequantize(data.reshape(1, -1), T(code)).astype(np.float32).reshape(-1)


def main():
    binaries = sys.argv[1:]
    if not binaries:
        sys.exit(__doc__)
    rng = np.random.default_rng(1224)
    failures = 0
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "dequant.gguf")
        header = bytearray(struct.pack("<4sIQQ", b"GGUF", 3, len(KINDS), 0))
        payload, want = bytearray(), {}
        for kind, (code, elems, size, _) in KINDS.items():
            data = blocks(rng, kind)
            want[kind] = reference(kind, data)
            assert want[kind].size == ELEMENTS
            assert kind in ("f32", "bf16") or not np.isnan(want[kind]).any()
            payload += bytes(-len(payload) % 32)
            header += string("t." + kind) + struct.pack("<IQIQ", 1, ELEMENTS, code, len(payload))
            payload += data.tobytes()
        with open(path, "wb") as f:
            f.write(bytes(header) + bytes(-len(header) % 32) + bytes(payload))
        for binary in binaries:
            bad = 0
            for kind in KINDS:
                # the whole tensor (asked for more), a part, and a count that is not whole blocks
                for asked, count in ((ELEMENTS + 1000, ELEMENTS), (512, 512), (700, 512)):
                    run = subprocess.run([binary, "dequant", "t." + kind, str(asked), path], capture_output=True)
                    got = np.frombuffer(run.stdout, dtype="<f4")
                    ref = want[kind][:count]
                    if run.returncode != 0 or got.size != count or got.tobytes() != ref.tobytes():
                        bad += 1
                        differ = int(np.count_nonzero(got.view(np.uint32)[:count] != ref.view(np.uint32)[:got.size])) if got.size else "-"
                        print(f"T-DEQUANT: {binary}: t.{kind} asked {asked}: status {run.returncode}, "
                              f"{got.size} values (expected {count}), {differ} differ, {run.stderr[:80]!r}")
            run = subprocess.run([binary, "dequant", "t.none", "256", path], capture_output=True)
            if run.returncode != 1 or b"no tensor of that name" not in run.stderr:
                bad += 1
                print(f"T-DEQUANT: {binary}: a name the file does not have: status {run.returncode}, {run.stderr[:80]!r}")
            failures += bad
            if not bad:
                print(f"T-DEQUANT: {binary}: {len(KINDS)} element types, {ELEMENTS} values each, bit for bit as gguf-py dequantizes them")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
