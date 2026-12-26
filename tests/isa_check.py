"""T-ISA: every kernel family the processor can run gives the same products.

The engine chooses its kernels and the form of its weights when it starts (src/zenv.s).
This check makes a small model file with one matrix of every integer type (Q8_0, Q4_K,
Q5_K, Q6_K) and a stack of experts, asks `q4asm test-linear` for W x with every choice
that the processor allows (Q4ASM_ISA = avx, avx2, vnni, avx512; Q4ASM_MEM = copy, file) and with
Q4ASM_TEST=localize, which places the weights as a model run does, and compares:

- with an independent calculation in NumPy: the blocks decoded as the GGML formats define
  them, the activation quantized as the engine quantizes it (one scale for 32 values with
  Q8_0, for 256 with the K types), the sums in float64;
- among the choices: the same bytes (but for a stack of Q8_0 experts, which a copy and
  the file multiply in another order: there among the choices with the same Q4ASM_MEM).

That part needs no model.  The expectation is of the integer kernels: a K matrix that was
not placed, or whose kernel was not chosen, is multiplied in floats without quantizing
the activation, which is 1% away and fails the comparison.  `q4asm env` must name the
kernels of every level asked for.

With a directory, token ids and the model's files, the logits of those tokens (16 a
batch) are then compared, byte for byte, between the machine's own choice and the kernels
of every level with the experts in the file.  That part covers the kernels for several
activations on the model; T-KFILE (tests/kfile_check.py) covers them on a written file.

usage: isa_check.py <q4asm> [<directory for the dumps> <id,id,...> <split 1> <split 2>]
"""
import os
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

Q8_0, Q4_K, Q5_K, Q6_K = 8, 12, 13, 14
BLOCK = {Q8_0: (32, 34), Q4_K: (256, 144), Q5_K: (256, 176), Q6_K: (256, 210)}
NAME = {Q8_0: "Q8_0", Q4_K: "Q4_K", Q5_K: "Q5_K", Q6_K: "Q6_K"}


def string(value):
    value = value.encode()
    return struct.pack("<Q", len(value)) + value


def gguf(path, tensors):
    """tensors: (name, type, shape as in the file (n_in first), bytes)."""
    header = bytearray(struct.pack("<4sIQQ", b"GGUF", 3, len(tensors), 0))
    data = bytearray()
    for name, kind, shape, raw in tensors:
        header += string(name) + struct.pack("<I", len(shape))
        header += struct.pack("<" + "Q" * len(shape), *shape)
        header += struct.pack("<IQ", kind, len(data))
        data += raw
        data += bytes(-len(data) % 32)
    path.write_bytes(header + bytes(-len(header) % 32) + data)


def f16(rng, n, lo, hi):
    return rng.uniform(lo, hi, size=n).astype(np.float16)


def random_blocks(rng, kind, blocks):
    """Random valid blocks of a type, as bytes."""
    elems, size = BLOCK[kind]
    raw = rng.integers(0, 256, size=(blocks, size), dtype=np.uint8)
    if kind == Q8_0:
        raw[:, 0:2] = f16(rng, blocks, 0.001, 0.02).view(np.uint8).reshape(blocks, 2)
    elif kind in (Q4_K, Q5_K):
        raw[:, 0:2] = f16(rng, blocks, 0.0005, 0.01).view(np.uint8).reshape(blocks, 2)
        raw[:, 2:4] = f16(rng, blocks, 0.0005, 0.01).view(np.uint8).reshape(blocks, 2)
    else:
        raw[:, 208:210] = f16(rng, blocks, 0.0002, 0.004).view(np.uint8).reshape(blocks, 2)
    return raw


def scale_min_k4(scales):
    """The 8 scales and 8 mins (6 bits each) of Q4_K / Q5_K blocks: (blocks, 8) each."""
    q = scales.astype(np.int64)
    sc = np.empty(q.shape[:1] + (8,), dtype=np.int64)
    mn = np.empty_like(sc)
    for j in range(8):
        if j < 4:
            sc[:, j] = q[:, j] & 63
            mn[:, j] = q[:, j + 4] & 63
        else:
            sc[:, j] = (q[:, j + 4] & 0x0F) | ((q[:, j - 4] >> 6) << 4)
            mn[:, j] = (q[:, j + 4] >> 4) | ((q[:, j] >> 6) << 4)
    return sc, mn


def decode(kind, raw):
    """Blocks -> (integer weights (blocks, elems), factor of each weight, offset of each weight):
    weight = factor * integer + offset, in float64."""
    b = raw.astype(np.int64)
    n = raw.shape[0]
    if kind == Q8_0:
        d = raw[:, 0:2].copy().view(np.float16).astype(np.float64)
        q = raw[:, 2:34].copy().view(np.int8).astype(np.int64)
        return q, np.repeat(d, 32, axis=1), np.zeros((n, 32))
    if kind in (Q4_K, Q5_K):
        d = raw[:, 0:2].copy().view(np.float16).astype(np.float64)
        dmin = raw[:, 2:4].copy().view(np.float16).astype(np.float64)
        sc, mn = scale_min_k4(raw[:, 4:16])
        q = np.empty((n, 256), dtype=np.int64)
        if kind == Q4_K:
            qs = b[:, 16:144]
            for j in range(4):
                part = qs[:, 32 * j:32 * j + 32]
                q[:, 64 * j:64 * j + 32] = part & 0x0F
                q[:, 64 * j + 32:64 * j + 64] = part >> 4
        else:
            qh = b[:, 16:48]
            qs = b[:, 48:176]
            for j in range(4):
                part = qs[:, 32 * j:32 * j + 32]
                q[:, 64 * j:64 * j + 32] = (part & 0x0F) + 16 * ((qh >> (2 * j)) & 1)
                q[:, 64 * j + 32:64 * j + 64] = (part >> 4) + 16 * ((qh >> (2 * j + 1)) & 1)
        factor = np.repeat(d * sc, 32, axis=1)
        offset = -np.repeat(dmin * mn, 32, axis=1)
        return q, factor, offset
    ql = b[:, 0:128]
    qh = b[:, 128:192]
    sc = raw[:, 192:208].copy().view(np.int8).astype(np.float64)
    d = raw[:, 208:210].copy().view(np.float16).astype(np.float64)
    q = np.empty((n, 256), dtype=np.int64)
    for half in range(2):
        lo, hi = ql[:, 64 * half:64 * half + 64], qh[:, 32 * half:32 * half + 32]
        base = 128 * half
        q[:, base:base + 32] = (lo[:, 0:32] & 0x0F) | (((hi >> 0) & 3) << 4)
        q[:, base + 32:base + 64] = (lo[:, 32:64] & 0x0F) | (((hi >> 2) & 3) << 4)
        q[:, base + 64:base + 96] = (lo[:, 0:32] >> 4) | (((hi >> 4) & 3) << 4)
        q[:, base + 96:base + 128] = (lo[:, 32:64] >> 4) | (((hi >> 6) & 3) << 4)
    return q - 32, np.repeat(d * sc, 16, axis=1), np.zeros((n, 256))


def activation(n):
    return ((37 * np.arange(n) % 101 - 50) / np.float32(50)).astype(np.float32)


def quantized(x, group):
    """The activation as the engine multiplies it: one scale for every `group` values."""
    x = x.reshape(-1, group)
    peak = np.abs(x).max(axis=1, keepdims=True)
    scale = np.where(peak > 0, np.float32(127) / peak, np.float32(0)).astype(np.float32)
    q = np.rint(x * scale)
    return (q * (peak.astype(np.float64) / 127)).reshape(-1)


def expected(kind, raw, n_in, rows):
    elems, _ = BLOCK[kind]
    q, factor, offset = decode(kind, raw)
    w = (factor * q + offset).reshape(rows, n_in)
    return w @ quantized(activation(n_in), elems)


def run(binary, env, command):
    result = subprocess.run([binary, "-t", "2", *command], capture_output=True,
                            env={**os.environ, "Q4ASM_TEST": "localize", **env})
    if result.returncode:
        raise SystemExit(f"T-ISA: {env} {command[:3]} failed: {result.stderr.decode().strip()}")
    return result.stdout


def clean():
    """The environment without the variables that take the choice from the program."""
    return {k: v for k, v in os.environ.items() if not k.startswith("Q4ASM_")}


def levels(binary):
    report = subprocess.run([binary, "env"], capture_output=True, env=clean())
    lines = report.stdout.decode().splitlines()
    line = next((l for l in lines if l.startswith("processor:")), None)
    if report.returncode or line is None:
        raise SystemExit(f"T-ISA: `{binary} env` does not name the processor")
    found = ["avx"]
    if "AVX2" in line:
        found.append("avx2")
    if "AVX-VNNI" in line:
        found.append("vnni")
    if "AVX-512" in line:
        found.append("avx512")
    for level in found:                             # the level asked for is the level taken
        asked = subprocess.run([binary, "env"], capture_output=True,
                               env={**clean(), "Q4ASM_ISA": level}).stdout.decode()
        if not any(l.startswith("kernels:") and l.split()[1] == level for l in asked.splitlines()):
            raise SystemExit(f"T-ISA: Q4ASM_ISA={level} does not give the kernels of {level}")
    return found


def model_part(binary, isa, where, ids, files):
    """The logits of the model's tokens with every level against the machine's own choice."""
    own = Path(where) / "isa-own.bin"
    other = Path(where) / "isa-choice.bin"

    def dump(env, path):
        done = subprocess.run([binary, "-b", "16", "-l", "fwd", str(path), ids, *files],
                              capture_output=True, env={**clean(), **env})
        if done.returncode:
            raise SystemExit(f"T-ISA: fwd with {env} failed: {done.stderr.decode().strip()[-300:]}")
        return path.read_bytes()
    first = dump({}, own)
    if len(first) < 1 << 20:
        raise SystemExit("T-ISA: the dump of the logits is too small to be one")
    for level in isa:
        if dump({"Q4ASM_ISA": level, "Q4ASM_MEM": "file"}, other) != first:
            raise SystemExit(f"T-ISA: the logits with Q4ASM_ISA={level} Q4ASM_MEM=file differ "
                             "from those of the machine's own choice")
    print(f"T-ISA: the logits of {ids.count(',') + 1} tokens of the model, {len(first)} bytes, are "
          f"the same with the kernels of {', '.join(isa)} (experts in the file) and with the "
          "machine's own choice")


def main():
    binary = sys.argv[1]
    rng = np.random.default_rng(87)
    isa = levels(binary)
    n_in, rows, experts = 512, 48, 3
    tensors, cases = [], []
    for kind in (Q8_0, Q4_K, Q5_K, Q6_K):
        elems, size = BLOCK[kind]
        raw = random_blocks(rng, kind, rows * n_in // elems)
        name = f"blk.0.t{kind}.weight"
        tensors.append((name, kind, (n_in, rows), raw.tobytes()))
        cases.append((NAME[kind], ["test-linear", name], expected(kind, raw, n_in, rows)))
    raw = random_blocks(rng, Q8_0, rows * 160 // 32)    # rows that are not whole blocks of
    tensors.append(("blk.0.short.weight", Q8_0, (160, rows), raw.tobytes()))    # 256: not placed
    cases.append(("Q8_0, 160 a row", ["test-linear", "blk.0.short.weight"], expected(Q8_0, raw, 160, rows)))
    for kind in (Q8_0, Q4_K, Q5_K, Q6_K):          # stacks of experts: rows of the second
        elems, size = BLOCK[kind]
        raw = random_blocks(rng, kind, experts * rows * n_in // elems)
        name = f"blk.0.x{kind}_exps.weight"
        tensors.append((name, kind, (n_in, rows, experts), raw.tobytes()))
        want = expected(kind, raw, n_in, experts * rows)[rows + 5:rows + 5 + 30]
        cases.append((NAME[kind] + " expert", ["test-linear-at", name, str(rows + 5), "30"], want))
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp) / "isa.gguf"
        gguf(base, tensors)
        choices = [(level, mem) for level in isa for mem in ("copy", "file")]
        for label, command, want in cases:
            # One exception to "the same bytes": a stack of Q8_0 experts that stays in the
            # file is multiplied by kern_q8, block by block, and its copy by the kernels
            # for rearranged rows, eight blocks a step; the sums are the same, their order
            # is not.  There the bytes are compared among the choices with the same Q4ASM_MEM.
            by_mem = label == "Q8_0 expert"
            seen = {}
            for level, mem in choices:
                out = run(binary, {"Q4ASM_ISA": level, "Q4ASM_MEM": mem}, command + [str(base)])
                got = np.frombuffer(out, dtype="<f4")
                if got.shape != want.shape:
                    raise SystemExit(f"T-ISA {label} {level}/{mem}: {got.size} values, expected {want.size}")
                np.testing.assert_allclose(got, want, rtol=2e-4, atol=2e-4,
                                           err_msg=f"T-ISA {label} {level}/{mem} against NumPy")
                key = mem if by_mem else ""
                if seen.setdefault(key, out) != out:
                    raise SystemExit(f"T-ISA {label}: {level}/{mem} differs from the choices before it")
            auto = subprocess.run([binary, "-t", "2", *command, str(base)], capture_output=True,
                                  env={**clean(), "Q4ASM_TEST": "localize"}).stdout
            if auto not in seen.values():           # what the machine chooses itself
                raise SystemExit(f"T-ISA {label}: the machine's own choice differs")
        for level in {"avx", "avx2", "vnni", "avx512"} - set(isa):  # what the processor lacks
            bad = subprocess.run([binary, "env"], capture_output=True, env={**clean(), "Q4ASM_ISA": level})
            if bad.returncode != 1 or b"does not have" not in bad.stderr:
                raise SystemExit(f"T-ISA: Q4ASM_ISA={level} was accepted")
        # Wrong settings stop the program.
        for env in ({"Q4ASM_ISA": "sse"}, {"Q4ASM_MEM": "all"}):
            bad = subprocess.run([binary, "env"], capture_output=True, env={**clean(), **env})
            if bad.returncode != 1 or b"q4asm: Q4ASM_" not in bad.stderr:
                raise SystemExit(f"T-ISA: {env} was accepted")
    print(f"T-ISA: {len(cases)} products, {len(choices)} choices of kernels and weights "
          f"({', '.join(isa)} x copy, file) and the machine's own: NumPy within 2e-4, "
          "the same bytes among them")
    if len(sys.argv) > 2:
        model_part(binary, isa, sys.argv[2], sys.argv[3], sys.argv[4:])


if __name__ == "__main__":
    main()
