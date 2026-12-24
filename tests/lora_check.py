"""T-LORA: check native GGUF LoRA against independent NumPy calculations.

Usage: lora_check.py <q4asm> [<second q4asm> ...]
With several binaries every command is run by each, each result is checked against NumPy,
and the results must be the same bit for bit (the AArch64 port against the x86 engine:
the base matrices here are F32, which both multiply through the float kernel)."""
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np


def string(value):
    value = value.encode()
    return struct.pack("<Q", len(value)) + value


def gguf(path, tensors, metadata=()):
    header = bytearray(struct.pack("<4sIQQ", b"GGUF", 3, len(tensors), len(metadata)))
    for key, kind, val in metadata:
        header += string(key) + struct.pack("<I", kind)
        header += string(val) if kind == 8 else struct.pack("<f", val)
    data = bytearray()
    for name, matrix in tensors:
        kind = {np.dtype("float32"): 0, np.dtype("float16"): 1, np.dtype("uint16"): 30}[matrix.dtype]
        header += string(name) + struct.pack("<I", matrix.ndim)
        header += struct.pack("<" + "Q" * matrix.ndim, *matrix.shape[::-1])
        header += struct.pack("<IQ", kind, len(data))
        data += matrix.tobytes()
        data += bytes(-len(data) % 32)
    path.write_bytes(header + bytes(-len(header) % 32) + data)


def floats(matrix):
    if matrix.dtype == np.uint16:
        return (matrix.astype(np.uint32) << 16).view(np.float32)
    return matrix.astype(np.float32)


def run(binary, base, options, command):
    first = None
    for one in binary:
        result = subprocess.run([one, "-t", "2", *options, *command, str(base)],
                                capture_output=True, check=True)
        if first is None:
            first = result.stdout
        elif result.stdout != first:
            raise AssertionError(f"{one} does not write the bits of {binary[0]}: {' '.join(command)}")
    return np.frombuffer(first, dtype="<f4")


def pair(name, a, b):
    return [(name + ".lora_b", b), (name + ".lora_a", a)]


def activation(n):
    return ((37 * np.arange(n) % 101 - 50) / 50).astype(np.float32)


def activations(n, batch):
    """The activations of `-b <batch> test-linear` (.Ltest_linear_b of main.s)."""
    i = np.arange(n, dtype=np.int64)
    return [((37 * i + 11 * k) % 101 - 50).astype(np.float32)
            / (50 + 10 * ((i // 256 + 3 * k) % 7)).astype(np.float32) for k in range(batch)]


def close(actual, expected):
    np.testing.assert_allclose(actual, expected, rtol=3e-5, atol=3e-5)


def reject(binary, base, options, command):
    for one in binary:
        try:
            run([one], base, options, command)
        except subprocess.CalledProcessError as failure:
            assert failure.returncode == 1 and b"invalid or unsupported LoRA" in failure.stderr
        else:
            raise AssertionError("invalid adapter accepted")


def main():
    binary = sys.argv[1:]
    if not binary:
        sys.exit(__doc__)
    rng = np.random.default_rng(22)
    meta = (("general.architecture", 8, "qwen4exp"), ("adapter.type", 8, "lora"),
            ("adapter.lora.alpha", 6, 16.0))
    with tempfile.TemporaryDirectory() as tmp:
        base, adapter, second = (Path(tmp) / name for name in ("base.gguf", "one.gguf", "two.gguf"))
        opt = ["--lora", str(adapter)]
        name = "blk.0.attn_qkv_gate.weight"
        command = ["test-linear", name]
        w = rng.normal(size=(64, 64)).astype(np.float32)
        gguf(base, [(name, w)])
        plain = run(binary, base, [], command)
        x = activation(64)
        for rank, dtype in ((1, np.float16), (3, np.float16), (8, np.float16),
                            (16, np.float16), (32, np.float16), (17, np.float32),
                            (11, np.uint16)):
            a = rng.normal(size=(rank, 64)).astype(np.float32)
            b = rng.normal(size=(64, rank)).astype(np.float32)
            if dtype == np.uint16:
                a = (a.view(np.uint32) >> 16).astype(np.uint16)
                b = (b.view(np.uint32) >> 16).astype(np.uint16)
            else:
                a, b = a.astype(dtype), b.astype(dtype)
            gguf(adapter, pair(name, a, b), meta)
            delta = (16 / rank) * (floats(b) @ (floats(a) @ x))
            actual = run(binary, base, opt, command)
            close(actual, plain + delta)
            # Native half/bfloat storage must use exactly the same reduction
            # as the same values expanded to F32.
            gguf(second, pair(name, floats(a), floats(b)), meta)
            expanded = run(binary, base, ["--lora", str(second)], command)
            assert actual.tobytes() == expanded.tobytes()
            # Two differently scaled adapters targeting the same base matrix.
            a2 = rng.normal(size=(5, 64)).astype(np.float32)
            b2 = rng.normal(size=(64, 5)).astype(np.float32)
            gguf(second, pair(name, a2, b2), meta)
            scales = ["--lora-scaled", str(adapter), "0.5",
                      "--lora-scaled", str(second), "-0.25"]
            close(run(binary, base, scales, command),
                  plain + 0.5 * delta - 0.25 * (16 / 5) * (b2 @ (a2 @ x)))
            zero = ["--lora-scaled", str(adapter), "0"]
            assert run(binary, base, zero, command).tobytes() == plain.tobytes()
            gguf(adapter, pair(name, a, b[:-1]), meta)
            reject(binary, base, opt, command)
        # Several activations in one product: every pair has its own projection, and the
        # batch must be the single products bit for bit (the command writes both).
        a = rng.normal(size=(3, 64)).astype(np.float16)
        b = rng.normal(size=(64, 3)).astype(np.float16)
        gguf(adapter, pair(name, a, b), meta)
        gguf(second, pair(name, a2, b2), meta)
        both = opt + ["--lora-scaled", str(second), "-0.25"]
        for batch in (2, 3, 5):
            xs = activations(64, batch)
            expected = np.concatenate([w @ x + (16 / 3) * (floats(b) @ (floats(a) @ x))
                                       - 0.25 * (16 / 5) * (b2 @ (a2 @ x)) for x in xs])
            actual = run(binary, base, ["-b", str(batch)] + both, command)
            assert actual.size == 2 * expected.size
            close(actual[:expected.size], expected)
            assert actual[:expected.size].tobytes() == actual[expected.size:].tobytes()
        # Rows of a multiple of 256 have a kernel that takes the activations of a segment
        # together: the delta is then added per activation after one call of it, and
        # after 32 activations the rest follow in another.
        wide = rng.normal(size=(24, 256)).astype(np.float32)
        gguf(base, [(name, wide)])
        aw = rng.normal(size=(3, 256)).astype(np.float16)
        bw = rng.normal(size=(24, 3)).astype(np.float16)
        aw2 = rng.normal(size=(5, 256)).astype(np.float32)
        bw2 = rng.normal(size=(24, 5)).astype(np.float32)
        gguf(adapter, pair(name, aw, bw), meta)
        gguf(second, pair(name, aw2, bw2), meta)
        for batch in (2, 3, 40):
            xs = activations(256, batch)
            expected = np.concatenate([wide @ x + (16 / 3) * (floats(bw) @ (floats(aw) @ x))
                                       - 0.25 * (16 / 5) * (bw2 @ (aw2 @ x)) for x in xs])
            actual = run(binary, base, ["-b", str(batch)] + both, command)
            assert actual.size == 2 * expected.size
            close(actual[:expected.size], expected)
            assert actual[:expected.size].tobytes() == actual[expected.size:].tobytes()
        print("T-LORA dense: native F16/F32/BF16, odd ranks, negative/zero scales and stacking;"
              " batches of 2 to 40 activations as single products")

        # 3-D MoE: another expert and an interior row segment.
        name = "blk.0.ffn_down_exps.weight"
        w = rng.normal(size=(3, 32, 64)).astype(np.float32)
        a = rng.normal(size=(3, 5, 64)).astype(np.float16)
        b = rng.normal(size=(3, 32, 5)).astype(np.float16)
        gguf(base, [(name, w)])
        gguf(adapter, pair(name, a, b), meta)
        for expert in range(3):
            command = ["test-linear-at", name, str(expert * 32 + 3), "11"]
            plain = run(binary, base, [], command)
            delta = (16 / 5) * (floats(b[expert, 3:14]) @ (floats(a[expert]) @ x))
            close(run(binary, base, opt, command), plain + delta)
            expected = np.concatenate([w[expert, 3:14] @ x3
                                       + (16 / 5) * (floats(b[expert, 3:14]) @ (floats(a[expert]) @ x3))
                                       for x3 in activations(64, 3)])
            actual = run(binary, base, ["-b", "3"] + opt, command)
            assert actual.size == 2 * expected.size
            close(actual[:expected.size], expected)
            assert actual[:expected.size].tobytes() == actual[expected.size:].tobytes()
        gguf(adapter, pair(name, a[:2], b[:2]), meta)
        reject(binary, base, opt, command)
        print("T-LORA MoE: all three expert offsets and partial rows match NumPy")

        # Embedding matrix uses GGUF's transposed A layout.
        for name in ("token_embd.weight", "per_layer_token_embd.weight"):
            w = rng.normal(size=(13, 64)).astype(np.float32)
            a = rng.normal(size=(13, 5)).astype(np.float16)
            b = rng.normal(size=(64, 5)).astype(np.float16)
            gguf(base, [(name, w)])
            gguf(adapter, pair(name, a, b), meta)
            for row in (0, 7, 12):
                command = ["test-lookup", name, str(row)]
                close(run(binary, base, opt, command),
                      w[row] + (16 / 5) * (floats(b) @ floats(a[row])))
        print("T-LORA lookup: token embedding and PLE n-gram rows match NumPy")

        # Convolutions consume the materialized weights.
        for name in ("blk.0.ssm_conv1d.weight", "blk.1.ple_conv1d.weight"):
            w = rng.normal(size=(64, 4)).astype(np.float32)
            a = rng.normal(size=(3, 4)).astype(np.float16)
            b = rng.normal(size=(64, 3)).astype(np.float16)
            gguf(base, [(name, w)])
            gguf(adapter, pair(name, a, b), meta)
            command = ["test-linear", name]
            close(run(binary, base, opt, command),
                  (w + (16 / 3) * (floats(b) @ floats(a))) @ activation(4))
        print("T-LORA convolution: SSM and PLE weight materialization match NumPy")

        # Unsupported/unmatched/duplicated targets fail instead of being ignored.
        name = "blk.0.attn_q_norm.weight"
        gguf(base, [(name, np.ones((8, 8), dtype=np.float32))])
        a = np.ones((3, 8), dtype=np.float32)
        b = np.ones((8, 3), dtype=np.float32)
        gguf(adapter, pair(name, a, b), meta)
        reject(binary, base, opt, ["test-linear", name])
        name = "output.weight"
        gguf(base, [(name, np.ones((8, 8), dtype=np.float32))])
        gguf(adapter, [(name + ".lora_a", a)], meta)
        reject(binary, base, opt, ["test-linear", name])
        gguf(adapter, pair(name, a, b) + pair(name, a, b), meta)
        reject(binary, base, opt, ["test-linear", name])
        print("T-LORA validation: unsupported targets, missing pairs and duplicate names rejected")
        if len(binary) > 1:
            print(f"T-LORA: the {len(binary)} binaries write the same bits")


if __name__ == "__main__":
    main()
