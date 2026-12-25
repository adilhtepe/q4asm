#!/usr/bin/env python3
"""T-MATH: the functions of math2.s and vec.s against NumPy.

`q4asm test-math <file>` applies sigmoidf, siluf, softplusf, sincos, vec_silu, vec_sigmoid,
swiglu, vec_mul, vec_scale, rms_norm (without and with weights), rms_norm4 and f16_round
to the floats of a file and writes the results. Three files are written here: 805 values
between -30 and 30, so that softplusf passes its switch at 20 and sincos sees every
quadrant; 85 values up to 1e-3, where the eps of the norm decides its scale; and 85 values
up to +-100, beyond the two bounds that expf and vexp8 hold their argument to. Each result
must be within a bound, about twice the error found (1.2e-7 to 3.5e-7 of the value, 6e-8
for sincos, none for f16_round), of the function as NumPy computes it in double
precision. With several binaries, their outputs must also
be the same bit for bit (the AArch64 port against the x86 engine); `--bits <sha256>` asks
every binary for the output with that checksum, the one of the x86 engine, where that
engine cannot be built. Without `--bits`, MATH_BITS=1 prints the checksum of the output
(of the first binary; the others wrote the same): run on the x86 engine, that is how the
recorded one is renewed. No model needed.

Usage: math_check.py [--bits <sha256>] <q4asm> [<second q4asm> ...]
"""
import hashlib
import os
import subprocess
import sys
import tempfile

import numpy as np

binaries, bits = sys.argv[1:], None
if binaries[:1] == ["--bits"]:
    bits, binaries = binaries[1], binaries[2:]
if not binaries:
    sys.exit(__doc__)
LO, HI = float(np.float32(-87.3365478515625)), float(np.float32(88.3762626647949))
EPS = float(np.float32(1e-6))


def numbers(count, modulus, divisor, seed):
    """`count` multiples of 1 / divisor between -+(modulus // 2) / divisor: the same on every
    machine and version of NumPy, so that the checksum of the output can be recorded."""
    state, values = seed, []
    for _ in range(count):
        state = (state * 6364136223846793005 + 1442695040888963407) % (1 << 64)
        values.append(((state >> 33) % modulus - modulus // 2) / divisor)
    return values


# Three files.  Wide: 805 values (8 * 100 + 5: the vector loops and their tails) between -30
# and 30.  Small: values up to 1e-3, where the eps of the norm decides its scale.  Far:
# values up to +-100, beyond the bounds expf and vexp8 hold their argument to.
wide = numbers(805, 60001, 1000, 1225)
wide[:8] = (1.7, 0.0, -0.0, 20.0, 20.5, -25.0, 1e-3, 19.999)   # x[0] is the factor of vec_scale
small = numbers(85, 2001, 1e6, 7)
far = numbers(85, 200001, 1000, 11)
far[:8] = (3.25, 88.5, -88.5, 100.0, -100.0, 88.37, -87.33, 87.0)
INPUTS = [("wide", wide), ("small", small), ("far", far)]


def E(v):
    """exp as the engine takes it: of the argument held between its two bounds."""
    return np.exp(np.clip(v, LO, HI))


def sigmoid(v):
    return 1 / (1 + E(-v))


def softplus(v):
    u = E(np.minimum(v, 20.0))
    return np.where(v > 20, v, np.where(u < 1e-9, u, np.log1p(u)))


def rms(v, g=None):
    """The norm as vec.s defines it: the scale in single precision, then the products."""
    s = np.float32(1) / np.sqrt(np.float32(np.float32(np.mean(v * v)) + np.float32(EPS)), dtype=np.float32)
    y = v * float(s) if g is None else v * float(s) * g
    return y, float(s)


def sections(x):
    """name, values expected, bound on the error relative to the larger of |value| and `floor`"""
    N = x.size
    M, Q = N // 8 * 8, N // 4 // 8 * 8
    X = x.astype(np.float64)
    n1, s1 = rms(X[:M])
    n2, s2 = rms(X[:M], X[:M])
    n4 = np.concatenate([rms(X[k * Q:(k + 1) * Q], X[k * Q:(k + 1) * Q])[0] for k in range(4)])
    half = x[:M].astype(np.float16).astype(np.float64)
    tiny = 1e-30        # below it a value is a subnormal float, or close: its error is absolute
    return [
        ("sigmoidf", sigmoid(X), 2e-7, tiny), ("siluf", X * sigmoid(X), 2.5e-7, tiny),
        ("softplusf", softplus(X), 2.5e-7, tiny),
        ("sincos", np.column_stack([np.sin(np.abs(X)), np.cos(np.abs(X))]).reshape(-1), 6e-8, 1),
        ("vec_silu", X * sigmoid(X), 2.5e-7, tiny), ("vec_sigmoid", sigmoid(X), 2e-7, tiny),
        ("swiglu", X * sigmoid(X) * X, 3.5e-7, tiny), ("vec_mul", X[:M] * X[:M], 1.2e-7, tiny),
        ("vec_scale", X * X[0], 1.2e-7, tiny),
        ("rms_norm", np.append(n1, s1), 1.2e-7, tiny), ("rms_norm with weights", np.append(n2, s2), 2e-7, tiny),
        ("rms_norm4", n4, 2e-7, tiny), ("f16_round", half, 0, 0),
    ]


failures, outputs = 0, []
with tempfile.TemporaryDirectory() as tmp:
    for binary in binaries:
        written, bad, worst, count = b"", 0, [], 0
        for label, values in INPUTS:
            x = np.array(values, dtype=np.float32)
            path = os.path.join(tmp, label + ".f32")
            x.tofile(path)
            run = subprocess.run([binary, "test-math", path], capture_output=True, timeout=120)
            got = np.frombuffer(run.stdout, dtype="<f4").astype(np.float64)
            written += run.stdout
            expected = sections(x)
            total = sum(want.size for _, want, _, _ in expected)
            count += total
            if run.returncode != 0 or got.size != total:
                bad += 1
                print(f"T-MATH: {binary}: {label}: status {run.returncode}, {got.size} values (expected {total}), {run.stderr[:80]!r}")
                continue
            at = 0
            for name, want, bound, floor in expected:
                part = got[at:at + want.size]
                at += want.size
                error = np.abs(part - want) / np.maximum(np.abs(want), max(floor, 1e-300))
                error[(part == want)] = 0
                top = float(error.max())
                worst.append(top)
                if not top <= bound:
                    bad += 1
                    i = int(np.argmax(error))
                    print(f"T-MATH: {binary}: {label}: {name}: value {i} is {part[i]!r}, expected {want[i]!r} (off by {top:.3g}, limit {bound})")
        outputs.append(written)
        failures += bad
        if not bad:
            print(f"T-MATH: {binary}: 13 functions on {len(INPUTS)} files, {count} values, the worst {max(worst):.2g} from NumPy")
if len(binaries) > 1 and not failures:
    if any(out != outputs[0] for out in outputs[1:]):
        failures += 1
        print("T-MATH: the binaries do not write the same bits")
    else:
        print(f"T-MATH: the {len(binaries)} binaries write the same bits")
if bits and not failures:
    for binary, out in zip(binaries, outputs):
        if hashlib.sha256(out).hexdigest() != bits:
            failures += 1
            print(f"T-MATH: {binary}: not the bits of the x86 engine (sha256 {hashlib.sha256(out).hexdigest()})")
    if not failures:
        print("T-MATH: the bits of the x86 engine as recorded")
elif os.environ.get("MATH_BITS") and not failures:
    print("MATHBITS", hashlib.sha256(outputs[0]).hexdigest())
sys.exit(1 if failures else 0)
