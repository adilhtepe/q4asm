#!/usr/bin/env python3
"""T-EXP: `q4asm test-exp` against NumPy.

The command writes exp(x) for the 18,001 values x = i * 0.01 - 90 (computed in single
precision, as the engine computes them). The engine's expf holds x between -87.3365478515625
and 88.3762626647949 first, so outside that range the value is the one of the bound. Every
value must be within 1.5e-7 of NumPy's exp in double precision, relatively: the engine's
polynomial is good to about 1e-7 (7.4e-8 at its worst of these values). With several binaries, their outputs must also be the
same bit for bit (the AArch64 port against the x86 engine). The bound alone does not see
an operation that is fused or reordered (that moves a value by less); the bits do. Where
the x86 engine cannot be built, on an AArch64 machine, `--bits <sha256>` asks every binary
for the output with that checksum, the one of the x86 engine. Without `--bits`, EXP_BITS=1
prints the checksum of the output (of the first binary; the others wrote the same): run
on the x86 engine, that is how the recorded one is renewed. No model needed.

Usage: exp_check.py [--bits <sha256>] <q4asm> [<second q4asm> ...]
"""
import hashlib
import os
import subprocess
import sys

import numpy as np

LIMIT = 1.5e-7
binaries, bits = sys.argv[1:], None
if binaries[:1] == ["--bits"]:
    bits, binaries = binaries[1], binaries[2:]
if not binaries:
    sys.exit(__doc__)
x = np.arange(18001, dtype=np.float32) * np.float32(0.01) + np.float32(-90.0)
x = np.clip(x, np.float32(-87.3365478515625), np.float32(88.3762626647949))
want = np.exp(x.astype(np.float64))
failures, outputs = 0, []
for binary in binaries:
    run = subprocess.run([binary, "test-exp"], capture_output=True)
    got = np.frombuffer(run.stdout, dtype="<f4")
    outputs.append(run.stdout)
    if run.returncode != 0 or got.size != want.size:
        failures += 1
        print(f"T-EXP: {binary}: status {run.returncode}, {got.size} values, {run.stderr[:80]!r}")
        continue
    error = np.abs(got.astype(np.float64) - want) / want
    worst = int(np.argmax(error))
    if not error[worst] < LIMIT:
        failures += 1
        print(f"T-EXP: {binary}: exp({x[worst]:.2f}) is off by {error[worst]:.3g} of its value (limit {LIMIT})")
    else:
        print(f"T-EXP: {binary}: 18001 values within {error[worst]:.2g} of NumPy's exp (limit {LIMIT})")
if len(binaries) > 1 and not failures:
    if any(out != outputs[0] for out in outputs[1:]):
        failures += 1
        print("T-EXP: the binaries do not write the same bits")
    else:
        print(f"T-EXP: the {len(binaries)} binaries write the same bits")
if bits and not failures:
    for binary, out in zip(binaries, outputs):
        if hashlib.sha256(out).hexdigest() != bits:
            failures += 1
            print(f"T-EXP: {binary}: not the bits of the x86 engine (sha256 {hashlib.sha256(out).hexdigest()})")
    if not failures:
        print("T-EXP: the bits of the x86 engine as recorded")
elif os.environ.get("EXP_BITS") and not failures:
    print("EXPBITS", hashlib.sha256(outputs[0]).hexdigest())
sys.exit(1 if failures else 0)
