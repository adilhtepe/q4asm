"""T-HC: the hyper-connection mix (hc_mix in src/model.s) against NumPy, no model needed.

hc_mix normalizes the four streams, quantizes the result in the same pass and multiplies it
with the down matrix without going through mv_act, so no other check without a model runs
it; the order in which the kernel of the machine reads the activation has to be right in
hc_mix itself (hc_order in src/zzhook.s).  The check links the objects of the engine with
tests/hc_driver.s, writes a small model file with a norm, a down and an up matrix (Q8_0),
and compares, for one token and for three, with every level of kernels the processor has:

- li (the down product, scaled and through silu), inj and xm with a calculation in NumPy;
- the bytes of the levels with each other.

usage: hc_check.py <directory of the objects> <q4asm>
"""
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from isa_check import Q8_0, activation, clean, decode, gguf, levels, quantized, random_blocks

D, HCD, N_LI = 2048, 8192, 256
FIELDS = ("O_R", "O_li", "O_inj", "O_xm", "WS_SIZE")


def sh(*command):
    subprocess.run([str(c) for c in command], check=True)


def build(objects, tmp, tokens):
    names = subprocess.run(["nm", objects / "model.o"], check=True, capture_output=True, text=True).stdout
    sizes = {n: re.search(rf"^([0-9a-f]+) a {n}$", names, re.M).group(1) for n in FIELDS}
    sh("as", "--64", "-I", "src", *(w for n, v in sizes.items() for w in ("--defsym", f"{n}=0x{v}")),
       "--defsym", f"HC_BT={tokens}", "-o", tmp / "driver.o", "tests/hc_driver.s")
    sh("objcopy", "--globalize-symbol=hc_mix", "--globalize-symbol=bt", objects / "model.o", tmp / "model.o")
    sh("objcopy", "--redefine-sym", "linear_at=hc_test", objects / "main.o", tmp / "main.o")
    rest = [o for o in sorted(objects.glob("*.o")) if o.name not in ("model.o", "main.o")]
    binary = tmp / f"hc{tokens}"
    sh("ld", "-static", "-e", "env_start", "-o", binary, tmp / "main.o", tmp / "model.o", *rest, tmp / "driver.o")
    return binary


def matrix(raw, rows, n_in):
    q, factor, offset = decode(Q8_0, raw)
    return (q * factor + offset).reshape(rows, n_in)


def expected(gain, down, up, token):
    x = np.roll(activation(HCD), -37 * token).astype(np.float64).reshape(4, D)
    xn = (x / np.sqrt((x * x).mean(axis=1, keepdims=True) + 1e-6)).reshape(-1) * gain
    li = down @ quantized(xn.astype(np.float32), 32) / 4
    inj = li[N_LI:N_LI + 4]
    li = li[:N_LI] / (1 + np.exp(-li[:N_LI]))
    gate = 1 / (1 + np.exp(-(up @ quantized(li.astype(np.float32), 32))))
    return li, inj, (xn * gate).reshape(4, D).sum(axis=0) / 4


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    objects, engine = Path(sys.argv[1]), sys.argv[2]
    isa = levels(engine)
    rng = np.random.default_rng(91)
    gain = rng.uniform(0.2, 2.0, HCD).astype(np.float32)
    runs = 0
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        for tokens in (1, 3):
            binary = build(objects, tmp, tokens)
            for rows in (N_LI, N_LI + 4):               # the second: the block's inject matrix
                down = random_blocks(rng, Q8_0, rows * HCD // 32)
                down[:, 0:2] = np.float16(0.0002).tobytes()[0], np.float16(0.0002).tobytes()[1]
                up = random_blocks(rng, Q8_0, HCD * N_LI // 32)
                path = tmp / "hc.gguf"
                gguf(path, [("blk.0.norm.weight", 0, (HCD,), gain.tobytes()),
                            ("blk.0.down.weight", Q8_0, (HCD, rows), down.tobytes()),
                            ("blk.0.up.weight", Q8_0, (N_LI, HCD), up.tobytes())])
                w_down, w_up = matrix(down, rows, HCD), matrix(up, HCD, N_LI)
                first = None
                for level in isa:
                    done = subprocess.run([binary, "-t", "2", "test-linear", "blk.0.down.weight", path],
                                          capture_output=True,
                                          env={**clean(), "Q4ASM_ISA": level, "Q4ASM_TEST": "localize"})
                    what = f"T-HC: {level}, {tokens} tokens, {rows} rows"
                    if done.returncode:
                        sys.exit(f"{what}: status {done.returncode}: {done.stderr.decode()[-300:]}")
                    got = np.frombuffer(done.stdout, dtype="<f4").reshape(tokens, N_LI + 4 + D)
                    for t in range(tokens):
                        li, inj, xm = expected(gain, w_down, w_up, t)
                        parts = [("li", got[t, :N_LI], li), ("xm", got[t, N_LI + 4:], xm)]
                        if rows > N_LI:
                            parts.append(("inj", got[t, N_LI:N_LI + 4], inj))
                        for name, a, b in parts:
                            worst = np.abs(a - b).max() / np.abs(b).max()
                            if not worst < 1e-3:
                                sys.exit(f"{what}: {name} of token {t} is {worst:.2g} of its largest "
                                         "value away from NumPy")
                    if first is not None and done.stdout != first:
                        sys.exit(f"{what}: the bytes differ from those of {isa[0]}")
                    first = done.stdout
                    runs += 1
    print(f"T-HC: {runs} runs of hc_mix (1 and 3 tokens, 256 and 260 rows; {', '.join(isa)}): "
          "NumPy within 1e-3 of the largest value, the same bytes among the kernels")


if __name__ == "__main__":
    main()
