#!/usr/bin/env python3
"""Compare `q4asm dequant` with the gguf-py dequantizer, one tensor per quantization type.

Usage: dequant_check.py <q4asm> <first split> <second split>
Prints one line per tensor: type, element count, bit-identical or the largest difference.
"""
import subprocess, sys
import numpy as np
import os
if os.environ.get("GGUF_PY"):       # gguf-py of a llama.cpp tree; else an installed gguf package
    sys.path.insert(0, os.environ["GGUF_PY"])
from gguf import GGUFReader
from gguf.quants import dequantize

exe, files = sys.argv[1], sys.argv[2:]
LIMIT = 1 << 22  # elements compared per tensor
seen, bad = set(), 0
for path in files:
    for t in GGUFReader(path).tensors:
        if t.tensor_type in seen:
            continue
        seen.add(t.tensor_type)
        n = min(int(np.prod(t.shape)), LIMIT) // 256 * 256
        got = np.frombuffer(subprocess.run([exe, "dequant", t.name, str(n), *files], check=True, capture_output=True).stdout, dtype=np.float32)
        rows = n // int(t.shape[0])  # gguf-py data is row-major: [rows, ne0]
        data = t.data[:rows] if t.data.ndim == 2 else t.data.reshape(-1, t.data.shape[-1])[:rows]
        ref = dequantize(np.ascontiguousarray(data), t.tensor_type).astype(np.float32).reshape(-1)[:n]
        if got.size != n:
            print(f"{t.tensor_type.name:7} {t.name}: size {got.size}, expected {n}"); bad += 1; continue
        same = got.view(np.uint32) == ref.view(np.uint32)
        if same.all():
            print(f"{t.tensor_type.name:7} {t.name}: {n} elements bit-identical")
        else:
            d = np.abs(got - ref); bad += 1
            print(f"{t.tensor_type.name:7} {t.name}: {int((~same).sum())} of {n} differ, max abs diff {d.max():.3e}, first at {int(np.argmax(~same))}")
sys.exit(1 if bad else 0)
