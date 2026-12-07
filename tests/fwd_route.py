#!/usr/bin/env python3
"""Write the experts llama.cpp chose (top 8 of its router probabilities, per position and
block) as i32 for `q4asm fwd-route`.

usage: fwd_route.py <reference dir> <positions> <out file>
"""
import sys

import numpy as np

ref, n_pos, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
sel = np.zeros((n_pos, 40, 8), dtype="<i4")
for il in range(40):
    p = np.fromfile(f"{ref}/ffn_moe_probs-{il}#0.bin", dtype="<f4").reshape(n_pos, 256)
    sel[:, il, :] = np.argsort(-p, axis=1, kind="stable")[:, :8]
sel.tofile(out)
