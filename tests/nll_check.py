#!/usr/bin/env python3
"""Perplexity of a token list under q4asm and under llama.cpp.

    nll_check.py <q4asm logits dump (fwd with -l)> <ids file> <ref argmax output> [<ref argmax output> ..]

Prints, per range of positions, the mean negative log-likelihood of the next token and the
perplexity for q4asm and for each llama.cpp run (tests/ref.cpp, mode argmax), and how often
the most likely token is the same.
"""
import math
import struct
import sys

import numpy as np

dump, ids_file, refs = sys.argv[1], sys.argv[2], sys.argv[3:]
ids = [int(x) for x in open(ids_file).read().replace(",", " ").split()]

mine_nll, mine_top = {}, {}
with open(dump, "rb") as f:
    while True:
        h = f.read(40)
        if len(h) < 40:
            break
        il, half, pos, n = struct.unpack("<iiii", h[24:])
        l = np.frombuffer(f.read(4 * n), dtype="<f4").astype(np.float64)
        if pos + 1 < len(ids):
            m = l.max()
            mine_nll[pos] = math.log(np.exp(l - m).sum()) + m - l[ids[pos + 1]]
        mine_top[pos] = int(l.argmax())

runs = []
for path in refs:
    nll, top = {}, {}
    for line in open(path):
        p = line.split()
        if len(p) >= 7 and p[0] == "pos" and p[5] == "nll":
            pos = int(p[1].rstrip(":"))
            top[pos] = int(p[3])
            nll[pos] = float(p[6])
    runs.append((path, nll, top))

n = min([len(mine_top)] + [len(t) for _, _, t in runs]) - 1
if n < 100:
    raise SystemExit("too few positions to compare: %d" % n)
edges = [0, min(1000, n), min(2051, n), n]
for a, b in zip(edges, edges[1:]):
    if b <= a:
        continue
    span = range(a, b)
    mean = sum(mine_nll[i] for i in span) / len(span)
    print("positions %d-%d" % (a, b))
    print("  q4asm                         nll %.4f  perplexity %.3f" % (mean, math.exp(mean)))
    for path, nll, top in runs:
        mean = sum(nll[i] for i in span) / len(span)
        same = sum(mine_top[i] == top[i] for i in span)
        print("  %-28s  nll %.4f  perplexity %.3f  same top token as q4asm %d of %d" % (
            path.split("/")[-1], mean, math.exp(mean), same, len(span)))
    if len(runs) >= 2:
        same = sum(runs[0][2][i] == runs[1][2][i] for i in span)
        print("  the two llama.cpp runs agree on the top token at %d of %d" % (same, len(span)))
