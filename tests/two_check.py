#!/usr/bin/env python3
"""T-TWO: two sequences in one pass give what each gives alone.

    two_check.py <q4asm> <split 1> <split 2>

For pairs of prompts: `gen2` (the prompts and then the generation in passes for both
sequences) and `gen2s` (a pass for each sequence in turn) must print the same ids and the
same checksums of both states, and the ids must be those of `-s 0 gen` for each prompt.
"""
import subprocess
import sys

exe, files = sys.argv[1], sys.argv[2:4]
PAIRS = [
    (60, "The history of the Roman aqueducts begins in the fourth century BC, when the city",
     'def fibonacci(n):\n    """Return the n-th Fibonacci number."""\n    if n < 2:'),
    (40, "x", "Bir varmış bir yokmuş, evvel zaman içinde kalbur saman içinde, develer tellal iken"),
    (24, " ".join("Item %d: the shelf in aisle %d carries %d boxes." % (i, 2 * i + 3, 5 * i % 17) for i in range(40)),
     "Q: What is the capital of France?\nA:"),
]
failed = 0


def run(*args):
    return subprocess.run([exe] + list(args) + files, capture_output=True, text=True).stdout.split("\n")


for n, a, b in PAIRS:
    two = run("gen2", str(n), a, b)
    solo = run("gen2s", str(n), a, b)
    ga = run("-s", "0", "gen", str(n), a)[0].split()
    gb = run("-s", "0", "gen", str(n), b)[0].split()
    ok = (len(two) >= 4 and two[:4] == solo[:4] and two[0].split()[1:] == ga and two[1].split()[1:] == gb
          and len(ga) == n and "state" in two[2] and "state" in two[3])
    print(("PASS " if ok else "FAIL ") + "two sequences, %d tokens each after prompts of %d and %d characters : %s"
          % (n, len(a), len(b), " ".join(two[2:4])), flush=True)
    failed += not ok
print("T-TWO: %d failed" % failed)
sys.exit(1 if failed else 0)
