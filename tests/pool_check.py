#!/usr/bin/env python3
"""T-POOL: the thread pool of the AArch64 port against itself.

`q4asm -t N test-pool` (a64/pooltest.s) runs 300 row jobs, 200 jobs of every thread,
pool_pair and part_range, and stops with a message when a row was not computed exactly
once, a thread did not run a job exactly once, a call was lost or two shares do not follow
one another. This script runs it with 1, 2, 3, 4, 8 and 64 threads and also asks that the
work was shared: with two threads or more, more than one thread computed chunks, and
where the machine has a processor for every thread, every thread did. A pool whose
workers never take part computes every row too, and would pass without that.

On an ARM processor this is the check of the pool's memory ordering, as far as running it
can be one; an emulator on an x86 processor keeps the order of that processor.

Usage: pool_check.py <q4asm of the port> [repeats, default 1]
"""
import os
import subprocess
import sys

if len(sys.argv) < 2:
    sys.exit(__doc__)
binary, repeats = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 1
failures = runs = 0
for _ in range(repeats):
    for threads in (1, 2, 3, 4, 8, 64):
        runs += 1
        try:
            run = subprocess.run([binary, "-t", str(threads), "test-pool"], capture_output=True, timeout=600)
        except subprocess.TimeoutExpired:
            failures += 1
            print(f"T-POOL: -t {threads}: no end after 600 s")
            continue
        lines = run.stdout.decode(errors="replace").splitlines()
        if run.returncode != 0 or len(lines) != 2 or not lines[0].endswith(": ok") or not lines[1].startswith("chunks:"):
            failures += 1
            print(f"T-POOL: -t {threads}: status {run.returncode}, {run.stdout[:120]!r} {run.stderr[:120]!r}")
            continue
        chunks = [int(c) for c in lines[1].split()[1:]]
        at_work = sum(1 for c in chunks if c)
        if len(chunks) != threads or (threads >= 2 and at_work < 2) or (threads <= (os.cpu_count() or 1) and at_work != threads):
            failures += 1
            print(f"T-POOL: -t {threads}: {at_work} of {threads} threads computed chunks: {chunks}")
print(f"T-POOL: {runs - failures}/{runs} runs: every row once, every thread once a job, the work shared")
sys.exit(1 if failures else 0)
