#!/usr/bin/env python3
"""T-MACENV: the macOS build finds the memory of the machine.

`q4asm env` prints what the program found when it started. The Linux build asks `sysinfo`
for the memory. In the macOS build that call goes to the layer (`os_sysinfo` in
src/macos.s), which asks the system for `hw.memsize` (the `sysctl` system call); in
`q4asm-macemu` tests/darwin_emu.s, the stand-in for the macOS kernel, answers that with
8 GiB, the memory of the MacBook the build is for, so that the program chooses under the
stand-in what it chooses there. So the Linux build must print the machine's physical
memory as the C library tells it (`sysconf`: pages by their size), and the macOS build
through the stand-in 8192 MiB. A macOS build that does not ask prints "not known" and
fails here.

What this cannot show: what the kernel of a Mac answers. The stand-in is written from the
sources of that kernel (xnu-4903.270.47, bsd/kern/kern_newsysctl.c and kern_mib.c); that
the kernel behaves as they read takes a run on the Mac. No model needed.

Usage: macenv_check.py <q4asm> <q4asm-macemu>
"""
import os
import re
import subprocess
import sys

if len(sys.argv) != 3:
    sys.exit(__doc__)
expected = [os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") >> 20, 8192]
clean = {k: v for k, v in os.environ.items() if not k.startswith("Q4ASM_")}
failures = 0
lines = []
for binary, wanted in zip(sys.argv[1:], expected):
    run = subprocess.run([binary, "env"], capture_output=True, env=clean, timeout=120)
    report = run.stdout.decode(errors="replace").splitlines()
    memory = [line for line in report if line.startswith("memory:")]
    if run.returncode != 0 or run.stderr or len(memory) != 1:
        failures += 1
        print(f"T-MACENV: {binary} env: status {run.returncode}, {len(memory)} lines of memory, "
              f"stderr {run.stderr[:120]!r}")
        lines.append(None)
        continue
    lines.append(memory[0])
    found = re.fullmatch(r"memory:\s+(\d+) MiB", memory[0])
    if not found or int(found.group(1)) != wanted:
        failures += 1
        print(f"T-MACENV: {binary} env: {memory[0]!r}, expected {wanted} MiB")
if failures:
    print(f"T-MACENV: {failures} failures")
    sys.exit(1)
print(f"T-MACENV: the Linux build prints {lines[0]!r}, the memory of this machine; "
      f"the macOS build through the stand-in {lines[1]!r}, the stand-in's answer")
