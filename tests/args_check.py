#!/usr/bin/env python3
"""T-ARGS: command lines that name no command, or stop where a value should follow.

Every such line must end with the whole usage text on standard error (its first and its
last line are looked for) and exit status 1, never with a signal: an option that is the last word of the line has nothing after it to read.
Lines that are complete must still run their command (`test-exp`: exit status 0 and the
size of its output; what an option does is not checked here). No model needed.

Usage: args_check.py <q4asm>
"""
import subprocess
import sys

if len(sys.argv) != 2:
    sys.exit(__doc__)
BINARY = sys.argv[1]
FLAGS = ["-l", "-P", "-G"]                                          # options without a value
VALUED = [["-t", "2"], ["-b", "2"], ["-s", "0"], ["-q", "6"], ["-k", "f"], ["-K", "9"],
          ["-M", "f"], ["-F", "f"], ["-L", "d"], ["--lora", "f"]]    # in the order main.s reads them
SCALED = ["--lora-scaled", "f", "1.5"]

usage = [[]]
for flag in FLAGS:
    usage.append([flag])
usage += [FLAGS[:2], FLAGS, ["-t", "2", "-l"], ["-b", "2", "-P"], ["-l", "-k", "f", "-P"],
          ["-P", "-G"], ["-l", "-G"]]
for option in VALUED:
    usage.append(option[:1])            # the option alone
    usage.append(option)                # with its value and no command
usage += [SCALED[:1], SCALED[:2], SCALED, [o for option in VALUED[:9] for o in option],
          ["no-such-command"], ["-l", "no-such-command"], ["list"]]

failures = 0
for line in usage:
    run = subprocess.run([BINARY, *line], capture_output=True, timeout=120)
    if (run.returncode != 1 or not run.stderr.startswith(b"usage: q4asm")
            or not run.stderr.endswith(b"q4asm test-math <file of f32>\n")):
        failures += 1
        print(f"T-ARGS: q4asm {' '.join(line)}: status {run.returncode}, stderr {run.stderr[:60]!r}")
# Complete lines: the options are read and the command runs.  Every option also stands
# directly before the command, where it has the fewest words after it that it may ask for.
complete = [["test-exp"], FLAGS + ["test-exp"], ["-t", "2", "-b", "2", "-l", "-P", "-G", "test-exp"]]
complete += [[flag, "test-exp"] for flag in FLAGS]
complete += [option + ["test-exp"] for option in VALUED] + [SCALED + ["test-exp"]]
for line in complete:
    run = subprocess.run([BINARY, *line], capture_output=True, timeout=120)
    if run.returncode != 0 or len(run.stdout) != 18001 * 4:
        failures += 1
        print(f"T-ARGS: q4asm {' '.join(line)}: status {run.returncode}, {len(run.stdout)} bytes, stderr {run.stderr[:60]!r}")
total = len(usage) + len(complete)
print(f"T-ARGS: {total - failures}/{total} command lines handled as expected")
sys.exit(1 if failures else 0)
