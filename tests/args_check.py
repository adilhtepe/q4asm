#!/usr/bin/env python3
"""T-ARGS: the command line: what is refused, how, and what must still run.

Refused with the whole usage text on standard error and exit status 1, never with a
signal (an option that is the last word of the line has nothing after it to read):
a line that names no command or one that does not exist, an option without its value or
without a command after it, an option given twice, a value that is not what the option
takes (no number, a number with something behind it, one outside the limits), and every
command without its arguments or with one too few.
Refused with a message of their own and exit status 1: a count of threads outside 1 to
48, a port of `serve` that is not a number from 1 to 65535 (before a file is opened), a
ninth adapter, and every command with its arguments and a model file that does not
exist, which shows that the engine knows the command.
The usage text names the commands and the options of docs/usage.md, no more and no
fewer: it is compared with the two lists below, which are written from that page by hand
(the page itself is not read).
Lines that are complete must run their command (`test-exp`: exit status 0 and the size
of its output), with the options in the order of docs/usage.md and in others; `env`
prints its seven lines.  What an option does is not checked here, but for `-t` and `-b`
behind other options, whose limits still hold there.  No model needed.

Usage: args_check.py <q4asm>
"""
import os
import glob
import re
import subprocess
import sys
import tempfile

if len(sys.argv) != 2:
    sys.exit(__doc__)
BINARY = sys.argv[1]
FLAGS = ["-l", "-P", "-G"]                                          # options without a value
VALUED = [["-t", "2"], ["-b", "2"], ["-s", "0"], ["-q", "6"], ["-k", "f"], ["-K", "9"],
          ["-M", "f"], ["-F", "f"], ["-L", "d"], ["--lora", "f"]]    # in the order of docs/usage.md
SCALED = ["--lora-scaled", "f", "1.5"]
# The options and the commands that docs/usage.md documents.  A command: the words
# between it and the model files; None: it takes no model.
OPTIONS = ["-t", "-b", "-s", "-q", "-l", "-k", "-K", "-M", "-F", "-L", "-G", "-P", "--lora",
           "--lora-scaled"]
COMMANDS = {
    "env": None, "serve": ["8197"], "tokenize": ["text"], "gen2": ["1", "a", "b"],
    "gen2s": ["1", "a", "b"], "gen": ["1", "text"], "fwd": ["-", "1,2"],
    "fwd-route": ["-", "1,2", "experts"], "render": ["request"], "toolcall": ["request", "text"],
    "bench-mv": ["tensor", "1"], "list": [], "dequant": ["tensor", "256"],
    "test-linear": ["tensor"], "test-exp": None, "test-math": None,
    "test-linear-at": ["tensor", "0", "1"], "test-lookup": ["tensor", "0"],
}
E_THREADS = b"q4asm: thread count must be 1 to 48\n"
E_PORT = b"q4asm: the port of serve must be a number from 1 to 65535\n"
E_ADAPTERS = b"q4asm: at most eight LoRA adapters may be loaded\n"
E_MODEL = b"q4asm: cannot open or map the model file\n"
E_FILE = b"q4asm: cannot open or map the file\n"
EXP = ["test-exp"]
EXP_BYTES = 18001 * 4

failures = 0
total = 0


def run(line):
    return subprocess.run([BINARY, *line], capture_output=True, timeout=120)


def fail(line, got, what):
    global failures
    failures += 1
    print(f"T-ARGS: q4asm {' '.join(line)}: status {got.returncode}, {len(got.stdout)} bytes, "
          f"stderr {got.stderr[:60]!r}; expected {what}")


# The usage text: what a line without words prints.
USAGE = run([]).stderr
total += 1
if (not USAGE.startswith(b"usage: q4asm")
        or not USAGE.endswith(b"       q4asm test-math <file of f32>\n")):
    failures += 1
    print(f"T-ARGS: the usage text begins {USAGE[:40]!r} and ends {USAGE[-40:]!r}")
total += 1
named = sorted(c.decode() for c in re.findall(rb"^ +q4asm ([a-z][a-z0-9-]*)", USAGE, re.M))
if named != sorted(COMMANDS):
    failures += 1
    print("T-ARGS: the usage text and the list of this script differ in the commands:",
          " ".join(sorted(set(named) ^ set(COMMANDS))) or "one is named twice")
total += 1
named = sorted(o.decode() for o in re.findall(rb"\[(--?[A-Za-z][A-Za-z-]*)", USAGE))
if named != sorted(OPTIONS):
    failures += 1
    print("T-ARGS: the usage text and the list of this script differ in the options:",
          " ".join(sorted(set(named) ^ set(OPTIONS))) or "one is named twice")
if sorted(OPTIONS) != sorted(FLAGS + [option[0] for option in VALUED] + SCALED[:1]):
    sys.exit("T-ARGS: the lists of this script name different options")

# Lines that end with the usage text.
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
# A value that is not what the option takes.
for option, values in [("-t", ["x", "2x", "", "-1", "4294967296"]),
                       ("-b", ["0", "129", "x", "2x", "", "18446744073709551617"]),
                       ("-s", ["x", "1x", "", "autox", "gains", "codex", "cod", "hermesx", "herme"]),
                       ("-q", ["7", "3", "x", "6x", ""]),
                       ("-K", ["x", "9x", "", "2147484"])]:
    usage += [[option, value] + EXP for value in values]
usage += [SCALED[:2] + [value] + EXP for value in ["x", "1.5x", "", "nan", "1e999", "-1e999"]]
# An option twice; one that the engine puts in front itself (-t) twice behind another.
usage += [[flag, flag] + EXP for flag in FLAGS]
usage += [option + option + EXP for option in VALUED[:9]]
usage += [["-t", "2", "-b", "2", "-t", "2"] + EXP, ["-b", "2", "-t", "2", "-t", "2"] + EXP,
          ["-l", "-b", "2", "-G", "-l"] + EXP, ["-s", "auto", "-P", "-s", "gain"] + EXP]
# The limits of a value hold wherever the option stands; a word that begins like an option.
usage += [["-G", "-b", "129"] + EXP, ["-P", "-q", "7"] + EXP, ["-l", "-t", "2x"] + EXP,
          ["-tx", "2"] + EXP, ["-lP"] + EXP, ["--lorax", "f"] + EXP, ["-"] + EXP, ["--"] + EXP]
# Every command alone and with one word too few.
for command, words in COMMANDS.items():
    if command in ("env", "test-exp"):
        continue
    usage.append([command])
    if words:
        usage.append([command] + words)                 # no model file
        usage.append([command] + words[:-1] + ["m"])    # a word too few before it
for line in usage:
    got = run(line)
    total += 1
    if got.returncode != 1 or got.stderr != USAGE or got.stdout:
        fail(line, got, "the usage text and status 1")

# Lines that end with a message of their own.
with tempfile.TemporaryDirectory() as empty:
    missing = empty + "/missing.gguf"
    messages = [(["-t", "0"] + EXP, E_THREADS), (["-t", "49"] + EXP, E_THREADS),
                (["-b", "2", "-t", "0"] + EXP, E_THREADS), (["-l", "-G", "-t", "49"] + EXP, E_THREADS),
                (["--lora", "f"] * 9 + EXP, E_ADAPTERS),
                (["--lora", "f"] * 4 + ["-l"] + SCALED * 5 + EXP, E_ADAPTERS)]
    for port in ["0", "65536", "x", "80x", "", "-1", "8197.5", "18446744073709551617"]:
        messages.append((["serve", port, missing], E_PORT))
    for port in ["1", "65535"]:
        messages.append((["serve", port, missing], E_MODEL))
    for command, words in COMMANDS.items():
        if command == "fwd-route":      # its file of experts is opened first
            messages.append(([command] + words[:-1] + [missing, missing], E_FILE))
        elif words is not None:
            messages.append(([command] + words + [missing], E_MODEL))
    messages += [(["test-math", missing], E_FILE),
                 (["-G", "-b", "2", "-t", "2", "list", missing], E_MODEL)]
    for line, message in messages:
        got = run(line)
        total += 1
        if got.returncode != 1 or got.stderr != message or got.stdout:
            fail(line, got, f"{message!r} and status 1")

# Complete lines: the options are read and the command runs.  Every option also stands
# directly before the command, where it has the fewest words after it that it may ask for.
complete = [EXP, FLAGS + EXP, ["-t", "2", "-b", "2", "-l", "-P", "-G"] + EXP]
complete += [[flag] + EXP for flag in FLAGS]
complete += [option + EXP for option in VALUED] + [SCALED + EXP]
# The ends of the limits, and the kinds of -s.
complete += [[option, value] + EXP for option, value in
             [("-t", "1"), ("-t", "48"), ("-b", "1"), ("-b", "128"), ("-b", "0128"), ("-q", "4"),
              ("-q", "6"), ("-K", "0"), ("-K", "2147483"), ("-s", "1"), ("-s", "4"), ("-s", "9"),
              ("-s", "auto"), ("-s", "gain"), ("-s", "code"), ("-s", "hermes")]]
# Other orders: all options from the last to the first, every option before the one that
# docs/usage.md lists above it, the adapters among the others, and as many adapters as fit.
groups = VALUED[:9] + [[flag] for flag in FLAGS]
everything = groups + [VALUED[9], SCALED]
complete.append([word for group in reversed(everything) for word in group] + EXP)
complete.append([word for group in everything[1::2] + everything[0::2] for word in group] + EXP)
complete += [later + earlier + EXP for earlier, later in zip(everything, everything[1:])]
complete += [["-b", "2", "-t", "2"] + EXP, ["-G", "-t", "2", "-l"] + EXP,
             VALUED[9] + ["-l"] + SCALED + ["-t", "2"] + VALUED[9] + ["-b", "2"] + EXP,
             ["--lora", "f"] * 8 + EXP, SCALED * 4 + ["-P"] + ["--lora", "f"] * 4 + EXP]
for line in complete:
    got = run(line)
    total += 1
    if got.returncode != 0 or len(got.stdout) != EXP_BYTES:
        fail(line, got, f"status 0 and {EXP_BYTES} bytes")

# env: the seven lines, and a count of threads that -t takes.
got = run(["env"])
total += 1
labels = [line.split(b":")[0] for line in got.stdout.splitlines()]
threads = re.search(rb"^threads: +(\d+)$", got.stdout, re.M)
if (got.returncode != 0 or got.stderr
        or labels != [b"processor", b"kernels", b"memory", b"weights", b"nodes", b"threads", b"cpus"]
        or not threads or not 1 <= int(threads.group(1)) <= 48):
    fail(["env"], got, "status 0 and the seven lines")

# On an AMD processor with one memory node and two third-level caches (D93) the halves of the
# threads take a cache each; where the caches have unlike numbers of cpus or of cores, the
# order is one list, the second hardware threads last.  The shape is asked of the system.
allowed, caches, first = os.sched_getaffinity(0), {}, set()
for cpu in allowed:
    base = f"/sys/devices/system/cpu/cpu{cpu}"
    try:
        caches.setdefault(int(open(base + "/cache/index3/id").read()), set()).add(cpu)
        if int(re.match(r"\d+", open(base + "/topology/thread_siblings_list").read()).group()) == cpu:
            first.add(cpu)
    except OSError:
        pass
nodes = [n for n in glob.glob("/sys/devices/system/node/node[0-9]*") if open(n + "/cpulist").read().strip()]
info = open("/proc/cpuinfo").read()
halves = sorted(caches.values(), key=min)
if (b"not pinned" not in got.stdout and len(nodes) == 1 and len(halves) == 2 and "AuthenticAMD" in info
        and " topoext" in info and len(halves[0]) == len(halves[1])
        and len(halves[0] & first) == len(halves[1] & first)):
    shapes = [(allowed, halves), (allowed - {max(allowed)}, None)]
    if len(first) < len(allowed) and len(halves[0] & first) >= 4:
        cores = sorted(halves[1] & first)       # as many cpus of each cache, half the cores of one
        less = set(cores[:len(cores) // 2])
        less |= {c for c in halves[1] - first
                 if int(re.match(r"\d+", open(f"/sys/devices/system/cpu/cpu{c}/topology/thread_siblings_list")
                                 .read()).group()) in less}
        shapes.append((set(sorted(halves[0] & first)[:len(less)]) | less, None))
    for some, want in shapes:
        os.sched_setaffinity(0, some)
        got = run(["env"])
        total += 1
        order = [list(map(int, part.split())) for part in got.stdout.split(b"cpus:")[1].split(b"|")]
        if b"nodes:     1\n" not in got.stdout or (
                [set(part) for part in order] != want if want
                else len(order) != 1 or order[0] != sorted(some & first) + sorted(some - first)):
            fail(["env"], got, f"one node and the cpus {want or 'in one list, cores first'}")
    os.sched_setaffinity(0, allowed)
else:
    print("T-ARGS: threads on two third-level caches: not a machine that shows it, not tested")

print(f"T-ARGS: {total - failures}/{total} command lines handled as expected")
sys.exit(1 if failures else 0)
