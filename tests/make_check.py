#!/usr/bin/env python3
"""T-MAKE: the check targets of the Makefile against themselves.

What a target runs is written once, in the Makefile; what this check asks is that the
targets keep the promises made about them, which nothing else looks at:

- every `check*` and `need-*` target is phony;
- every `check-*` target is run by `make check`, but for those named in LEFT_OUT below
  with the reason, and those are not run by it;
- `make check` begins with check-nomodel, then need-model, need-refs and build/ref, so
  that a tree without the model, the dumps or the llama.cpp tree is told so before a
  check loads the model; and
  check-nomodel runs every check that needs neither the model nor the llama.cpp tree
  (no need-model, need-w, need-refs, `refs` or build/ref among what it depends on), and
  no other;
- every check of check-nomodel that is given the program ($(Q) among what it depends
  on or in what it runs) is also run through the macOS build's engine by check-macemu
  (T-MACEMU), with the same commands, but for those named in NOT_MACEMU; and
  check-macemu runs nothing else;
- a check can fail and tests the present program: no recipe of a check target ignores a
  failure (a leading `-`, `|| true`, .IGNORE), every one runs a script of tests/, `cmp`
  or make, and one that names $(Q) depends on it;
- every tests/*_check.py is run by a check target or named in NOT_RUN with the reason,
  and none by two targets but those named in SHARED;
- check-fwd without the reference dumps, or with one of the two only, stops with a
  message that names `make refs` before it starts the program, and starts the program
  when both are there (in a scratch directory, with a stand-in for the program: no
  model is read);
- the checksums the Makefile records for T-EXP, T-MATH and T-LINEAR are those the given
  program writes, by the commands the Makefile names for renewing them (EXP_BITS=1,
  MATH_BITS=1, LINEAR_BITS=1). The two others, of T-KFILE and T-TOKFILE, are compared
  by check-kfile and check-tokfile themselves.

Only `make -n`, `make -p` and the three checks named run; no model needed. make is run
in the C locale: what `make -p` says of a target is read here, and it says it in the
language of the shell otherwise.

Usage: make_check.py <q4asm> [<Makefile>]   (the Makefile beside tests/ otherwise; of
       another one, what check-macemu runs is still read from the Makefile of its
       directory, which is the one the make it starts reads)
"""
import os
import re
import subprocess
import sys
import tempfile

LEFT_OUT = {
    "check-ctx": "a conversation beyond the old context limit, about 25 minutes",
    "check-a64": "needs the cross tools and an emulator on an x86-64 machine",
}
NOT_MACEMU = {
    "check-hc": "links the objects of the Linux build with a driver of its own",
    "check-keep": "links the objects of the Linux build with a driver of its own",
    "check-make": "about the Makefile, not the engine",
    "check-macenv": "starts q4asm-macemu itself, beside the Linux build",
    "check-install": "the installer is for Linux with systemd",
}
NOT_RUN = {
    "nll_check.py": "T-PPL, by hand: it writes a dump of 2.6 GB",
    "dequant_check.py": "T-DEQUANT on the model's files, by hand",
    "serve_check.py": "serve_run.py of check-srv starts it",
}
SHARED = {"isa_check.py": {"check-isa", "check-isa-file"}}
NEEDS = {"need-model", "need-w", "need-refs", "refs", "build/ref"}
failures = 0


def fault(text):
    global failures
    failures += 1
    print("T-MAKE: " + text)


def make(makefile, *args, cwd=None):
    """Runs make without what a make above this process handed down, in the C locale."""
    env = {k: v for k, v in os.environ.items()
           if k not in ("MAKEFLAGS", "MFLAGS", "MAKELEVEL", "MAKEOVERRIDES", "GNUMAKEFLAGS", "LANGUAGE")}
    env["LC_ALL"] = "C"
    return subprocess.run(["make", "-f", makefile, *args], capture_output=True, text=True, env=env,
                          cwd=cwd or os.path.dirname(makefile))


def rules(makefile):
    """{target: prerequisites}, the set of phony targets and the value of MACEMU_CHECKS,
    from make's own reading (with Q=./q4asm)."""
    text = make(makefile, "-pRrq", "MODEL=", "W=", "Q=./q4asm", "no-such-target").stdout
    targets, phony, skip, last = {}, set(), False, None
    for line in text.splitlines():
        if line.startswith("# Not a target"):
            skip = True
        elif re.match(r"^[^#\t\s=:][^=:]*:(?!=)", line):
            name, _, rest = line.partition(":")
            last = None
            if not skip:
                last = name.strip()
                targets[last] = rest.lstrip(":").split("|")[0].split() + rest.partition("|")[2].split()
            skip = False
        elif line.startswith("#  Phony target") and last:
            phony.add(last)
    through = re.search(r"^MACEMU_CHECKS :?= (.*)$", text, re.M)
    return targets, phony, through.group(1).split() if through else []


def started(makefile, target, program):
    """The commands `make -n <target> Q=<program>` shows that name the program."""
    run = make(makefile, "-n", target, "MODEL=", "W=", "Q=" + program)
    if run.returncode != 0:
        fault(f"make -n {target} Q={program}: status {run.returncode}: {(run.stderr or run.stdout).strip()[-300:]}")
    return {" ".join(line.split()) for line in run.stdout.splitlines() if program in line.split()}


def recipes(makefile):
    """{target: (prerequisites, recipe lines)} as the Makefile is written, and whether it
    has an .IGNORE."""
    found, names, ignore = {}, [], False
    with open(makefile) as f:
        for line in f.read().replace("\\\n", " ").splitlines():
            if line.startswith("\t"):
                for name in names:
                    found[name][1].append(line[1:].strip())
                continue
            m = re.match(r"^([^#=\s:][^=:#]*):(?!=)([^=]*)$", line)
            if m:
                names = m.group(1).split()
                for name in names:
                    found.setdefault(name, ([], []))[0].extend(m.group(2).split())
                ignore = ignore or ".IGNORE" in names
            elif line and not line.startswith("#"):
                names = []
    return found, ignore


def closure(targets, name):
    seen, todo = set(), [name]
    while todo:
        for p in targets.get(todo.pop(), []):
            if p not in seen:
                seen.add(p)
                todo.append(p)
    return seen


def main():
    if len(sys.argv) not in (2, 3):
        sys.exit(__doc__)
    program = sys.argv[1]
    here = os.path.dirname(os.path.abspath(__file__))
    makefile = os.path.abspath(sys.argv[2] if len(sys.argv) == 3 else os.path.join(here, "..", "Makefile"))
    targets, phony, through = rules(makefile)
    if not phony:
        fault("`make -p` names no phony target: its output is not what this check reads (GNU make?)")
    checks = sorted(t for t in targets if t.startswith("check-") and t != "check-nomodel")
    for name in ("check", "check-nomodel", "check-macemu", "check-fwd"):
        if name not in targets:
            fault(f"there is no target {name}")
    if failures:
        sys.exit(1)

    # Phony, and where each check is run.
    for t in sorted(targets):
        if (t.startswith("check") or t.startswith("need-")) and t not in phony:
            fault(f"{t} is not phony: a file of that name would turn the check off")
    whole, free = closure(targets, "check"), closure(targets, "check-nomodel")
    for c in checks:
        if c not in whole and c not in LEFT_OUT:
            fault(f"`make check` does not run {c}, and it is not named as left out")
        if c in whole and c in LEFT_OUT:
            fault(f"`make check` runs {c}, which is named here as left out of it ({LEFT_OUT[c]})")
    first = ["check-nomodel", "need-model", "need-refs", "build/ref"]
    if targets["check"][:4] != first:
        fault(f"`make check` does not begin with {', '.join(first)}: " + " ".join(targets["check"][:4]))

    # That a check can fail, runs something, and runs the present program.
    written, ignore = recipes(makefile)
    if ignore:
        fault(".IGNORE: the failures of a target it names do not count")
    by = {}
    for c in checks:
        needs, lines = written.get(c, ([], []))
        for line in lines:
            if re.match(r"^[@+]*-", line) or re.search(r"\|\|\s*(true|:|exit 0)\b|;\s*true\s*$", line):
                fault(f"{c} ignores a failure: {line}")
            for script in re.findall(r"\btests/(\w+\.py)", line):
                by.setdefault(script, set()).add(c)
        if not any(re.search(r"\btests/\w+\.py\b|\bcmp \S|\$\(MAKE\)", line) for line in lines):
            fault(f"{c} runs no script of tests/, no cmp and no make: it checks nothing")
        if any("$(Q)" in line for line in lines) and "$(Q)" not in needs:
            fault(f"{c} runs $(Q) and does not depend on it: it would run whatever program lies there")
    for script in sorted(f for f in os.listdir(here) if f.endswith("_check.py")):
        if script not in by and script not in NOT_RUN:
            fault(f"no check target runs tests/{script}, and it is not named as left out")
        if script in by and script in NOT_RUN:
            fault(f"{', '.join(sorted(by[script]))} runs tests/{script}, which is named here as left out "
                  f"({NOT_RUN[script]})")
        users = by.get(script, set()) - {"check-a64"}
        if len(users) > 1 and users != SHARED.get(script):
            fault(f"tests/{script} is run by {', '.join(sorted(users))}: one of them runs another's script")
    for c in checks:
        needs = NEEDS & (closure(targets, c) | {c})
        if c in free and needs:
            fault(f"check-nomodel runs {c}, which depends on {', '.join(sorted(needs))}")
        if c not in free and not needs and c not in LEFT_OUT:
            fault(f"{c} needs no model and no llama.cpp tree, and check-nomodel does not run it")

    # Which checks without a model are given the program, and that check-macemu runs
    # just those through the macOS build's engine: the commands they show with
    # Q=./q4asm-macemu, and no command with the Linux build.
    linux, wanted = set(), set()
    for c in sorted(free & set(checks)):
        lines = started(makefile, c, "./q4asm")
        linux |= lines
        given = "./q4asm" in targets[c] or bool(lines)
        if given and c not in through and c not in NOT_MACEMU:
            fault(f"{c} is given the program and check-macemu does not run it (MACEMU_CHECKS), "
                  "and it is not named as left out of it")
        if c in through and not given:
            fault(f"check-macemu runs {c}, which is not given the program: there is nothing to run through it")
        if c in through and c in NOT_MACEMU:
            fault(f"check-macemu runs {c}, which is named here as left out of it ({NOT_MACEMU[c]})")
        if c in through:
            wanted |= started(makefile, c, "./q4asm-macemu")
    for c in sorted(set(through) - free):
        fault(f"check-macemu runs {c}, which check-nomodel does not run with the Linux build")
    for line in sorted(started(makefile, "check-macemu", "./q4asm")):
        fault(f"check-macemu starts the Linux build: {line}")
    macemu = started(makefile, "check-macemu", "./q4asm-macemu")
    for line in sorted(wanted - macemu):
        fault(f"check-macemu does not run: {line}")
    for line in sorted(macemu - wanted):
        fault(f"check-macemu runs what no check of MACEMU_CHECKS shows with Q=./q4asm-macemu: {line}")
    # Both run in one `make check-nomodel`, with -j at the same time: no scratch path of
    # build/ may be given to both.
    def scratch(lines):
        return {word for line in lines for word in line.split() if word.startswith("build/")}
    for word in sorted(scratch(linux) & scratch(macemu)):
        fault(f"{word} is given to a check of the Linux build and to one through q4asm-macemu: "
              "the two would write the same files")

    # check-fwd and the dumps, in a directory that has neither sources nor dumps.
    with tempfile.TemporaryDirectory() as tmp:
        with open(os.path.join(tmp, "stand-in"), "w") as f:
            f.write("#!/bin/sh\ntouch started\n")
        os.chmod(os.path.join(tmp, "stand-in"), 0o755)
        args = ("check-fwd", "Q=./stand-in", "MODEL=none", "W=")
        run = make(makefile, *args, cwd=tmp)
        if run.returncode == 0 or "make refs" not in run.stdout + run.stderr:
            fault("check-fwd without the reference dumps does not stop with a message that names `make refs`: "
                  + (run.stdout + run.stderr).strip()[-200:])
        for d in ("ref1", "ref5"):
            os.makedirs(os.path.join(tmp, "build", d))
        for there in ("ref1", "ref5"):              # one of the two dumps only
            dump = os.path.join(tmp, "build", there, "logits.bin")
            open(dump, "w").close()
            run = make(makefile, *args, cwd=tmp)
            if run.returncode == 0 or "make refs" not in run.stdout + run.stderr:
                fault(f"check-fwd with the dump of build/{there} alone does not stop with a message that "
                      "names `make refs`")
            os.remove(dump)
        if os.path.exists(os.path.join(tmp, "started")):
            fault("check-fwd without both reference dumps starts the program before it stops")
        else:
            for d in ("ref1", "ref5"):
                open(os.path.join(tmp, "build", d, "logits.bin"), "w").close()
            make(makefile, *args, cwd=tmp)          # fails later: there is nothing to compare
            if not os.path.exists(os.path.join(tmp, "started")):
                fault("check-fwd does not start the program when the reference dumps are there")

    # The recorded checksums that no target of `make check` compares otherwise.
    with open(makefile) as f:
        recorded = dict(re.findall(r"^A64_(\w+)_BITS := ([0-9a-f]{64})$", f.read(), re.M))
    for name in ("EXP", "MATH", "LINEAR"):
        script = os.path.join(here, name.lower() + "_check.py")
        run = subprocess.run([sys.executable, script, program], capture_output=True, text=True,
                             env={**os.environ, name + "_BITS": "1"})
        found = re.findall(rf"^{name}BITS ([0-9a-f]{{64}})$", run.stdout, re.M)
        if run.returncode != 0 or len(found) != 1:
            fault(f"{name}_BITS=1 {os.path.basename(script)} {program}: status {run.returncode}, no checksum printed: "
                  + (run.stdout + run.stderr).strip()[-200:])
        elif found[0] != recorded.get(name):
            fault(f"T-{name}: {program} writes the checksum {found[0]}; the Makefile records {recorded.get(name)} "
                  f"(A64_{name}_BITS; its comment says how it is renewed)")
    if failures:
        sys.exit(1)
    print(f"T-MAKE: {len(checks)} check targets: all phony, all in `make check` but {', '.join(sorted(LEFT_OUT))}; "
          f"the {len(free & set(checks))} that need no model in check-nomodel, the {len(through)} of them that are "
          f"given the program through q4asm-macemu too but {', '.join(sorted(NOT_MACEMU))} ({len(macemu)} commands); "
          f"check-fwd stops without both dumps; the checksums of T-EXP, T-MATH and T-LINEAR as recorded")


if __name__ == "__main__":
    main()
