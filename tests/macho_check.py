#!/usr/bin/env python3
"""T-MACHO: q4asm-macos is a Mach-O file that the loader of macOS 10.14.6 accepts.

tools/elf2macho.py writes the file; this check reads it with another program,
`llvm-objdump --macho --private-headers`, and asks for what the kernel's loader asks of
a static executable (xnu-4903.270.47, bsd/kern/mach_loader.c; docs/machines/mbp2019.md):

- the header of a 64-bit x86-64 executable, with as many load commands as it names, and
  no flag but NOUNDEFS: with PIE the loader slides the file by a random distance
  (parse_machfile), which a program linked for fixed addresses does not survive, and
  DYLDLINK and the others are of files for the dynamic linker;
- a page zero: a segment at address 0 of at least a page, without bytes in the file,
  that cannot be read, written or executed;
- exactly one segment that maps the start of the file, readable and executable, which
  holds the header and the load commands;
- every segment page-aligned (4,096 bytes) in memory and in the file, inside the file,
  no two sharing memory, none with a right at the start that its maximum does not hold;
- one LC_UNIXTHREAD of the x86-64 thread state whose rip, the entry point, lies in the
  bytes of a segment other than the one of the header that is readable and executable
  at the start (what the loader asks) and at most;
- no LC_MAIN, no dynamic linker and no library: the kernel starts the program itself;
- a minimum system version of 10.14 or below.

With the ELF file the Mach-O file was made from (`build/mac/q4asm.elf`) it also asks,
through `nm` and `readelf -lW`, that the entry point is env_start, and that every
loadable segment of the ELF file but the one of its headers is in the Mach-O file at
the same address with the same protection (at the start and at most) and the same
bytes, with zeros behind them up to the end of the page where the segment is larger in
memory than in the file.

Where llvm-objdump is not installed the check says so and fails; the newest
llvm-objdump-<version> of PATH stands in for it, and LLVM_OBJDUMP names any other. No
model needed. What the check cannot show is that the kernel of the MacBook does what its sources say: that is T-MAC.

Usage: macho_check.py <q4asm-macos> [<the ELF file it was made from>]
"""
import os
import re
import shutil
import subprocess
import sys

PAGE = 4096
faults = []


def fault(text):
    faults.append(text)
    print("T-MACHO: " + text)


def output(command):
    """What a tool prints, in the C locale: its words are read here."""
    env = {**{k: v for k, v in os.environ.items() if k != "LANGUAGE"}, "LC_ALL": "C"}
    run = subprocess.run(command, capture_output=True, text=True, env=env)
    if run.returncode != 0:
        print(f"T-MACHO: {' '.join(command)}: status {run.returncode}: {run.stderr.strip()[:200]}")
        sys.exit(1)
    return run.stdout


def headers(text):
    """The values of the header line and the load commands: a dict of the fields of each,
    with the lines of the command as 'text'."""
    lines = text.splitlines()
    header, commands = {}, []
    for i, line in enumerate(lines):
        if line.split()[:2] == ["magic", "cputype"]:
            header = dict(zip(line.split(), lines[i + 1].split()))
        elif line.startswith("Load command"):
            commands.append({"text": ""})
        elif line.startswith("Section"):
            commands.append({"text": "", "cmd": "(section)"})     # its fields are not the segment's
        elif commands:
            part = line.split(None, 1)
            if len(part) == 2:
                commands[-1].setdefault(part[0], part[1].strip())
            commands[-1]["text"] += line + "\n"
    return header, [c for c in commands if c.get("cmd") != "(section)"]


def flags_of(text):
    """The flags of the header: the words behind the seven other values of its line
    (llvm-objdump writes 0x00000000 where there is none)."""
    lines = text.splitlines()
    for i, line in enumerate(lines[:-1]):
        if line.split()[:2] == ["magic", "cputype"]:
            return [word for word in lines[i + 1].split()[7:] if not re.fullmatch("0x0+", word)]
    return []


def number(command, field):
    try:
        return int(command[field], 0)
    except (KeyError, ValueError):
        fault(f"{command.get('segname', command.get('cmd'))}: no number in the field {field}")
        return 0


def installed():
    """llvm-objdump, or where only a versioned one is in PATH (Ubuntu: llvm-objdump-21) the newest."""
    if shutil.which("llvm-objdump"):
        return "llvm-objdump"
    found = {int(m.group(1)) for d in os.get_exec_path() if os.path.isdir(d)
             for m in (re.fullmatch(r"llvm-objdump-(\d+)", name) for name in os.listdir(d)) if m}
    return f"llvm-objdump-{max(found)}" if found else "llvm-objdump"


def main():
    if len(sys.argv) not in (2, 3):
        sys.exit(__doc__)
    path = sys.argv[1]
    objdump = os.environ.get("LLVM_OBJDUMP") or installed()
    if not shutil.which(objdump):
        print(f"T-MACHO: {objdump} is not installed (it comes with LLVM; LLVM_OBJDUMP names it where it is called "
              "otherwise): the check cannot run")
        sys.exit(1)
    if not os.path.exists(path):
        print(f"T-MACHO: there is no file {path} (make q4asm-macos)")
        sys.exit(1)
    text = output([objdump, "--macho", "--private-headers", path])
    header, commands = headers(text)
    size = os.path.getsize(path)

    # The header.
    for field, want in (("magic", "MH_MAGIC_64"), ("cputype", "X86_64"), ("filetype", "EXECUTE")):
        if header.get(field) != want:
            fault(f"the header's {field} is {header.get(field)}, not {want}")
    if str(len(commands)) != header.get("ncmds"):
        fault(f"the header names {header.get('ncmds')} load commands, the file shows {len(commands)}")
    other = [flag for flag in flags_of(text) if flag != "NOUNDEFS"]
    if other:
        fault(f"the header has the flags {' '.join(other)} beside NOUNDEFS: PIE makes the loader slide a program "
              "that is linked for fixed addresses, the others are of files for the dynamic linker")

    # The segments.
    segments = []
    for c in commands:
        if c.get("cmd") != "LC_SEGMENT_64":
            continue
        s = {k: number(c, k) for k in ("vmaddr", "vmsize", "fileoff", "filesize")}
        s.update(name=c.get("segname", "?"), init=c.get("initprot", "?"), max=c.get("maxprot", "?"))
        segments.append(s)
        for field in ("vmaddr", "vmsize", "fileoff", "filesize"):
            if s[field] % PAGE:
                fault(f"{s['name']}: {field} {s[field]:#x} is not a multiple of a page")
        if s["filesize"] > s["vmsize"]:
            fault(f"{s['name']}: more bytes in the file than in memory")
        if s["fileoff"] + s["filesize"] > size:
            fault(f"{s['name']}: its bytes end at {s['fileoff'] + s['filesize']}, the file at {size}")
        if len(s["init"]) != 3 or len(s["max"]) != 3 or any(a != "-" and a != b for a, b in zip(s["init"], s["max"])):
            fault(f"{s['name']}: {s['init']} at the start, but at most {s['max']}")
    ordered = sorted(segments, key=lambda s: s["vmaddr"])
    for a, b in zip(ordered, ordered[1:]):
        if a["vmaddr"] + a["vmsize"] > b["vmaddr"]:
            fault(f"{a['name']} and {b['name']} share memory")

    zero = [s for s in segments if s["vmaddr"] == 0]
    if len(zero) != 1:
        fault(f"{len(zero)} segments at address 0: no page zero, or two")
    elif zero[0]["vmsize"] < PAGE or zero[0]["filesize"] or zero[0]["init"] != "---" or zero[0]["max"] != "---":
        z = zero[0]
        fault(f"the segment at address 0 ({z['name']}: {z['vmsize']:#x} bytes, {z['filesize']} of the file, "
              f"{z['init']}, at most {z['max']}) is no page zero: at least a page, nothing of the file, no access")

    first = [s for s in segments if s["fileoff"] == 0 and s["filesize"]]
    if len(first) != 1:
        fault(f"{len(first)} segments map the start of the file, not one")
    else:
        f = first[0]
        if f["init"] != "r-x" or f["max"] != "r-x":
            fault(f"the segment at the start of the file ({f['name']}) is {f['init']}, at most {f['max']}: "
                  "not readable and executable")
        try:
            end = 32 + int(header.get("sizeofcmds", ""))
        except ValueError:
            end = None
        if end is None or end > f["filesize"]:
            fault(f"the header and its load commands ({end} bytes) are not inside {f['name']}")

    # The entry point.
    entry = None
    threads = [c for c in commands if c.get("cmd") == "LC_UNIXTHREAD"]
    if len(threads) != 1:
        fault(f"{len(threads)} LC_UNIXTHREAD commands, not one")
    else:
        rip = re.search(r"\brip\s+(0x[0-9a-fA-F]+)", threads[0]["text"])
        if threads[0].get("flavor") != "x86_THREAD_STATE64" or not rip:
            fault("LC_UNIXTHREAD does not hold an x86-64 thread state with rip")
        else:
            entry = int(rip.group(1), 16)
            inside = [s for s in segments if s["vmaddr"] <= entry < s["vmaddr"] + s["filesize"]]
            if not inside:
                fault(f"the entry point {entry:#x} is not in the bytes of a segment")
            elif inside[0]["init"] != "r-x" or inside[0]["max"] != "r-x" or inside[0] in first:
                fault(f"the entry point {entry:#x} lies in {inside[0]['name']} ({inside[0]['init']}, at most "
                      f"{inside[0]['max']}): not a readable and executable segment behind the header's")
    for c in commands:
        cmd = c.get("cmd", "?")
        if cmd in ("LC_MAIN", "LC_LOAD_DYLINKER") or "DYLIB" in cmd:
            fault(f"{cmd}: the file is not a static executable that the kernel starts itself")
    versions = [c for c in commands if c.get("cmd") == "LC_VERSION_MIN_MACOSX"]
    version = re.fullmatch(r"(\d+)\.(\d+)(\.\d+)?", versions[0].get("version", "")) if len(versions) == 1 else None
    if not version:
        fault("no LC_VERSION_MIN_MACOSX with a version, or two")
    elif (int(version.group(1)), int(version.group(2))) > (10, 14):
        fault(f"the minimum system version is {versions[0]['version']}, above 10.14")

    # Against the ELF file: the entry point by name, and the segments by their bytes.
    compared = ""
    if len(sys.argv) == 3:
        elf = sys.argv[2]
        named = [line.split() for line in output(["nm", elf]).splitlines()]
        start = [int(p[0], 16) for p in named if len(p) == 3 and p[2] == "env_start" and p[1] == "T"]
        if start != [entry]:
            fault(f"the entry point is {entry if entry is None else hex(entry)}; env_start of {elf} is "
                  f"{', '.join(hex(a) for a in start) or 'not there'}")
        with open(elf, "rb") as f:
            old = f.read()
        with open(path, "rb") as f:
            new = f.read()
        loads = re.findall(r"^\s*LOAD\s+(0x\w+)\s+(0x\w+)\s+0x\w+\s+(0x\w+)\s+(0x\w+)\s+([RWE ]{3})",
                           output(["readelf", "-lW", elf]), re.M)
        count = 0
        for offset, address, filesz, memsz, flags in loads:
            offset, address, filesz, memsz = (int(v, 16) for v in (offset, address, filesz, memsz))
            if offset == 0:
                continue                    # the ELF headers, which the Mach-O header replaces
            count += 1
            want = "".join(c if c in flags else "-" for c in "RWE").lower().replace("e", "x")
            home = [s for s in segments
                    if s["vmaddr"] <= address and address + memsz <= s["vmaddr"] + s["vmsize"]]
            if not home:
                fault(f"no segment holds the {memsz:#x} bytes at {address:#x} of {elf}")
                continue
            h, what = home[0], f"the segment at {address:#x} of {elf}"
            if h["init"] != want or h["max"] != want:
                fault(f"{h['name']} is {h['init']}, at most {h['max']}; {what} is {want}")
            place = h["fileoff"] + address - h["vmaddr"]     # of its bytes in the Mach-O file
            if place + filesz > h["fileoff"] + h["filesize"]:
                fault(f"{h['name']} has no room for the {filesz:#x} bytes of {what}")
            elif new[place:place + filesz] != old[offset:offset + filesz]:
                where = next(i for i in range(filesz) if new[place + i:place + i + 1] != old[offset + i:offset + i + 1])
                fault(f"{h['name']} has other bytes than {what}, the first at {address + where:#x}")
            elif memsz > filesz and any(new[place + filesz:h["fileoff"] + h["filesize"]]):
                # Linux clears the rest of the last page of the file; macOS maps it as it is.
                fault(f"{h['name']} has bytes that are not zero behind the {filesz:#x} of {what}, where its "
                      "variables without a value begin")
        compared = f"; it is env_start, and the {count} segments of {elf} are there with their bytes"
    if faults:
        sys.exit(1)
    names = ", ".join(s["name"] for s in segments)
    print(f"T-MACHO: {path}: {len(segments)} segments ({names}) as the loader of macOS 10.14 asks: no flag that "
          f"asks for a slide or the dynamic linker, a page zero, one readable and executable segment at the start "
          f"of the file, all page-aligned, the entry point {entry:#x} of LC_UNIXTHREAD in executable bytes{compared}")


if __name__ == "__main__":
    main()
