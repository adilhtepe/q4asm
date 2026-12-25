#!/usr/bin/env python3
"""T-ABS: no instruction reads or writes memory at an address that is a constant.

In Intel syntax GNU as takes a name it does not know yet for an address: `mov edx, NAME`,
with NAME a constant (.equ) of another file, or of the same file but defined behind the
line, is assembled as a load from the address NAME, not as the number.  That assembles and
links without a word and faults when the instruction runs; `offset NAME` is the number.
objdump shows such an operand as `ds:0x...`: an absolute address, no register, no rip.

Every x86-64 object (*.o) that lies in one of the directories (not below it) is
disassembled.  An instruction with such an operand is a failure when
- the address is not relocated at all, whatever the number: an object holds no address of
  the program as a plain number, so the number came from a constant of the same file, or
  from an expression with one (`NAME-16`); or
- the address is relocated to a symbol that is absolute (a .equ of that object, or of
  another object of the directory), or that no object of the directory defines.
Not failures, counted in the line of each directory and listed with -v:
- an address relocated to a symbol of a section: a variable addressed without rip;
- `lea`: no access, it gives the number;
- `movabs`: the assembler does not write it for the mistake (a name it does not know gets
  the form with 32 bits, and a value that does not fit there is an error).  These are
  constants that lie in .text, which objdump reads as instructions;
- an operand under a symbol listed in DATA_IN_TEXT below, for data in .text that objdump
  reads as an instruction of the failing form.  The list is empty: nothing needs it yet.

A second look does not go by what objdump reads as instructions, because objdump starts
anew only at a symbol: code that follows data in .text with no named label between (a
numeric or .L label only) is read as part of the data.  Every R_X86_64_32S relocation of
a code section to a constant is a failure when the two bytes before it are those of a
memory operand without register (ModRM with mod 00 and rm 100, SIB 0x25), wherever it
lies, unless objdump reads these bytes as the end of one instruction with another
operand (`mov qword ptr [rsp+0x25], offset NAME` has the same six bytes).  That finds a
constant of another file there (and takes a `lea` of one there for an access).

Limits:
- A constant of the same file defined behind the line, in code that follows data with no
  named label between, is not found: nothing in the object tells that instruction from
  data.  Put a named label behind data in .text.
- A jump or call to a constant, and a constant in an operand with a register, are not
  looked for: the first is no memory operand, the second is the number that was meant.

Before the directories the script assembles the mistake in six forms and nine lines that
are none, and looks for them: if objdump shows them in another way than this script
reads, it says so and ends with status 2 instead of passing.  Needs as, nm and objdump of
GNU binutils; no model.

Usage: abs_check.py [-v] <build directory> [<build directory> ...]
Exit status: 0 no failure, 1 at least one, 2 the check could not be made.
"""
import glob
import os
import re
import subprocess
import sys
import tempfile

# (object, symbol) of data in .text that objdump reads as an instruction of the failing
# form, for example ("gen.o", "gn_tau").  Each entry needs the reason beside it.
DATA_IN_TEXT = set()

SECTION = re.compile(r"^Disassembly of section (.+):$")
HEAD = re.compile(r"^([0-9a-f]+) <(.+)>:$")
INSN = re.compile(r"^\s*([0-9a-f]+):\t((?:[0-9a-f]{2} )+)\s*\t(.+)$")
MORE = re.compile(r"^\s*([0-9a-f]+):\t((?:[0-9a-f]{2} )+)\s*$")    # further bytes of the instruction
RELOC = re.compile(r"^\s+([0-9a-f]+): (R_X86_64_\S+)\s+(\S+?)(?:[+-]0x[0-9a-f]+)?$")
OPERAND = re.compile(r"\bds:0x([0-9a-f]+)")
KINDS = ("variable without rip", "lea", "movabs", "listed data")
SELF_TEST = (""".intel_syntax noprefix
.text
f:  mov edx, later_n            # 0x00: a constant defined behind the line
    cmp r13d, EXT_K             # 0x07: a constant of the other file
    mov eax, big_k              # 0x0f: a constant that could be an address of the program
    cmp rax, big_k-16           # 0x16: an expression with such a constant
    mov later_n, eax            # 0x1e: a store
                                # (the address itself lies 3 or 4 bytes behind each)
    mov eax, [ext_var]          # a variable of the other file, addressed without rip
    mov eax, [loc_var]          # a variable of this file
    lea rax, EXT_K              # no access
    mov edx, offset EXT_K       # the number
    mov edx, offset later_n
    mov eax, [rsp]              # ends with 0x24, and the next line begins with 0x25:
    and eax, offset EXT_K       # the number (R_X86_64_32), no memory operand
    mov qword ptr [rsp+0x25], offset EXT_K  # the number, behind the bytes 0x24 0x25
    ret
tab: .ascii "abcdefgh"          # data, and code behind it with no named label:
1:  cmp r13d, EXT_K             # 0x5f: objdump does not read this as an instruction
    ret
flt: .byte 0xa1, 1, 2, 3, 4, 5, 6, 7, 8             # data that reads as movabs
    ret
listed: .byte 0x8b, 0x14, 0x25, 0x44, 0x33, 0x22, 0x11  # data that reads as the mistake
    ret
msg: .ascii "hello"
.equ later_n, . - msg
.equ big_k, 0x1000000
.data
loc_var: .long 0
""", """.globl EXT_K, ext_var
.equ EXT_K, 8
.data
ext_var: .long 1
""")
# What the script must find in a.o: the failures by the place of the address in .text, and
# how many of each kind that is none.
SELF_TEST_FAILURES = [0x03, 0x0b, 0x12, 0x1a, 0x21, 0x63]
SELF_TEST_REST = {"variable without rip": 2, "lea": 1, "movabs": 1, "listed data": 1}


def tool(*command):
    """The standard output of a tool; status 2 when it cannot be run or fails."""
    try:
        run = subprocess.run(command, capture_output=True, text=True,
                             env={**os.environ, "LC_ALL": "C"})      # (objdump's headings are translated)
    except OSError as error:
        print(f"T-ABS: cannot run {command[0]}: {error}")
        sys.exit(2)
    if run.returncode != 0:
        print(f"T-ABS: {' '.join(command)}: status {run.returncode}: {run.stderr.strip()}")
        sys.exit(2)
    return run.stdout


def is_x86_64(path):
    try:
        with open(path, "rb") as file:
            head = file.read(20)
    except OSError as error:
        print(f"T-ABS: cannot read {path}: {error}")
        sys.exit(2)
    return head[:5] == b"\x7fELF\x02" and head[18:20] == b"\x3e\x00"


def symbols(path):
    """name -> (type letter of nm, value or None) for the symbols of an object."""
    table = {}
    for line in tool("nm", path).splitlines():
        fields = line.split()
        if len(fields) == 3:
            table[fields[2]] = (fields[1], int(fields[0], 16))
        elif len(fields) == 2:
            table[fields[1]] = (fields[0], None)
    return table


def disassembly(path):
    """-> (instructions, relocations, bytes) of the object's code as objdump prints it.
    instructions: [section, address, bytes, text, symbol, symbol address] each;
    relocations: {(section, address of the field): (type, symbol)};
    bytes: {(section, address): (the instruction it is printed in, its place there)}."""
    found, relocations, at = [], {}, {}
    section, symbol, symbol_at = "?", "?", 0
    for line in tool("objdump", "-d", "-r", "-z", "-M", "intel", path).splitlines():
        match = SECTION.match(line)
        if match:
            section, symbol, symbol_at = match.group(1), "?", 0
            continue
        match = HEAD.match(line)
        if match:
            symbol_at, symbol = int(match.group(1), 16), match.group(2)
            continue
        match = INSN.match(line)
        if match:
            text = " ".join(match.group(3).split("#")[0].split())
            found.append([section, int(match.group(1), 16), b"", text, symbol, symbol_at])
        else:
            match = MORE.match(line)
        if match and found:
            record = found[-1]
            for byte in bytes.fromhex(match.group(2)):
                at[(section, record[1] + len(record[2]))] = (record, len(record[2]))
                record[2] += bytes([byte])
            continue
        match = RELOC.match(line)
        if match:
            relocations[(section, int(match.group(1), 16))] = (match.group(2), match.group(3))
    return found, relocations, at


def check_directory(directory, data_in_text):
    """-> (objects looked at, objects left out, failures, the rest).
    failures: [(object, section, address of the address in the code, the line to print)];
    the rest: [(kind, the line to print)] for the operands that are no failure."""
    objects = sorted(glob.glob(os.path.join(directory, "*.o")))
    looked_at = [path for path in objects if is_x86_64(path)]
    tables = {path: symbols(path) for path in looked_at}
    defined = {}                                    # global name -> [(object, absolute?)]
    for path, table in tables.items():
        for name, (kind, _) in table.items():
            if kind.isupper() and kind != "U":
                defined.setdefault(name, []).append((path, kind == "A"))

    def constant(table, name):
        """Why a relocation to this name is no address, or None."""
        kind = table.get(name, ("section", None))[0]
        if kind in ("a", "A"):
            return f"{name} is a constant (.equ), not an address"
        if kind in ("U", "w", "v"):
            places = defined.get(name, [])
            absolute = [os.path.basename(place) for place, is_absolute in places if is_absolute]
            if absolute:
                return f"{name} is a constant (.equ) of {absolute[0]}, not an address"
            if not places:
                return (f"{name} is defined in no object of {directory}: if the linker "
                        "defines it, address it with rip")
        return None

    failures, rest = [], []
    for path in looked_at:
        table, name_of_object = tables[path], os.path.basename(path)
        found, relocations, at = disassembly(path)
        judged = set()
        for section, address, code, text, symbol, symbol_at in found:
            match = OPERAND.search(text)
            if not match:
                continue
            number = int(match.group(1), 16)
            line = f"{path}: {symbol}+{address - symbol_at:#x}: {code.hex(' ')}  {text}"
            # The operand as the assembler writes it: ModRM with mod 00 and rm 100, the
            # SIB byte 0x25 (no base, no index), then the 32 bits of the address.
            field = None
            for i in range(1, len(code) - 5):
                if (code[i] & 0xC7 == 0x04 and code[i + 1] == 0x25
                        and int.from_bytes(code[i + 2:i + 6], "little") == number & 0xFFFFFFFF):
                    field = address + i + 2
                    break
            judged.add((section, field))
            words = text.split()
            if "lea" in words or "movabs" in words:
                rest.append(("lea" if "lea" in words else "movabs", line))
                continue
            if (name_of_object, symbol) in data_in_text:
                rest.append(("listed data", line))
                continue
            if (section, field) in relocations:
                name = relocations[(section, field)][1]
                why = constant(table, name)
                if why is None:
                    rest.append(("variable without rip", f"{line}: {name}"))
                    continue
            else:
                same = sorted(n for n, (kind, value) in table.items()
                              if kind in ("a", "A") and value == number)
                why = f"the address {number:#x} is a number of the source, no symbol"
                if same:
                    why += (": the value of " + ", ".join(same[:3])
                            + (", ..." if len(same) > 3 else ""))
            failures.append((name_of_object, section, address if field is None else field,
                             f"{line}: {why}"))
        # The second look: by the relocations and the bytes before them alone.
        for (section, field), (kind, name) in sorted(relocations.items()):
            before = [at.get((section, field - back)) for back in (2, 1)]
            if kind != "R_X86_64_32S" or (section, field) in judged or None in before:
                continue
            (record, place), (record1, place1) = before
            symbol = record[4]
            if (record[2][place] & 0xC7 != 0x04 or record1[2][place1] != 0x25
                    or (name_of_object, symbol) in data_in_text):
                continue
            if (record[1] + len(record[2]) == field + 4 and "ds:" not in record[3]
                    and "(bad)" not in record[3]):
                continue                            # the number, as that instruction's last operand
            why = constant(table, name)
            if why:
                failures.append((name_of_object, section, field,
                                 f"{path}: {symbol}+{field - 2 - record[5]:#x}: "
                                 f"{record[2][place]:02x} 25 and an address relocated to {name}, "
                                 "where objdump reads no such instruction (data before it in "
                                 f"the code, with no named label between?): {why}"))
    return len(looked_at), len(objects) - len(looked_at), failures, rest


def self_test():
    """The mistake in six forms, and nine lines that are none, must be told apart."""
    with tempfile.TemporaryDirectory() as directory:
        for name, source in zip(("a", "b"), SELF_TEST):
            path = os.path.join(directory, name)
            with open(path + ".s", "w") as file:
                file.write(source)
            tool("as", "--64", "-o", path + ".o", path + ".s")
        _, _, failures, rest = check_directory(directory, {("a.o", "listed")})
    places = sorted(failure[2] for failure in failures if failure[:2] == ("a.o", ".text"))
    kinds = {kind: sum(1 for entry in rest if entry[0] == kind) for kind in KINDS}
    if places != SELF_TEST_FAILURES or len(places) != len(failures) or kinds != SELF_TEST_REST:
        print("T-ABS: the check does not find its own examples: it expects the mistake at "
              f"{', '.join(hex(place) for place in SELF_TEST_FAILURES)} of a.o and "
              f"{SELF_TEST_REST} beside it, and found {kinds} and these:")
        for failure in failures:
            print(f"    at {failure[2]:#x}: {failure[3]}")
        sys.exit(2)


arguments = sys.argv[1:]
verbose = arguments[:1] == ["-v"]
directories = arguments[1:] if verbose else arguments
if not directories:
    print(__doc__)
    sys.exit(2)
self_test()
total = 0
for directory in directories:
    looked_at, left_out, failures, rest = check_directory(directory, DATA_IN_TEXT)
    if not looked_at:
        print(f"T-ABS: {directory}: no x86-64 object (*.o) to look at")
        sys.exit(2)
    for failure in failures:
        print("T-ABS: " + failure[3])
    if verbose:
        for kind, line in rest:
            print(f"T-ABS: no failure ({kind}): {line}")
    total += len(failures)
    counts = ", ".join(f"{kind} {sum(1 for entry in rest if entry[0] == kind)}" for kind in KINDS)
    left = f"; left out, not x86-64: {left_out}" if left_out else ""
    print(f"T-ABS: {directory}: objects: {looked_at}, failures: {len(failures)}; operands "
          f"that are none: {counts}{left}")
if total:
    print("T-ABS: write `offset NAME` where the number is meant")
sys.exit(1 if total else 0)
