#!/usr/bin/env python3
"""T-PLACE: the code of the program lies where a recorded list says it lies.

The kernels and the code around them were measured where they lay, so a change must not
move them (docs/agent-engineering.md, Code placement). The Makefile stops a build in which
src/main.s changed its size; a file added before it in the link, or code added to another
file, it does not see. tests/place.txt records, for the files of src/ that are not z*.s
(linked last, they may grow; but the zk_*.s among them hold the kernels for AVX2,
AVX-VNNI and AVX-512 and are recorded) and not src/main.s (whose own symbols may move inside its
padding), and this check asks the program for the same:

- the address of every code symbol (`nm` types t and T): exactly those symbols at exactly
  those addresses;
- where the code of each file begins and how many bytes it has (the section .text of its
  object): a file that grows into the alignment of the file behind it moves no symbol;
- for the files of HOT below, which hold the kernels and the code measured around them,
  where the instructions begin between each symbol and the next: the offsets of all
  instructions that are not padding (nop, int3), as `objdump -d` of the object reads
  them, as a count and a checksum. Code that moves in front of an alignment or a .skip
  that takes the difference moves no symbol either. A symbol whose bytes objdump cannot
  all read as instructions holds data; of it the bytes of the object are recorded
  (`bytes:`), which are what the assembler wrote, before the linker put addresses in;
- of the constants and variables, how many bytes of .rodata, .data and .bss each file has
  and how they are aligned (src/main.s too), and where in a page each of the three
  begins in the program. The files are linked in one order, so with these as recorded
  every constant and every variable keeps its place in its page.

Which file a symbol belongs to is taken from the objects the program was linked from: one
for every src/*.s, as in the Makefile (every object of the directory where there is no
src/ beside it), `nm` of each, and the one place in the program where all its symbols fit.
So two files may use one name, and an object left behind by a file that is gone is not
looked at.

What the check does not see: data that moves inside one file or by whole pages; the code
of src/main.s and of the other z*.s files; bytes in front of the first symbol of a file; in the files that are not in HOT, code that moves between two symbols of the
file; in those of HOT, an instruction replaced by others that begin at the same places,
and nop put where padding was. The type of a symbol is in the list for the reader and is
not compared.

The files are linked in the order the shell's locale gives (Makefile): math2.o before
math.o under en_US.UTF-8, after it under C. The list is of the first order. A program
linked in the other order has the code of src/math.s and src/math2.s, and that of
src/zk_avx.s and src/zk_avx2.s, in each other's place and nothing else of the list elsewhere; the check says so in its first line and
then asks for that, and passes when it is so: src/math.s beginning where src/math2.s is
recorded to begin, src/math2.s behind it and ending before the next file is recorded to
begin, every symbol of the two as far from its record as its file, the same for the
other pair, everything else as recorded. (Which of the two orders the builds that were
measured had is not known,
docs/decisions.md D87: so neither is refused.)

Exit status 1 with the symbols that moved and how far, those that are gone and those that
are new, the files whose code begins elsewhere or has another length, and the symbols of
the files of HOT inside which instructions begin elsewhere. `--all` prints every name of a
long group. `--write` writes the list from the program instead (not from one linked in
the other order) and prints what changed against the list as it was, which is what the
commit that renews it has to explain.

Usage: place_check.py [--write] [--all] <q4asm> <list> [<directory of the objects>]
       (the objects are looked for in build/ beside the program)
"""
import collections
import hashlib
import os
import re
import struct
import subprocess
import sys

# The files with the kernels and the code that was measured around them. A change may
# replace instructions there by others of the same length, and nothing else.
HOT = ("blas.s", "qdot.s", "model.s", "thread.s", "gen.s", "math.s", "math2.s", "vec.s", "dequant.s",
       "zk_avx.s", "zk_avx2.s", "zk_vnni.s", "zk_zen4.s")
# The files that stand in each other's place in the two orders of the link: the C locale
# has the first of a pair first, en_US.UTF-8 (the list) the second.
PAIRS = (("math.s", "math2.s"), ("zk_avx.s", "zk_avx2.s"))
DATA = (".rodata", ".data", ".bss")


def followed(source):
    """Whether the code of a file is in the list."""
    return source != "main.s" and (not source.startswith("z") or source in HOT)


HEAD = """\
# T-PLACE (tests/place_check.py): where the code of q4asm lies, for the files of src/ that
# are not main.s and not z*.s but for the zk_*.s, which hold kernels.  Of the program
# linked in the order of LC_ALL=en_US.UTF-8 (math2.o before math.o).  Kinds of lines:
#   <address> code <bytes> <file>      where the code of the file begins, and its length
#   <address> <type> <name> <file> [<instructions>]
#       a code symbol; the type as nm gives it (not compared).  For the files with the
#       kernels and the code measured around them, <instructions> is the number of
#       instructions that are not padding between the symbol and the next, and a
#       checksum of where they begin; or, for a symbol that holds data, bytes:<number>:
#       and a checksum of the bytes of the object.
#   size <section> <bytes> <alignment> <file>    the constants and variables of a file
#   page <section> <offset>            where in a page the section of the program begins
# Written by `python3 tests/place_check.py --write q4asm tests/place.txt`; renew it only
# with a change that is meant to move code, and say there what moved.
"""
SHOWN = 8           # names printed of a group, without --all
PADDING = re.compile(r"\bnop\b|^int3$|^xchg\s+ax,ax$")
TOOL_ENV = {**{k: v for k, v in os.environ.items() if k != "LANGUAGE"}, "LC_ALL": "C"}


def fail(text):
    print("T-PLACE: " + text)
    sys.exit(1)


def tool(*command):
    """The output of nm or objdump, in the C locale: their words are read here."""
    try:
        run = subprocess.run(command, capture_output=True, text=True, env=TOOL_ENV)
    except OSError as e:
        fail(f"{command[0]} cannot be started ({e.strerror}): the check needs GNU binutils")
    if run.returncode != 0:
        fail(f"{' '.join(command)}: {run.stderr.strip()}")
    return run.stdout


def symbols(path):
    """(address or offset, type, name) of every code symbol of a program or an object"""
    found = []
    for line in tool("nm", path).splitlines():
        part = line.split()
        if len(part) == 3 and part[1] in ("t", "T"):
            found.append((int(part[0], 16), part[1], part[2]))
    return found


def sections(path):
    """{name: (address, bytes, alignment, offset in the file)} of an ELF file (64 bits,
    little-endian), and the contents of the file."""
    with open(path, "rb") as f:
        data = f.read()
    if data[:6] != b"\x7fELF\x02\x01":
        fail(f"{path} is not an ELF file of 64 bits")
    shoff, = struct.unpack_from("<Q", data, 0x28)
    shentsize, shnum, shstrndx = struct.unpack_from("<HHH", data, 0x3a)

    def header(i):          # name, type, flags, address, offset, size, link, info, alignment
        return struct.unpack_from("<IIQQQQIIQ", data, shoff + i * shentsize)
    names, found = header(shstrndx)[4], {}
    for i in range(shnum):
        name, _, _, address, offset, size, _, _, align = header(i)
        found[data[names + name:data.index(b"\0", names + name)].decode()] = (address, size, align, offset)
    return found, data


def text_of(path):
    """The bytes of the section .text of an object."""
    found, data = sections(path)
    _, size, _, offset = found.get(".text", (0, 0, 0, 0))
    return data[offset:offset + size]


def data_of(program, objdir):
    """The constants and variables: {(section, file): (bytes, alignment)} for the files
    that are not z*.s and have any, and {section: where in a page it begins} for the
    program."""
    sizes, whole = {}, sections(program)[0]
    for obj in linked(objdir):
        if obj.startswith("z"):
            continue
        own = sections(os.path.join(objdir, obj))[0]
        for section in DATA:
            if own.get(section, (0, 0))[1]:
                sizes[(section, obj[:-2] + ".s")] = own[section][1:3]
    return sizes, {section: whole[section][0] % 4096 for section in DATA if section in whole}


def data_difference(old, new):
    """Lines for the constants and variables that are not as recorded."""
    (sizes, pages), (sizes_now, pages_now), lines = old, new, []
    for section, source in sorted(set(sizes) | set(sizes_now)):
        was, is_ = sizes.get((section, source), (0, 1)), sizes_now.get((section, source), (0, 1))
        if was != is_:
            lines.append(f"  {source}: its {section} has {is_[0]} bytes aligned to {is_[1]}, "
                         f"{was[0]} aligned to {was[1]} recorded: what lies behind it moves within its page")
    for section in sorted(set(pages) | set(pages_now)):
        if pages.get(section) != pages_now.get(section):
            lines.append(f"  {section} of the program begins {pages_now.get(section)} bytes into a page, "
                         f"{pages.get(section)} recorded")
    return lines


def instructions(obj, own, text):
    """{name: (how the instructions lie, how the bytes are)} for the code symbols of an
    object, each up to the next symbol: 'count:checksum' of the offsets from the symbol
    at which the instructions that are not padding begin, or None where objdump cannot
    read all bytes as instructions; and 'bytes:count:checksum' of the bytes."""
    begins = []
    for line in tool("objdump", "-d", "-z", "-M", "intel", "--no-show-raw-insn", "-j", ".text", obj).splitlines():
        m = re.match(r"^\s*([0-9a-f]+):\t(.*)$", line)
        if m:
            begins.append((int(m.group(1), 16), m.group(2).strip()))
    edges = sorted({offset for offset, _, _ in own} | {len(text)})
    found = {}
    for offset, _, name in own:
        end = edges[edges.index(offset) + 1] if offset < len(text) else offset
        inside = [(at - offset, what) for at, what in begins if offset <= at < end]
        real = [at for at, what in inside if not PADDING.search(what)]
        lie = None
        if not any("(bad)" in what for _, what in inside):
            lie = f"{len(real)}:" + hashlib.sha256(",".join(f"{at:x}" for at in real).encode()).hexdigest()[:12]
        found[name] = (lie, f"bytes:{end - offset}:" + hashlib.sha256(text[offset:end]).hexdigest()[:12])
    return found


def linked(objdir):
    """The objects the Makefile links: one for every src/*.s beside the directory of the
    objects; every object of the directory where there is no src/."""
    src = os.path.join(os.path.dirname(os.path.abspath(objdir)), "src")
    try:
        if os.path.isdir(src):
            return sorted(f[:-2] + ".o" for f in os.listdir(src) if f.endswith(".s"))
        return sorted(f for f in os.listdir(objdir) if f.endswith(".o"))
    except OSError:
        return []


def placed(program, objdir):
    """What the program has: {(file, name): (address, type)} for its code symbols,
    {file: (address, bytes)} for the code of each file, and {(file, name): (lie, bytes)}
    as instructions() gives them for the files of HOT. An object lies where every one of
    its symbols is a symbol of the program with the same name."""
    at = collections.defaultdict(set)
    for address, _, name in symbols(program):
        at[name].add(address)
    total = sum(len(v) for v in at.values())
    if not total:
        fail(f"{program} has no code symbols (stripped?)")
    objects = linked(objdir)
    if not objects:
        fail(f"no objects in {objdir}: the check needs those the program was linked from (make q4asm)")
    where, extent, lies, used = {}, {}, {}, set()
    for obj in objects:
        path = os.path.join(objdir, obj)
        if not os.path.exists(path):
            fail(f"there is no {path} for src/{obj[:-2]}.s: the check needs the objects the program was linked from (make q4asm)")
        own = symbols(path)
        if not own:
            continue                    # no code in this build (src/macos.s)
        offset0, _, name0 = own[0]
        fits = [a - offset0 for a in sorted(at[name0])
                if all(a - offset0 + offset in at[name] for offset, _, name in own)]
        if len(fits) != 1:
            fail(f"{path}: its {len(own)} code symbols are together at {len(fits)} places of {program}, not at one: "
                 "the object is not the one the program was linked from (make q4asm), or it has code in more "
                 "than one section, which this check does not follow")
        source, text = obj[:-2] + ".s", text_of(path)
        extent[source] = (fits[0], len(text))
        for offset, kind, name in own:
            where[(source, name)] = (fits[0] + offset, kind)
            used.add((fits[0] + offset, name))
        if source in HOT:
            for name, both in instructions(path, own, text).items():
                lies[(source, name)] = both
    if len(used) != total:
        missed = sorted(name for name, addresses in at.items() if any((a, name) not in used for a in addresses))
        fail(f"{total - len(used)} code symbols of {program} are in none of the objects of {objdir} "
             f"({', '.join(missed[:SHOWN])}): they are not the ones it was linked from (make q4asm)")
    return where, extent, lies


def recorded(path):
    """The list: {(file, name): address}, {file: (address, bytes)}, {(file, name): instructions},
    and what data_of() gives"""
    listed, extent, lies, sizes, pages = {}, {}, {}, {}, {}
    if not os.path.exists(path):
        fail(f"there is no list {path} (--write makes one from a program that was checked otherwise)")
    with open(path) as f:
        for number, line in enumerate(f, 1):
            part = line.split()
            if not part or part[0].startswith("#"):
                continue
            try:
                if part[0] == "size" and len(part) == 5 and (part[1], part[4]) not in sizes:
                    sizes[(part[1], part[4])] = (int(part[2]), int(part[3]))
                    continue
                if part[0] == "page" and len(part) == 3 and part[1] not in pages:
                    pages[part[1]] = int(part[2])
                    continue
                address = int(part[0], 16)
                if len(part) == 4 and part[1] == "code" and part[3] not in extent:
                    extent[part[3]] = (address, int(part[2]))
                    continue
                if len(part) not in (4, 5) or part[1] not in ("t", "T") or (part[3], part[2]) in listed:
                    raise ValueError
            except ValueError:
                fail(f"{path}, line {number}: not 'address code bytes file' or 'address type name file "
                     "[instructions]', or a file or a symbol twice")
            listed[(part[3], part[2])] = address
            if len(part) == 5:
                lies[(part[3], part[2])] = part[4]
    return listed, extent, lies, (sizes, pages)


def some(names, everything):
    more = len(names) - SHOWN
    if more > 0 and not everything:
        names = names[:SHOWN] + [f"and {more} more (--all names them)"]
    return ", ".join(names)


def groups(moved, everything):
    """Lines for the symbols that moved: one for each file and distance."""
    by = collections.defaultdict(list)
    for (source, name), (old, new) in moved.items():
        by[(source, new - old)].append((old, name))
    lines = []
    for (source, distance), members in sorted(by.items(), key=lambda kv: min(kv[1])):
        count = "1 symbol" if len(members) == 1 else f"{len(members)} symbols"
        lines.append(f"  {source}: {count} moved by {distance:+d} bytes: "
                     + some([name for _, name in sorted(members)], everything))
    return lines


def difference(old, new, everything):
    """What the program (new) has otherwise than the list (old), each a triple as
    recorded() gives it, the lies of the program as instructions() does: lines, empty
    when nothing."""
    (listed, extent, lies), (now, extent_now, lies_now) = old, new
    moved = {k: (listed[k], now[k]) for k in listed if k in now and listed[k] != now[k]}
    lines = groups(moved, everything)
    gone = sorted(k for k in listed if k not in now)
    added = sorted((now[k], k) for k in now if k not in listed)
    if gone:
        lines.append("  gone: " + ", ".join(f"{name} ({source})" for source, name in gone))
    if added:
        lines.append("  new: " + ", ".join(f"{name} ({source}, at {address:x})" for address, (source, name) in added))
    for source in sorted(set(extent) | set(extent_now), key=lambda s: extent_now.get(s, extent.get(s))):
        was, is_ = extent.get(source), extent_now.get(source)
        if was is None or is_ is None:
            lines.append(f"  {source}: " + ("a file the list does not have" if was is None else
                                            "a file of the list that the program does not have"))
        elif was != is_:
            what = []
            if was[0] != is_[0] and not any(k[0] == source for k in moved):     # else said above, by its symbols
                what.append(f"begins at {is_[0]:x}, {is_[0] - was[0]:+d} bytes from its record")
            if was[1] != is_[1]:
                what.append(f"is {is_[1]} bytes long, {was[1]} recorded")
            if what:
                lines.append(f"  {source}: its code " + " and ".join(what))
    inside = collections.defaultdict(list)
    for k in sorted(set(lies) | set(lies_now), key=lambda k: (k[0], now.get(k, 0))):
        if k not in listed or k not in now:
            continue                    # named above as gone or new
        want, (lie, data) = lies.get(k), lies_now.get(k, (None, None))
        if want is None or lie is None and data is None:
            inside[(k[0], "the list and the program do not agree on whether the file is followed "
                          "instruction by instruction")].append(k[1])
        elif want.startswith("bytes:"):
            if want != data:
                has, had = data.split(":")[1], want.split(":")[1]
                inside[(k[0], "the bytes are not those recorded, of symbols that hold data")].append(
                    f"{k[1]} ({has} bytes" + (")" if has == had else f", {had} recorded)"))
        elif want != lie:
            has, had = "no" if lie is None else lie.split(":")[0], want.split(":")[0]
            inside[(k[0], "instructions do not begin where they are recorded to begin, inside")].append(
                f"{k[1]} (" + ("bytes that are no instruction" if lie is None else
                               f"{has} instructions that are not padding" + ("" if has == had else f", {had} recorded")) + ")")
    for (source, what), names in inside.items():
        lines.append(f"  {source}: {what}: {some(names, everything)}")
    return lines


def main():
    args = sys.argv[1:]
    write, everything = "--write" in args, "--all" in args
    args = [a for a in args if a not in ("--write", "--all")]
    if len(args) not in (2, 3):
        sys.exit(__doc__)
    program, path = args[:2]
    objdir = args[2] if len(args) == 3 else os.path.join(os.path.dirname(program), "build")
    where, extent, lies = placed(program, objdir)
    data = data_of(program, objdir)
    kept = {k: v for k, v in where.items() if followed(k[0])}
    now = {k: address for k, (address, _) in kept.items()}
    extent = {source: v for source, v in extent.items() if followed(source)}
    lies = {k: v for k, v in lies.items() if followed(k[0])}
    other = "math.s" in extent and "math2.s" in extent and extent["math.s"][0] < extent["math2.s"][0]
    order = ("T-PLACE: this program was linked with math.o before math2.o, the order of the C locale; "
             "the list is of the order of en_US.UTF-8 (math2.o first)")

    if write:
        if other:
            fail(order[9:] + f". Not written. Link it in that order first: rm {program}; LC_ALL=en_US.UTF-8 make {program}")
        before = recorded(path) if os.path.exists(path) else None
        with open(path, "w") as f:
            f.write(HEAD)
            rows = [(address, 0, f"{address:016x} code {size} {source}") for source, (address, size) in extent.items()]
            for (source, name), (address, kind) in kept.items():
                lie, raw = lies.get((source, name), (None, None))
                rows.append((address, 1, f"{address:016x} {kind} {name} {source}"
                             + (f" {lie or raw}" if source in HOT else "")))
            f.write("".join(row + "\n" for _, _, row in sorted(rows)))
            f.write("".join(f"size {section} {size} {align} {source}\n"
                            for (section, source), (size, align) in sorted(data[0].items())))
            f.write("".join(f"page {section} {offset}\n" for section, offset in sorted(data[1].items())))
        print(f"T-PLACE: {path} written: {len(kept)} code symbols of {len(extent)} files, "
              f"{sum(1 for k in kept if k[0] in HOT)} of them with their instructions")
        if before is None:
            print("T-PLACE: there was no list before: say in the commit which build it records")
            return
        lines = difference(before[:3], (now, extent, lies), everything) + data_difference(before[3], data)
        if not lines:
            print("T-PLACE: the same as the list was")
            return
        print("T-PLACE: against the list as it was:")
        print("\n".join(lines))
        print("T-PLACE: say in the commit which change moved, added or removed these and that it was meant\n"
              "         (docs/agent-engineering.md, Code placement): a file the change did not touch must\n"
              "         not be among them, and code that was measured where it lay has to be measured again")
        return

    listed, extent_listed, lies_listed, data_listed = recorded(path)
    if other:
        # The two files of a pair in each other's place: math.s where math2.s is recorded to
        # begin, math2.s behind it and ending before the next file is recorded to begin, and every
        # symbol of each as far from its record as the code of its file.
        print(order)
        for both in PAIRS:
            one, two = both
            if not all(s in extent_listed and s in extent for s in both):
                continue
            shift = {s: extent[s][0] - extent_listed[s][0] for s in both}
            end = extent_listed[one][0] + extent_listed[one][1]     # and to the file behind the two:
            end = min((a for a, _ in extent_listed.values() if a >= end), default=end)  # the filling
            whole = all(now[k] - listed[k] == shift[k[0]] for k in listed if k[0] in both and k in now)
            if (whole and extent[one][0] == extent_listed[two][0]
                    and extent[one][0] + extent[one][1] <= extent[two][0]
                    and extent[two][0] + extent[two][1] <= end):
                for s in both:
                    own = [k for k in listed if k[0] == s and k in now]
                    print(f"T-PLACE: the code of src/{s} lies {shift[s]:+d} bytes from its record as a whole "
                          f"({len(own)} of its symbols): the two files stand in each other's place")
                    extent_listed[s] = (extent[s][0], extent_listed[s][1])
                    for k in own:
                        listed[k] = now[k]
    lines = (difference((listed, extent_listed, lies_listed), (now, extent, lies), everything)
             + data_difference(data_listed, data))
    if lines:
        print(f"T-PLACE: the code of {program} does not lie as {path} records it:")
        print("\n".join(lines))
        if other:
            print("T-PLACE: (beyond what the order of the link explains)")
        print(f"T-PLACE: a change must not move code of a file it does not touch, nor the kernels at all\n"
              f"         (docs/agent-engineering.md, Code placement).  Where this is meant:\n"
              f"         python3 tests/place_check.py --write {program} {path}, and say in the commit what changed")
        sys.exit(1)
    raw = sum(1 for v in lies_listed.values() if v.startswith("bytes:"))
    print(f"T-PLACE: {len(listed)} code symbols of {len(extent_listed)} files lie where {path} records them, "
          f"each file's code as long as recorded, and inside {len(lies_listed)} symbols of "
          f"{len({s for s, _ in lies_listed})} files the instructions begin where recorded "
          f"({raw} of them hold data: their bytes are as recorded); the constants and variables of the files "
          f"have the sizes and the places within a page recorded"
          + (", but for the files of the other order" if other else ""))


if __name__ == "__main__":
    main()
