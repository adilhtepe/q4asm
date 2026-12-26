#!/usr/bin/env python3
"""Turn the statically linked ELF file of the macOS build into a static Mach-O executable.

    python3 tools/elf2macho.py build/mac/q4asm.elf q4asm-macos

The ELF file is linked for fixed addresses and needs no dynamic linker, so nothing in it
is relocated: every loadable segment keeps its address and is written to whole pages of its
own, one behind the other (ld lets two of them share a page of the ELF file), and the
ELF header at the start of the file (which the program never reads) gives way to the
Mach-O header and its load commands.

What the kernel of macOS 10.14.6 asks of such a file (xnu-4903.270.47,
bsd/kern/mach_loader.c):
- a page zero of at least 4 KiB that cannot be accessed (__PAGEZERO);
- exactly one segment that maps the start of the file, readable and executable;
- every segment page-aligned in the file and in memory;
- LC_UNIXTHREAD with the entry point inside a readable and executable segment; without
  LC_MAIN and LC_LOAD_DYLINKER the kernel starts the program itself, with argc, argv and
  the environment on the stack as Linux leaves them.
"""
import struct
import sys

PAGE = 0x1000
MH_MAGIC_64, CPU_X86_64, CPU_SUBTYPE_ALL = 0xFEEDFACF, 0x01000007, 3
MH_EXECUTE, MH_NOUNDEFS = 2, 1
LC_SEGMENT_64, LC_UNIXTHREAD, LC_VERSION_MIN_MACOSX = 0x19, 0x5, 0x24
X86_THREAD_STATE64, X86_THREAD_STATE64_COUNT = 4, 42
PAGEZERO = 0x10000
PT_LOAD = 1


def fail(msg):
    sys.exit("elf2macho: " + msg)


def segment(name, vmaddr, vmsize, fileoff, filesize, prot):
    return struct.pack("<II16sQQQQIIII", LC_SEGMENT_64, 72, name.encode(), vmaddr, vmsize,
                       fileoff, filesize, prot, prot, 0, 0)


def convert(elf):
    if elf[:4] != b"\x7fELF" or elf[4] != 2 or elf[5] != 1:
        fail("not a little-endian ELF64 file")
    e_type, e_machine = struct.unpack_from("<HH", elf, 16)
    entry, phoff = struct.unpack_from("<QQ", elf, 24)
    phentsize, phnum = struct.unpack_from("<HH", elf, 54)
    if e_type != 2 or e_machine != 62:
        fail("not a statically linked x86-64 executable")
    loads = []
    for i in range(phnum):
        p_type, p_flags, p_offset, p_vaddr, _, p_filesz, p_memsz, _ = struct.unpack_from(
            "<IIQQQQQQ", elf, phoff + i * phentsize)
        if p_type == PT_LOAD:
            loads.append((p_vaddr, p_offset, p_filesz, p_memsz, p_flags))
        elif p_type in (2, 3, 7):          # PT_DYNAMIC, PT_INTERP, PT_TLS
            fail("the ELF file is not static, or uses thread-local storage")
    loads.sort()
    if not loads or loads[0][1] != 0 or loads[0][0] % PAGE or loads[0][0] < PAGEZERO:
        fail("the first segment must map the start of the file at a page above page zero")
    if loads[0][2] > phoff + phnum * phentsize or loads[0][3] != loads[0][2]:
        # Its bytes are replaced by the Mach-O header below: it may hold nothing else.
        fail("the first segment holds more than the ELF header and the program headers")

    cmds = [segment("__PAGEZERO", 0, PAGEZERO, 0, 0, 0)]
    out = bytearray()
    end = 0                                # end of the last segment in memory
    names = {5: "__TEXT", 1: "__RODATA", 3: "__DATA"}       # read 1, write 2, execute 4
    entry_ok = False
    for n, (vaddr, offset, filesz, memsz, flags) in enumerate(loads):
        if vaddr % PAGE != offset % PAGE:
            fail("a segment is not congruent to its place in the file")
        lead = vaddr % PAGE
        vm0, off0 = vaddr - lead, len(out)   # (two ELF segments may share a page of the file; here none do)
        if vm0 < end:
            fail("two segments share a page")
        fsize = -(-(lead + filesz) // PAGE) * PAGE
        vsize = -(-(lead + memsz) // PAGE) * PAGE
        end = vm0 + vsize
        # The bytes of the segment; what the ELF file has around them in the same pages
        # (headers of other segments, symbol tables) is left out: the kernel maps whole
        # pages, and the part of a page behind the data must read as zero.
        out += bytes(lead) + elf[offset:offset + filesz] + bytes(fsize - lead - filesz)
        prot = (1 if flags & 4 else 0) | (2 if flags & 2 else 0) | (4 if flags & 1 else 0)
        if n == 0:
            # The segment at the start of the file holds the Mach-O header.  The kernel
            # wants it readable and executable; nothing in it is code.
            prot = 5
        if prot & 2 and prot & 4:
            fail("a segment is writable and executable")
        if vm0 <= entry < vm0 + vsize and prot == 5 and n > 0:
            entry_ok = True
        name = names.get(prot, "__SEG") if n else "__HEADER"
        cmds.append(segment(name, vm0, vsize, off0, fsize, prot))
    if not entry_ok:
        fail("the entry point is not in a readable and executable segment")

    regs = [0] * 21                        # rax rbx rcx rdx rdi rsi rbp rsp r8-r15 rip rflags cs fs gs
    regs[16] = entry
    cmds.append(struct.pack("<IIII21Q", LC_UNIXTHREAD, 16 + 21 * 8, X86_THREAD_STATE64,
                            X86_THREAD_STATE64_COUNT, *regs))
    cmds.append(struct.pack("<IIII", LC_VERSION_MIN_MACOSX, 16, 0x000A0E00, 0x000A0E00))  # 10.14
    body = b"".join(cmds)
    head = struct.pack("<IIIIIIII", MH_MAGIC_64, CPU_X86_64, CPU_SUBTYPE_ALL, MH_EXECUTE,
                       len(cmds), len(body), MH_NOUNDEFS, 0) + body
    first_filesz = loads[0][2]
    if len(head) > first_filesz and len(loads) > 1 and len(head) > loads[1][1]:
        fail("no room for the Mach-O header before the first segment's data")
    if len(head) > PAGE:
        fail("the Mach-O header is larger than a page")
    out[:first_filesz] = bytes(first_filesz)     # the ELF header and program headers go
    out[:len(head)] = head
    return bytes(out)


def main():
    if len(sys.argv) != 3:
        fail("usage: elf2macho.py <static ELF file> <Mach-O file>")
    with open(sys.argv[1], "rb") as f:
        data = convert(f.read())
    with open(sys.argv[2], "wb") as f:
        f.write(data)
    import os
    os.chmod(sys.argv[2], 0o755)


if __name__ == "__main__":
    main()
