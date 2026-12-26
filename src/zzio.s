# Standard output without silent loss: the write that out_flush and out_bytes (io.s) and
# write_all (util.s) end in.
#
# Until this file out_flush and the direct write of out_bytes did not read what the
# system call returned: a full disk or a closed pipe gave a short output and exit status
# 0, and a write that took a part of the bytes lost the rest.  out_write writes all of
# its bytes: it goes on after a short write, makes a write again that a signal
# interrupted, and ends the program on any other failure, with a message on stderr and
# exit status 1 (but not the command serve: see out_write).
#
# io.s and util.s lie before the kernels in the link and cannot grow (docs/agent-
# engineering.md, Code placement).  They reach this file through instructions that take
# the place of instructions of the same length: in out_flush, out_bytes and write_all the
# system call became a call of or a jump to out_write, and die calls die_flush where it
# called out_flush.  The file is linked last: its name sorts behind zk_vnni.s (a z file
# that sorts before the zk_*.s files moves their kernels).  As in zenv.s the message lies
# in .text and the variable in zvars, so that .rodata, .data and .bss keep their sizes.
.include "defs.inc"

.section zvars,"aw",@nobits
.balign 8
out_dying:  .skip 8                 # 1: die is running (die_flush)
out_serves: .skip 8                 # 1: the command is serve (main.s sets it)

.text
e_out:      .ascii "q4asm: cannot write to standard output\n"
.equ e_out_n, . - e_out
            .byte 0

.globl out_write, die_flush, out_serves

# Write rdx bytes at rsi to stdout, all of them, past the output buffer (the caller has
# flushed it).  A short write is continued; a write that a signal interrupted (EINTR) is
# made again.  Any other failure, and a write that takes nothing, ends the program
# through die with the message e_out; inside die (die_flush) the message is written here
# and the routine returns, so that die goes on to its own message and exit status 1.
# One exception, the command serve (out_serves): it does not end because its standard
# output is gone (a full disk, a journal that restarted, a closed pipe), neither while it
# listens nor before, where keep_read (gen.s) reports the kept conversations; what it
# writes there is dropped, as the lines of its log on stderr are.  It does not make an
# interrupted write again either: its stop signals come without SA_RESTART (http.s), and
# a write to a full pipe that is made again would keep it from stopping.
# Clobbers rax, rcx, rsi, rdi, r11; rdx is kept.
out_write:
    push rdx
1:  test rdx, rdx
    jz 3f
    mov eax, SYS_write
    mov edi, 1
    syscall
    test rax, rax
    jle 2f
    add rsi, rax
    sub rdx, rax
    jmp 1b
2:  cmp qword ptr [rip+out_serves], 0
    jne 3f                          # serve: the rest is dropped, also after a stop signal
    cmp rax, -4                     # EINTR: nothing was written
    je 1b
    lea rsi, [rip+e_out]
    cmp qword ptr [rip+out_dying], 0
    je die                          # (die does not return: what is on the stack stays)
    mov eax, SYS_write
    mov edi, 2
    mov edx, e_out_n
    syscall
3:  pop rdx
    ret

# The flush that die begins with: out_flush, but a buffer that cannot be written is
# reported by out_write without ending the program there, and die still writes the
# message it was called with.  Preserves all registers except rax, rcx, r11.
die_flush:
    mov qword ptr [rip+out_dying], 1
    jmp out_flush

# ld begins the variables at a page only where that takes fewer pages than beginning them
# where the constants end; elsewhere every variable lies in another place of its page than
# in the build that was measured.  These bytes, the last of the program and never touched,
# make it so: the variables then end shortly before the end of a page (T-PLACE compares
# where .data begins).
.section zvars,"aw",@nobits
.skip 3000 - 560 - 712              # (560: the variables of zpark.s, 712: of zserve.s)
