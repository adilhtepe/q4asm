# Buffered output to stdout and process exit. No libc.  AArch64; follows src/io.s.
.include "defs.inc"

.equ OUTBUF_SIZE, 65536

.bss
.lcomm outbuf, OUTBUF_SIZE
.lcomm outpos, 8
.lcomm out_dying, 8                 // 1: die is running (die_flush)

.section .rodata
e_out:      .ascii "q4asm: cannot write to standard output\n"
.equ e_out_n, . - e_out
            .byte 0

.text
.globl out_flush, out_bytes, out_cstr, out_char, out_u64, die, exit_ok, out_write

# Write the buffer to stdout, all of it: a short write is continued, and a write that
# fails ends the program with a message and exit status 1 (out_write).
# Preserves all registers except rax, x8 and t0 .. t7.
out_flush:
    LA t0, outpos
    ldr t1, [t0]
    cbz t1, 1f
    stp x30, rdi, [sp, #-32]!
    stp rsi, rdx, [sp, #16]
    str xzr, [t0]                   // before the write: a failure ends in die, which flushes
    LA rsi, outbuf
    mov rdx, t1
    bl out_write
    ldp rsi, rdx, [sp, #16]
    ldp x30, rdi, [sp], #32
1:  ret

# Write rdx bytes at rsi to stdout, all of them, past the output buffer (the caller has
# flushed it).  A short write is continued; a write that a signal interrupted (EINTR) is
# made again.  Any other failure, and a write that takes nothing, ends the program
# through die with the message e_out; inside die (die_flush) the message is written here
# and the routine returns, so that die goes on to its own message and exit status 1.
# (src/zzio.s has this routine and die_flush: src/io.s cannot grow.  Its exception for the
# command serve is not here: the port has no server.)
# Clobbers rax, rsi, rdi, x8, t0, t5, t6; rdx is kept.
out_write:
    mov t5, rdx
1:  cbz rdx, 3f
    mov rdi, #1
    SYSCALL SYS_write
    cmp rax, #0
    b.le 2f
    add rsi, rsi, rax
    sub rdx, rdx, rax
    b 1b
2:  cmn rax, #4                     // EINTR: nothing was written
    b.eq 1b
    LA rsi, e_out
    LA t0, out_dying
    ldr t0, [t0]
    cbz t0, die                     // (die does not return)
    mov rdi, #2
    mov rdx, #e_out_n
    SYSCALL SYS_write
3:  mov rdx, t5
    ret

# The flush that die begins with: out_flush, but a buffer that cannot be written is
# reported by out_write without ending the program there, and die still writes the
# message it was called with.  Preserves all registers except rax, x8 and t0 .. t7.
die_flush:
    LA t0, out_dying
    mov t1, #1
    str t1, [t0]
    b out_flush

# rsi = pointer, rdx = length. Clobbers rax, rcx, rsi, rdi, r11.
out_bytes:
    PUSH x30
    cmp rdx, #OUTBUF_SIZE
    b.hs 2f
    LA t0, outpos
    ldr rax, [t0]
    add rax, rax, rdx
    cmp rax, #OUTBUF_SIZE
    b.ls 1f
    bl out_flush
1:  LA t0, outpos
    ldr t1, [t0]
    LA rdi, outbuf
    add rdi, rdi, t1
    mov rcx, rdx
    cbz rcx, 4f
3:  ldrb t2w, [rsi], #1             // rep movsb
    strb t2w, [rdi], #1
    subs rcx, rcx, #1
    b.ne 3b
4:  add t1, t1, rdx
    str t1, [t0]
    POP x30
    ret
2:  bl out_flush                    // too large for the buffer: written directly, all of it
    POP x30
    b out_write

# rsi = zero-terminated string. Clobbers rax, rcx, rdx, rsi, rdi, r11.
out_cstr:
    mov rdx, #0
1:  ldrb t0w, [rsi, rdx]
    cbz t0w, 2f
    add rdx, rdx, #1
    b 1b
2:  b out_bytes

# The low byte of rax = character. Clobbers rcx, rdx, rsi, rdi, r11; rax is kept.
out_char:
    stp x30, rax, [sp, #-16]!
    add rsi, sp, #8
    mov rdx, #1
    bl out_bytes
    ldp x30, rax, [sp], #16
    ret

# rax = unsigned number, printed in decimal. Clobbers rax, rcx, rdx, rsi, rdi, r11.
out_u64:
    sub sp, sp, #48
    str x30, [sp, #40]
    add rsi, sp, #32
    mov rcx, #10
1:  udiv t0, rax, rcx
    msub rdx, t0, rcx, rax
    mov rax, t0
    add edx, edx, #'0'
    strb edx, [rsi, #-1]!
    cbnz rax, 1b
    add rdx, sp, #32
    sub rdx, rdx, rsi
    bl out_bytes
    ldr x30, [sp, #40]
    add sp, sp, #48
    ret

# rsi = zero-terminated message. Prints it to stderr and exits with status 1.  The
# buffer is written first; when that fails, a message of its own precedes this one
# (die_flush).
die:
    bl die_flush
    mov rdx, #0
1:  ldrb t0w, [rsi, rdx]
    cbz t0w, 2f
    add rdx, rdx, #1
    b 1b
2:  mov rdi, #2
    SYSCALL SYS_write
    mov rdi, #1
    SYSCALL SYS_exit

# Writes the buffer and exits with status 0; when the buffer cannot be written, with a
# message and status 1 (out_flush).
exit_ok:
    bl out_flush
    mov rdi, #0
    SYSCALL SYS_exit
