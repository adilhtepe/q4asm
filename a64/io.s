# Buffered output to stdout and process exit. No libc.  AArch64; follows src/io.s.
.include "defs.inc"

.equ OUTBUF_SIZE, 65536

.bss
.lcomm outbuf, OUTBUF_SIZE
.lcomm outpos, 8

.text
.globl out_flush, out_bytes, out_cstr, out_char, out_u64, die, exit_ok

# Write the buffer to stdout. Preserves all registers except rax, x8 and t0 .. t7.
out_flush:
    LA t0, outpos
    ldr t1, [t0]
    cbz t1, 1f
    mov t2, rdi
    mov t3, rsi
    mov t4, rdx
    mov rdi, #1
    LA rsi, outbuf
    mov rdx, t1
    SYSCALL SYS_write
    str xzr, [t0]
    mov rdi, t2
    mov rsi, t3
    mov rdx, t4
1:  ret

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
2:  bl out_flush                    // too large for the buffer: write directly
    mov rdi, #1
    SYSCALL SYS_write
    POP x30
    ret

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

# rsi = zero-terminated message. Prints it to stderr and exits with status 1.
die:
    bl out_flush
    mov rdx, #0
1:  ldrb t0w, [rsi, rdx]
    cbz t0w, 2f
    add rdx, rdx, #1
    b 1b
2:  mov rdi, #2
    SYSCALL SYS_write
    mov rdi, #1
    SYSCALL SYS_exit

exit_ok:
    bl out_flush
    mov rdi, #0
    SYSCALL SYS_exit
