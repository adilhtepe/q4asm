# Buffered output to stdout and process exit. No libc.
.include "defs.inc"

.equ OUTBUF_SIZE, 65536
# The bytes of the system call instruction: where a write stood that out_write (zzio.s)
# now makes, its place is filled, so that the code behind it stays where it was.  In the
# macOS build the instruction is a call (defs.inc).
.ifdef MACOS
.equ SYSC, 5
.else
.equ SYSC, 2
.endif

.bss
.lcomm outbuf, OUTBUF_SIZE
.lcomm outpos, 8

.text
.globl out_flush, out_bytes, out_cstr, out_char, out_u64, die, exit_ok

# Write the buffer to stdout, all of it: a short write is continued, and a write that
# fails ends the program with a message and exit status 1 (out_write, zzio.s; the
# command serve goes on without the bytes).
# Preserves all registers except rax, rcx, r11.
out_flush:
    push rdi
    push rsi
    push rdx
    mov rdx, [rip+outpos]
    test rdx, rdx
    jz 1f
    lea rsi, [rip+outbuf]
    mov qword ptr [rip+outpos], 0   # before the write: a failure ends in die, which flushes
    call out_write
    .skip 5+SYSC, 0x90              # the place of the write that stood here
1:  pop rdx
    pop rsi
    pop rdi
    ret

# rsi = pointer, rdx = length. Clobbers rax, rcx, rsi, rdi, r11.
out_bytes:
    cmp rdx, OUTBUF_SIZE
    jae 2f
    mov rax, [rip+outpos]
    add rax, rdx
    cmp rax, OUTBUF_SIZE
    jbe 1f
    call out_flush
1:  lea rdi, [rip+outbuf]
    add rdi, [rip+outpos]
    mov rcx, rdx
    rep movsb
    add [rip+outpos], rdx
    ret
2:  call out_flush                  # too large for the buffer: written directly, all of it
    jmp out_write
    .skip 6+SYSC, 0xcc              # the place of the write that stood here

# rsi = zero-terminated string. Clobbers rax, rcx, rdx, rsi, rdi, r11.
out_cstr:
    xor edx, edx
1:  cmp byte ptr [rsi+rdx], 0
    je 2f
    inc rdx
    jmp 1b
2:  jmp out_bytes

# al = character. Clobbers rax, rcx, rdx, rsi, rdi, r11.
out_char:
    push rax
    mov rsi, rsp
    mov edx, 1
    call out_bytes
    pop rax
    ret

# rax = unsigned number, printed in decimal. Clobbers rax, rcx, rdx, rsi, rdi, r11.
out_u64:
    sub rsp, 40
    lea rsi, [rsp+32]
    mov ecx, 10
1:  xor edx, edx
    div rcx
    add dl, '0'
    dec rsi
    mov [rsi], dl
    test rax, rax
    jnz 1b
    lea rdx, [rsp+32]
    sub rdx, rsi
    call out_bytes
    add rsp, 40
    ret

# rsi = zero-terminated message. Prints it to stderr and exits with status 1.  The
# buffer is written first; when that fails, a message of its own precedes this one
# (die_flush, zzio.s).
die:
    call die_flush
    xor edx, edx
1:  cmp byte ptr [rsi+rdx], 0
    je 2f
    inc rdx
    jmp 1b
2:  mov eax, SYS_write
    mov edi, 2
    syscall
    mov eax, SYS_exit
    mov edi, 1
    syscall

# Writes the buffer and exits with status 0; when the buffer cannot be written, with a
# message and status 1 (out_flush).
exit_ok:
    call out_flush
    mov eax, SYS_exit
    xor edi, edi
    syscall
