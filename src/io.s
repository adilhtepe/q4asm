# Buffered output to stdout and process exit. No libc.
.include "defs.inc"

.equ OUTBUF_SIZE, 65536

.bss
.lcomm outbuf, OUTBUF_SIZE
.lcomm outpos, 8

.text
.globl out_flush, out_bytes, out_cstr, out_char, out_u64, die, exit_ok

# Write the buffer to stdout. Preserves all registers except rax, rcx, r11.
out_flush:
    push rdi
    push rsi
    push rdx
    mov rdx, [rip+outpos]
    test rdx, rdx
    jz 1f
    mov eax, SYS_write
    mov edi, 1
    lea rsi, [rip+outbuf]
    syscall
    mov qword ptr [rip+outpos], 0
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
2:  call out_flush                  # too large for the buffer: write directly
    mov eax, SYS_write
    mov edi, 1
    syscall
    ret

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

# rsi = zero-terminated message. Prints it to stderr and exits with status 1.
die:
    call out_flush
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

exit_ok:
    call out_flush
    mov eax, SYS_exit
    xor edi, edi
    syscall
