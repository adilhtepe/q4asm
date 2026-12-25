# The part of T-HC in assembly (tests/hc_check.py builds it into a program of its own, with
# the objects of the engine): in main.o the call of linear_at from `q4asm test-linear` goes
# to hc_test.  Not a part of the engine.
.include "defs.inc"
.section .rodata
n_norm: .asciz "blk.0.norm.weight"
n_up:   .asciz "blk.0.up.weight"
.bss
.lcomm h_norm, 8
.lcomm h_down, 8
.lcomm h_x, 8
.text
# rdi = the down tensor, rsi = x (8192 floats).  Token t of HC_BT gets x rotated by 37 t
# values as its streams.  Runs hc_mix and writes for every token li, inj and xm; ends the
# program.
.globl hc_test
hc_test:
    push rbp
    mov [rip+h_down], rdi
    mov [rip+h_x], rsi
    lea rsi, [rip+n_norm]
    call find_tensor
    mov [rip+h_norm], rax
    mov rdi, HC_BT*WS_SIZE
    call alloc
    mov [rip+ws_base], rax
    mov qword ptr [rip+bt], HC_BT
    xor r8d, r8d                    # t
1:  imul rdi, r8, WS_SIZE
    add rdi, [rip+ws_base]
    add rdi, O_R
    imul rdx, r8, 37
    mov rsi, [rip+h_x]
    xor ecx, ecx
2:  lea rax, [rcx+rdx]
    and eax, 8191
    vmovss xmm0, [rsi+rax*4]
    vmovss [rdi+rcx*4], xmm0
    inc rcx
    cmp rcx, 8192
    jb 2b
    inc r8
    cmp r8, HC_BT
    jb 1b
    lea rsi, [rip+n_up]
    call find_tensor
    mov rdx, rax
    mov rdi, [rip+h_norm]
    mov rsi, [rip+h_down]
    call hc_mix
    mov rbx, [rip+ws_base]
    mov r12d, HC_BT
3:  lea rsi, [rbx+O_li]
    mov edx, 256*4
    call write_all
    lea rsi, [rbx+O_inj]
    mov edx, 16
    call write_all
    lea rsi, [rbx+O_xm]
    mov edx, 2048*4
    call write_all
    add rbx, WS_SIZE
    dec r12
    jnz 3b
    mov eax, SYS_exit
    xor edi, edi
    syscall
