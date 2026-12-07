# q4asm entry point.
#   q4asm list <files...>                     print the tensor table
#   q4asm dequant <tensor> <max> <files...>   write the first <max> elements as raw f32
#   q4asm test-linear <tensor> <files...>     write W x as raw f32, x[i] = ((37 i) mod 101 - 50) / 50
#   q4asm test-exp                            write exp(x) as raw f32 for x = -90, -89.99, .. 90
.include "defs.inc"

.section .rodata
s_usage:    .ascii "usage: q4asm list <model.gguf> [<second split file>]\n"
            .asciz "       q4asm dequant <tensor> <max elements> <model.gguf> [<second split file>]\n"
s_list:     .asciz "list"
s_dequant:  .asciz "dequant"
s_tlinear:  .asciz "test-linear"
s_texp:     .asciz "test-exp"
.balign 4
f_50:       .float 50.0
f_step:     .float 0.01
f_m90:      .float -90.0
e_notensor: .asciz "q4asm: no tensor of that name\n"

.text
.globl _start
_start:
    mov rbx, [rsp]                  # argc
    lea rbp, [rsp+8]                # argv
    cmp rbx, 2
    jb .Lusage
    mov rsi, [rbp+8]
    lea rdi, [rip+s_texp]
    call str_eq
    je .Lcmd_texp
    cmp rbx, 3
    jb .Lusage
    mov rsi, [rbp+8]
    lea rdi, [rip+s_list]
    call str_eq
    je .Lcmd_list
    mov rsi, [rbp+8]
    lea rdi, [rip+s_dequant]
    call str_eq
    je .Lcmd_dequant
    mov rsi, [rbp+8]
    lea rdi, [rip+s_tlinear]
    call str_eq
    je .Lcmd_tlinear
.Lusage:
    lea rsi, [rip+s_usage]
    jmp die

.Lcmd_tlinear:
    cmp rbx, 4
    jb .Lusage
    mov r12d, 3
    call load_files
    mov rsi, [rbp+16]
    call find_tensor
    test rax, rax
    jz .Lnotensor
    mov r13, rax
    mov rdi, [r13+T_DIMS]
    shl rdi, 2
    call alloc
    mov r14, rax                    # x
    xor ecx, ecx
1:  cmp rcx, [r13+T_DIMS]
    jae 2f
    imul rax, rcx, 37
    xor edx, edx
    mov esi, 101
    div rsi
    sub rdx, 50
    vcvtsi2ss xmm0, xmm0, rdx
    vdivss xmm0, xmm0, [rip+f_50]
    vmovss [r14+rcx*4], xmm0
    inc rcx
    jmp 1b
2:  mov rdi, [r13+T_DIMS+8]
    shl rdi, 2
    call alloc
    mov r15, rax                    # y
    mov rdi, r13
    mov rsi, r14
    mov rdx, r15
    call linear
    mov rsi, r15
    mov rdx, [r13+T_DIMS+8]
    shl rdx, 2
    call write_all
    jmp exit_ok

.Lcmd_texp:
    mov edi, 18001*4
    call alloc
    mov r15, rax
    xor r12d, r12d
1:  vcvtsi2ss xmm0, xmm0, r12d
    vmulss xmm0, xmm0, [rip+f_step]
    vaddss xmm0, xmm0, [rip+f_m90]
    call expf
    vmovss [r15+r12*4], xmm0
    inc r12d
    cmp r12d, 18001
    jb 1b
    mov rsi, r15
    mov edx, 18001*4
    call write_all
    jmp exit_ok

.Lcmd_list:
    mov qword ptr [rip+opt_list], 1
    mov r12d, 2
    call load_files
    jmp exit_ok

.Lcmd_dequant:
    cmp rbx, 5
    jb .Lusage
    mov r12d, 4
    call load_files
    mov rsi, [rbp+16]
    call find_tensor
    test rax, rax
    jz .Lnotensor
    mov r13, rax                    # table entry
    mov rsi, [rbp+24]
    call parse_u64
    mov r14, rax
    mov rdi, r13
    call tensor_count
    cmp r14, rax
    cmova r14, rax
    and r14, -256                   # whole blocks only
    lea rdi, [r14*4]
    call alloc
    mov r15, rax
    mov edi, [r13+T_TYPE]
    mov rsi, [r13+T_DATA]
    mov rdx, r15
    mov rcx, r14
    call dequant
    mov rsi, r15
    lea rdx, [r14*4]
    call write_all
    jmp exit_ok
.Lnotensor:
    lea rsi, [rip+e_notensor]
    jmp die

# Load argv[r12 .. argc-1] as model files.
load_files:
1:  cmp r12, rbx
    jae 2f
    mov rdi, [rbp+r12*8]
    call gguf_load
    inc r12
    jmp 1b
2:  ret
