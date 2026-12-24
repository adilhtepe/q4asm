# q4asm entry point, AArch64 port.  Follows src/main.s; the commands that are ported:
#   q4asm list <files...>                     print the tensor table
#   q4asm dequant <tensor> <max> <files...>   write the first <max> elements as raw f32
#   q4asm test-exp                            write exp(x) as raw f32 for x = -90, -89.99, .. 90
# Every other command of src/main.s ends with the usage text, and so does an option before
# the command (-t, -b, --lora, ...: none is read yet).  The usage text names what this
# build has, so it is not the one of src/main.s.  docs/arm64.md says what is ported and
# what is next.
.include "defs.inc"

.section .rodata
s_usage:    .ascii "usage: q4asm <command>; commands of the AArch64 port so far:\n"
            .ascii "       q4asm list <model.gguf> [<second split file>]\n"
            .ascii "       q4asm dequant <tensor> <max elements> <model.gguf> [<second split file>]\n"
            .asciz "       q4asm test-exp\n"
s_list:     .asciz "list"
s_dequant:  .asciz "dequant"
s_texp:     .asciz "test-exp"
e_notensor: .asciz "q4asm: no tensor of that name\n"
.balign 4
f_step:     .float 0.01
f_m90:      .float -90.0

.text
.globl _start
_start:
    ldr rbx, [sp]                   // argc
    add rbp, sp, #8                 // argv
    cmp rbx, #2
    b.lo .Lusage
    ldr rsi, [rbp, #8]
    LA rdi, s_texp
    bl str_eq
    b.eq .Lcmd_texp
    cmp rbx, #3
    b.lo .Lusage
    ldr rsi, [rbp, #8]
    LA rdi, s_list
    bl str_eq
    b.eq .Lcmd_list
    ldr rsi, [rbp, #8]
    LA rdi, s_dequant
    bl str_eq
    b.eq .Lcmd_dequant
.Lusage:
    LA rsi, s_usage
    b die

.Lcmd_texp:
    mov rdi, #(18001*4) & 0xffff
    movk rdi, #(18001*4) >> 16, lsl #16
    bl alloc
    mov r15, rax
    mov r12d, #0
    LA t0, f_step
    ldr s8, [t0]
    ldr s9, [t0, #4]
    mov r13d, #18001
1:  scvtf s0, r12d
    fmul s0, s0, s8
    fadd s0, s0, s9
    bl expf
    str s0, [r15, r12, lsl #2]
    add r12d, r12d, #1
    cmp r12d, r13d
    b.lo 1b
    mov rsi, r15
    mov rdx, #(18001*4) & 0xffff
    movk rdx, #(18001*4) >> 16, lsl #16
    bl write_all
    b exit_ok

.Lcmd_list:
    LA t0, opt_list
    mov t1, #1
    str t1, [t0]
    mov r12, #2
    bl load_files
    b exit_ok

.Lcmd_dequant:
    cmp rbx, #5
    b.lo .Lusage
    mov r12, #4
    bl load_files
    ldr rsi, [rbp, #16]
    bl find_tensor
    cbz rax, .Lnotensor
    mov r13, rax                    // table entry
    ldr rsi, [rbp, #24]
    bl parse_u64
    mov r14, rax
    mov rdi, r13
    bl tensor_count
    cmp r14, rax
    csel r14, rax, r14, hi
    and r14, r14, #-256             // whole blocks only
    lsl rdi, r14, #2
    bl alloc
    mov r15, rax
    ldr edi, [r13, #T_TYPE]
    ldr rsi, [r13, #T_DATA]
    mov rdx, r15
    mov rcx, r14
    bl dequant
    mov rsi, r15
    lsl rdx, r14, #2
    bl write_all
    b exit_ok
.Lnotensor:
    LA rsi, e_notensor
    b die

# Load argv[r12 .. argc-1] as model files.
load_files:
    PUSH x30
1:  cmp r12, rbx
    b.hs 2f
    ldr rdi, [rbp, r12, lsl #3]
    bl gguf_load
    add r12, r12, #1
    b 1b
2:  POP x30
    ret
