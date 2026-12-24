# q4asm entry point, AArch64 port.  Follows src/main.s; the commands that are ported:
#   q4asm list <files...>                     print the tensor table
#   q4asm dequant <tensor> <max> <files...>   write the first <max> elements as raw f32
#   q4asm test-exp                            write exp(x) as raw f32 for x = -90, -89.99, .. 90
#   q4asm test-math <file>                    the functions of math2.s and vec.s on the floats of a file
# Every other command of src/main.s ends with the usage text, and so does an option before
# the command (-t, -b, --lora, ...: none is read yet).  The usage text names what this
# build has, so it is not the one of src/main.s.  docs/arm64.md says what is ported and
# what is next.
.include "defs.inc"

.section .rodata
s_usage:    .ascii "usage: q4asm <command>; commands of the AArch64 port so far:\n"
            .ascii "       q4asm list <model.gguf> [<second split file>]\n"
            .ascii "       q4asm dequant <tensor> <max elements> <model.gguf> [<second split file>]\n"
            .ascii "       q4asm test-exp\n"
            .asciz "       q4asm test-math <file of f32>\n"
s_list:     .asciz "list"
s_dequant:  .asciz "dequant"
s_texp:     .asciz "test-exp"
s_tmath:    .asciz "test-math"
e_notensor: .asciz "q4asm: no tensor of that name\n"
.balign 4
f_step:     .float 0.01
f_m90:      .float -90.0
tm_eps:     .float 1.0e-6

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
    ldr rsi, [rbp, #8]
    LA rdi, s_tmath
    bl str_eq
    b.eq .Lcmd_tmath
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

# q4asm test-math <file>: the functions of math2.s and vec.s on the N floats x of a file
# (N at least 40), for a check against an oracle (T-MATH).  M = N rounded down to a multiple
# of 8, Q = N / 4 rounded down to one.  Writes, as raw f32 and in this order:
#   sigmoidf(x[i]), siluf(x[i]), softplusf(x[i])     N values each
#   sincos(|x[i]|)                                   N pairs: sin, cos
#   vec_silu, vec_sigmoid of x; swiglu(x, x)         N values each
#   vec_mul(x, x)                                    M values
#   vec_scale of x by x[0]                           N values
#   rms_norm of x[0 .. M) without weights            M values, then the scale it returns
#   rms_norm of x[0 .. M) with the weights x         M values, then the scale
#   rms_norm4 of x[0 .. 4Q) with the weights x       4 Q values
#   f16_round of x[0 .. M)                           M values
# The norms take eps = 1e-6.  As .Lcmd_tmath of src/main.s.
.Lcmd_tmath:
    ldr rdi, [rbp, #16]
    bl map_file
    mov r12, rax                    // x
    lsr r13, rdx, #2                // N
    cmp r13, #40
    b.lo .Lusage
    lsl rdi, r13, #3
    add rdi, rdi, #64
    bl alloc
    mov r14, rax                    // the results of one function
    LA r15, sigmoidf
    bl tm_scalar
    LA r15, siluf
    bl tm_scalar
    LA r15, softplusf
    bl tm_scalar
    mov rbx, #0
1:  ldr s0, [r12, rbx, lsl #2]
    fabs s0, s0
    bl sincos
    add t0, r14, rbx, lsl #3
    stp s0, s1, [t0]
    add rbx, rbx, #1
    cmp rbx, r13
    b.lo 1b
    lsl rdx, r13, #3
    bl tm_out
    bl tm_copy
    mov rsi, r14
    mov rcx, r13
    bl vec_silu
    lsl rdx, r13, #2
    bl tm_out
    bl tm_copy
    mov rsi, r14
    mov rcx, r13
    bl vec_sigmoid
    lsl rdx, r13, #2
    bl tm_out
    bl tm_copy
    mov rsi, r14
    mov rdx, r12
    mov rcx, r13
    bl swiglu
    lsl rdx, r13, #2
    bl tm_out
    and rbp, r13, #-8               // M
    bl tm_copy
    mov rsi, r14
    mov rdx, r12
    mov rcx, rbp
    bl vec_mul
    lsl rdx, rbp, #2
    bl tm_out
    bl tm_copy
    ldr s0, [r12]
    mov rsi, r14
    mov rcx, r13
    bl vec_scale
    lsl rdx, r13, #2
    bl tm_out
    mov rsi, r12
    mov rdx, r14
    mov rcx, rbp
    mov r8, #0
    LA t0, tm_eps
    ldr s0, [t0]
    bl rms_norm
    str s0, [r14, rbp, lsl #2]
    lsl rdx, rbp, #2
    add rdx, rdx, #4
    bl tm_out
    mov rsi, r12
    mov rdx, r14
    mov rcx, rbp
    mov r8, r12
    LA t0, tm_eps
    ldr s0, [t0]
    bl rms_norm
    str s0, [r14, rbp, lsl #2]
    lsl rdx, rbp, #2
    add rdx, rdx, #4
    bl tm_out
    lsr rbx, r13, #2
    and rbx, rbx, #-8               // Q
    mov rsi, r12
    mov rdx, r14
    mov rcx, rbx
    mov r8, r12
    LA t0, tm_eps
    ldr s0, [t0]
    bl rms_norm4
    lsl rdx, rbx, #4
    bl tm_out
    bl tm_copy
    mov rsi, r14
    mov rcx, rbp
    bl f16_round
    lsl rdx, rbp, #2
    bl tm_out
    b exit_ok
# r15 = a function of s0: its value for every x, written.  Clobbers what it clobbers, rbx.
tm_scalar:
    PUSH x30
    mov rbx, #0
1:  ldr s0, [r12, rbx, lsl #2]
    blr r15
    str s0, [r14, rbx, lsl #2]
    add rbx, rbx, #1
    cmp rbx, r13
    b.lo 1b
    lsl rdx, r13, #2
    POP x30
tm_out:                             // write rdx bytes of the results
    mov rsi, r14
    b write_all
tm_copy:                            // x to where the results go
    mov rdi, r14
    mov rsi, r12
    mov rcx, r13
    b vec_copy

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
