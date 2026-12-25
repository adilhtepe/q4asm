# q4asm entry point, AArch64 port.  Follows src/main.s; the commands that are ported:
#   q4asm list <files...>                     print the tensor table
#   q4asm dequant <tensor> <max> <files...>   write the first <max> elements as raw f32
#   q4asm test-exp                            write exp(x) as raw f32 for x = -90, -89.99, .. 90
#   q4asm test-math <file>                    the functions of math2.s and vec.s on the floats of a file
#   q4asm test-linear <tensor> <files...>     write W x as raw f32, x[i] = ((37 i) mod 101 - 50) / 50
#   q4asm test-linear-at <tensor> <first> <count> <files...>   the same for rows first .. first + count - 1
#   q4asm test-lookup <tensor> <row> <files...>   a dequantized row of a lookup table, with its adapters
#   q4asm tokenize <text> <files...>          the token ids of a text
#   q4asm test-pool                           the thread pool against itself (a64/pooltest.s; not in src/)
# Options before the command, in this order: -t <threads> (1 to 64; 2 if not given, the
# cores of the machine the port was begun for), -b <activations of test-linear> (1 to 128),
# then any number of --lora <adapter.gguf> and --lora-scaled <adapter.gguf> <scale>.
# A number is read up to the first character that is no digit (parse_u64); src/main.s
# refuses such a word, and takes its options in any order.
# Every other command of src/main.s ends with the usage text, and so does any other option
# (-s, -l, -k, ...: not read yet).  The usage text names what this build has, so it is
# not the one of src/main.s.  docs/arm64.md says what is ported and what is next.
.include "defs.inc"

.section .rodata
s_usage:    .ascii "usage: q4asm [-t <threads>] [-b <activations>] [--lora <adapter.gguf> ...] <command>; commands of the AArch64 port so far:\n"
            .ascii "       q4asm list <model.gguf> [<second split file>]\n"
            .ascii "       q4asm dequant <tensor> <max elements> <model.gguf> [<second split file>]\n"
            .ascii "       q4asm test-exp\n"
            .ascii "       q4asm test-math <file of f32>\n"
            .ascii "       q4asm test-linear <tensor> <model.gguf> [<second split file>]\n"
            .ascii "       q4asm test-linear-at <tensor> <first row> <rows> <model.gguf> [<second split file>]\n"
            .ascii "       q4asm test-lookup <tensor> <row> <model.gguf> [<second split file>]\n"
            .ascii "       q4asm [--lora-scaled <adapter.gguf> <scale>] <command>\n"
            .ascii "       q4asm tokenize <text> <model.gguf> [<second split file>]\n"
            .asciz "       q4asm test-pool\n"
s_list:     .asciz "list"
s_dequant:  .asciz "dequant"
s_texp:     .asciz "test-exp"
s_tmath:    .asciz "test-math"
s_tlinear:  .asciz "test-linear"
s_tpool:    .asciz "test-pool"
s_tlookup:  .asciz "test-lookup"
s_tokenize: .asciz "tokenize"
s_lora:     .asciz "--lora"
s_lora_scaled: .asciz "--lora-scaled"
s_tlinear_at: .asciz "test-linear-at"
e_notensor: .asciz "q4asm: no tensor of that name\n"
s_nomulti:  .ascii "q4asm: these rows have no kernel for several activations\n"
.equ s_nomulti_n, . - s_nomulti
.balign 4
f_step:     .float 0.01
f_m90:      .float -90.0
tm_eps:     .float 1.0e-6
f_50:       .float 50.0

.bss
.lcomm batch_n, 8
.lcomm test_first, 8
.lcomm test_count, 8

.text
.globl _start
_start:
    ldr rbx, [sp]                   // argc
    add rbp, sp, #8                 // argv
    cmp rbx, #2
    b.lo .Lusage
    LA t0, batch_n
    mov t1, #1
    str t1, [t0]
    mov r14, #2                     // threads: the cores of the machine the port was begun for
    ldr rsi, [rbp, #8]
    ldrh t0w, [rsi]
    mov t1w, #0x742d                // "-t"
    cmp t0w, t1w
    b.ne 1f
    ldrb t0w, [rsi, #2]
    cbnz t0w, 1f
    cmp rbx, #4
    b.lo .Lusage
    ldr rsi, [rbp, #16]
    bl parse_u64
    mov r14, rax
    add rbp, rbp, #16               // drop the option from the argument list
    sub rbx, rbx, #2
1:  ldr rsi, [rbp, #8]
    ldrh t0w, [rsi]
    mov t1w, #0x622d                // "-b": activations of test-linear
    cmp t0w, t1w
    b.ne 2f
    ldrb t0w, [rsi, #2]
    cbnz t0w, 2f
    cmp rbx, #4
    b.lo .Lusage
    ldr rsi, [rbp, #16]
    bl parse_u64
    cbz rax, .Lusage
    cmp rax, #TMAX
    b.hi .Lusage
    LA t0, batch_n
    str rax, [t0]
    add rbp, rbp, #16
    sub rbx, rbx, #2
2:
66: ldr rsi, [rbp, #8]
    LA rdi, s_lora
    bl str_eq
    b.ne 68f
    cmp rbx, #4
    b.lo .Lusage
    ldr rdi, [rbp, #16]
    fmov s0, #1.0
    bl lora_register
    add rbp, rbp, #16
    sub rbx, rbx, #2
    b 66b
68: ldr rsi, [rbp, #8]
    LA rdi, s_lora_scaled
    bl str_eq
    b.ne 67f
    cmp rbx, #5
    b.lo .Lusage
    ldr rsi, [rbp, #24]
    bl js_valid
    cmp eax, #3
    b.ne .Lusage
    ldr rsi, [rbp, #24]
    bl js_ws
    bl js_num
    fcvt s0, d0
    fmov eax, s0
    and eax, eax, #0x7fffffff
    mov t0w, #0x7f800000
    cmp eax, t0w
    b.hs .Lusage
    ldr rdi, [rbp, #16]
    bl lora_register
    add rbp, rbp, #24
    sub rbx, rbx, #3
    b 66b
67: mov rdi, r14
    bl pool_init
    ldr rsi, [rbp, #8]
    LA rdi, s_texp
    bl str_eq
    b.eq .Lcmd_texp
    ldr rsi, [rbp, #8]
    LA rdi, s_tpool
    bl str_eq
    b.eq pool_test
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
    ldr rsi, [rbp, #8]
    LA rdi, s_tlinear
    bl str_eq
    b.eq .Lcmd_tlinear
    ldr rsi, [rbp, #8]
    LA rdi, s_tlinear_at
    bl str_eq
    b.eq .Lcmd_tlinear_at
    ldr rsi, [rbp, #8]
    LA rdi, s_tlookup
    bl str_eq
    b.eq .Lcmd_tlookup
    ldr rsi, [rbp, #8]
    LA rdi, s_tokenize
    bl str_eq
    b.eq .Lcmd_tokenize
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

.Lcmd_tlinear_at:
    cmp rbx, #6
    b.lo .Lusage
    ldr rsi, [rbp, #24]
    bl parse_u64
    LA t0, test_first
    str rax, [t0]
    ldr rsi, [rbp, #32]
    bl parse_u64
    cbz rax, .Lusage
    LA t0, test_count
    str rax, [t0]
    mov r12, #5
    b .Ltest_linear
.Lcmd_tlinear:
    cmp rbx, #4
    b.lo .Lusage
    mov r12, #3
.Ltest_linear:
    bl load_files
    ldr rsi, [rbp, #16]
    bl find_tensor
    cbz rax, .Lnotensor
    mov r13, rax
    LA t0, test_count
    ldr rax, [t0]
    cbnz rax, 3f
    ldr rax, [r13, #T_DIMS+8]
    str rax, [t0]
3:  LA t0, test_first
    ldr rax, [t0]
    ldr t1, [r13, #T_DIMS+8]
    udiv t2, rax, t1                // which matrix of a stack, and the row in it
    msub rdx, t2, t1, rax
    ldr t3, [r13, #T_DIMS+16]
    cmp t2, t3
    b.hs .Lusage
    LA t0, test_count
    ldr t0, [t0]
    adds rdx, rdx, t0
    b.cs .Lusage
    cmp rdx, t1
    b.hi .Lusage
    LA t0, batch_n
    ldr t0, [t0]
    cmp t0, #1
    b.hi .Ltest_linear_b
    ldr rdi, [r13, #T_DIMS]
    lsl rdi, rdi, #2
    bl alloc
    mov r14, rax                    // x
    mov rcx, #0
    LA t0, f_50
    ldr s1, [t0]
    mov t1, #37
    mov t2, #101
    ldr t3, [r13, #T_DIMS]
1:  cmp rcx, t3
    b.hs 2f
    mul rax, rcx, t1
    udiv t4, rax, t2
    msub rdx, t4, t2, rax
    sub rdx, rdx, #50
    scvtf s0, rdx
    fdiv s0, s0, s1
    str s0, [r14, rcx, lsl #2]
    add rcx, rcx, #1
    b 1b
2:  LA t0, test_count
    ldr rdi, [t0]
    lsl rdi, rdi, #2
    bl alloc
    mov r15, rax                    // y
    mov rdi, r13
    mov rsi, r14
    mov rdx, r15
    LA t0, test_first
    ldr rcx, [t0]
    LA t0, test_count
    ldr r8, [t0]
    bl linear_at
    mov rsi, r15
    LA t0, test_count
    ldr rdx, [t0]
    lsl rdx, rdx, #2
    bl write_all
    b exit_ok

# test-linear and test-linear-at with -b N, N > 1: the same rows against N activations,
# activation k being x[i] = ((37 i + 11 k) mod 101 - 50) / (50 + 10 ((i / 256 + 3 k) mod 7)),
# so that the blocks of 256 and the activations differ in their scales.  First as one
# product with N pairs, then as N products of one pair.  Writes the N results of the
# first, then the N of the second; the two halves must be the same bit for bit.  Where
# the type of the rows has no kernel for several activations (Q8_0, IQ4_NL, short rows),
# the first product is N passes too, and a line on standard error says so.  r13 = the
# tensor.  As .Ltest_linear_b of src/main.s.
.Ltest_linear_b:
    LA t0, batch_n
    ldr rbx, [t0]                   // N (argc is not needed any more)
    LA t0, test_count
    ldr rbp, [t0]                   // rows (nor argv)
    ldr rdi, [r13, #T_DIMS]
    mul rdi, rdi, rbx
    lsl rdi, rdi, #2
    bl alloc
    mov r14, rax                    // x of every activation
    mov rdi, rax
    mov r12, #0                     // k
    mov t1, #37
    mov t2, #101
    mov t3, #11
    mov t5, #7
    mov t6, #10
1:  mov rcx, #0
2:  ldr t4, [r13, #T_DIMS]
    cmp rcx, t4
    b.hs 3f
    mul rax, rcx, t1
    madd rax, r12, t3, rax
    udiv t4, rax, t2
    msub rdx, t4, t2, rax
    sub rdx, rdx, #50
    scvtf s0, rdx
    lsr rax, rcx, #8
    add rdx, r12, r12, lsl #1
    add rax, rax, rdx
    udiv t4, rax, t5
    msub rdx, t4, t5, rax
    mul rdx, rdx, t6
    add rdx, rdx, #50
    scvtf s1, rdx
    fdiv s0, s0, s1
    str s0, [rdi], #4
    add rcx, rcx, #1
    b 2b
3:  add r12, r12, #1
    cmp r12, rbx
    b.lo 1b
    mul rdi, rbp, rbx
    lsl rdi, rdi, #3
    bl alloc
    mov r15, rax                    // y: 2 N vectors
    mov rdi, r13
    bl mv_begin
    LA t0, mv_kern_m
    ldr t0, [t0]
    cbnz t0, 40f
    mov rdi, #2
    LA rsi, s_nomulti
    mov rdx, #s_nomulti_n
    SYSCALL SYS_write
40: mov r12, #0
4:  ldr rsi, [r13, #T_DIMS]
    lsl rsi, rsi, #2
    madd rsi, rsi, r12, r14
    mov rdi, r12
    bl mv_act
    add r12, r12, #1
    cmp r12, rbx
    b.lo 4b
    mov rdi, r13
    LA t0, test_first
    ldr rsi, [t0]
    mov rdx, rbp
    bl mv_seg
    mov r12, #0
5:  lsl rsi, rbp, #2
    madd rsi, rsi, r12, r15
    mov rdi, r12
    bl mv_pair
    add r12, r12, #1
    cmp r12, rbx
    b.lo 5b
    bl mv_run
    mov r12, #0                     // a product for every activation
6:  mov rdi, r13
    bl mv_begin
    ldr rsi, [r13, #T_DIMS]
    lsl rsi, rsi, #2
    madd rsi, rsi, r12, r14
    mov rdi, #0
    bl mv_act
    mov rdi, r13
    LA t0, test_first
    ldr rsi, [t0]
    mov rdx, rbp
    bl mv_seg
    add rsi, rbx, r12
    mul rsi, rsi, rbp
    add rsi, r15, rsi, lsl #2
    mov rdi, #0
    bl mv_pair
    bl mv_run
    add r12, r12, #1
    cmp r12, rbx
    b.lo 6b
    mov rsi, r15
    mul rdx, rbp, rbx
    lsl rdx, rdx, #3
    bl write_all
    b exit_ok

# tokenize <text> <files...>: print the token ids.
.Lcmd_tokenize:
    cmp rbx, #4
    b.lo .Lusage
    mov r12, #3
    bl load_files
    bl tok_init
    mov rdi, #4 << 20
    bl alloc
    mov r13, rax
    ldr rsi, [rbp, #16]
    mov rdx, #0
1:  ldrb t0w, [rsi, rdx]
    cbz t0w, 2f
    add rdx, rdx, #1
    b 1b
2:  mov rdi, r13
    mov rcx, #1 << 20
    bl tok_encode
    mov r14, rax
    mov r12, #0
3:  cmp r12, r14
    b.hs 4f
    ldr eax, [r13, r12, lsl #2]
    bl out_u64
    mov eax, #' '
    bl out_char
    add r12, r12, #1
    b 3b
4:  mov eax, #10
    bl out_char
    b exit_ok

# test-lookup <tensor> <row> <files...>: dequantized embedding plus LoRA.
.Lcmd_tlookup:
    cmp rbx, #5
    b.lo .Lusage
    ldr rsi, [rbp, #24]
    bl parse_u64
    mov r14, rax
    mov r12, #4
    bl load_files
    ldr rsi, [rbp, #16]
    bl find_tensor
    cbz rax, .Lnotensor
    mov r13, rax
    ldr t0, [r13, #T_DIMS+8]
    cmp r14, t0
    b.hs .Lusage
    ldr rdi, [r13, #T_DIMS]
    lsl rdi, rdi, #2
    bl alloc
    mov r15, rax
    ldr edi, [r13, #T_TYPE]
    ldr rsi, [r13, #T_DIMS]
    bl type_row_bytes
    mul rax, rax, r14
    ldr rsi, [r13, #T_DATA]
    add rsi, rsi, rax
    ldr edi, [r13, #T_TYPE]
    mov rdx, r15
    ldr rcx, [r13, #T_DIMS]
    bl dequant
    mov rdi, r13
    mov rsi, r14
    mov rdx, r15
    bl lora_lookup
    mov rsi, r15
    ldr rdx, [r13, #T_DIMS]
    lsl rdx, rdx, #2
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
    b lora_load
