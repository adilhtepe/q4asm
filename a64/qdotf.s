# Integer kernels for K-quant rows in the form they have in the model file (GT_Q4_K,
# GT_Q5_K, GT_Q6_K), with the activation of act_q8k (sums per 16, values in their order).
# AArch64; they do what the kernels of src/kfile.inc do, written anew: a block of 256 weights
# is unpacked once into sixteen registers, in the order of its elements, and then every
# activation of the segment is multiplied with it.  For each activation these are the
# integer sums of src/ (sdot gives the sum of four products that vpmaddubsw and vpmaddwd
# leave in a place there) and its float operations in its order, so a product has the
# bits of src/, and a batch gives every activation the bits a single product gives it:
# the kernel for one activation is the kernel for several, called with one (T-KFILE).
#
# Conventions as in qdot.s: rbp = view, r12 = first row, r13 = end row; the kernels for
# several activations also take r10 = pairs (32 bytes each: y, q, d, bs) and r11 = their
# number (at most KM_PAIRS, 32).  The result of a row goes to y of every pair.  They may clobber
# every register except rbp, r13 and sp.
.include "defs.inc"

.equ PF_K, 768                      // prefetch distance, bytes

.text
.globl kern_q4k_f, kern_q5k_f, kern_q6k_f, kern_q4k_fm, kern_q5k_fm, kern_q6k_fm

# The loops of a kernel.  \unpack: the block at r14 to v16 .. v31 and its scales to
# v8 .. v14 (it may use rax, rdx, rsi, rdi, t0, t1, v0 .. v7, v15).  \core: one activation
# against it: t1 = its values, t2 = its scale, t3 = its sums, v0 = its four running sums
# (it may use v1 .. v7).  The frame: the running sums of every activation, KM_PAIRS of
# them: mv_rows calls with no more.
.macro KFM_BODY unpack, core, bytes
    sub sp, sp, #KM_PAIRS*16
    LA t0, mv_rb
    ldr r14, [t0]
    mul r14, r14, r12
    ldr t0, [rbp, #SEG_W]
    add r14, r14, t0
    LA t0, mv_nin
    ldr rbx, [t0]
    lsr rbx, rbx, #8
1:  mov t0, sp
    mov t1, r11
2:  stp xzr, xzr, [t0], #16
    subs t1, t1, #1
    b.ne 2b
    mov r15, #0                     // block of the row
3:  prfm pldl1keep, [r14, #PF_K]
    prfm pldl1keep, [r14, #PF_K+64]
    prfm pldl1keep, [r14, #PF_K+128]
    \unpack
    mov t0, r10
    mov t4, r11
    mov t5, sp
4:  ldp t1, t2, [t0, #8]
    ldr t3, [t0, #24]
    add t1, t1, r15, lsl #8
    add t2, t2, r15, lsl #2
    add t3, t3, r15, lsl #5
    ldr q0, [t5]
    \core
    str q0, [t5], #16
    add t0, t0, #32
    subs t4, t4, #1
    b.ne 4b
    add r14, r14, #\bytes
    add r15, r15, #1
    cmp r15, rbx
    b.lo 3b
    mov t0, r10
    mov t4, r11
    mov t5, sp
5:  ldr q0, [t5], #16
    faddp v0.4s, v0.4s, v0.4s       // (s0 + s1) + (s2 + s3)
    faddp s0, v0.2s
    ldr t1, [t0], #32
    str s0, [t1, r12, lsl #2]
    subs t4, t4, #1
    b.ne 5b
    add r12, r12, #1
    cmp r12, r13
    b.lo 1b
    add sp, sp, #KM_PAIRS*16
    ret
.endm

# Q4_K and Q5_K: the two f16 scales of the block at [r14] to s11 (d) and s12 (dmin), the 12
# packed bytes at [r14+4] to v8, v9 = the 8 scales (32 bits each) and v10 = the 8 mins (16
# bits each).  Clobbers rax, rdx, rsi, rdi, t0, t1, v1.
.macro K45_SCALES
    ldr h11, [r14]
    fcvt s11, h11
    ldr h12, [r14, #2]
    fcvt s12, h12
    ldr eax, [r14, #4]
    ldr edx, [r14, #8]
    ldr esi, [r14, #12]
    lsr edi, esi, #4
    and edi, edi, #0x0f0f0f0f
    lsr t0w, edx, #6
    and t0w, t0w, #0x03030303
    orr edi, edi, t0w, lsl #4       // mins 4..7
    and t1w, edx, #0x3f3f3f3f       // mins 0..3
    and esi, esi, #0x0f0f0f0f
    lsr t0w, eax, #6
    and t0w, t0w, #0x03030303
    orr esi, esi, t0w, lsl #4       // scales 4..7
    and eax, eax, #0x3f3f3f3f       // scales 0..3
    orr rax, rax, rsi, lsl #32
    orr t1, t1, rdi, lsl #32
    fmov d1, rax
    uxtl v1.8h, v1.8b
    uxtl v8.4s, v1.4h
    uxtl2 v9.4s, v1.8h
    fmov d10, t1
    uxtl v10.8h, v10.8b
.endm

# Q4_K weights (144 bytes per 256: d, dmin, 12 scale bytes, 128 nibble bytes): the low
# nibbles of 32 bytes are 32 elements, their high nibbles the next 32.
.macro Q4K_QUAD k, a, b, c, d
    ldp q1, q2, [r14, #16+32*\k]
    and v\a\().16b, v1.16b, v7.16b
    and v\b\().16b, v2.16b, v7.16b
    ushr v\c\().16b, v1.16b, #4
    ushr v\d\().16b, v2.16b, #4
.endm
.macro Q4K_UNPACK
    K45_SCALES
    movi v7.16b, #15
    Q4K_QUAD 0, 16, 17, 18, 19
    Q4K_QUAD 1, 20, 21, 22, 23
    Q4K_QUAD 2, 24, 25, 26, 27
    Q4K_QUAD 3, 28, 29, 30, 31
.endm

# Q5_K weights (176 bytes per 256: d, dmin, 12 scale bytes, 32 high-bit bytes, 128 nibble
# bytes): as Q4_K, and bit 2k of high-bit byte l is the fifth bit of element 64k + l, bit
# 2k + 1 that of element 64k + 32 + l.
.macro Q5K_HALF dst, bits, mask
    cmtst v15.16b, v\bits\().16b, v\mask\().16b
    and v15.16b, v15.16b, v4.16b
    orr v\dst\().16b, v\dst\().16b, v15.16b
.endm
.macro Q5K_QUAD k, a, b, c, d
    ldp q1, q2, [r14, #48+32*\k]
    movi v3.16b, #1 << (2*\k)
    movi v0.16b, #1 << (2*\k+1)
    and v\a\().16b, v1.16b, v7.16b
    and v\b\().16b, v2.16b, v7.16b
    ushr v\c\().16b, v1.16b, #4
    ushr v\d\().16b, v2.16b, #4
    Q5K_HALF \a, 5, 3
    Q5K_HALF \b, 6, 3
    Q5K_HALF \c, 5, 0
    Q5K_HALF \d, 6, 0
.endm
.macro Q5K_UNPACK
    K45_SCALES
    movi v7.16b, #15
    movi v4.16b, #16
    ldp q5, q6, [r14, #16]          // the high bits of elements 0..15 and 16..31 of every 32
    Q5K_QUAD 0, 16, 17, 18, 19
    Q5K_QUAD 1, 20, 21, 22, 23
    Q5K_QUAD 2, 24, 25, 26, 27
    Q5K_QUAD 3, 28, 29, 30, 31
.endm

# One activation against a Q4_K or Q5_K block: the min term, v0 -= dmin * dx *
# sum(min_j * bsum_j), then v0 += d * dx * sum(scale_j * sum(q * x)).
# (K45_SUB: one sub-block of 32, v5 += scale * sum(q * x).)
.macro K45_SUB wa, wb, off, sreg, e
    ldp q1, q2, [t1, #\off]
    movi v3.4s, #0
    sdot v3.4s, v\wa\().16b, v1.16b
    sdot v3.4s, v\wb\().16b, v2.16b
    mla v5.4s, v3.4s, v\sreg\().s[\e]
.endm
.macro K45_CORE
    ldp q1, q2, [t3]
    addp v1.8h, v1.8h, v2.8h        // activation sums per 32
    smull v2.4s, v1.4h, v10.4h
    smull2 v3.4s, v1.8h, v10.8h
    addp v2.4s, v2.4s, v3.4s
    scvtf v2.4s, v2.4s
    ldr s6, [t2]
    fmul s4, s12, s6
    fmul v2.4s, v2.4s, v4.s[0]
    fsub v0.4s, v0.4s, v2.4s
    fmul s4, s11, s6
    movi v5.4s, #0
    K45_SUB 16, 17, 0, 8, 0
    K45_SUB 18, 19, 32, 8, 1
    K45_SUB 20, 21, 64, 8, 2
    K45_SUB 22, 23, 96, 8, 3
    K45_SUB 24, 25, 128, 9, 0
    K45_SUB 26, 27, 160, 9, 1
    K45_SUB 28, 29, 192, 9, 2
    K45_SUB 30, 31, 224, 9, 3
    scvtf v5.4s, v5.4s
    fmul v5.4s, v5.4s, v4.s[0]
    fadd v0.4s, v0.4s, v5.4s
.endm

# Q6_K weights (210 bytes per 256: 128 low-nibble bytes, 64 high-bit bytes, 16 int8
# scales, d).  Values are stored with an offset of 32.  Of every 128: the low nibbles of
# bytes 0..31 with bits 0-1 of the high-bit bytes are elements 0..31, the low nibbles of
# bytes 32..63 with bits 2-3 elements 32..63, the high nibbles of bytes 0..31 with bits
# 4-5 elements 64..95, the high nibbles of bytes 32..63 with bits 6-7 elements 96..127.
# v8 .. v11 = the 16 scales (32 bits each), v12, v13 = the same (16 bits each), s14 = d.
.macro Q6K_PIECE dst, lsrc, lsh, hsrc, hsh
    .if \lsh == 0
    and v\dst\().16b, v\lsrc\().16b, v7.16b
    .else
    ushr v\dst\().16b, v\lsrc\().16b, #4
    .endif
    .if \hsh == 0
    and v15.16b, v\hsrc\().16b, v6.16b
    .else
    ushr v15.16b, v\hsrc\().16b, #\hsh
    and v15.16b, v15.16b, v6.16b
    .endif
    shl v15.16b, v15.16b, #4
    orr v\dst\().16b, v\dst\().16b, v15.16b
.endm
.macro Q6K_HALF h, p0, p1, p2, p3, p4, p5, p6, p7
    ldp q1, q2, [r14, #64*\h]
    ldp q3, q4, [r14, #64*\h+32]
    ldp q5, q0, [r14, #128+32*\h]
    Q6K_PIECE \p0, 1, 0, 5, 0
    Q6K_PIECE \p1, 2, 0, 0, 0
    Q6K_PIECE \p2, 3, 0, 5, 2
    Q6K_PIECE \p3, 4, 0, 0, 2
    Q6K_PIECE \p4, 1, 4, 5, 4
    Q6K_PIECE \p5, 2, 4, 0, 4
    Q6K_PIECE \p6, 3, 4, 5, 6
    Q6K_PIECE \p7, 4, 4, 0, 6
.endm
.macro Q6K_UNPACK
    prfm pldl1keep, [r14, #PF_K+192]
    ldr q1, [r14, #192]
    sxtl v12.8h, v1.8b
    sxtl2 v13.8h, v1.16b
    sxtl v8.4s, v12.4h
    sxtl2 v9.4s, v12.8h
    sxtl v10.4s, v13.4h
    sxtl2 v11.4s, v13.8h
    ldr h14, [r14, #208]
    fcvt s14, h14
    movi v7.16b, #15
    movi v6.16b, #3
    Q6K_HALF 0, 16, 17, 18, 19, 20, 21, 22, 23
    Q6K_HALF 1, 24, 25, 26, 27, 28, 29, 30, 31
.endm

# One activation against a Q6_K block: v0 += d * dx * (sum(scale_j * sum(q * x)) -
# 32 * sum(scale_j * bsum_j)).
# (K6_SUB: one piece of 16, v5 += scale * sum(q * x).)
.macro K6_SUB w, off, sreg, e
    ldr q1, [t1, #\off]
    movi v3.4s, #0
    sdot v3.4s, v\w\().16b, v1.16b
    mla v5.4s, v3.4s, v\sreg\().s[\e]
.endm
.macro K6_CORE
    ldp q1, q2, [t3]
    smull v3.4s, v12.4h, v1.4h
    smull2 v4.4s, v12.8h, v1.8h
    addp v3.4s, v3.4s, v4.4s
    smull v4.4s, v13.4h, v2.4h
    smull2 v5.4s, v13.8h, v2.8h
    addp v4.4s, v4.4s, v5.4s
    add v3.4s, v3.4s, v4.4s
    shl v3.4s, v3.4s, #5
    neg v5.4s, v3.4s                // the offset term
    K6_SUB 16, 0, 8, 0
    K6_SUB 17, 16, 8, 1
    K6_SUB 18, 32, 8, 2
    K6_SUB 19, 48, 8, 3
    K6_SUB 20, 64, 9, 0
    K6_SUB 21, 80, 9, 1
    K6_SUB 22, 96, 9, 2
    K6_SUB 23, 112, 9, 3
    K6_SUB 24, 128, 10, 0
    K6_SUB 25, 144, 10, 1
    K6_SUB 26, 160, 10, 2
    K6_SUB 27, 176, 10, 3
    K6_SUB 28, 192, 11, 0
    K6_SUB 29, 208, 11, 1
    K6_SUB 30, 224, 11, 2
    K6_SUB 31, 240, 11, 3
    ldr s6, [t2]
    fmul s4, s14, s6
    scvtf v5.4s, v5.4s
    fmul v5.4s, v5.4s, v4.s[0]
    fadd v0.4s, v0.4s, v5.4s
.endm

# One activation: the pair is the view from its result on.
kern_q4k_f:
    add r10, rbp, #SEG_Y
    mov r11, #1
kern_q4k_fm:
    KFM_BODY Q4K_UNPACK, K45_CORE, 144

kern_q5k_f:
    add r10, rbp, #SEG_Y
    mov r11, #1
kern_q5k_fm:
    KFM_BODY Q5K_UNPACK, K45_CORE, 176

kern_q6k_f:
    add r10, rbp, #SEG_Y
    mov r11, #1
kern_q6k_fm:
    KFM_BODY Q6K_UNPACK, K6_CORE, 210
