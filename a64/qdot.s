# The row job of a product and its kernels.  AArch64; follows src/qdot.s.  So far: the
# variables of a product, mv_rows, the float kernels, the two routines that quantize an
# activation (act_q8, act_q8k) and the kernel for Q8_0 rows.  The kernels for K-quant rows
# in the form of the model file are in qdotf.s.  Not ported: the private forms that
# model_localize writes and their kernels (GT_Q4KP, GT_Q5KP, GT_Q6KP, GT_Q8R, GT_N6, GT_N5,
# GT_N4); they come with model_localize (docs/arm64.md).
#
# The integer kernels form their sums of products with sdot (the dot product of the
# Armv8.2 extension), four bytes of weights and activation to a 32-bit sum.  Those are the
# sums vpmaddubsw and vpmaddwd leave in the four places of a vector in src/, and the float
# operations on them are the ones of src/ in its order, so a product has the bits it has
# there.  One exception: where act_q8 writes -128 (the same bytes in both builds: for a
# NaN, for an infinity, and for every value of a block whose largest magnitude is below
# 127 / FLT_MAX, about 3.7e-37, so that 127 / max overflows), kern_q8 of src/ forms
# |w| * -128 for a negative weight, a product of the wrong sign, and sdot forms w * -128.
.include "defs.inc"

.equ SLOT_Q, 8192                   // bytes of int8 per slot
.equ SLOT_D, 1024                   // bytes of scales per slot
.equ SLOT_BS, 1024                  // bytes of sums per slot

.bss
.balign 64
.globl mv_post, mv_segs, mv_nseg, mv_pairs, mv_npair, mv_total, mv_rb, mv_nin, mv_kern, mv_kern_m, mv_type
.lcomm mv_segs, MAX_SEG*32
.lcomm mv_pairs, MAX_PAIR*32
.lcomm mv_nseg, 8
.lcomm mv_npair, 8
.lcomm mv_total, 16                 // rows of node 0, of node 1, over all segments
.lcomm mv_rb, 8                     // bytes per row
.lcomm mv_nin, 8                    // elements per row
.lcomm mv_kern, 8                   // kernel: rbp = view, r12 = first row, r13 = end row
.lcomm mv_kern_m, 8                 // 0, or the kernel for all activations of a segment at once
.lcomm mv_post, 8                   // 0, or a routine run on every finished part of a result
.lcomm mv_type, 8                   // ggml type of the rows (float kernel)
.balign 64
.globl act_q, act_d, act_bs
.lcomm act_q, N_SLOT*SLOT_Q
.lcomm act_d, N_SLOT*SLOT_D
.lcomm act_bs, N_SLOT*SLOT_BS

.text
.globl mv_rows, kern_float, kern_float_m, act_q8, act_q8k, kern_q8

# \a = \a > \b ? \a : \b in every place, as vmaxps does (the second where one is a NaN).
# Clobbers v20.
.macro VMAX a, b
    fcmgt v20.4s, \a\().4s, \b\().4s
    bif \a\().16b, \b\().16b, v20.16b
.endm

# The largest of the eight magnitudes in v4 (places 0 .. 3) and v5 (4 .. 7), in the order
# of src/, to s4; then d = that / 127 to [rdx] and v6 = 127 / that in every place, or 0
# where it is 0 or a NaN.  Clobbers v5, v7, v20.
.macro ACT_SCALE
    VMAX v4, v5
    ext v5.16b, v4.16b, v4.16b, #8
    VMAX v4, v5
    mov s5, v4.s[1]
    fcmp s4, s5
    fcsel s4, s4, s5, gt
    mov t0w, #0x42fe0000            // 127.0
    fmov s7, t0w
    fdiv s5, s4, s7
    str s5, [rdx]
    fdiv s6, s7, s4
    movi d7, #0
    fcmp s4, #0.0
    fcsel s6, s7, s6, eq
    fcsel s6, s7, s6, vs
    dup v6.4s, v6.s[0]
.endm

# Four floats in \r times the scale in v6, rounded to the nearest integer, as vcvtps2dq
# leaves them: 0x80000000 for a NaN and for what does not fit.  v21 = 2^31, v22 =
# 0x80000000 in every place.  Clobbers v20.
.macro ACT_CVT r
    fmul \r\().4s, \r\().4s, v6.4s
    facgt v20.4s, v21.4s, \r\().4s
    fcvtns \r\().4s, \r\().4s
    bif \r\().16b, v22.16b, v20.16b
.endm

# Sixteen floats in v0 .. v3 to sixteen int8 in v0 (vpackssdw, vpacksswb: saturating).
.macro ACT_PACK
    ACT_CVT v0
    ACT_CVT v1
    ACT_CVT v2
    ACT_CVT v3
    sqxtn v0.4h, v0.4s
    sqxtn2 v0.8h, v1.4s
    sqxtn v2.4h, v2.4s
    sqxtn2 v2.8h, v3.4s
    sqxtn v0.8b, v0.8h
    sqxtn2 v0.16b, v2.8h
.endm

# Quantize a vector to int8 with one scale per block of 32 (the Q8_0 scheme):
# d = max|x| / 127, q = round(x / d), and the sum of q per block.  rsi = x, rcx = n
# (multiple of 32), rdi = int8 destination, rdx = scale destination, r8 = sum destination
# (int16 per block).  Clobbers rax, rcx, rdx, rsi, rdi, r8, t0, v0-v7, v16-v22.
act_q8:
    lsr rcx, rcx, #5
    movi v21.4s, #0x4f, lsl #24
    movi v22.4s, #0x80, lsl #24
1:  ldp q0, q1, [rsi]
    ldp q2, q3, [rsi, #32]
    ldp q16, q17, [rsi, #64]
    ldp q18, q19, [rsi, #96]
    fabs v4.4s, v0.4s
    fabs v5.4s, v1.4s
    fabs v7.4s, v2.4s
    VMAX v4, v7
    fabs v7.4s, v3.4s
    VMAX v5, v7
    fabs v7.4s, v16.4s
    VMAX v4, v7
    fabs v7.4s, v17.4s
    VMAX v5, v7
    fabs v7.4s, v18.4s
    VMAX v4, v7
    fabs v7.4s, v19.4s
    VMAX v5, v7
    ACT_SCALE
    ACT_PACK
    str q0, [rdi]
    saddlv h4, v0.16b
    mov v0.16b, v16.16b
    mov v1.16b, v17.16b
    mov v2.16b, v18.16b
    mov v3.16b, v19.16b
    ACT_PACK
    str q0, [rdi, #16]
    saddlv h5, v0.16b
    add v4.4h, v4.4h, v5.4h
    str h4, [r8], #2
    add rsi, rsi, #128
    add rdi, rdi, #32
    add rdx, rdx, #4
    subs rcx, rcx, #1
    b.ne 1b
    ret

# Quantize a vector to int8 with one scale per block of 256: d = max|x| / 127,
# q = round(x / d), and the sum of q over every 16 elements.  rsi = x, rcx = n (multiple
# of 256), rdi = int8 destination, rdx = scale destination, r8 = sum destination.
# Clobbers rax, rcx, rdx, rsi, rdi, r8, t0, v0-v7, v20-v22.
act_q8k:
    lsr rcx, rcx, #8
    movi v21.4s, #0x4f, lsl #24
    movi v22.4s, #0x80, lsl #24
1:  movi v4.4s, #0
    movi v5.4s, #0
    mov rax, #0
2:  add t0, rsi, rax
    ldp q0, q1, [t0]
    fabs v0.4s, v0.4s
    fabs v1.4s, v1.4s
    VMAX v4, v0
    VMAX v5, v1
    add rax, rax, #32
    cmp rax, #1024
    b.lo 2b
    ACT_SCALE
    mov rax, #16
4:  ldp q0, q1, [rsi]
    ldp q2, q3, [rsi, #32]
    ACT_PACK
    str q0, [rdi], #16
    saddlv h4, v0.16b
    str h4, [r8], #2
    add rsi, rsi, #64
    subs rax, rax, #1
    b.ne 4b
    add rdx, rdx, #4
    subs rcx, rcx, #1
    b.ne 1b
    ret

# Row job of every product: runs the kernel on the part of each segment that falls into
# rows first .. end of a node, once per activation of the segment.  Node 0 owns the first
# part of the rows of every segment (mv_split), node 1 the rest.
# rdi = node, rsi = first row, rdx = end row.
# The frame: 0 first, 8 end, 16 rows of this node before the current segment, 24 segments
# left, 32 node, 40 rows of this node in the segment, 48 first row for the kernel, 56 r13
# while the post-op runs, 64 pairs left, 72 the pair, 80 .. 127 the view, 128 the segment,
# 136 the pairs of one call of a kernel for several activations.
mv_rows:
    sub sp, sp, #224
    stp x30, rbx, [sp, #160]
    stp rbp, r12, [sp, #176]
    stp r13, r14, [sp, #192]
    str r15, [sp, #208]
    str rsi, [sp]
    str rdx, [sp, #8]
    str xzr, [sp, #16]
    LA t0, mv_nseg
    ldr rax, [t0]
    str rax, [sp, #24]
    str rdi, [sp, #32]
    LA rax, mv_segs
    str rax, [sp, #128]
1:  ldr rax, [sp, #128]
    ldr rcx, [rax, #8]
    LA rdx, mv_segs
    sub r9, rax, rdx
    lsr r9, r9, #2
    LA rdx, mv_split
    ldr rdx, [rdx, r9]              // rows of node 0 in the segment
    mov r8, #0                      // first row of this node in the segment
    mov r9, rdx                     // rows of this node in the segment
    ldr t0, [sp, #32]
    cbz t0, 2f
    mov r8, rdx
    sub r9, rcx, rdx
2:  str r9, [sp, #40]
    ldr rdx, [sp, #16]
    ldr r12, [sp]
    cmp r12, rdx
    csel r12, rdx, r12, lo
    sub r12, r12, rdx
    add r9, r9, rdx
    ldr r13, [sp, #8]
    cmp r13, r9
    csel r13, r9, r13, hi
    sub r13, r13, rdx
    cmp r12, r13
    b.ge 4f
    add r12, r12, r8
    add r13, r13, r8
    str r12, [sp, #48]
    ldr rcx, [rax]
    str rcx, [sp, #80]              // view: first row of the tensor part
    ldr rcx, [rax, #16]
    str rcx, [sp, #64]              // pairs left
    ldr rcx, [rax, #24]
    str rcx, [sp, #72]              // current pair
    LA t0, mv_kern_m                // several activations and a kernel that takes them
    ldr rax, [t0]                   // together: one call, then the post-op per activation
    cbz rax, 3f
63: ldr r11, [sp, #64]
    cmp r11, #2
    b.lo 3f
    mov t0, #KM_PAIRS               // the kernels hold that many accumulators: more in groups
    cmp r11, t0
    csel r11, t0, r11, hi
    str r11, [sp, #136]
    add rbp, sp, #80
    ldr r12, [sp, #48]
    ldr r10, [sp, #72]
    blr rax
    LA t0, mv_post
    ldr t0, [t0]
    cbnz t0, 6f
    ldr rax, [sp, #136]
    ldr t0, [sp, #64]
    sub t0, t0, rax
    str t0, [sp, #64]
    ldr t0, [sp, #72]
    add t0, t0, rax, lsl #5
    str t0, [sp, #72]
    b 62f
6:  ldr rcx, [sp, #72]
    ldp t0, t1, [rcx]
    stp t0, t1, [sp, #96]
    ldp t0, t1, [rcx, #16]
    stp t0, t1, [sp, #112]
    add rbp, sp, #80
    ldr rsi, [sp, #48]
    mov rdx, r13
    str r13, [sp, #56]
    LA t0, mv_post
    ldr t0, [t0]
    blr t0                          // (rcx = the pair, for the LoRA post-op)
    ldr r13, [sp, #56]
    ldr t0, [sp, #72]
    add t0, t0, #32
    str t0, [sp, #72]
    ldr t0, [sp, #64]
    sub t0, t0, #1
    str t0, [sp, #64]
    ldr t0, [sp, #136]
    subs t0, t0, #1
    str t0, [sp, #136]
    b.ne 6b
62: ldr t0, [sp, #64]
    cbz t0, 4f
    LA t0, mv_kern_m
    ldr rax, [t0]
    b 63b
3:  ldr rcx, [sp, #72]
    ldp t0, t1, [rcx]
    stp t0, t1, [sp, #96]
    ldp t0, t1, [rcx, #16]
    stp t0, t1, [sp, #112]
    add rbp, sp, #80
    ldr r12, [sp, #48]
    LA t0, mv_kern
    ldr t0, [t0]
    blr t0
    LA t0, mv_post
    ldr rax, [t0]
    cbz rax, 5f
    add rbp, sp, #80
    ldr rsi, [sp, #48]
    mov rdx, r13
    str r13, [sp, #56]
    ldr rcx, [sp, #72]              // pair identity for the LoRA post-op
    blr rax
    ldr r13, [sp, #56]
5:  ldr t0, [sp, #72]
    add t0, t0, #32
    str t0, [sp, #72]
    ldr t0, [sp, #64]
    subs t0, t0, #1
    str t0, [sp, #64]
    b.ne 3b
4:  ldr rax, [sp, #40]
    ldr t0, [sp, #16]
    add t0, t0, rax
    str t0, [sp, #16]
    ldr t0, [sp, #128]
    add t0, t0, #32
    str t0, [sp, #128]
    ldr t0, [sp, #24]
    subs t0, t0, #1
    str t0, [sp, #24]
    b.ne 1b
    ldr r15, [sp, #208]
    ldp r13, r14, [sp, #192]
    ldp rbp, r12, [sp, #176]
    ldp x30, rbx, [sp, #160]
    add sp, sp, #224
    ret

# Kernels: rbp = view (SEG_* fields), r12 = first row, r13 = end row (r12 < r13).  They may clobber
# every register except rbp, r13 and sp.

# Any tensor type: dequantize the row on the stack, f32 dot product.
kern_float:
    sub sp, sp, #8, lsl #12         // 8192 floats
    str x30, [sp, #-16]!
    LA t0, mv_rb
    ldr r14, [t0]
    mul r14, r14, r12
    ldr t0, [rbp, #SEG_W]
    add r14, r14, t0
    ldr r15, [rbp, #SEG_Y]
1:  LA t0, mv_type
    ldr edi, [t0]
    mov rsi, r14
    add rdx, sp, #16
    LA t0, mv_nin
    ldr rcx, [t0]
    bl dequant
    add rsi, sp, #16
    ldr rdx, [rbp, #SEG_Q]
    LA t0, mv_nin
    ldr rcx, [t0]
    bl dot_f32
    str s0, [r15, r12, lsl #2]
    LA t0, mv_rb
    ldr t0, [t0]
    add r14, r14, t0
    add r12, r12, #1
    cmp r12, r13
    b.lo 1b
    ldr x30, [sp], #16
    add sp, sp, #8, lsl #12
    ret

# The float kernel for several activations: r10 = pairs (32 bytes each: y, x, -, -), r11 =
# their number.  Dequantizes as many rows as fit in 128 KiB once, then multiplies them with
# every activation: for each the dot_f32 of kern_float, so its bits.  (src/ takes two rows
# a step there, dot2_f32, with the operations of dot_f32 for each; this takes one.)
# The frame: 0 x30, 8 pairs, 16 their number, 24 rows a group, 32 rows of this group,
# 40 bytes a row; 64 .. the rows.
.equ KF_BYTES, 1 << 17
kern_float_m:
    sub sp, sp, #KF_BYTES >> 12, lsl #12
    sub sp, sp, #64
    stp x30, r10, [sp]
    str r11, [sp, #16]
    LA t0, mv_nin
    ldr rcx, [t0]
    lsl rcx, rcx, #2
    str rcx, [sp, #40]
    mov rax, #KF_BYTES
    udiv rax, rax, rcx
    str rax, [sp, #24]
    LA t0, mv_rb
    ldr r14, [t0]
    mul r14, r14, r12
    ldr t0, [rbp, #SEG_W]
    add r14, r14, t0
1:  sub rbx, r13, r12
    ldr t0, [sp, #24]
    cmp rbx, t0
    csel rbx, t0, rbx, hi
    str rbx, [sp, #32]
    mov r15, #0
2:  LA t0, mv_type
    ldr edi, [t0]
    mov rsi, r14
    ldr t0, [sp, #40]
    mul rdx, r15, t0
    add rdx, sp, rdx
    add rdx, rdx, #64
    LA t0, mv_nin
    ldr rcx, [t0]
    bl dequant
    LA t0, mv_rb
    ldr t0, [t0]
    add r14, r14, t0
    add r15, r15, #1
    cmp r15, rbx
    b.lo 2b
    ldr r15, [sp, #8]
    ldr rbx, [sp, #16]
3:  mov r8, #0                      // row of the group
    add r9, sp, #64
4:  mov rsi, r9
    ldr rdx, [r15, #8]
    LA t0, mv_nin
    ldr rcx, [t0]
    bl dot_f32                      // (leaves r8, r9)
    ldr rax, [r15]
    add rcx, r12, r8
    str s0, [rax, rcx, lsl #2]
    ldr t0, [sp, #40]
    add r9, r9, t0
    add r8, r8, #1
    ldr t0, [sp, #32]
    cmp r8, t0
    b.lo 4b
    add r15, r15, #32
    subs rbx, rbx, #1
    b.ne 3b
    ldr t0, [sp, #32]
    add r12, r12, t0
    cmp r12, r13
    b.lo 1b
    ldr x30, [sp]
    add sp, sp, #64
    add sp, sp, #KF_BYTES >> 12, lsl #12
    ret

# Q8_0 rows (34 bytes per 32: the f16 scale, 32 int8) against the activation of act_q8.
kern_q8:
    LA t0, mv_rb
    ldr r14, [t0]
    mul r14, r14, r12
    ldr t0, [rbp, #SEG_W]
    add r14, r14, t0
    ldr r15, [rbp, #SEG_Y]
    LA t0, mv_nin
    ldr rbx, [t0]
    lsr rbx, rbx, #5
1:  ldr r8, [rbp, #SEG_Q]
    ldr r9, [rbp, #SEG_D]
    mov rcx, rbx
    movi v0.4s, #0
2:  ldr h1, [r14]
    fcvt s1, h1
    ldr s2, [r9], #4
    fmul s1, s1, s2                 // weight scale * activation scale
    ldur q2, [r14, #2]
    ldur q3, [r14, #18]
    ldp q4, q5, [r8], #32
    movi v6.4s, #0
    sdot v6.4s, v2.16b, v4.16b
    sdot v6.4s, v3.16b, v5.16b
    scvtf v6.4s, v6.4s
    fmul v6.4s, v6.4s, v1.s[0]
    fadd v0.4s, v0.4s, v6.4s
    add r14, r14, #34
    subs rcx, rcx, #1
    b.ne 2b
    faddp v0.4s, v0.4s, v0.4s
    faddp s0, v0.2s
    str s0, [r15, r12, lsl #2]
    add r12, r12, #1
    cmp r12, r13
    b.lo 1b
    ret
