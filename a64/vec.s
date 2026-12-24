# Element-wise vector helpers for the forward pass.  All are reentrant.
# AArch64; follows src/vec.s.  Eight floats a step as there, in two registers of four;
# four doubles in two registers of two.  The sums of squares are added in the order of
# src/ (two sums of four lanes, then lanes 0+2 and 1+3, then those two), so a norm has
# the same bits.
.include "defs.inc"

.text
.globl rms_norm, rms_norm4, vec_silu, vec_sigmoid, vec_scale, vec_copy, tensor_f32, f16_round, swiglu, vec_mul

# The squares of the eight floats at \p + 4 rax, as doubles, added to four sums of two:
# \a (floats 0, 1), \b (2, 3), \c (4, 5), \d (6, 7).  Clobbers v0, v5, v6, t0.
.macro RSQ p, a, b, c, d
    add t0, \p, rax, lsl #2
    ldp q0, q6, [t0]
    fcvtl v5.2d, v0.2s
    fmul v5.2d, v5.2d, v5.2d
    fadd \a\().2d, \a\().2d, v5.2d
    fcvtl2 v5.2d, v0.4s
    fmul v5.2d, v5.2d, v5.2d
    fadd \b\().2d, \b\().2d, v5.2d
    fcvtl v5.2d, v6.2s
    fmul v5.2d, v5.2d, v5.2d
    fadd \c\().2d, \c\().2d, v5.2d
    fcvtl2 v5.2d, v6.4s
    fmul v5.2d, v5.2d, v5.2d
    fadd \d\().2d, \d\().2d, v5.2d
.endm

# y[i] = x[i] * s [* g[i]] with s = 1 / sqrtf(mean(x^2) + eps); the sum of squares is taken
# in double precision, as ggml does.  rsi = x, rdx = y (may be x), rcx = n (multiple of 8),
# r8 = g or 0, s0 = eps.  Returns s0 = s.  Clobbers rax, v1-v6, v16, t0.
rms_norm:
    fmov s16, s0
    movi v1.2d, #0
    movi v2.2d, #0
    movi v3.2d, #0
    movi v4.2d, #0
    mov rax, #0
1:  RSQ rsi, v1, v2, v3, v4
    add rax, rax, #8
    cmp rax, rcx
    b.lo 1b
    fmov s0, s16
rms_fin:                            // the sums in v1, v2 (the ymm1 of src/: its lower and
    fadd v1.2d, v1.2d, v3.2d        // upper half) and v3, v4 (ymm2) -> the scale, applied.
    fadd v2.2d, v2.2d, v4.2d        // s0 = eps.  Clobbers rax, v1-v6, t0
    fadd v1.2d, v1.2d, v2.2d
    faddp d1, v1.2d
    scvtf d2, rcx
    fdiv d1, d1, d2
    fcvt s1, d1
    fadd s1, s1, s0
    fsqrt s1, s1
    fmov s0, #1.0
    fdiv s0, s0, s1
    dup v1.4s, v0.s[0]
    mov rax, #0
    cbz r8, 3f
2:  add t0, rsi, rax, lsl #2
    ldp q2, q3, [t0]
    fmul v2.4s, v1.4s, v2.4s
    fmul v3.4s, v1.4s, v3.4s
    add t0, r8, rax, lsl #2
    ldp q5, q6, [t0]
    fmul v2.4s, v2.4s, v5.4s
    fmul v3.4s, v3.4s, v6.4s
    add t0, rdx, rax, lsl #2
    stp q2, q3, [t0]
    add rax, rax, #8
    cmp rax, rcx
    b.lo 2b
    ret
3:  add t0, rsi, rax, lsl #2
    ldp q2, q3, [t0]
    fmul v2.4s, v1.4s, v2.4s
    fmul v3.4s, v1.4s, v3.4s
    add t0, rdx, rax, lsl #2
    stp q2, q3, [t0]
    add rax, rax, #8
    cmp rax, rcx
    b.lo 3b
    ret

# rms_norm of four vectors one after the other in memory (x, y and g each four times rcx
# elements), each with exactly the arithmetic of rms_norm.  s0 = eps.
# Clobbers rax, rsi, rdx, r8, r9, r10, r11, v0-v7, v16-v31, t0.
rms_norm4:
    PUSH x30
    fmov s7, s0
    add r9, rsi, rcx, lsl #2
    add r10, r9, rcx, lsl #2
    add r11, r10, rcx, lsl #2
    .irp r, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31
    movi v\r\().2d, #0
    .endr
    mov rax, #0
1:  RSQ rsi, v16, v17, v18, v19
    RSQ r9, v20, v21, v22, v23
    RSQ r10, v24, v25, v26, v27
    RSQ r11, v28, v29, v30, v31
    add rax, rax, #8
    cmp rax, rcx
    b.lo 1b
    mov v1.16b, v16.16b
    mov v2.16b, v17.16b
    mov v3.16b, v18.16b
    mov v4.16b, v19.16b
    bl 2f
    mov v1.16b, v20.16b
    mov v2.16b, v21.16b
    mov v3.16b, v22.16b
    mov v4.16b, v23.16b
    bl 2f
    mov v1.16b, v24.16b
    mov v2.16b, v25.16b
    mov v3.16b, v26.16b
    mov v4.16b, v27.16b
    bl 2f
    mov v1.16b, v28.16b
    mov v2.16b, v29.16b
    mov v3.16b, v30.16b
    mov v4.16b, v31.16b
    bl 2f
    POP x30
    ret
2:  PUSH x30                        // one vector: scale and weights, then to the next
    fmov s0, s7
    bl rms_fin
    add rsi, rsi, rcx, lsl #2
    add rdx, rdx, rcx, lsl #2
    add r8, r8, rcx, lsl #2
    POP x30
    ret

# x[i] = silu(x[i]).  rsi = x, rcx = n > 0.  Clobbers rax, rcx, rsi, v0-v5, v16-v19, t0.
vec_silu:
    PUSH x30
1:  cmp rcx, #8
    b.lo 2f
    ldp q4, q5, [rsi]
    fneg v0.4s, v4.4s
    fneg v1.4s, v5.4s
    bl vexp8
    fmov v16.4s, #1.0
    fadd v0.4s, v0.4s, v16.4s
    fadd v1.4s, v1.4s, v16.4s
    fdiv v0.4s, v4.4s, v0.4s
    fdiv v1.4s, v5.4s, v1.4s
    stp q0, q1, [rsi], #32
    subs rcx, rcx, #8
    b.ne 1b
    POP x30
    ret
2:  ldr s0, [rsi]
    bl siluf
    str s0, [rsi], #4
    subs rcx, rcx, #1
    b.ne 2b
    POP x30
    ret

# x[i] = sigmoid(x[i]).  rsi = x, rcx = n > 0.  Clobbers rax, rcx, rsi, v0-v4, v16-v19, t0.
vec_sigmoid:
    PUSH x30
1:  cmp rcx, #8
    b.lo 2f
    ldp q0, q1, [rsi]
    fneg v0.4s, v0.4s
    fneg v1.4s, v1.4s
    bl vexp8
    fmov v4.4s, #1.0
    fadd v0.4s, v0.4s, v4.4s
    fadd v1.4s, v1.4s, v4.4s
    fdiv v0.4s, v4.4s, v0.4s
    fdiv v1.4s, v4.4s, v1.4s
    stp q0, q1, [rsi], #32
    subs rcx, rcx, #8
    b.ne 1b
    POP x30
    ret
2:  ldr s0, [rsi]
    bl sigmoidf
    str s0, [rsi], #4
    subs rcx, rcx, #1
    b.ne 2b
    POP x30
    ret

# g[i] = silu(g[i]) * u[i].  rsi = g, rdx = u, rcx = n > 0.
# Clobbers rax, rcx, rdx, rsi, v0-v5, v16-v19, t0.
swiglu:
    PUSH x30
1:  cmp rcx, #8
    b.lo 2f
    ldp q4, q5, [rsi]
    fneg v0.4s, v4.4s
    fneg v1.4s, v5.4s
    bl vexp8
    fmov v16.4s, #1.0
    fadd v0.4s, v0.4s, v16.4s
    fadd v1.4s, v1.4s, v16.4s
    fdiv v0.4s, v4.4s, v0.4s
    fdiv v1.4s, v5.4s, v1.4s
    ldp q2, q3, [rdx], #32
    fmul v0.4s, v0.4s, v2.4s
    fmul v1.4s, v1.4s, v3.4s
    stp q0, q1, [rsi], #32
    subs rcx, rcx, #8
    b.ne 1b
    POP x30
    ret
2:  ldr s0, [rsi]
    bl siluf
    ldr s1, [rdx], #4
    fmul s0, s0, s1
    str s0, [rsi], #4
    subs rcx, rcx, #1
    b.ne 2b
    POP x30
    ret

# g[i] *= u[i].  rsi = g, rdx = u, rcx = n, a multiple of 8.  Clobbers rcx, rdx, rsi, v0-v3.
vec_mul:
1:  ldp q0, q1, [rsi]
    ldp q2, q3, [rdx], #32
    fmul v0.4s, v0.4s, v2.4s
    fmul v1.4s, v1.4s, v3.4s
    stp q0, q1, [rsi], #32
    subs rcx, rcx, #8
    b.hi 1b
    ret

# x[i] *= s0.  rsi = x, rcx = n > 0.  Clobbers rcx, rsi, v1-v3.
vec_scale:
    dup v1.4s, v0.s[0]
1:  cmp rcx, #8
    b.lo 2f
    ldp q2, q3, [rsi]
    fmul v2.4s, v1.4s, v2.4s
    fmul v3.4s, v1.4s, v3.4s
    stp q2, q3, [rsi], #32
    subs rcx, rcx, #8
    b.ne 1b
    ret
2:  ldr s2, [rsi]
    fmul s2, s0, s2
    str s2, [rsi], #4
    subs rcx, rcx, #1
    b.ne 2b
    ret

# Copy rcx floats from rsi to rdi.  Clobbers rcx, rsi, rdi, t0.
vec_copy:
    cbz rcx, 2f
1:  ldr t0w, [rsi], #4
    str t0w, [rdi], #4
    subs rcx, rcx, #1
    b.ne 1b
2:  ret

# Dequantize a whole tensor.  rdi = tensor entry, rdx = destination (f32).
# Clobbers rax, rcx, rdx, rsi, rdi, r8-r11, v0-v7, v16-v21.
tensor_f32:
    PUSH x30
    bl tensor_count
    POP x30
    mov rcx, rax
    ldr rsi, [rdi, #T_DATA]
    ldr edi, [rdi, #T_TYPE]
    b dequant

# Round floats to half precision and back, as a half-precision cache would.
# rsi = x, rcx = n, a multiple of 8.  Clobbers rcx, rsi, v0, v1.
f16_round:
1:  ldp q0, q1, [rsi]
    fcvtn v0.4h, v0.4s
    fcvtn v1.4h, v1.4s
    fcvtl v0.4s, v0.4h
    fcvtl v1.4s, v1.4h
    stp q0, q1, [rsi], #32
    subs rcx, rcx, #8
    b.hi 1b
    ret
