# Elementary functions built on expf, and double-precision log and sin/cos.
# AArch64; follows src/math2.s.  Every operation is the one of src/, in its order, none
# fused.  Where src/ has eight floats in a ymm register, two registers hold them here.
.include "defs.inc"

.section .rodata
.balign 8
d_c:
d_tiny:     .double 1.0e-9
d_sqrt2:    .double 1.4142135623730951
d_ln2:      .double 0.6931471805599453
d_2opi:     .double 0.6366197723675814
d_pio2_hi:  .double 1.5707963267948966
d_pio2_lo:  .double 6.123233995736766e-17
log_c:      .double 0.06666666666666667, 0.07692307692307693, 0.09090909090909091
            .double 0.1111111111111111, 0.14285714285714285, 0.2, 0.3333333333333333
sin_c:      .double 1.6059043836821613e-10, -2.505210838544172e-08, 2.7557319223985893e-06
            .double -0.0001984126984126984, 0.008333333333333333, -0.16666666666666666
cos_c:      .double -1.1470745597729725e-11, 2.08767569878681e-09, -2.755731922398589e-07
            .double 2.48015873015873e-05, -0.001388888888888889, 0.041666666666666664, -0.5
.balign 4
vexp_c:     .long 0x42b0c0a5        // 88.3762626647949
            .long 0xc2aeac50        // -87.3365478515625
            .long 0x3fb8aa3b        // log2 e
            .long 0x3f318000        // 0.693359375
            .long 0xb95e8083        // -2.12194440e-4
            .long 0x39506967, 0x3ab743ce, 0x3c088908, 0x3d2aa9c1, 0x3e2aaaaa, 0x3f000000
            .long 0x3f800000        // 1

.text
.globl sigmoidf, siluf, softplusf, sincos, vexp8

# s0 = 1 / (1 + exp(-s0)).  Clobbers eax, s1-s3, s16, t0.
sigmoidf:
    PUSH x30
    fneg s0, s0
    bl expf
    fmov s1, #1.0
    fadd s0, s0, s1
    fdiv s0, s1, s0
    POP x30
    ret

# s0 = x / (1 + exp(-x)).  Clobbers eax, s1-s4, s16, t0.
siluf:
    PUSH x30
    fmov s4, s0
    fneg s0, s0
    bl expf
    fmov s1, #1.0
    fadd s0, s0, s1
    fdiv s0, s4, s0
    POP x30
    ret

# s0 = x when x > 20, else log(1 + exp(x)).  The logarithm is taken in double precision:
# 1 + u = m 2^e with m in [sqrt(1/2), sqrt(2)), log m = 2 atanh((m-1)/(m+1)) as a series.
# Clobbers rax, rcx, rdx, v1-v5, s16, t0.
softplusf:
    fmov s1, #20.0
    fcmp s0, s1
    b.gt 9f
    PUSH x30
    bl expf
    POP x30
    fcvt d0, s0                             // u
    LA t0, d_c
    ldr d1, [t0, #d_tiny-d_c]
    fcmp d0, d1
    b.lt 8f                                 // log(1+u) = u for tiny u
    fmov d5, #1.0
    fadd d0, d0, d5
    fmov rax, d0
    lsr rcx, rax, #52
    sub rcx, rcx, #1023                     // e
    and rax, rax, #0x000fffffffffffff
    orr rax, rax, #0x3ff0000000000000
    fmov d0, rax                            // m in [1, 2)
    ldr d1, [t0, #d_sqrt2-d_c]
    fcmp d0, d1
    b.le 1f
    fmov d1, #0.5
    fmul d0, d0, d1
    add rcx, rcx, #1
1:  fsub d1, d0, d5
    fadd d2, d0, d5
    fdiv d1, d1, d2                         // s
    fmul d2, d1, d1                         // s^2
    add rax, t0, #log_c-d_c
    ldr d3, [rax]
    mov edx, #1
2:  fmul d3, d3, d2
    ldr d4, [rax, rdx, lsl #3]
    fadd d3, d3, d4
    add edx, edx, #1
    cmp edx, #7
    b.lo 2b
    fmul d3, d3, d2
    fadd d3, d3, d5
    fmul d3, d3, d1
    fmov d4, #2.0
    fmul d3, d3, d4                         // log m
    scvtf d4, rcx
    ldr d5, [t0, #d_ln2-d_c]
    fmul d4, d4, d5
    fadd d0, d3, d4
8:  fcvt s0, d0
9:  ret

# One step of a polynomial in d2: \acc = \acc * d2 + the coefficient at rdx + \off.
.macro PSTEP acc, off
    fmul \acc, \acc, d2
    ldr d5, [rdx, #\off]
    fadd \acc, \acc, d5
.endm

# s0 = angle (float, >= 0) -> s0 = sin, s1 = cos (float).  Computed in double precision:
# r = x - n pi/2, Taylor series on |r| <= pi/4, then the quadrant.  Clobbers rax, rdx, v2-v5, t0, t1.
sincos:
    fcvt d0, s0
    LA t0, d_c
    ldr d5, [t0, #d_2opi-d_c]
    fmul d1, d0, d5
    fcvtns rax, d1                          // n, nearest; past the range x86 gives the
    mov t1, #0x7fffffffffffffff             // smallest integer where this instruction gives
    cmp rax, t1                             // the largest (which no angle rounds to)
    cinc rax, rax, eq
    scvtf d1, rax
    ldr d5, [t0, #d_pio2_hi-d_c]
    fmul d2, d1, d5
    fsub d0, d0, d2
    ldr d5, [t0, #d_pio2_lo-d_c]
    fmul d2, d1, d5
    fsub d0, d0, d2                         // r
    fmul d2, d0, d0                         // r^2
    add rdx, t0, #sin_c-d_c
    ldr d3, [rdx]
    PSTEP d3, 8
    PSTEP d3, 16
    PSTEP d3, 24
    PSTEP d3, 32
    PSTEP d3, 40
    fmul d3, d3, d2
    fmov d5, #1.0
    fadd d3, d3, d5
    fmul d3, d3, d0                         // sin r
    add rdx, t0, #cos_c-d_c
    ldr d4, [rdx]
    PSTEP d4, 8
    PSTEP d4, 16
    PSTEP d4, 24
    PSTEP d4, 32
    PSTEP d4, 40
    PSTEP d4, 48
    fmul d4, d4, d2
    fmov d5, #1.0
    fadd d4, d4, d5                         // cos r
    and eax, eax, #3
    cbz eax, 4f
    cmp eax, #2
    b.lo 1f
    b.eq 2f
    fneg d0, d4                             // 3: sin = -cos r, cos = sin r
    fmov d1, d3
    b 5f
1:  fmov d0, d4                             // 1: sin = cos r, cos = -sin r
    fneg d1, d3
    b 5f
2:  fneg d0, d3                             // 2: both negated
    fneg d1, d4
    b 5f
4:  fmov d0, d3
    fmov d1, d4
5:  fcvt s0, d0
    fcvt s1, d1
    ret

# v0, v1 = exp(v0, v1), eight values (the ymm0 of src/: v0 its lower four, v1 its upper
# four); the same range reduction and polynomial as expf.
# Clobbers v2, v3, v16-v19, t0.
vexp8:
    LA t0, vexp_c
    ld1r {v16.4s}, [t0], #4
    fcmgt v17.4s, v16.4s, v0.4s             // vminps: x where x < bound, else the bound (a NaN
    fcmgt v18.4s, v16.4s, v1.4s             // too)
    bif v0.16b, v16.16b, v17.16b
    bif v1.16b, v16.16b, v18.16b
    ld1r {v16.4s}, [t0], #4
    fcmgt v17.4s, v0.4s, v16.4s             // vmaxps: x where x > bound, else the bound
    fcmgt v18.4s, v1.4s, v16.4s
    bif v0.16b, v16.16b, v17.16b
    bif v1.16b, v16.16b, v18.16b
    ld1r {v16.4s}, [t0], #4
    fmul v2.4s, v0.4s, v16.4s
    fmul v3.4s, v1.4s, v16.4s
    frintn v2.4s, v2.4s                     // n
    frintn v3.4s, v3.4s
    ld1r {v16.4s}, [t0], #4
    fmul v17.4s, v2.4s, v16.4s
    fmul v18.4s, v3.4s, v16.4s
    fsub v0.4s, v0.4s, v17.4s
    fsub v1.4s, v1.4s, v18.4s
    ld1r {v16.4s}, [t0], #4
    fmul v17.4s, v2.4s, v16.4s
    fmul v18.4s, v3.4s, v16.4s
    fsub v0.4s, v0.4s, v17.4s               // r
    fsub v1.4s, v1.4s, v18.4s
    ld1r {v16.4s}, [t0], #4
    fmul v17.4s, v0.4s, v16.4s              // the polynomial, in v17 and v18
    fmul v18.4s, v1.4s, v16.4s
    .rept 4
    ld1r {v16.4s}, [t0], #4
    fadd v17.4s, v17.4s, v16.4s
    fadd v18.4s, v18.4s, v16.4s
    fmul v17.4s, v17.4s, v0.4s
    fmul v18.4s, v18.4s, v1.4s
    .endr
    ld1r {v16.4s}, [t0], #4
    fadd v17.4s, v17.4s, v16.4s
    fadd v18.4s, v18.4s, v16.4s
    fmul v19.4s, v0.4s, v0.4s
    fmul v17.4s, v17.4s, v19.4s
    fadd v17.4s, v17.4s, v0.4s
    fmul v19.4s, v1.4s, v1.4s
    fmul v18.4s, v18.4s, v19.4s
    fadd v18.4s, v18.4s, v1.4s
    ld1r {v16.4s}, [t0], #4
    fadd v17.4s, v17.4s, v16.4s
    fadd v18.4s, v18.4s, v16.4s
    fcvtns v2.4s, v2.4s
    fcvtns v3.4s, v3.4s
    movi v16.4s, #127
    add v2.4s, v2.4s, v16.4s
    add v3.4s, v3.4s, v16.4s
    shl v2.4s, v2.4s, #23                   // 2^n
    shl v3.4s, v3.4s, #23
    fmul v0.4s, v17.4s, v2.4s
    fmul v1.4s, v18.4s, v3.4s
    ret
