# Elementary functions in single precision.  AArch64; follows src/math.s.
.include "defs.inc"

.section .rodata
.balign 4
exp_c:
exp_hi:     .float 88.3762626647949
exp_lo:     .float -87.3365478515625
log2e:      .float 1.44269504088896341
ln2_hi:     .float 0.693359375
ln2_lo:     .float -2.12194440e-4
exp_p0:     .float 1.9875691500e-4
exp_p1:     .float 1.3981999507e-3
exp_p2:     .float 8.3334519073e-3
exp_p3:     .float 4.1665795894e-2
exp_p4:     .float 1.6666665459e-1
exp_p5:     .float 5.0000001201e-1
one:        .float 1.0

.text
.globl expf

# s0 = exp(s0) (xmm0 of src/).  Range reduction x = n ln2 + r, degree-5 polynomial (Cephes
# expf); relative error about 1e-7.  Inputs below -87.3 give 1.2e-38, not 0.  Every
# operation is the one of src/math.s in its order, none fused: the same bits, also for a
# NaN, which the two bounds turn into the upper one as vminss and vmaxss do (fminnm and
# fmaxnm would not for a signaling one).
# Clobbers eax, s1-s3, s16, t0.
expf:
    LA t0, exp_c
    ldr s16, [t0, #exp_hi-exp_c]
    fcmp s0, s16                            // vminss: x where x < bound, else the bound
    fcsel s0, s0, s16, mi                   // (so for a NaN too, signaling or not)
    ldr s16, [t0, #exp_lo-exp_c]
    fcmp s0, s16                            // vmaxss: x where x > bound, else the bound
    fcsel s0, s0, s16, gt
    ldr s16, [t0, #log2e-exp_c]
    fmul s1, s0, s16
    frintn s1, s1                           // n, nearest
    ldr s16, [t0, #ln2_hi-exp_c]
    fmul s2, s1, s16
    fsub s0, s0, s2
    ldr s16, [t0, #ln2_lo-exp_c]
    fmul s2, s1, s16
    fsub s0, s0, s2                         // r
    ldr s2, [t0, #exp_p0-exp_c]
    fmul s2, s2, s0
    ldr s16, [t0, #exp_p1-exp_c]
    fadd s2, s2, s16
    fmul s2, s2, s0
    ldr s16, [t0, #exp_p2-exp_c]
    fadd s2, s2, s16
    fmul s2, s2, s0
    ldr s16, [t0, #exp_p3-exp_c]
    fadd s2, s2, s16
    fmul s2, s2, s0
    ldr s16, [t0, #exp_p4-exp_c]
    fadd s2, s2, s16
    fmul s2, s2, s0
    ldr s16, [t0, #exp_p5-exp_c]
    fadd s2, s2, s16
    fmul s3, s0, s0
    fmul s2, s2, s3
    fadd s2, s2, s0
    ldr s16, [t0, #one-exp_c]
    fadd s2, s2, s16
    fcvtns eax, s1
    add eax, eax, #127
    lsl eax, eax, #23
    fmov s1, eax                            // 2^n
    fmul s0, s2, s1
    ret
