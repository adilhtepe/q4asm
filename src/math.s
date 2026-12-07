# Elementary functions in single precision.
.include "defs.inc"

.section .rodata
.balign 4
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

# xmm0 = exp(xmm0).  Range reduction x = n ln2 + r, degree-5 polynomial (Cephes expf);
# relative error about 1e-7.  Inputs below -87.3 give 1.2e-38, not 0.  Clobbers eax, xmm1-xmm3.
expf:
    vminss xmm0, xmm0, [rip+exp_hi]
    vmaxss xmm0, xmm0, [rip+exp_lo]
    vmulss xmm1, xmm0, [rip+log2e]
    vroundss xmm1, xmm1, xmm1, 0            # n, nearest
    vmulss xmm2, xmm1, [rip+ln2_hi]
    vsubss xmm0, xmm0, xmm2
    vmulss xmm2, xmm1, [rip+ln2_lo]
    vsubss xmm0, xmm0, xmm2                 # r
    vmovss xmm2, [rip+exp_p0]
    vmulss xmm2, xmm2, xmm0
    vaddss xmm2, xmm2, [rip+exp_p1]
    vmulss xmm2, xmm2, xmm0
    vaddss xmm2, xmm2, [rip+exp_p2]
    vmulss xmm2, xmm2, xmm0
    vaddss xmm2, xmm2, [rip+exp_p3]
    vmulss xmm2, xmm2, xmm0
    vaddss xmm2, xmm2, [rip+exp_p4]
    vmulss xmm2, xmm2, xmm0
    vaddss xmm2, xmm2, [rip+exp_p5]
    vmulss xmm3, xmm0, xmm0
    vmulss xmm2, xmm2, xmm3
    vaddss xmm2, xmm2, xmm0
    vaddss xmm2, xmm2, [rip+one]
    vcvtss2si eax, xmm1
    add eax, 127
    shl eax, 23
    vmovd xmm1, eax                         # 2^n
    vmulss xmm0, xmm2, xmm1
    ret
