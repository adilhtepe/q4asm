# Elementary functions built on expf, and double-precision log and sin/cos.
.include "defs.inc"

.section .rodata
.balign 16
m_sign:     .long 0x80000000, 0, 0, 0
d_sign:     .quad 0x8000000000000000, 0
.balign 8
d_one:      .double 1.0
d_two:      .double 2.0
d_half:     .double 0.5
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
.balign 32
v_exp_hi:   .fill 8, 4, 0x42b0c0a5      # 88.3762626647949
v_exp_lo:   .fill 8, 4, 0xc2aeac50      # -87.3365478515625
v_log2e:    .fill 8, 4, 0x3fb8aa3b
v_ln2_hi:   .fill 8, 4, 0x3f318000      # 0.693359375
v_ln2_lo:   .fill 8, 4, 0xb95e8083      # -2.12194440e-4
v_p0:       .fill 8, 4, 0x39506967
v_p1:       .fill 8, 4, 0x3ab743ce
v_p2:       .fill 8, 4, 0x3c088908
v_p3:       .fill 8, 4, 0x3d2aa9c1
v_p4:       .fill 8, 4, 0x3e2aaaaa
v_p5:       .fill 8, 4, 0x3f000000
v_one:      .fill 8, 4, 0x3f800000
v_sign:     .fill 8, 4, 0x80000000
v_127:      .fill 4, 4, 127
.balign 4
m_one:      .float 1.0
m_twenty:   .float 20.0

.text
.globl sigmoidf, siluf, softplusf, sincos, vexp8, v_one, v_sign

# xmm0 = 1 / (1 + exp(-xmm0)).  Clobbers eax, xmm1-xmm3.
sigmoidf:
    vxorps xmm0, xmm0, [rip+m_sign]
    call expf
    vaddss xmm0, xmm0, [rip+m_one]
    vmovss xmm1, [rip+m_one]
    vdivss xmm0, xmm1, xmm0
    ret

# xmm0 = x / (1 + exp(-x)).  Clobbers eax, xmm1-xmm4.
siluf:
    vmovaps xmm4, xmm0
    vxorps xmm0, xmm0, [rip+m_sign]
    call expf
    vaddss xmm0, xmm0, [rip+m_one]
    vdivss xmm0, xmm4, xmm0
    ret

# xmm0 = x when x > 20, else log(1 + exp(x)).  The logarithm is taken in double precision:
# 1 + u = m 2^e with m in [sqrt(1/2), sqrt(2)), log m = 2 atanh((m-1)/(m+1)) as a series.
# Clobbers rax, rcx, rdx, xmm1-xmm5.
softplusf:
    vucomiss xmm0, [rip+m_twenty]
    ja 9f
    call expf
    vcvtss2sd xmm0, xmm0, xmm0              # u
    vucomisd xmm0, [rip+d_tiny]
    jb 8f                                   # log(1+u) = u for tiny u
    vaddsd xmm0, xmm0, [rip+d_one]
    vmovq rax, xmm0
    mov rcx, rax
    shr rcx, 52
    sub rcx, 1023                           # e
    mov rdx, 0x000fffffffffffff
    and rax, rdx
    mov rdx, 0x3ff0000000000000
    or rax, rdx
    vmovq xmm0, rax                         # m in [1, 2)
    vucomisd xmm0, [rip+d_sqrt2]
    jbe 1f
    vmulsd xmm0, xmm0, [rip+d_half]
    inc rcx
1:  vsubsd xmm1, xmm0, [rip+d_one]
    vaddsd xmm2, xmm0, [rip+d_one]
    vdivsd xmm1, xmm1, xmm2                 # s
    vmulsd xmm2, xmm1, xmm1                 # s^2
    lea rax, [rip+log_c]
    vmovsd xmm3, [rax]
    mov edx, 1
2:  vmulsd xmm3, xmm3, xmm2
    vaddsd xmm3, xmm3, [rax+rdx*8]
    inc edx
    cmp edx, 7
    jb 2b
    vmulsd xmm3, xmm3, xmm2
    vaddsd xmm3, xmm3, [rip+d_one]
    vmulsd xmm3, xmm3, xmm1
    vmulsd xmm3, xmm3, [rip+d_two]          # log m
    vcvtsi2sd xmm4, xmm4, rcx
    vmulsd xmm4, xmm4, [rip+d_ln2]
    vaddsd xmm0, xmm3, xmm4
8:  vcvtsd2ss xmm0, xmm0, xmm0
9:  ret

# xmm0 = angle (float, >= 0) -> xmm0 = sin, xmm1 = cos (float).  Computed in double precision:
# r = x - n pi/2, Taylor series on |r| <= pi/4, then the quadrant.  Clobbers rax, rdx, xmm2-xmm5.
sincos:
    vcvtss2sd xmm0, xmm0, xmm0
    vmulsd xmm1, xmm0, [rip+d_2opi]
    vcvtsd2si rax, xmm1                     # n, nearest
    vcvtsi2sd xmm1, xmm1, rax
    vmulsd xmm2, xmm1, [rip+d_pio2_hi]
    vsubsd xmm0, xmm0, xmm2
    vmulsd xmm2, xmm1, [rip+d_pio2_lo]
    vsubsd xmm0, xmm0, xmm2                 # r
    vmulsd xmm2, xmm0, xmm0                 # r^2
    lea rdx, [rip+sin_c]
    vmovsd xmm3, [rdx]
    vmulsd xmm3, xmm3, xmm2
    vaddsd xmm3, xmm3, [rdx+8]
    vmulsd xmm3, xmm3, xmm2
    vaddsd xmm3, xmm3, [rdx+16]
    vmulsd xmm3, xmm3, xmm2
    vaddsd xmm3, xmm3, [rdx+24]
    vmulsd xmm3, xmm3, xmm2
    vaddsd xmm3, xmm3, [rdx+32]
    vmulsd xmm3, xmm3, xmm2
    vaddsd xmm3, xmm3, [rdx+40]
    vmulsd xmm3, xmm3, xmm2
    vaddsd xmm3, xmm3, [rip+d_one]
    vmulsd xmm3, xmm3, xmm0                 # sin r
    lea rdx, [rip+cos_c]
    vmovsd xmm4, [rdx]
    vmulsd xmm4, xmm4, xmm2
    vaddsd xmm4, xmm4, [rdx+8]
    vmulsd xmm4, xmm4, xmm2
    vaddsd xmm4, xmm4, [rdx+16]
    vmulsd xmm4, xmm4, xmm2
    vaddsd xmm4, xmm4, [rdx+24]
    vmulsd xmm4, xmm4, xmm2
    vaddsd xmm4, xmm4, [rdx+32]
    vmulsd xmm4, xmm4, xmm2
    vaddsd xmm4, xmm4, [rdx+40]
    vmulsd xmm4, xmm4, xmm2
    vaddsd xmm4, xmm4, [rdx+48]
    vmulsd xmm4, xmm4, xmm2
    vaddsd xmm4, xmm4, [rip+d_one]          # cos r
    and eax, 3
    jz 4f
    cmp eax, 2
    jb 1f
    je 2f
    vxorpd xmm0, xmm4, [rip+d_sign]         # 3: sin = -cos r, cos = sin r
    vmovapd xmm1, xmm3
    jmp 5f
1:  vmovapd xmm0, xmm4                      # 1: sin = cos r, cos = -sin r
    vxorpd xmm1, xmm3, [rip+d_sign]
    jmp 5f
2:  vxorpd xmm0, xmm3, [rip+d_sign]         # 2: both negated
    vxorpd xmm1, xmm4, [rip+d_sign]
    jmp 5f
4:  vmovapd xmm0, xmm3
    vmovapd xmm1, xmm4
5:  vcvtsd2ss xmm0, xmm0, xmm0
    vcvtsd2ss xmm1, xmm1, xmm1
    ret

# ymm0 = exp(ymm0), eight values; the same range reduction and polynomial as expf.
# Clobbers ymm1-ymm3.
vexp8:
    vminps ymm0, ymm0, [rip+v_exp_hi]
    vmaxps ymm0, ymm0, [rip+v_exp_lo]
    vmulps ymm1, ymm0, [rip+v_log2e]
    vroundps ymm1, ymm1, 0
    vmulps ymm2, ymm1, [rip+v_ln2_hi]
    vsubps ymm0, ymm0, ymm2
    vmulps ymm2, ymm1, [rip+v_ln2_lo]
    vsubps ymm0, ymm0, ymm2
    vmulps ymm2, ymm0, [rip+v_p0]
    vaddps ymm2, ymm2, [rip+v_p1]
    vmulps ymm2, ymm2, ymm0
    vaddps ymm2, ymm2, [rip+v_p2]
    vmulps ymm2, ymm2, ymm0
    vaddps ymm2, ymm2, [rip+v_p3]
    vmulps ymm2, ymm2, ymm0
    vaddps ymm2, ymm2, [rip+v_p4]
    vmulps ymm2, ymm2, ymm0
    vaddps ymm2, ymm2, [rip+v_p5]
    vmulps ymm3, ymm0, ymm0
    vmulps ymm2, ymm2, ymm3
    vaddps ymm2, ymm2, ymm0
    vaddps ymm2, ymm2, [rip+v_one]
    vcvtps2dq ymm1, ymm1
    vextractf128 xmm3, ymm1, 1
    vpaddd xmm1, xmm1, [rip+v_127]
    vpslld xmm1, xmm1, 23
    vpaddd xmm3, xmm3, [rip+v_127]
    vpslld xmm3, xmm3, 23
    vinsertf128 ymm1, ymm1, xmm3, 1
    vmulps ymm0, ymm2, ymm1
    ret
