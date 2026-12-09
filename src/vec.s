# Element-wise vector helpers for the forward pass.  All are reentrant.
.include "defs.inc"

.section .rodata
.balign 4
v1:         .float 1.0

.text
.globl rms_norm, rms_norm4, vec_silu, vec_sigmoid, vec_scale, vec_copy, tensor_f32, f16_round, swiglu, vec_mul

# y[i] = x[i] * s [* g[i]] with s = 1 / sqrtf(mean(x^2) + eps); the sum of squares is taken
# in double precision, as ggml does.  rsi = x, rdx = y (may be x), rcx = n (multiple of 8),
# r8 = g or 0, xmm0 = eps.  Returns xmm0 = s.  Clobbers rax, ymm1-ymm3.
rms_norm:
    vxorpd ymm1, ymm1, ymm1
    vxorpd ymm2, ymm2, ymm2
    xor eax, eax
1:  vcvtps2pd ymm3, xmmword ptr [rsi+rax*4]
    vmulpd ymm3, ymm3, ymm3
    vaddpd ymm1, ymm1, ymm3
    vcvtps2pd ymm3, xmmword ptr [rsi+rax*4+16]
    vmulpd ymm3, ymm3, ymm3
    vaddpd ymm2, ymm2, ymm3
    add rax, 8
    cmp rax, rcx
    jb 1b
rms_fin:                            # the sums in ymm1 and ymm2 -> the scale, applied
    vaddpd ymm1, ymm1, ymm2
    vextractf128 xmm2, ymm1, 1
    vaddpd xmm1, xmm1, xmm2
    vhaddpd xmm1, xmm1, xmm1
    vcvtsi2sd xmm2, xmm2, rcx
    vdivsd xmm1, xmm1, xmm2
    vcvtsd2ss xmm1, xmm1, xmm1
    vaddss xmm1, xmm1, xmm0
    vsqrtss xmm1, xmm1, xmm1
    vmovss xmm0, [rip+v1]
    vdivss xmm0, xmm0, xmm1
    vshufps xmm1, xmm0, xmm0, 0
    vinsertf128 ymm1, ymm1, xmm1, 1
    xor eax, eax
    test r8, r8
    jz 3f
2:  vmulps ymm2, ymm1, [rsi+rax*4]
    vmulps ymm2, ymm2, [r8+rax*4]
    vmovups [rdx+rax*4], ymm2
    add rax, 8
    cmp rax, rcx
    jb 2b
    ret
3:  vmulps ymm2, ymm1, [rsi+rax*4]
    vmovups [rdx+rax*4], ymm2
    add rax, 8
    cmp rax, rcx
    jb 3b
    ret

# rms_norm of four vectors one after the other in memory (x, y and g each four times rcx
# elements), each with exactly the arithmetic of rms_norm: the four sums of squares run
# side by side, which keeps the adders busy where one sum waits for its last addition.
# Clobbers rax, rsi, rdx, r8, r9, r10, r11, ymm0-ymm3, ymm6, ymm8-ymm15.
rms_norm4:
    vmovaps xmm6, xmm0
    lea r9, [rsi+rcx*4]
    lea r10, [r9+rcx*4]
    lea r11, [r10+rcx*4]
    vxorpd ymm8, ymm8, ymm8
    vxorpd ymm9, ymm9, ymm9
    vxorpd ymm10, ymm10, ymm10
    vxorpd ymm11, ymm11, ymm11
    vxorpd ymm12, ymm12, ymm12
    vxorpd ymm13, ymm13, ymm13
    vxorpd ymm14, ymm14, ymm14
    vxorpd ymm15, ymm15, ymm15
    xor eax, eax
1:  vcvtps2pd ymm0, xmmword ptr [rsi+rax*4]
    vcvtps2pd ymm1, xmmword ptr [rsi+rax*4+16]
    vcvtps2pd ymm2, xmmword ptr [r9+rax*4]
    vcvtps2pd ymm3, xmmword ptr [r9+rax*4+16]
    vmulpd ymm0, ymm0, ymm0
    vmulpd ymm1, ymm1, ymm1
    vmulpd ymm2, ymm2, ymm2
    vmulpd ymm3, ymm3, ymm3
    vaddpd ymm8, ymm8, ymm0
    vaddpd ymm9, ymm9, ymm1
    vaddpd ymm10, ymm10, ymm2
    vaddpd ymm11, ymm11, ymm3
    vcvtps2pd ymm0, xmmword ptr [r10+rax*4]
    vcvtps2pd ymm1, xmmword ptr [r10+rax*4+16]
    vcvtps2pd ymm2, xmmword ptr [r11+rax*4]
    vcvtps2pd ymm3, xmmword ptr [r11+rax*4+16]
    vmulpd ymm0, ymm0, ymm0
    vmulpd ymm1, ymm1, ymm1
    vmulpd ymm2, ymm2, ymm2
    vmulpd ymm3, ymm3, ymm3
    vaddpd ymm12, ymm12, ymm0
    vaddpd ymm13, ymm13, ymm1
    vaddpd ymm14, ymm14, ymm2
    vaddpd ymm15, ymm15, ymm3
    add rax, 8
    cmp rax, rcx
    jb 1b
    vmovapd ymm1, ymm8
    vmovapd ymm2, ymm9
    call 2f
    vmovapd ymm1, ymm10
    vmovapd ymm2, ymm11
    call 2f
    vmovapd ymm1, ymm12
    vmovapd ymm2, ymm13
    call 2f
    vmovapd ymm1, ymm14
    vmovapd ymm2, ymm15
2:  vmovaps xmm0, xmm6              # one vector: scale and weights, then to the next
    call rms_fin
    lea rsi, [rsi+rcx*4]
    lea rdx, [rdx+rcx*4]
    lea r8, [r8+rcx*4]
    ret

# x[i] = silu(x[i]).  rsi = x, rcx = n > 0.  Clobbers rax, rcx, rsi, ymm0-ymm4.
vec_silu:
1:  cmp rcx, 8
    jb 2f
    vmovups ymm4, [rsi]
    vxorps ymm0, ymm4, [rip+v_sign]
    call vexp8
    vaddps ymm0, ymm0, [rip+v_one]
    vdivps ymm0, ymm4, ymm0
    vmovups [rsi], ymm0
    add rsi, 32
    sub rcx, 8
    jnz 1b
    ret
2:  vmovss xmm0, [rsi]
    call siluf
    vmovss [rsi], xmm0
    add rsi, 4
    dec rcx
    jnz 2b
    ret

# x[i] = sigmoid(x[i]).  rsi = x, rcx = n > 0.  Clobbers rax, rcx, rsi, ymm0-ymm4.
vec_sigmoid:
1:  cmp rcx, 8
    jb 2f
    vmovups ymm0, [rsi]
    vxorps ymm0, ymm0, [rip+v_sign]
    call vexp8
    vaddps ymm0, ymm0, [rip+v_one]
    vmovaps ymm4, [rip+v_one]
    vdivps ymm0, ymm4, ymm0
    vmovups [rsi], ymm0
    add rsi, 32
    sub rcx, 8
    jnz 1b
    ret
2:  vmovss xmm0, [rsi]
    call sigmoidf
    vmovss [rsi], xmm0
    add rsi, 4
    dec rcx
    jnz 2b
    ret

# g[i] = silu(g[i]) * u[i].  rsi = g, rdx = u, rcx = n > 0.
# Clobbers rax, rcx, rdx, rsi, ymm0-ymm4.
swiglu:
1:  cmp rcx, 8
    jb 2f
    vmovups ymm4, [rsi]
    vxorps ymm0, ymm4, [rip+v_sign]
    call vexp8
    vaddps ymm0, ymm0, [rip+v_one]
    vdivps ymm0, ymm4, ymm0
    vmulps ymm0, ymm0, [rdx]
    vmovups [rsi], ymm0
    add rsi, 32
    add rdx, 32
    sub rcx, 8
    jnz 1b
    ret
2:  vmovss xmm0, [rsi]
    call siluf
    vmulss xmm0, xmm0, [rdx]
    vmovss [rsi], xmm0
    add rsi, 4
    add rdx, 4
    dec rcx
    jnz 2b
    ret

# g[i] *= u[i].  rsi = g, rdx = u, rcx = n, a multiple of 8.  Clobbers rcx, rdx, rsi, ymm0.
vec_mul:
1:  vmovups ymm0, [rsi]
    vmulps ymm0, ymm0, [rdx]
    vmovups [rsi], ymm0
    add rsi, 32
    add rdx, 32
    sub rcx, 8
    ja 1b
    ret

# x[i] *= xmm0.  rsi = x, rcx = n > 0.  Clobbers rcx, rsi, ymm1, ymm2.
vec_scale:
    vshufps xmm1, xmm0, xmm0, 0
    vinsertf128 ymm1, ymm1, xmm1, 1
1:  cmp rcx, 8
    jb 2f
    vmulps ymm2, ymm1, [rsi]
    vmovups [rsi], ymm2
    add rsi, 32
    sub rcx, 8
    jnz 1b
    ret
2:  vmulss xmm2, xmm0, [rsi]
    vmovss [rsi], xmm2
    add rsi, 4
    dec rcx
    jnz 2b
    ret

# Copy rcx floats from rsi to rdi.  Clobbers rcx, rsi, rdi.
vec_copy:
    rep movsd
    ret

# Dequantize a whole tensor.  rdi = tensor entry, rdx = destination (f32).
# Clobbers rax, rcx, rdx, rsi, rdi, r8-r11, xmm0-xmm7.
tensor_f32:
    call tensor_count
    mov rcx, rax
    mov rsi, [rdi+T_DATA]
    mov edi, [rdi+T_TYPE]
    jmp dequant

# Round floats to half precision and back, as a half-precision cache would.
# rsi = x, rcx = n, a multiple of 8.  Clobbers rcx, rsi, ymm0.
f16_round:
1:  vmovups ymm0, [rsi]
    vcvtps2ph xmm0, ymm0, 0
    vcvtph2ps ymm0, xmm0
    vmovups [rsi], ymm0
    add rsi, 32
    sub rcx, 8
    ja 1b
    ret
