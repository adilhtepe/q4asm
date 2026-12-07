# Dequantization of the tensor formats used by the model to f32.
# Element order and arithmetic order follow ggml (dequantize_row_* in ggml-quants.c).
.include "defs.inc"

.section .rodata
.balign 16
mask_0f:    .long 15, 15, 15, 15
mask_01:    .long 1, 1, 1, 1
mask_03:    .long 3, 3, 3, 3
const_32:   .long 32, 32, 32, 32
bmask_0f:   .fill 16, 1, 15
iq4nl_tab:  .byte -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
e_dqtype:   .asciz "q4asm: no dequantizer for this tensor type\n"

.text
.globl dequant

# edi = ggml type, rsi = source, rdx = destination (f32), rcx = element count.
# The count must be a multiple of the block size of the type (256 covers all of them).
# Clobbers rax, rcx, rdx, rsi, rdi, r8-r11, xmm0-xmm7.
dequant:
    cmp edi, GT_F32
    je dq_f32
    cmp edi, GT_F16
    je dq_f16
    cmp edi, GT_BF16
    je dq_bf16
    cmp edi, GT_Q8_0
    je dq_q8_0
    cmp edi, GT_Q4_K
    je dq_q4_k
    cmp edi, GT_Q5_K
    je dq_q5_k
    cmp edi, GT_Q6_K
    je dq_q6_k
    cmp edi, GT_IQ4_NL
    je dq_iq4_nl
    lea rsi, [rip+e_dqtype]
    jmp die

dq_f32:
    mov rdi, rdx
    shl rcx, 2
    rep movsb
    ret

dq_f16:
    shr rcx, 3
    jz 2f
1:  vcvtph2ps ymm0, xmmword ptr [rsi]
    vmovups [rdx], ymm0
    add rsi, 16
    add rdx, 32
    dec rcx
    jnz 1b
2:  vzeroupper
    ret

# bf16 is the upper half of an f32
dq_bf16:
    shr rcx, 2
    jz 2f
1:  vpmovzxwd xmm0, qword ptr [rsi]
    vpslld xmm0, xmm0, 16
    vmovdqu [rdx], xmm0
    add rsi, 8
    add rdx, 16
    dec rcx
    jnz 1b
2:  ret

# block of 32: f16 d, int8 q[32]            x = d * q
dq_q8_0:
    shr rcx, 5
    jz 3f
1:  movzx eax, word ptr [rsi]
    vmovd xmm6, eax
    vcvtph2ps xmm6, xmm6
    vshufps xmm6, xmm6, xmm6, 0
    xor eax, eax
2:  vpmovsxbd xmm0, dword ptr [rsi+rax+2]
    vcvtdq2ps xmm0, xmm0
    vmulps xmm0, xmm0, xmm6
    vmovups [rdx+rax*4], xmm0
    add eax, 4
    cmp eax, 32
    jb 2b
    add rsi, 34
    add rdx, 128
    dec rcx
    jnz 1b
3:  ret

# Scale and minimum of sub-block j (0..7) from the 12 packed bytes at r8.
# in: r10d = j   out: eax = scale, r11d = minimum   clobbers edi
k4_scale_min:
    cmp r10d, 4
    jae 1f
    movzx eax, byte ptr [r8+r10]
    and eax, 63
    movzx r11d, byte ptr [r8+r10+4]
    and r11d, 63
    ret
1:  movzx eax, byte ptr [r8+r10+4]
    mov r11d, eax
    and eax, 15
    shr r11d, 4
    movzx edi, byte ptr [r8+r10-4]
    shr edi, 6
    shl edi, 4
    or eax, edi
    movzx edi, byte ptr [r8+r10]
    shr edi, 6
    shl edi, 4
    or r11d, edi
    ret

# block of 256: f16 d, f16 dmin, u8 scales[12], u8 qs[128]
# 8 sub-blocks of 32:  x = (d * sc) * q - (dmin * m),  q = 4-bit
dq_q4_k:
    shr rcx, 8
    jz 4f
1:  movzx eax, word ptr [rsi]
    vmovd xmm6, eax
    vcvtph2ps xmm6, xmm6
    movzx eax, word ptr [rsi+2]
    vmovd xmm7, eax
    vcvtph2ps xmm7, xmm7
    lea r8, [rsi+4]
    xor r10d, r10d
2:  call k4_scale_min
    vcvtsi2ss xmm0, xmm0, eax
    vmulss xmm0, xmm0, xmm6
    vshufps xmm0, xmm0, xmm0, 0
    vcvtsi2ss xmm1, xmm1, r11d
    vmulss xmm1, xmm1, xmm7
    vshufps xmm1, xmm1, xmm1, 0
    mov eax, r10d
    shr eax, 1
    shl eax, 5
    lea r9, [rsi+rax+16]            # the 32 bytes shared by sub-blocks 2i and 2i+1
    mov eax, r10d
    and eax, 1
    shl eax, 2
    vmovd xmm5, eax                 # low nibble for even j, high nibble for odd j
    xor eax, eax
3:  vpmovzxbd xmm2, dword ptr [r9+rax]
    vpsrld xmm2, xmm2, xmm5
    vpand xmm2, xmm2, [rip+mask_0f]
    vcvtdq2ps xmm2, xmm2
    vmulps xmm2, xmm2, xmm0
    vsubps xmm2, xmm2, xmm1
    vmovups [rdx+rax*4], xmm2
    add eax, 4
    cmp eax, 32
    jb 3b
    add rdx, 128
    inc r10d
    cmp r10d, 8
    jb 2b
    add rsi, 144
    dec rcx
    jnz 1b
4:  ret

# block of 256: f16 d, f16 dmin, u8 scales[12], u8 qh[32], u8 qs[128]
# as Q4_K with a fifth bit: bit j of qh[l] for sub-block j
dq_q5_k:
    shr rcx, 8
    jz 4f
1:  movzx eax, word ptr [rsi]
    vmovd xmm6, eax
    vcvtph2ps xmm6, xmm6
    movzx eax, word ptr [rsi+2]
    vmovd xmm7, eax
    vcvtph2ps xmm7, xmm7
    lea r8, [rsi+4]
    xor r10d, r10d
2:  call k4_scale_min
    vcvtsi2ss xmm0, xmm0, eax
    vmulss xmm0, xmm0, xmm6
    vshufps xmm0, xmm0, xmm0, 0
    vcvtsi2ss xmm1, xmm1, r11d
    vmulss xmm1, xmm1, xmm7
    vshufps xmm1, xmm1, xmm1, 0
    mov eax, r10d
    shr eax, 1
    shl eax, 5
    lea r9, [rsi+rax+48]
    mov eax, r10d
    and eax, 1
    shl eax, 2
    vmovd xmm5, eax
    vmovd xmm4, r10d                # bit number inside qh
    xor eax, eax
3:  vpmovzxbd xmm2, dword ptr [r9+rax]
    vpsrld xmm2, xmm2, xmm5
    vpand xmm2, xmm2, [rip+mask_0f]
    vpmovzxbd xmm3, dword ptr [rsi+rax+16]
    vpsrld xmm3, xmm3, xmm4
    vpand xmm3, xmm3, [rip+mask_01]
    vpslld xmm3, xmm3, 4
    vpor xmm2, xmm2, xmm3
    vcvtdq2ps xmm2, xmm2
    vmulps xmm2, xmm2, xmm0
    vsubps xmm2, xmm2, xmm1
    vmovups [rdx+rax*4], xmm2
    add eax, 4
    cmp eax, 32
    jb 3b
    add rdx, 128
    inc r10d
    cmp r10d, 8
    jb 2b
    add rsi, 176
    dec rcx
    jnz 1b
4:  ret

# block of 256: u8 ql[128], u8 qh[64], int8 scales[16], f16 d
# 16 sub-blocks of 16:  x = (d * sc[j]) * (q - 32),  q = 6-bit
# sub-block j: c = j>>3, jj = j&7, k = jj>>1, h = jj&1
#   low 4 bits : ql[64c + 16h + 32(k&1) + t] >> 4(k>>1)
#   high 2 bits: qh[32c + 16h + t] >> 2k
dq_q6_k:
    shr rcx, 8
    jz 4f
1:  movzx eax, word ptr [rsi+208]
    vmovd xmm6, eax
    vcvtph2ps xmm6, xmm6
    xor r10d, r10d
2:  movsx eax, byte ptr [rsi+r10+192]
    vcvtsi2ss xmm0, xmm0, eax
    vmulss xmm0, xmm0, xmm6
    vshufps xmm0, xmm0, xmm0, 0
    mov r8d, r10d
    shr r8d, 3                      # c
    mov r9d, r10d
    and r9d, 7                      # jj
    mov r11d, r9d
    and r11d, 1
    shl r11d, 4                     # 16h
    shr r9d, 1                      # k
    mov eax, r8d
    shl eax, 5
    add eax, r11d
    lea rdi, [rsi+rax+128]          # qh bytes
    mov eax, r8d
    shl eax, 6
    add eax, r11d
    mov r8d, r9d
    and r8d, 1
    shl r8d, 5
    add eax, r8d
    lea r8, [rsi+rax]               # ql bytes
    mov eax, r9d
    shr eax, 1
    shl eax, 2
    vmovd xmm5, eax                 # nibble shift
    lea eax, [r9+r9]
    vmovd xmm4, eax                 # qh shift
    xor eax, eax
3:  vpmovzxbd xmm2, dword ptr [r8+rax]
    vpsrld xmm2, xmm2, xmm5
    vpand xmm2, xmm2, [rip+mask_0f]
    vpmovzxbd xmm3, dword ptr [rdi+rax]
    vpsrld xmm3, xmm3, xmm4
    vpand xmm3, xmm3, [rip+mask_03]
    vpslld xmm3, xmm3, 4
    vpor xmm2, xmm2, xmm3
    vpsubd xmm2, xmm2, [rip+const_32]
    vcvtdq2ps xmm2, xmm2
    vmulps xmm2, xmm2, xmm0
    vmovups [rdx+rax*4], xmm2
    add eax, 4
    cmp eax, 16
    jb 3b
    add rdx, 64
    inc r10d
    cmp r10d, 16
    jb 2b
    add rsi, 210
    dec rcx
    jnz 1b
4:  ret

# block of 32: f16 d, u8 qs[16]     x[i] = d * tab[qs[i] & 15], x[16+i] = d * tab[qs[i] >> 4]
dq_iq4_nl:
    shr rcx, 5
    jz 4f
    vmovdqa xmm7, [rip+iq4nl_tab]
1:  movzx eax, word ptr [rsi]
    vmovd xmm6, eax
    vcvtph2ps xmm6, xmm6
    vshufps xmm6, xmm6, xmm6, 0
    vmovdqu xmm2, [rsi+2]
    vpand xmm3, xmm2, [rip+bmask_0f]
    vpshufb xmm3, xmm7, xmm3        # values of the low nibbles
    vpsrlw xmm4, xmm2, 4
    vpand xmm4, xmm4, [rip+bmask_0f]
    vpshufb xmm4, xmm7, xmm4        # values of the high nibbles
    xor eax, eax
2:  vpmovsxbd xmm0, xmm3
    vcvtdq2ps xmm0, xmm0
    vmulps xmm0, xmm0, xmm6
    vmovups [rdx+rax*4], xmm0
    vpmovsxbd xmm0, xmm4
    vcvtdq2ps xmm0, xmm0
    vmulps xmm0, xmm0, xmm6
    vmovups [rdx+rax*4+64], xmm0
    vpsrldq xmm3, xmm3, 4
    vpsrldq xmm4, xmm4, 4
    add eax, 4
    cmp eax, 16
    jb 2b
    add rsi, 18
    add rdx, 128
    dec rcx
    jnz 1b
4:  ret
