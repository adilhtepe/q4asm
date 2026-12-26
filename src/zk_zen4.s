# The kernels for AVX-512 (F, BW, DQ, VL) with VNNI; src/zenv.s chooses.  Written for Zen 4
# (docs/machines/ryzen7950x.md), which has vpdpbusd in the EVEX form only.
#
# Q8_0 rows: the values of every eight blocks are stored in turn, four of each block
# (zk_tr8, for the weights and for the activation), so vpdpbusd adds a block up in one
# dword and no sum is moved across a register.  K blocks lie as in the file: a block of 256 is unpacked once into four zmm registers, its scales
# into four more, and every activation of the segment is multiplied from there; nothing of
# a block goes through the stack.  The integer sums of the four lanes, the float
# operations and their order are those of the kernels of kfile.inc: the same results bit
# for bit (T-ISA, T-KFILE).  One activation is a segment of one, by the same code.
.equ KF_512, 1
.include "kfile.inc"

.balign 64
z_nib:      .fill 4, 8, 0               # shifts: low nibbles | high nibbles
            .fill 4, 8, 4
z_hl1:      .fill 4, 8, 4               # Q6_K, weights 0..63: bits 0-1 | 2-3 of the high bytes
            .fill 4, 8, 2               # to bits 4-5 (shift left)
z_hr2:      .fill 4, 8, 0               # weights 64..127: bits 4-5 | 6-7 (shift right)
            .fill 4, 8, 2
z_bit:      .fill 32, 1, 1              # Q5_K: the high bit of sub-blocks 2k | 2k+1
            .fill 32, 1, 2
            .fill 32, 1, 4
            .fill 32, 1, 8
            .fill 32, 1, 16
            .fill 32, 1, 32
            .fill 32, 1, 64
            .fill 32, 1, 128
z_s32:      .irp j, 0, 1, 2, 3, 4, 5, 6, 7      # vpermw: scale j for 32 weights (16 words)
            .fill 16, 2, \j
            .endr
z_s16:      .irp j, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15
            .fill 8, 2, \j                      # scale j for 16 weights (8 words)
            .endr
z_0f:       .long 0x0f0f0f0f
z_10:       .long 0x10101010
z_30:       .long 0x30303030

# Registers of a block, for all its activations:
#   zmm16 .. zmm19  the 256 weights as bytes      zmm20 .. zmm23  a scale (word) per pair
#   xmm2  the 8 mins (Q4_K, Q5_K); xmm2, xmm3 the 16 scales (Q6_K)
#   xmm13 dmin, xmm14 d; zmm24 .. zmm30 constants

# One activation: the kernel of one is the kernel of several on the pair in the view.
.macro KZ_ONE name
\name:
    lea r10, [rbp+SEG_Y]                # y, q, d, bs lie as in a pair
    mov r11d, 1
    jmp \name\()_m
.endm
.if (SEG_Q-SEG_Y-8) | (SEG_D-SEG_Y-16) | (SEG_BS-SEG_Y-24)
.error "a view does not hold y, q, d, bs as a pair does"
.endif
    KZ_ONE kf_q4k
    KZ_ONE kf_q5k
    KZ_ONE kf_q6k

# zmm6 = 16 dwords, sums of scale * weight * activation of the block at [rsi] -> xmm6, the
# four lanes added.  Clobbers zmm7 .. zmm11.
.macro KZ_DOT
    vpmaddubsw zmm8, zmm16, [rsi]
    vpmaddubsw zmm9, zmm17, [rsi+64]
    vpmaddubsw zmm10, zmm18, [rsi+128]
    vpmaddubsw zmm11, zmm19, [rsi+192]
    vpmaddwd zmm6, zmm8, zmm20
    vpmaddwd zmm7, zmm9, zmm21
    vpdpwssd zmm6, zmm10, zmm22
    vpdpwssd zmm7, zmm11, zmm23
    vpaddd zmm6, zmm6, zmm7
    vextracti64x4 ymm7, zmm6, 1
    vpaddd ymm6, ymm6, ymm7
    vextracti128 xmm7, ymm6, 1
    vpaddd xmm6, xmm6, xmm7
.endm

# Head of a Q4_K / Q5_K block: scales, mins, d, dmin.
.macro KZ45_HEAD
    K45_UNPACK
    vpermw zmm20, zmm27, zmm1
    vpermw zmm21, zmm28, zmm1
    vpermw zmm22, zmm29, zmm1
    vpermw zmm23, zmm30, zmm1
    movzx eax, word ptr [r14]
    vmovd xmm14, eax
    vcvtph2ps xmm14, xmm14
    movzx eax, word ptr [r14+2]
    vmovd xmm13, eax
    vcvtph2ps xmm13, xmm13
.endm

# One activation, in the order of the kernels of kfile.inc: the min term, then the sums.
.macro KZ45_PAIR
    KM_PAIR_PTRS
    vmovups xmm0, [r15]
    vmovdqu xmm3, [rdx]
    vphaddw xmm3, xmm3, [rdx+16]
    vpmaddwd xmm3, xmm3, xmm2
    vcvtdq2ps xmm3, xmm3
    vmulss xmm5, xmm13, [rdi+rbx*4]
    vshufps xmm5, xmm5, xmm5, 0
    vmulps xmm3, xmm3, xmm5
    vsubps xmm0, xmm0, xmm3
    KZ_DOT
    vmulss xmm4, xmm14, [rdi+rbx*4]
    vshufps xmm4, xmm4, xmm4, 0
    vcvtdq2ps xmm6, xmm6
    vmulps xmm6, xmm6, xmm4
    vaddps xmm0, xmm0, xmm6
    vmovups [r15], xmm0
    add r9, 32
    add r15, 16
.endm

.macro KZ_CONST tab
    vmovdqu64 zmm24, [rip+z_nib]
    vpbroadcastd zmm25, [rip+z_0f]
    vmovdqu64 zmm27, [rip+\tab]
    vmovdqu64 zmm28, [rip+\tab+64]
    vmovdqu64 zmm29, [rip+\tab+128]
    vmovdqu64 zmm30, [rip+\tab+192]
.endm

# 32 packed bytes at off -> 64 weights: the low nibbles, then the high ones.
.macro KZ_NIB dst, off
    vbroadcasti64x4 \dst, [r14+\off]
    vpsrlvq \dst, \dst, zmm24
    vpandd \dst, \dst, zmm25
.endm

.macro KZ_PREFETCH
    prefetcht0 [r14+PF_K]
    prefetcht0 [r14+PF_K+64]
    prefetcht0 [r14+PF_K+128]
.endm

.macro KZ_BLOCK_END bytes
    add r14, \bytes
    inc rbx
    cmp rbx, [rsp+KM_NBLK]
    jb 2b
    KM_ROW_END
    cmp r12, r13
    jb 1b
    add rsp, KM_FRAME
    ret
.endm

kf_q4k_m:
    KM_ENTER
    KZ_CONST z_s32
1:  KM_ROW_BEGIN
2:  KZ_PREFETCH
    KZ45_HEAD
    KZ_NIB zmm16, 16
    KZ_NIB zmm17, 48
    KZ_NIB zmm18, 80
    KZ_NIB zmm19, 112
    KM_PAIRS_BEGIN
3:  KZ45_PAIR
    dec rcx
    jnz 3b
    KZ_BLOCK_END 144

kf_q5k_m:
    KM_ENTER
    KZ_CONST z_s32
    vpbroadcastd zmm26, [rip+z_10]
1:  KM_ROW_BEGIN
2:  KZ_PREFETCH
    KZ45_HEAD
    vbroadcasti64x4 zmm12, [r14+16]     # the high bits, for both halves
    KZ_NIB zmm16, 48
    KZ_NIB zmm17, 80
    KZ_NIB zmm18, 112
    KZ_NIB zmm19, 144
    vptestmb k1, zmm12, [rip+z_bit]
    vptestmb k2, zmm12, [rip+z_bit+64]
    vptestmb k3, zmm12, [rip+z_bit+128]
    vptestmb k4, zmm12, [rip+z_bit+192]
    vpaddb zmm16{k1}, zmm16, zmm26
    vpaddb zmm17{k2}, zmm17, zmm26
    vpaddb zmm18{k3}, zmm18, zmm26
    vpaddb zmm19{k4}, zmm19, zmm26
    KM_PAIRS_BEGIN
3:  KZ45_PAIR
    dec rcx
    jnz 3b
    KZ_BLOCK_END 176

# 128 weights of a Q6_K block: 64 bytes of nibbles at 64 h, 32 bytes of high bits.
.macro KZ6_HALF lo, hi, h
    vmovdqu64 \hi, [r14+64*\h]
    vbroadcasti64x4 zmm8, [r14+128+32*\h]
    vpsllvq zmm9, zmm8, [rip+z_hl1]
    vpsrlvq zmm10, zmm8, [rip+z_hr2]
    vpandd \lo, \hi, zmm25
    vpsrlq \hi, \hi, 4
    vpandd \hi, \hi, zmm25
    vpternlogd \lo, zmm9, zmm26, 0xf8   # lo | (bits & 0x30)
    vpternlogd \hi, zmm10, zmm26, 0xf8
.endm

kf_q6k_m:
    KM_ENTER
    KZ_CONST z_s16
    vpbroadcastd zmm26, [rip+z_30]
1:  KM_ROW_BEGIN
2:  KZ_PREFETCH
    prefetcht0 [r14+PF_K+192]
    vpmovsxbw ymm1, xmmword ptr [r14+192]   # the 16 scales
    vpermw zmm20, zmm27, zmm1
    vpermw zmm21, zmm28, zmm1
    vpermw zmm22, zmm29, zmm1
    vpermw zmm23, zmm30, zmm1
    vmovdqa xmm2, xmm1
    vextracti128 xmm3, ymm1, 1
    movzx eax, word ptr [r14+208]
    vmovd xmm14, eax
    vcvtph2ps xmm14, xmm14
    KZ6_HALF zmm16, zmm17, 0
    KZ6_HALF zmm18, zmm19, 1
    KM_PAIRS_BEGIN
3:  KM_PAIR_PTRS
    KZ_DOT
    vpmaddwd xmm4, xmm2, [rdx]              # offset term: -32 * sum(scale_j * bsum_j)
    vpmaddwd xmm5, xmm3, [rdx+16]
    vpaddd xmm4, xmm4, xmm5
    vpslld xmm4, xmm4, 5
    vpsubd xmm6, xmm6, xmm4
    vmulss xmm5, xmm14, [rdi+rbx*4]
    vshufps xmm5, xmm5, xmm5, 0
    vcvtdq2ps xmm6, xmm6
    vmulps xmm6, xmm6, xmm5
    vaddps xmm6, xmm6, [r15]
    vmovups [r15], xmm6
    add r9, 32
    add r15, 16
    dec rcx
    jnz 3b
    KZ_BLOCK_END 210

# ---- Q8_0 rows ----

# The values of every eight Q8_0 blocks (256 bytes), four of each block in turn: dword g of
# block b goes from place 8 b + g to place 8 g + b.  Its own inverse.
# rdi = the values, rcx = groups of 256 bytes (1 or more).  Clobbers rcx, rdi, zmm16 .. zmm31.
.globl zk_tr8
zk_tr8:
1:  vmovdqu32 ymm16, [rdi]
    vmovdqu32 ymm17, [rdi+32]
    vmovdqu32 ymm18, [rdi+64]
    vmovdqu32 ymm19, [rdi+96]
    vinserti32x8 zmm16, zmm16, [rdi+128], 1     # blocks 0 | 4, 1 | 5, 2 | 6, 3 | 7
    vinserti32x8 zmm17, zmm17, [rdi+160], 1
    vinserti32x8 zmm18, zmm18, [rdi+192], 1
    vinserti32x8 zmm19, zmm19, [rdi+224], 1
    vpunpckldq zmm20, zmm16, zmm17
    vpunpckhdq zmm21, zmm16, zmm17
    vpunpckldq zmm22, zmm18, zmm19
    vpunpckhdq zmm23, zmm18, zmm19
    vpunpcklqdq zmm24, zmm20, zmm22     # lanes: g 0 | 4 of blocks 0-3, of blocks 4-7
    vpunpckhqdq zmm25, zmm20, zmm22     # g 1 | 5
    vpunpcklqdq zmm26, zmm21, zmm23     # g 2 | 6
    vpunpckhqdq zmm27, zmm21, zmm23     # g 3 | 7
    vshufi32x4 zmm28, zmm24, zmm25, 0x88        # g 0, g 1
    vshufi32x4 zmm29, zmm26, zmm27, 0x88        # g 2, g 3
    vshufi32x4 zmm30, zmm24, zmm25, 0xdd        # g 4, g 5
    vshufi32x4 zmm31, zmm26, zmm27, 0xdd        # g 6, g 7
    vmovdqu32 [rdi], zmm28
    vmovdqu32 [rdi+64], zmm29
    vmovdqu32 [rdi+128], zmm30
    vmovdqu32 [rdi+192], zmm31
    add rdi, 256
    dec rcx
    jnz 1b
    ret

.equ KQ_Y, 0                        # y, d, bs of up to four activations
.equ KQ_D, 32
.equ KQ_BS, 64
.equ KQ_FIRST, 96                   # first row, pairs and activations left
.equ KQ_PAIRS, 104
.equ KQ_NP, 112
.equ KQ_FRAME, 120

# Pair a of the pass: its q to a register, the rest to the frame.  r15 = the pairs.
.macro KQ_OPEN a, q
    mov rax, [r15+32*\a]
    mov [rsp+KQ_Y+8*\a], rax
    mov \q, [r15+32*\a+8]
    mov rax, [r15+32*\a+16]
    mov [rsp+KQ_D+8*\a], rax
    mov rax, [r15+32*\a+24]
    mov [rsp+KQ_BS+8*\a], rax
.endm

# Eight blocks (weights in zmm16 .. zmm19, their scales in ymm5) against activation a:
# ymm\a += (sum(u a) - 128 sum(a)) * (weight scale * activation scale), as kf_q8r.
.macro KQ_STEP a, q
    vpxor xmm8, xmm8, xmm8
    vpdpbusd zmm8, zmm16, [\q+rdx]
    vpdpbusd zmm8, zmm17, [\q+rdx+64]
    vpdpbusd zmm8, zmm18, [\q+rdx+128]
    vpdpbusd zmm8, zmm19, [\q+rdx+192]
    vextracti64x4 ymm9, zmm8, 1
    vpaddd ymm8, ymm8, ymm9
    mov rax, [rsp+KQ_BS+8*\a]
    vpmovsxwd ymm9, xmmword ptr [rax+rdi]
    vpslld ymm9, ymm9, 7
    vpsubd ymm8, ymm8, ymm9
    vcvtdq2ps ymm8, ymm8
    mov rax, [rsp+KQ_D+8*\a]
    vmulps ymm9, ymm5, [rax+rdi*2]
    vmulps ymm8, ymm8, ymm9
    vaddps ymm\a, ymm\a, ymm8
.endm

.macro KQ_CLOSE a
    vextractf128 xmm8, ymm\a, 1
    vaddps xmm8, xmm\a, xmm8
    vhaddps xmm8, xmm8, xmm8
    vhaddps xmm8, xmm8, xmm8
    mov rax, [rsp+KQ_Y+8*\a]
    vmovss [rax+r12*4], xmm8
.endm

# The rows r12 .. r13 against n activations (4 or 1).
.macro KQ_ROWS n
    KQ_OPEN 0, r8
    .if \n > 1
    KQ_OPEN 1, r9
    KQ_OPEN 2, r10
    KQ_OPEN 3, rsi
    .endif
1:  vxorps xmm0, xmm0, xmm0
    .if \n > 1
    vxorps xmm1, xmm1, xmm1
    vxorps xmm2, xmm2, xmm2
    vxorps xmm3, xmm3, xmm3
    .endif
    mov rcx, [rip+mv_nin]
    shr rcx, 4
    lea r11, [r14+rcx]              # the values, behind two bytes of scale a block
    shl rcx, 4                      # bytes of the values
    xor edx, edx
    xor edi, edi
2:  vcvtph2ps ymm5, xmmword ptr [r14+rdi]
    prefetcht0 [r11+rdx+PF_D]       # the hardware stream stops at every 4 KiB page
    prefetcht0 [r11+rdx+PF_D+64]
    prefetcht0 [r11+rdx+PF_D+128]
    prefetcht0 [r11+rdx+PF_D+192]
    vmovdqu64 zmm16, [r11+rdx]
    vmovdqu64 zmm17, [r11+rdx+64]
    vmovdqu64 zmm18, [r11+rdx+128]
    vmovdqu64 zmm19, [r11+rdx+192]
    KQ_STEP 0, r8
    .if \n > 1
    KQ_STEP 1, r9
    KQ_STEP 2, r10
    KQ_STEP 3, rsi
    .endif
    add rdi, 16
    add rdx, 256
    cmp rdx, rcx
    jb 2b
    KQ_CLOSE 0
    .if \n > 1
    KQ_CLOSE 1
    KQ_CLOSE 2
    KQ_CLOSE 3
    .endif
    add r14, [rip+mv_rb]
    inc r12
    cmp r12, r13
    jb 1b
.endm

# Q8_0 rows for any number of activations: four a pass over the rows of the call (the
# passes after the first find them in the cache), then one a pass.
    KZ_ONE kf_q8r
kf_q8r_m:
    sub rsp, KQ_FRAME
    mov [rsp+KQ_FIRST], r12
    mov [rsp+KQ_PAIRS], r10
    mov [rsp+KQ_NP], r11
3:  mov r12, [rsp+KQ_FIRST]
    mov r14, [rip+mv_rb]
    imul r14, r12
    add r14, [rbp+SEG_W]
    mov r15, [rsp+KQ_PAIRS]
    cmp qword ptr [rsp+KQ_NP], 4
    jb 4f
    KQ_ROWS 4
    add qword ptr [rsp+KQ_PAIRS], 128
    sub qword ptr [rsp+KQ_NP], 4
    jnz 3b
    add rsp, KQ_FRAME
    ret
4:  KQ_ROWS 1
    add qword ptr [rsp+KQ_PAIRS], 32
    dec qword ptr [rsp+KQ_NP]
    jnz 3b
    add rsp, KQ_FRAME
    ret

# The table of this family: Q8_0 rows for one activation and for several, then the K
# kernels for one activation (Q4_K, Q5_K, Q6_K) and for several.
.balign 8
.globl kf_tab_avx512
kf_tab_avx512:
    .quad kf_q8r, kf_q8r_m
    .quad kf_q4k, kf_q5k, kf_q6k
    .quad kf_q4k_m, kf_q5k_m, kf_q6k_m
