# Integer kernels for K-quant rows in the form they have in the model file (laptop).
#
# On this machine model_localize leaves the expert stacks in the mapped file: their copy
# (20.4 GiB) does not fit in 32 GB beside a desktop.  The kernels of qdot.s read the private
# forms model_localize writes (GT_Q4KP, GT_Q5KP, GT_Q6KP: the weights of every two
# sub-blocks interleaved), so rows that were not copied need kernels of their own: these,
# which read GT_Q4_K, GT_Q5_K and GT_Q6_K blocks as they are stored, with the activation
# of act_q8k (sums per 16, values in their order).  mv_begin (blas.s) picks them by the
# type of the tensor.
#
# They are the K kernels of the engine as it was before the private K forms (fa0f1f3),
# with the loops over a block for several activations in 256-bit integers (AVX2), which
# this processor has: 32 weights a step.  The integer sums are the same numbers whichever
# width forms them, and the kernel for several activations does for each of them the
# float operations of the kernel for one, in its order: a batch gives every activation
# the bits a single product gives it (T-KFILE).
#
# Conventions as in qdot.s: rbp = view, r12 = first row, r13 = end row; the kernels for
# several activations also take r10 = pairs (32 bytes each: y, q, d, bs) and r11 = their
# number (at most 32).  The result of a row goes to y of the view (one activation) or of
# every pair.  They may clobber every register except rbp, r13 and rsp.
.include "defs.inc"

.equ PF_K, 768                      # prefetch distance, bytes

.section .rodata
.balign 16
k_0f:       .fill 16, 1, 0x0f
k_03:       .fill 16, 1, 0x03
k_10:       .fill 16, 1, 0x10
k_80:       .fill 16, 1, 0x80
k_bias:     .fill 8, 2, 16*128
k_bit:      .fill 16, 1, 1          # byte masks 1 << b, b = 0 .. 7
            .fill 16, 1, 2
            .fill 16, 1, 4
            .fill 16, 1, 8
            .fill 16, 1, 16
            .fill 16, 1, 32
            .fill 16, 1, 64
            .fill 16, 1, 128
n5_lo:      .byte 0,0,0,0,0,0,0,0,1,1,1,1,1,1,1,1       # pshufb: the byte that holds the bit of value j
n5_hi:      .byte 2,2,2,2,2,2,2,2,3,3,3,3,3,3,3,3
n5_bit:     .byte 1,2,4,8,16,32,64,128,1,2,4,8,16,32,64,128
k_bw:       .byte 0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1       # pshufb: broadcast word j of 8
            .byte 2,3,2,3,2,3,2,3,2,3,2,3,2,3,2,3
            .byte 4,5,4,5,4,5,4,5,4,5,4,5,4,5,4,5
            .byte 6,7,6,7,6,7,6,7,6,7,6,7,6,7,6,7
            .byte 8,9,8,9,8,9,8,9,8,9,8,9,8,9,8,9
            .byte 10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11
            .byte 12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13
            .byte 14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15

.text
.globl kern_q4k_f, kern_q5k_f, kern_q6k_f, kern_q4k_fm, kern_q5k_fm, kern_q6k_fm

# Common entry of the K-quant kernels.
# Leaves r14 = row pointer, r15 = y, rbx = blocks of 256 per row.
.macro KJOB_ENTER
    mov r14, [rip+mv_rb]
    imul r14, r12
    add r14, [rbp+SEG_W]
    mov r15, [rbp+SEG_Y]
    mov rbx, [rip+mv_nin]
    shr rbx, 8
    vmovdqa xmm15, [rip+k_0f]
.endm

.macro KJOB_ROW
    mov r8, [rbp+SEG_Q]
    mov r9, [rbp+SEG_D]
    mov r10, [rbp+SEG_BS]
    mov rcx, rbx
    vxorps xmm0, xmm0, xmm0
.endm

# Unpack the 12 packed bytes at [r14+4] into xmm1 = 8 scales, xmm2 = 8 mins (int16), and
# apply the min term of the block: xmm0 -= dmin * dx * sum(min_j * bsum_j).
# Leaves xmm4 = d * dx broadcast.  Clobbers rax, rdx, rsi, rdi, r11, xmm3, xmm5.
.macro K45_HEAD
    mov eax, [r14+4]
    mov edx, [r14+8]
    mov esi, [r14+12]
    mov edi, esi
    shr edi, 4
    and edi, 0x0f0f0f0f
    mov r11d, edx
    shr r11d, 6
    and r11d, 0x03030303
    shl r11d, 4
    or edi, r11d                    # mins 4..7
    mov r11d, edx
    and r11d, 0x3f3f3f3f            # mins 0..3
    and esi, 0x0f0f0f0f
    mov edx, eax
    shr edx, 6
    and edx, 0x03030303
    shl edx, 4
    or esi, edx                     # scales 4..7
    and eax, 0x3f3f3f3f             # scales 0..3
    shl rsi, 32
    or rax, rsi
    vmovq xmm1, rax
    vpmovzxbw xmm1, xmm1
    shl rdi, 32
    or r11, rdi
    vmovq xmm2, r11
    vpmovzxbw xmm2, xmm2
    vmovdqu xmm3, [r10]
    vphaddw xmm3, xmm3, [r10+16]    # activation sums per 32
    vpmaddwd xmm3, xmm3, xmm2
    vcvtdq2ps xmm3, xmm3
    movzx eax, word ptr [r14+2]
    vmovd xmm5, eax
    vcvtph2ps xmm5, xmm5
    vmulss xmm5, xmm5, [r9]
    vshufps xmm5, xmm5, xmm5, 0
    vmulps xmm3, xmm3, xmm5
    vsubps xmm0, xmm0, xmm3
    movzx eax, word ptr [r14]
    vmovd xmm4, eax
    vcvtph2ps xmm4, xmm4
    vmulss xmm4, xmm4, [r9]
    vshufps xmm4, xmm4, xmm4, 0
.endm

# Q4_K weights (144 bytes per 256: d, dmin, 12 scale bytes, 128 nibble bytes).
kern_q4k_f:
    KJOB_ENTER
1:  KJOB_ROW
2:  prefetcht0 [r14+PF_K]
    prefetcht0 [r14+PF_K+64]
    prefetcht0 [r14+PF_K+128]
    K45_HEAD
    vpxor xmm6, xmm6, xmm6
    .irp k, 0, 1, 2, 3
    vmovdqu xmm8, [r14+16+32*\k]
    vmovdqu xmm9, [r14+32+32*\k]
    vpand xmm10, xmm8, xmm15
    vpand xmm11, xmm9, xmm15
    vpsrlw xmm8, xmm8, 4
    vpand xmm8, xmm8, xmm15
    vpsrlw xmm9, xmm9, 4
    vpand xmm9, xmm9, xmm15
    vpmaddubsw xmm10, xmm10, [r8+64*\k]
    vpmaddubsw xmm11, xmm11, [r8+64*\k+16]
    vpaddw xmm10, xmm10, xmm11
    vpmaddubsw xmm8, xmm8, [r8+64*\k+32]
    vpmaddubsw xmm9, xmm9, [r8+64*\k+48]
    vpaddw xmm8, xmm8, xmm9
    vpshufb xmm12, xmm1, [rip+k_bw+32*\k]
    vpmaddwd xmm10, xmm10, xmm12
    vpaddd xmm6, xmm6, xmm10
    vpshufb xmm12, xmm1, [rip+k_bw+32*\k+16]
    vpmaddwd xmm8, xmm8, xmm12
    vpaddd xmm6, xmm6, xmm8
    .endr
    vcvtdq2ps xmm6, xmm6
    vmulps xmm6, xmm6, xmm4
    vaddps xmm0, xmm0, xmm6
    add r14, 144
    add r8, 256
    add r9, 4
    add r10, 32
    dec rcx
    jnz 2b
    vhaddps xmm0, xmm0, xmm0
    vhaddps xmm0, xmm0, xmm0
    vmovss [r15+r12*4], xmm0
    inc r12
    cmp r12, r13
    jb 1b
    ret

# Q5_K weights (176 bytes per 256: d, dmin, 12 scale bytes, 32 high-bit bytes,
# 128 nibble bytes).
kern_q5k_f:
    KJOB_ENTER
1:  KJOB_ROW
2:  prefetcht0 [r14+PF_K]
    prefetcht0 [r14+PF_K+64]
    prefetcht0 [r14+PF_K+128]
    K45_HEAD
    vpxor xmm6, xmm6, xmm6
    vmovdqu xmm13, [r14+16]         # high bits of elements 0..15 of every sub-block
    vmovdqu xmm14, [r14+32]         # and of elements 16..31
    .irp k, 0, 1, 2, 3
    vmovdqu xmm8, [r14+48+32*\k]
    vmovdqu xmm9, [r14+64+32*\k]
    vpand xmm10, xmm8, xmm15
    vpand xmm11, xmm9, xmm15
    vpsrlw xmm8, xmm8, 4
    vpand xmm8, xmm8, xmm15
    vpsrlw xmm9, xmm9, 4
    vpand xmm9, xmm9, xmm15
    vmovdqa xmm7, [rip+k_bit+32*\k]
    vpand xmm12, xmm13, xmm7
    vpcmpeqb xmm12, xmm12, xmm7
    vpand xmm12, xmm12, [rip+k_10]
    vpor xmm10, xmm10, xmm12
    vpand xmm12, xmm14, xmm7
    vpcmpeqb xmm12, xmm12, xmm7
    vpand xmm12, xmm12, [rip+k_10]
    vpor xmm11, xmm11, xmm12
    vmovdqa xmm7, [rip+k_bit+32*\k+16]
    vpand xmm12, xmm13, xmm7
    vpcmpeqb xmm12, xmm12, xmm7
    vpand xmm12, xmm12, [rip+k_10]
    vpor xmm8, xmm8, xmm12
    vpand xmm12, xmm14, xmm7
    vpcmpeqb xmm12, xmm12, xmm7
    vpand xmm12, xmm12, [rip+k_10]
    vpor xmm9, xmm9, xmm12
    vpmaddubsw xmm10, xmm10, [r8+64*\k]
    vpmaddubsw xmm11, xmm11, [r8+64*\k+16]
    vpaddw xmm10, xmm10, xmm11
    vpmaddubsw xmm8, xmm8, [r8+64*\k+32]
    vpmaddubsw xmm9, xmm9, [r8+64*\k+48]
    vpaddw xmm8, xmm8, xmm9
    vpshufb xmm12, xmm1, [rip+k_bw+32*\k]
    vpmaddwd xmm10, xmm10, xmm12
    vpaddd xmm6, xmm6, xmm10
    vpshufb xmm12, xmm1, [rip+k_bw+32*\k+16]
    vpmaddwd xmm8, xmm8, xmm12
    vpaddd xmm6, xmm6, xmm8
    .endr
    vcvtdq2ps xmm6, xmm6
    vmulps xmm6, xmm6, xmm4
    vaddps xmm0, xmm0, xmm6
    add r14, 176
    add r8, 256
    add r9, 4
    add r10, 32
    dec rcx
    jnz 2b
    vhaddps xmm0, xmm0, xmm0
    vhaddps xmm0, xmm0, xmm0
    vmovss [r15+r12*4], xmm0
    inc r12
    cmp r12, r13
    jb 1b
    ret

# One 16-element piece of a Q6_K block: xmm6 += scale_j * sum(q * x).
# lo = register with the low 4 bits, hi = register with the 2 high bits already at bit 4.
.macro K6_PIECE lo, hi, xoff, sreg, j
    vpor \lo, \lo, \hi
    vpmaddubsw \lo, \lo, [r8+\xoff]
    vpshufb xmm12, \sreg, [rip+k_bw+16*\j]
    vpmaddwd \lo, \lo, xmm12
    vpaddd xmm6, xmm6, \lo
.endm

# Q6_K weights (210 bytes per 256: 128 low-nibble bytes, 64 high-bit bytes,
# 16 int8 scales, d).  Values are stored with an offset of 32.
kern_q6k_f:
    KJOB_ENTER
1:  KJOB_ROW
2:  prefetcht0 [r14+PF_K]
    prefetcht0 [r14+PF_K+64]
    prefetcht0 [r14+PF_K+128]
    prefetcht0 [r14+PF_K+192]
    vpmovsxbw xmm1, qword ptr [r14+192]     # scales 0..7
    vpmovsxbw xmm2, qword ptr [r14+200]     # scales 8..15
    vpmaddwd xmm6, xmm1, [r10]              # offset term: 32 * sum(scale_j * bsum_j)
    vpmaddwd xmm7, xmm2, [r10+16]
    vpaddd xmm6, xmm6, xmm7
    vpslld xmm6, xmm6, 5
    vpxor xmm7, xmm7, xmm7
    vpsubd xmm6, xmm7, xmm6
    .irp h, 0, 1
    vmovdqu xmm3, [r14+128+32*\h]           # high bits for elements l = 0..15
    vmovdqu xmm4, [r14+144+32*\h]           # l = 16..31
    # q1: low nibbles of ql[0..31], high bits 0-1
    vmovdqu xmm8, [r14+64*\h]
    vmovdqu xmm9, [r14+64*\h+16]
    vpand xmm10, xmm8, xmm15
    vpand xmm11, xmm3, [rip+k_03]
    vpsllw xmm11, xmm11, 4
    .if \h == 0
    K6_PIECE xmm10, xmm11, 0, xmm1, 0
    .else
    K6_PIECE xmm10, xmm11, 128, xmm2, 0
    .endif
    vpand xmm10, xmm9, xmm15
    vpand xmm11, xmm4, [rip+k_03]
    vpsllw xmm11, xmm11, 4
    .if \h == 0
    K6_PIECE xmm10, xmm11, 16, xmm1, 1
    .else
    K6_PIECE xmm10, xmm11, 144, xmm2, 1
    .endif
    # q3: high nibbles of ql[0..31], high bits 4-5
    vpsrlw xmm10, xmm8, 4
    vpand xmm10, xmm10, xmm15
    vpsrlw xmm11, xmm3, 4
    vpand xmm11, xmm11, [rip+k_03]
    vpsllw xmm11, xmm11, 4
    .if \h == 0
    K6_PIECE xmm10, xmm11, 64, xmm1, 4
    .else
    K6_PIECE xmm10, xmm11, 192, xmm2, 4
    .endif
    vpsrlw xmm10, xmm9, 4
    vpand xmm10, xmm10, xmm15
    vpsrlw xmm11, xmm4, 4
    vpand xmm11, xmm11, [rip+k_03]
    vpsllw xmm11, xmm11, 4
    .if \h == 0
    K6_PIECE xmm10, xmm11, 80, xmm1, 5
    .else
    K6_PIECE xmm10, xmm11, 208, xmm2, 5
    .endif
    # q2: low nibbles of ql[32..63], high bits 2-3
    vmovdqu xmm8, [r14+64*\h+32]
    vmovdqu xmm9, [r14+64*\h+48]
    vpand xmm10, xmm8, xmm15
    vpsrlw xmm11, xmm3, 2
    vpand xmm11, xmm11, [rip+k_03]
    vpsllw xmm11, xmm11, 4
    .if \h == 0
    K6_PIECE xmm10, xmm11, 32, xmm1, 2
    .else
    K6_PIECE xmm10, xmm11, 160, xmm2, 2
    .endif
    vpand xmm10, xmm9, xmm15
    vpsrlw xmm11, xmm4, 2
    vpand xmm11, xmm11, [rip+k_03]
    vpsllw xmm11, xmm11, 4
    .if \h == 0
    K6_PIECE xmm10, xmm11, 48, xmm1, 3
    .else
    K6_PIECE xmm10, xmm11, 176, xmm2, 3
    .endif
    # q4: high nibbles of ql[32..63], high bits 6-7
    vpsrlw xmm10, xmm8, 4
    vpand xmm10, xmm10, xmm15
    vpsrlw xmm11, xmm3, 6
    vpand xmm11, xmm11, [rip+k_03]
    vpsllw xmm11, xmm11, 4
    .if \h == 0
    K6_PIECE xmm10, xmm11, 96, xmm1, 6
    .else
    K6_PIECE xmm10, xmm11, 224, xmm2, 6
    .endif
    vpsrlw xmm10, xmm9, 4
    vpand xmm10, xmm10, xmm15
    vpsrlw xmm11, xmm4, 6
    vpand xmm11, xmm11, [rip+k_03]
    vpsllw xmm11, xmm11, 4
    .if \h == 0
    K6_PIECE xmm10, xmm11, 112, xmm1, 7
    .else
    K6_PIECE xmm10, xmm11, 240, xmm2, 7
    .endif
    .endr
    movzx eax, word ptr [r14+208]
    vmovd xmm5, eax
    vcvtph2ps xmm5, xmm5
    vmulss xmm5, xmm5, [r9]
    vshufps xmm5, xmm5, xmm5, 0
    vcvtdq2ps xmm6, xmm6
    vmulps xmm6, xmm6, xmm5
    vaddps xmm0, xmm0, xmm6
    add r14, 210
    add r8, 256
    add r9, 4
    add r10, 32
    dec rcx
    jnz 2b
    vhaddps xmm0, xmm0, xmm0
    vhaddps xmm0, xmm0, xmm0
    vmovss [r15+r12*4], xmm0
    inc r12
    cmp r12, r13
    jb 1b
    ret

# ---- K-quant kernels for a segment with several activations ----
# The single kernels above unpack a weight row once per activation.  These unpack every
# block of 256 once, into bytes and widened scales on the stack, and then run the integer
# dot product for each activation of the segment; the sums are formed in the same order,
# so the results are those of the single kernels bit for bit.
# rbp = view (SEG_W is read), r12 = first row, r13 = end row, r10 = the pairs of the
# segment (32 bytes each: y, q, d, bs), r11 = their number (1 .. 32).
# They may clobber every register except rbp, r13 and rsp.
.equ KM_TMP, 0                      # 256 unpacked weights of the block
.equ KM_SCL, 256                    # its scales, one vector of 8 words per 16 or 32 weights
.equ KM_ACC, 512                    # one float vector per activation
.equ KM_V1, 1024                    # Q6_K: scales 0..7 as words; Q4_K, Q5_K: the mins
.equ KM_V2, 1040                    # Q6_K: scales 8..15
.equ KM_D, 1056                     # d of the block, then dmin
.equ KM_PAIRS, 1064
.equ KM_NP, 1072
.equ KM_NBLK, 1080
.equ KM_FRAME, 1096

.macro KM_ENTER
    sub rsp, KM_FRAME
    mov [rsp+KM_PAIRS], r10
    mov [rsp+KM_NP], r11
    mov r14, [rip+mv_rb]
    imul r14, r12
    add r14, [rbp+SEG_W]
    mov rax, [rip+mv_nin]
    shr rax, 8
    mov [rsp+KM_NBLK], rax
    vmovdqa xmm15, [rip+k_0f]
.endm

.macro KM_ROW_BEGIN                 # clear the accumulators, block index rbx = 0
    vxorps xmm0, xmm0, xmm0
    mov rcx, [rsp+KM_NP]
    lea r15, [rsp+KM_ACC]
0:  vmovups [r15], xmm0
    add r15, 16
    dec rcx
    jnz 0b
    xor ebx, ebx
.endm

.macro KM_PAIRS_BEGIN               # r9 = pair, rcx = pairs left, r15 = its accumulator
    mov r9, [rsp+KM_PAIRS]
    mov rcx, [rsp+KM_NP]
    lea r15, [rsp+KM_ACC]
.endm

.macro KM_PAIR_PTRS                 # rsi = q, rdx = bs of this block; rdi = d of the pair
    mov rsi, rbx
    shl rsi, 8
    add rsi, [r9+8]
    mov rdx, rbx
    shl rdx, 5
    add rdx, [r9+24]
    mov rdi, [r9+16]
.endm

.macro KM_ROW_END                   # sums of the row to the results, next row
    mov r9, [rsp+KM_PAIRS]
    mov rcx, [rsp+KM_NP]
    lea r15, [rsp+KM_ACC]
0:  vmovups xmm0, [r15]
    vhaddps xmm0, xmm0, xmm0
    vhaddps xmm0, xmm0, xmm0
    mov rax, [r9]
    vmovss [rax+r12*4], xmm0
    add r9, 32
    add r15, 16
    dec rcx
    jnz 0b
    inc r12
.endm

# The 12 packed bytes at [r14+4] -> xmm1 = 8 scales, xmm2 = 8 mins (words), as K45_HEAD.
# Clobbers rax, rdx, rsi, rdi, r11.
.macro K45_UNPACK
    mov eax, [r14+4]
    mov edx, [r14+8]
    mov esi, [r14+12]
    mov edi, esi
    shr edi, 4
    and edi, 0x0f0f0f0f
    mov r11d, edx
    shr r11d, 6
    and r11d, 0x03030303
    shl r11d, 4
    or edi, r11d
    mov r11d, edx
    and r11d, 0x3f3f3f3f
    and esi, 0x0f0f0f0f
    mov edx, eax
    shr edx, 6
    and edx, 0x03030303
    shl edx, 4
    or esi, edx
    and eax, 0x3f3f3f3f
    shl rsi, 32
    or rax, rsi
    vmovq xmm1, rax
    vpmovzxbw xmm1, xmm1
    shl rdi, 32
    or r11, rdi
    vmovq xmm2, r11
    vpmovzxbw xmm2, xmm2
.endm

# Head of a Q4_K / Q5_K block for all its activations: scales widened, mins, d, dmin.
.macro KM45_HEAD
    K45_UNPACK
    vmovdqu [rsp+KM_V1], xmm2
    .irp j, 0, 1, 2, 3, 4, 5, 6, 7  # AVX2: the scale of a group of 32 as 16 words
    vpshufb xmm3, xmm1, [rip+k_bw+16*\j]
    vmovdqu [rsp+KM_SCL+32*\j], xmm3
    vmovdqu [rsp+KM_SCL+32*\j+16], xmm3
    .endr
    movzx eax, word ptr [r14]
    vmovd xmm4, eax
    vcvtph2ps xmm4, xmm4
    vmovss [rsp+KM_D], xmm4
    movzx eax, word ptr [r14+2]
    vmovd xmm5, eax
    vcvtph2ps xmm5, xmm5
    vmovss [rsp+KM_D+4], xmm5
.endm

# One activation against the unpacked Q4_K / Q5_K block, in the order of the single kernel:
# the min term is taken off, then the scaled sums are added.
.macro KM45_PAIR
    KM_PAIR_PTRS
    vmovups xmm0, [r15]
    vmovdqu xmm3, [rdx]
    vphaddw xmm3, xmm3, [rdx+16]
    vpmaddwd xmm3, xmm3, [rsp+KM_V1]
    vcvtdq2ps xmm3, xmm3
    vmovss xmm5, [rsp+KM_D+4]
    vmulss xmm5, xmm5, [rdi+rbx*4]
    vshufps xmm5, xmm5, xmm5, 0
    vmulps xmm3, xmm3, xmm5
    vsubps xmm0, xmm0, xmm3
    vpxor xmm6, xmm6, xmm6
    .irp j, 0, 1, 2, 3, 4, 5, 6, 7  # AVX2: 32 weights a step.  The two halves are added
    vmovdqu ymm10, [rsp+KM_TMP+32*\j]   # as dwords at the end instead of as words here:
    vpmaddubsw ymm10, ymm10, [rsi+32*\j]   # the same integers, so the same result
    vpmaddwd ymm10, ymm10, [rsp+KM_SCL+32*\j]
    vpaddd ymm6, ymm6, ymm10
    .endr
    vextracti128 xmm10, ymm6, 1
    vpaddd xmm6, xmm6, xmm10
    vmovss xmm4, [rsp+KM_D]
    vmulss xmm4, xmm4, [rdi+rbx*4]
    vshufps xmm4, xmm4, xmm4, 0
    vcvtdq2ps xmm6, xmm6
    vmulps xmm6, xmm6, xmm4
    vaddps xmm0, xmm0, xmm6
    vmovups [r15], xmm0
    add r9, 32
    add r15, 16
.endm

kern_q4k_fm:
    KM_ENTER
1:  KM_ROW_BEGIN
2:  prefetcht0 [r14+PF_K]
    prefetcht0 [r14+PF_K+64]
    prefetcht0 [r14+PF_K+128]
    KM45_HEAD
    .irp k, 0, 1, 2, 3
    vmovdqu xmm8, [r14+16+32*\k]
    vmovdqu xmm9, [r14+32+32*\k]
    vpand xmm10, xmm8, xmm15
    vpand xmm11, xmm9, xmm15
    vpsrlw xmm8, xmm8, 4
    vpand xmm8, xmm8, xmm15
    vpsrlw xmm9, xmm9, 4
    vpand xmm9, xmm9, xmm15
    vmovdqu [rsp+KM_TMP+64*\k], xmm10
    vmovdqu [rsp+KM_TMP+64*\k+16], xmm11
    vmovdqu [rsp+KM_TMP+64*\k+32], xmm8
    vmovdqu [rsp+KM_TMP+64*\k+48], xmm9
    .endr
    KM_PAIRS_BEGIN
3:  KM45_PAIR
    dec rcx
    jnz 3b
    add r14, 144
    inc rbx
    cmp rbx, [rsp+KM_NBLK]
    jb 2b
    KM_ROW_END
    cmp r12, r13
    jb 1b
    add rsp, KM_FRAME
    ret

kern_q5k_fm:
    KM_ENTER
1:  KM_ROW_BEGIN
2:  prefetcht0 [r14+PF_K]
    prefetcht0 [r14+PF_K+64]
    prefetcht0 [r14+PF_K+128]
    KM45_HEAD
    vmovdqu xmm13, [r14+16]         # high bits of elements 0..15 of every sub-block
    vmovdqu xmm14, [r14+32]         # and of elements 16..31
    .irp k, 0, 1, 2, 3
    vmovdqu xmm8, [r14+48+32*\k]
    vmovdqu xmm9, [r14+64+32*\k]
    vpand xmm10, xmm8, xmm15
    vpand xmm11, xmm9, xmm15
    vpsrlw xmm8, xmm8, 4
    vpand xmm8, xmm8, xmm15
    vpsrlw xmm9, xmm9, 4
    vpand xmm9, xmm9, xmm15
    vmovdqa xmm7, [rip+k_bit+32*\k]
    vpand xmm12, xmm13, xmm7
    vpcmpeqb xmm12, xmm12, xmm7
    vpand xmm12, xmm12, [rip+k_10]
    vpor xmm10, xmm10, xmm12
    vpand xmm12, xmm14, xmm7
    vpcmpeqb xmm12, xmm12, xmm7
    vpand xmm12, xmm12, [rip+k_10]
    vpor xmm11, xmm11, xmm12
    vmovdqa xmm7, [rip+k_bit+32*\k+16]
    vpand xmm12, xmm13, xmm7
    vpcmpeqb xmm12, xmm12, xmm7
    vpand xmm12, xmm12, [rip+k_10]
    vpor xmm8, xmm8, xmm12
    vpand xmm12, xmm14, xmm7
    vpcmpeqb xmm12, xmm12, xmm7
    vpand xmm12, xmm12, [rip+k_10]
    vpor xmm9, xmm9, xmm12
    vmovdqu [rsp+KM_TMP+64*\k], xmm10
    vmovdqu [rsp+KM_TMP+64*\k+16], xmm11
    vmovdqu [rsp+KM_TMP+64*\k+32], xmm8
    vmovdqu [rsp+KM_TMP+64*\k+48], xmm9
    .endr
    KM_PAIRS_BEGIN
3:  KM45_PAIR
    dec rcx
    jnz 3b
    add r14, 176
    inc rbx
    cmp rbx, [rsp+KM_NBLK]
    jb 2b
    KM_ROW_END
    cmp r12, r13
    jb 1b
    add rsp, KM_FRAME
    ret

# One 16-weight piece of a Q6_K block to the unpacked bytes: low 4 bits from lsrc (its high
# nibbles when lsh is 4), the 2 high bits from hsrc shifted right by hsh.
.macro KM6_PIECE lsrc, lsh, hsrc, hsh, xoff
    .if \lsh
    vpsrlw xmm10, \lsrc, 4
    vpand xmm10, xmm10, xmm15
    .else
    vpand xmm10, \lsrc, xmm15
    .endif
    .if \hsh
    vpsrlw xmm11, \hsrc, \hsh
    vpand xmm11, xmm11, xmm14
    .else
    vpand xmm11, \hsrc, xmm14
    .endif
    vpsllw xmm11, xmm11, 4
    vpor xmm10, xmm10, xmm11
    vmovdqu [rsp+KM_TMP+\xoff], xmm10
.endm

kern_q6k_fm:
    KM_ENTER
    vmovdqa xmm14, [rip+k_03]
1:  KM_ROW_BEGIN
2:  prefetcht0 [r14+PF_K]
    prefetcht0 [r14+PF_K+64]
    prefetcht0 [r14+PF_K+128]
    prefetcht0 [r14+PF_K+192]
    vpmovsxbw xmm1, qword ptr [r14+192]     # scales 0..7
    vpmovsxbw xmm2, qword ptr [r14+200]     # scales 8..15
    vmovdqu [rsp+KM_V1], xmm1
    vmovdqu [rsp+KM_V2], xmm2
    .irp j, 0, 1, 2, 3, 4, 5, 6, 7
    vpshufb xmm3, xmm1, [rip+k_bw+16*\j]
    vmovdqu [rsp+KM_SCL+16*\j], xmm3
    vpshufb xmm3, xmm2, [rip+k_bw+16*\j]
    vmovdqu [rsp+KM_SCL+128+16*\j], xmm3
    .endr
    movzx eax, word ptr [r14+208]
    vmovd xmm5, eax
    vcvtph2ps xmm5, xmm5
    vmovss [rsp+KM_D], xmm5
    .irp h, 0, 1
    vmovdqu xmm3, [r14+128+32*\h]           # high bits for elements l = 0..15
    vmovdqu xmm4, [r14+144+32*\h]           # l = 16..31
    vmovdqu xmm8, [r14+64*\h]
    vmovdqu xmm9, [r14+64*\h+16]
    KM6_PIECE xmm8, 0, xmm3, 0, 128*\h
    KM6_PIECE xmm9, 0, xmm4, 0, 128*\h+16
    KM6_PIECE xmm8, 4, xmm3, 4, 128*\h+64
    KM6_PIECE xmm9, 4, xmm4, 4, 128*\h+80
    vmovdqu xmm8, [r14+64*\h+32]
    vmovdqu xmm9, [r14+64*\h+48]
    KM6_PIECE xmm8, 0, xmm3, 2, 128*\h+32
    KM6_PIECE xmm9, 0, xmm4, 2, 128*\h+48
    KM6_PIECE xmm8, 4, xmm3, 6, 128*\h+96
    KM6_PIECE xmm9, 4, xmm4, 6, 128*\h+112
    .endr
    KM_PAIRS_BEGIN
3:  KM_PAIR_PTRS
    vmovdqu xmm6, [rsp+KM_V1]               # offset term: -32 * sum(scale_j * bsum_j)
    vmovdqu xmm7, [rsp+KM_V2]
    vpmaddwd xmm6, xmm6, [rdx]
    vpmaddwd xmm7, xmm7, [rdx+16]
    vpaddd xmm6, xmm6, xmm7
    vpslld xmm6, xmm6, 5
    vpxor xmm7, xmm7, xmm7
    vpsubd xmm6, xmm7, xmm6
    .irp j, 0, 1, 2, 3, 4, 5, 6, 7  # AVX2: two pieces of 16 (each with its scale) a step
    vmovdqu ymm10, [rsp+KM_TMP+32*\j]
    vpmaddubsw ymm10, ymm10, [rsi+32*\j]
    vpmaddwd ymm10, ymm10, [rsp+KM_SCL+32*\j]
    vpaddd ymm6, ymm6, ymm10
    .endr
    vextracti128 xmm10, ymm6, 1
    vpaddd xmm6, xmm6, xmm10
    vmovss xmm5, [rsp+KM_D]
    vmulss xmm5, xmm5, [rdi+rbx*4]
    vshufps xmm5, xmm5, xmm5, 0
    vcvtdq2ps xmm6, xmm6
    vmulps xmm6, xmm6, xmm5
    vaddps xmm6, xmm6, [r15]
    vmovups [r15], xmm6
    add r9, 32
    add r15, 16
    dec rcx
    jnz 3b
    add r14, 210
    inc rbx
    cmp rbx, [rsp+KM_NBLK]
    jb 2b
    KM_ROW_END
    cmp r12, r13
    jb 1b
    add rsp, KM_FRAME
    ret
