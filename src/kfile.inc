# Kernels for the weights in the layout of the model file, for the machines that
# src/zenv.s gives them to.  Included by zk_vnni.s, zk_avx2.s and zk_avx.s, each of which
# assembles it for one processor level and exports the table of its kernels, and by
# zk_zen4.s for its macros:
#
#   (no symbol)  AVX2 and AVX-VNNI: the Q8_0 rows through vpdpbusd, the K blocks 32 weights
#                a step.  Measured on a Core Ultra 5 225H (docs/machines/laptop.md).
#   NOVNNI       AVX2 without AVX-VNNI: the Q8_0 rows through vpmaddubsw on 32 bytes.
#   KF_512       AVX-512 with VNNI: the macros the kernels of zk_zen4.s share with these, no
#                kernel.
#   KF_AVX       AVX: the K kernels only, for a machine without AVX2 whose memory does not
#                hold a private copy of the expert weights (Q8_0 rows stay with qdot.s).
#
# The K kernels read Q4_K, Q5_K and Q6_K blocks as the file holds them, so the expert
# stacks can stay in the mapped file; the kernels of qdot.s read the private forms that
# model_localize writes.  Every kernel here forms the integer sums of the kernel it stands
# for, and the float operations in its order: the results are the same bit for bit
# (T-ISA).  Interface as in qdot.s: rbp = view (SEG_*), r12 = first row, r13 = end row;
# the _m kernels take r10 = the pairs of the segment and r11 = their number (1 .. 32).
# They may clobber every register except rbp, r13 and rsp.
.include "defs.inc"

.equ PF_K, 768                      # prefetch distances, as in qdot.s
.equ PF_D, 1536
.equ KF_G, 4                        # activations a Q8_0 row is multiplied with in one pass

.text                               # (the constants too: .rodata keeps its size, see zenv.s)
.balign 32
q_ones32:   .fill 16, 2, 1
q_ones:     .fill 8, 2, 1
k_0f:       .fill 16, 1, 0x0f
k_03:       .fill 16, 1, 0x03
k_10:       .fill 16, 1, 0x10
k_bit:      .fill 16, 1, 1          # byte masks 1 << b, b = 0 .. 7
            .fill 16, 1, 2
            .fill 16, 1, 4
            .fill 16, 1, 8
            .fill 16, 1, 16
            .fill 16, 1, 32
            .fill 16, 1, 64
            .fill 16, 1, 128
k_bw:       .byte 0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1       # pshufb: broadcast word j of 8
            .byte 2,3,2,3,2,3,2,3,2,3,2,3,2,3,2,3
            .byte 4,5,4,5,4,5,4,5,4,5,4,5,4,5,4,5
            .byte 6,7,6,7,6,7,6,7,6,7,6,7,6,7,6,7
            .byte 8,9,8,9,8,9,8,9,8,9,8,9,8,9,8,9
            .byte 10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11
            .byte 12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13
            .byte 14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15

.balign 64
.ifndef KF_AVX
.ifndef KF_512
# One Q8_0 block of 32 weights against 32 activation bytes, to eight dwords in \dst whose
# sum is the sum of the block.
#
# With AVX-VNNI the weights are stored as u = w + 128 (env_q8copy), and vpdpbusd multiplies
# unsigned by signed bytes and sums four products to a dword without saturating.  The sum
# of the block is sum(u a) - 128 sum(a); sum(a) is the block sum the activation carries
# (act_q8), taken off for eight blocks at once by Q8V_BIAS.  All of it is exact integer
# arithmetic, so the block sums are those of the kernel that multiplies |w| by a with the
# sign of w.
#
# NOVNNI (AVX2 without AVX-VNNI): the weights are stored as they are in the file.
# vpmaddubsw would saturate on u a (2 * 255 * 127 > 32767), so the sign of w goes to the
# activation and |w| <= 128 is multiplied (2 * 128 * 127 < 32768, exact); Q8V_BIAS then
# has nothing to take off.  The block sums are the same integers for activation bytes of
# -127 .. 127, which is what act_q8 gives for finite values.  A byte of -128 (a block with
# a NaN, an infinity, or nothing above 4e-37) loses its sign under a negative weight, as
# in kern_q8r of qdot.s, which multiplies the same way.
# Clobbers ymm1 (and ymm2 with NOVNNI).
.ifdef NOVNNI
.macro Q8V_BLK dst, off
    vmovdqu ymm1, [r11+\off]
    vmovdqu ymm2, [r8+\off]
    vpsignb ymm2, ymm2, ymm1        # a with the sign of w, 0 where w = 0
    vpabsb ymm1, ymm1
    vpmaddubsw ymm1, ymm1, ymm2
    vpmaddwd \dst, ymm1, [rip+q_ones32]
.endm
.macro Q8V_BIAS bs
.endm
.else
.macro Q8V_BLK dst, off
    vmovdqu ymm1, [r11+\off]
    vpxor \dst, \dst, \dst
    {vex} vpdpbusd \dst, ymm1, [r8+\off]
.endm
# ymm8 = eight block sums of u a -> of w a.  bs = address of the eight int16 sums of a.
.macro Q8V_BIAS bs
    vpmovsxwd ymm3, xmmword ptr \bs
    vpslld ymm3, ymm3, 7
    vpsubd ymm8, ymm8, ymm3
.endm
.endif
# ymm8 .. ymm15 (eight blocks, eight dwords each) -> ymm8 = the eight block sums in order.
.macro Q8V_SUMS
    vphaddd ymm8, ymm8, ymm9
    vphaddd ymm10, ymm10, ymm11
    vphaddd ymm8, ymm8, ymm10       # blocks 0..3: low halves | high halves
    vphaddd ymm12, ymm12, ymm13
    vphaddd ymm14, ymm14, ymm15
    vphaddd ymm12, ymm12, ymm14     # blocks 4..7
    vperm2i128 ymm9, ymm8, ymm12, 0x20
    vperm2i128 ymm10, ymm8, ymm12, 0x31
    vpaddd ymm8, ymm9, ymm10
.endm

# Q8_0 rows as env_q8copy stores them: all f16 block scales of the row, then all int8
# values in their order (plus 128 with AVX-VNNI).
# Eight blocks per step: integer sums per block, then one scale multiply for the eight.
kf_q8r:
    mov r14, [rip+mv_rb]
    imul r14, r12
    add r14, [rbp+SEG_W]
    mov r15, [rbp+SEG_Y]
    mov rbx, [rip+mv_nin]
    shr rbx, 5
    vmovdqa xmm7, [rip+q_ones]
1:  mov r8, [rbp+SEG_Q]
    mov r9, [rbp+SEG_D]
    mov rsi, [rbp+SEG_BS]
    mov r10, r14
    lea r11, [r14+rbx*2]
    mov rcx, rbx
    shr rcx, 3
    vxorps ymm0, ymm0, ymm0
2:  vcvtph2ps ymm6, xmmword ptr [r10]
    vmulps ymm6, ymm6, [r9]         # weight scale * activation scale, eight blocks
    prefetcht0 [r11+PF_D]           # the hardware stream stops at every 4 KiB page
    prefetcht0 [r11+PF_D+64]
    prefetcht0 [r11+PF_D+128]
    prefetcht0 [r11+PF_D+192]
    Q8V_BLK ymm8, 0
    Q8V_BLK ymm9, 32
    Q8V_BLK ymm10, 64
    Q8V_BLK ymm11, 96
    Q8V_BLK ymm12, 128
    Q8V_BLK ymm13, 160
    Q8V_BLK ymm14, 192
    Q8V_BLK ymm15, 224
    Q8V_SUMS
    Q8V_BIAS [rsi]
    vcvtdq2ps ymm8, ymm8
    vmulps ymm8, ymm8, ymm6
    vaddps ymm0, ymm0, ymm8
    add rsi, 16
    add r10, 16
    add r9, 32
    add r8, 256
    add r11, 256
    dec rcx
    jnz 2b
    vextractf128 xmm1, ymm0, 1
    vaddps xmm0, xmm0, xmm1
    vhaddps xmm0, xmm0, xmm0
    vhaddps xmm0, xmm0, xmm0
    vmovss [r15+r12*4], xmm0
    add r14, [rip+mv_rb]
    inc r12
    cmp r12, r13
    jb 1b
    ret

# The same rows for a segment with several activations (r10 = their pairs, r11 = their
# number, at most 32: the frame holds 32 accumulators).  A row is read once and every
# activation is multiplied with each step of eight blocks while it is in the cache.  The
# sums of an activation and their order are those of kf_q8r: the same results bit for
# bit.  kf_q8r_g, below, calls it with KF_G activations at a time.
.equ Q8M_ACC, 0                     # one float vector of 8 per activation
.equ Q8M_PAIRS, 1024
.equ Q8M_NP, 1032
.equ Q8M_NSTEP, 1040
.equ Q8M_FRAME, 1048
kf_q8r_m:
    sub rsp, Q8M_FRAME
    mov [rsp+Q8M_PAIRS], r10
    mov [rsp+Q8M_NP], r11
    mov r14, [rip+mv_rb]
    imul r14, r12
    add r14, [rbp+SEG_W]
    mov rbx, [rip+mv_nin]
    shr rbx, 5                      # blocks of a row
    mov rax, rbx
    shr rax, 3
    mov [rsp+Q8M_NSTEP], rax
    vmovdqa xmm7, [rip+q_ones]
1:  vxorps ymm0, ymm0, ymm0         # a row: clear the accumulators
    mov rcx, [rsp+Q8M_NP]
    lea r15, [rsp+Q8M_ACC]
0:  vmovups [r15], ymm0
    add r15, 32
    dec rcx
    jnz 0b
    mov r10, r14                    # scales of the row
    lea r11, [r14+rbx*2]            # its values
    xor edi, edi
2:  vcvtph2ps ymm5, xmmword ptr [r10]
    prefetcht0 [r11+PF_D]           # the hardware stream stops at every 4 KiB page
    prefetcht0 [r11+PF_D+64]
    prefetcht0 [r11+PF_D+128]
    prefetcht0 [r11+PF_D+192]
    mov r9, [rsp+Q8M_PAIRS]
    mov rcx, [rsp+Q8M_NP]
    lea r15, [rsp+Q8M_ACC]
3:  mov r8, rdi                     # an activation: q and d of this step
    shl r8, 8
    add r8, [r9+8]
    mov rax, rdi
    shl rax, 5
    add rax, [r9+16]
    vmulps ymm6, ymm5, [rax]        # weight scale * activation scale, eight blocks
    Q8V_BLK ymm8, 0
    Q8V_BLK ymm9, 32
    Q8V_BLK ymm10, 64
    Q8V_BLK ymm11, 96
    Q8V_BLK ymm12, 128
    Q8V_BLK ymm13, 160
    Q8V_BLK ymm14, 192
    Q8V_BLK ymm15, 224
    Q8V_SUMS
    mov rax, rdi                    # the sums of this activation for the eight blocks
    shl rax, 4
    add rax, [r9+24]
    Q8V_BIAS [rax]
    vcvtdq2ps ymm8, ymm8
    vmulps ymm8, ymm8, ymm6
    vmovups ymm0, [r15]
    vaddps ymm0, ymm0, ymm8
    vmovups [r15], ymm0
    add r9, 32
    add r15, 32
    dec rcx
    jnz 3b
    add r10, 16
    add r11, 256
    inc rdi
    cmp rdi, [rsp+Q8M_NSTEP]
    jb 2b
    mov r9, [rsp+Q8M_PAIRS]         # sums of the row to the results
    mov rcx, [rsp+Q8M_NP]
    lea r15, [rsp+Q8M_ACC]
0:  vmovups ymm0, [r15]
    vextractf128 xmm1, ymm0, 1
    vaddps xmm0, xmm0, xmm1
    vhaddps xmm0, xmm0, xmm0
    vhaddps xmm0, xmm0, xmm0
    mov rax, [r9]
    vmovss [rax+r12*4], xmm0
    add r9, 32
    add r15, 32
    dec rcx
    jnz 0b
    add r14, [rip+mv_rb]
    inc r12
    cmp r12, r13
    jb 1b
    add rsp, Q8M_FRAME
    ret

# kf_q8r_m for any number of activations (mv_rows gives up to 32): KF_G of them a pass
# over the rows of the call.  The first pass reads the rows from memory, the passes after
# it find them in the cache when the call is a chunk of a product (thread.s).
kf_q8r_g:
    cmp r11, KF_G
    jbe kf_q8r_m
    push r12                        # 16: first row, 8: pairs, 0: activations left
    push r10
    push r11
1:  mov r11, [rsp]
    mov eax, KF_G
    cmp r11, rax
    cmova r11, rax
    mov r10, [rsp+8]
    mov r12, [rsp+16]
    push r11
    call kf_q8r_m
    pop rax
    sub [rsp], rax
    shl rax, 5
    add [rsp+8], rax
    cmp qword ptr [rsp], 0
    jne 1b
    add rsp, 24
    ret
.endif
.endif

# ---- K-quant weights as the file holds them: activation with one scale per block of 256 ----

.ifndef KF_512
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
kf_q4k:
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
kf_q5k:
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
kf_q6k:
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

.endif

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

.ifndef KF_512
# Head of a Q4_K / Q5_K block for all its activations: scales widened, mins, d, dmin.
.macro KM45_HEAD
    K45_UNPACK
    vmovdqu [rsp+KM_V1], xmm2
.ifdef KF_AVX
    .irp j, 0, 1, 2, 3, 4, 5, 6, 7
    vpshufb xmm3, xmm1, [rip+k_bw+16*\j]
    vmovdqu [rsp+KM_SCL+16*\j], xmm3
    .endr
.else
    .irp j, 0, 1, 2, 3, 4, 5, 6, 7  # AVX2: the scale of a group of 32 as 16 words
    vpshufb xmm3, xmm1, [rip+k_bw+16*\j]
    vmovdqu [rsp+KM_SCL+32*\j], xmm3
    vmovdqu [rsp+KM_SCL+32*\j+16], xmm3
    .endr
.endif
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
.ifdef KF_AVX
    .irp j, 0, 1, 2, 3, 4, 5, 6, 7
    vmovdqu xmm10, [rsp+KM_TMP+32*\j]
    vmovdqu xmm11, [rsp+KM_TMP+32*\j+16]
    vpmaddubsw xmm10, xmm10, [rsi+32*\j]
    vpmaddubsw xmm11, xmm11, [rsi+32*\j+16]
    vpaddw xmm10, xmm10, xmm11
    vpmaddwd xmm10, xmm10, [rsp+KM_SCL+16*\j]
    vpaddd xmm6, xmm6, xmm10
    .endr
.else
    .irp j, 0, 1, 2, 3, 4, 5, 6, 7  # AVX2: 32 weights a step.  The two halves are added
    vmovdqu ymm10, [rsp+KM_TMP+32*\j]   # as dwords at the end instead of as words here:
    vpmaddubsw ymm10, ymm10, [rsi+32*\j]   # the same integers, so the same result
    vpmaddwd ymm10, ymm10, [rsp+KM_SCL+32*\j]
    vpaddd ymm6, ymm6, ymm10
    .endr
    vextracti128 xmm10, ymm6, 1
    vpaddd xmm6, xmm6, xmm10
.endif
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

kf_q4k_m:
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

kf_q5k_m:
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

kf_q6k_m:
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
.ifdef KF_AVX
    .irp j, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15
    vmovdqu xmm10, [rsp+KM_TMP+16*\j]
    vpmaddubsw xmm10, xmm10, [rsi+16*\j]
    vpmaddwd xmm10, xmm10, [rsp+KM_SCL+16*\j]
    vpaddd xmm6, xmm6, xmm10
    .endr
.else
    .irp j, 0, 1, 2, 3, 4, 5, 6, 7  # AVX2: two pieces of 16 (each with its scale) a step
    vmovdqu ymm10, [rsp+KM_TMP+32*\j]
    vpmaddubsw ymm10, ymm10, [rsi+32*\j]
    vpmaddwd ymm10, ymm10, [rsp+KM_SCL+32*\j]
    vpaddd ymm6, ymm6, ymm10
    .endr
    vextracti128 xmm10, ymm6, 1
    vpaddd xmm6, xmm6, xmm10
.endif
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
.endif
