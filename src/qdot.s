# Integer matrix-vector kernels: activations are quantized to int8 once per product, the
# rows are multiplied in integers, as llama.cpp does.  A product is a list of segments
# (rows of a tensor, an activation, a result); the rows of all segments are shared out
# among the worker threads in one job.
.include "defs.inc"
.ifndef Q8M_G
.equ Q8M_G, 4                       # activations a Q8R row is multiplied with while it is read
.endif                              # (2 and 3 measured: slower from three and four tokens on)

.equ SLOT_Q, 8192                   # bytes of int8 per slot
.equ SLOT_D, 1024                   # bytes of scales per slot
.equ PF_K, 768                     # and in the K kernels
.equ Q8C_MAX, 131072               # the rows of a call count as cached after a pass up to that many bytes
.equ PF_D, 1536                    # prefetch distance in the Q8_0 kernel, bytes
.equ SLOT_BS, 1024                  # bytes of sums per slot

.bss
.balign 64
.equ PAD_FLM, 245
.globl kern_float_m
.globl mv_post, mv_segs, mv_nseg, mv_pairs, mv_npair, mv_total, mv_rb, mv_nin, mv_kern, mv_kern_m, mv_type
.globl act_q, act_d, act_bs
.lcomm mv_segs, MAX_SEG*32
.lcomm mv_pairs, MAX_PAIR*32
.lcomm mv_nseg, 8
.lcomm mv_npair, 8
.lcomm mv_total, 16                 # rows of node 0, of node 1, over all segments
.lcomm mv_rb, 8                     # bytes per row
.lcomm mv_nin, 8                    # elements per row
.lcomm mv_kern, 8                   # kernel: rbp = view, r12 = first row, r13 = end row
.lcomm mv_kern_m, 8                 # 0, or the kernel for all activations of a segment at once
.lcomm mv_post, 8                   # 0, or a routine run on every finished part of a result
.lcomm mv_type, 8                   # ggml type of the rows (float kernel)
.balign 64
.lcomm act_q, N_SLOT*SLOT_Q
.lcomm act_d, N_SLOT*SLOT_D
.lcomm act_bs, N_SLOT*SLOT_BS

.section .rodata
.balign 32
q_abs:      .fill 8, 4, 0x7fffffff
.balign 16
q_ones:     .fill 8, 2, 1
.balign 4
q_127:      .float 127.0

.text
# The loops of the kernels are not aligned one by one; how they lie on the 64-byte lines
# was found by measuring, with the code of this file starting 36 bytes into a line.  The
# files linked before it grow, so the start is fixed here (a shift of 18 bytes cost 0.8%
# of a pass, 2026-12-09).
.balign 64
.skip 36
.globl act_q8, mv_rows, kern_float, kern_q8, kern_q8r, kern_q8r_w, kern_n6, kern_n5, kern_n4

# Quantize a vector to int8 with one scale per block of 32 (the Q8_0 scheme):
# d = max|x| / 127, q = round(x / d), and the sum of q per block.  rsi = x, rcx = n
# (multiple of 32), rdi = int8 destination, rdx = scale destination, r8 = sum destination
# (int16 per block).  Clobbers rax, rcx, rdx, rsi, rdi, r8, ymm0-ymm6.
act_q8:
    shr rcx, 5
1:  vmovups ymm0, [rsi]
    vmovups ymm1, [rsi+32]
    vmovups ymm2, [rsi+64]
    vmovups ymm3, [rsi+96]
    vandps ymm4, ymm0, [rip+q_abs]
    vandps ymm5, ymm1, [rip+q_abs]
    vmaxps ymm4, ymm4, ymm5
    vandps ymm5, ymm2, [rip+q_abs]
    vmaxps ymm4, ymm4, ymm5
    vandps ymm5, ymm3, [rip+q_abs]
    vmaxps ymm4, ymm4, ymm5
    vextractf128 xmm5, ymm4, 1
    vmaxps xmm4, xmm4, xmm5
    vmovhlps xmm5, xmm5, xmm4
    vmaxps xmm4, xmm4, xmm5
    vshufps xmm5, xmm4, xmm4, 1
    vmaxss xmm4, xmm4, xmm5         # max |x|
    vdivss xmm5, xmm4, [rip+q_127]
    vmovss [rdx], xmm5              # d
    vxorps xmm6, xmm6, xmm6
    vucomiss xmm4, xmm6
    je 2f
    vmovss xmm6, [rip+q_127]
    vdivss xmm6, xmm6, xmm4
2:  vshufps xmm6, xmm6, xmm6, 0
    vinsertf128 ymm6, ymm6, xmm6, 1
    vmulps ymm0, ymm0, ymm6
    vmulps ymm1, ymm1, ymm6
    vmulps ymm2, ymm2, ymm6
    vmulps ymm3, ymm3, ymm6
    vcvtps2dq ymm0, ymm0
    vcvtps2dq ymm1, ymm1
    vcvtps2dq ymm2, ymm2
    vcvtps2dq ymm3, ymm3
    vextractf128 xmm4, ymm0, 1
    vpackssdw xmm0, xmm0, xmm4
    vextractf128 xmm4, ymm1, 1
    vpackssdw xmm1, xmm1, xmm4
    vpacksswb xmm0, xmm0, xmm1
    vmovdqu [rdi], xmm0
    vextractf128 xmm4, ymm2, 1
    vpackssdw xmm2, xmm2, xmm4
    vextractf128 xmm4, ymm3, 1
    vpackssdw xmm3, xmm3, xmm4
    vpacksswb xmm2, xmm2, xmm3
    vmovdqu [rdi+16], xmm2
    vpxor xmm0, xmm0, [rip+k_80]    # sum of the 32 signed bytes through psadbw
    vpxor xmm2, xmm2, [rip+k_80]
    vpxor xmm1, xmm1, xmm1
    vpsadbw xmm0, xmm0, xmm1
    vpsadbw xmm2, xmm2, xmm1
    vpaddw xmm0, xmm0, xmm2
    vpshufd xmm1, xmm0, 0x4e
    vpaddw xmm0, xmm0, xmm1
    vpsubw xmm0, xmm0, [rip+k_bias]
    vpsubw xmm0, xmm0, [rip+k_bias]
    vpextrw [r8], xmm0, 0
    add rsi, 128
    add rdi, 32
    add rdx, 4
    add r8, 2
    dec rcx
    jnz 1b
    vzeroupper
    ret

# Row job of every product: runs the kernel on the part of each segment that falls into
# rows first .. end of a node, once per activation of the segment.  Node 0 owns the first
# half of the rows of every segment, node 1 the second half; the weights are placed in
# memory the same way.  rdi = node, rsi = first row, rdx = end row.
mv_rows:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp, 152
    mov [rsp], rsi
    mov [rsp+8], rdx
    mov qword ptr [rsp+16], 0       # rows of this node before the current segment
    mov rax, [rip+mv_nseg]
    mov [rsp+24], rax
    mov [rsp+32], rdi
    lea rax, [rip+mv_segs]
    mov [rsp+128], rax
1:  mov rax, [rsp+128]
    mov rcx, [rax+8]
    lea rdx, [rip+mv_segs]
    mov r9, rax
    sub r9, rdx
    shr r9, 2
    lea rdx, [rip+mv_split]
    mov rdx, [rdx+r9]               # rows of node 0 in the segment
    xor r8d, r8d                    # first row of this node in the segment
    mov r9, rdx                     # rows of this node in the segment
    cmp qword ptr [rsp+32], 0
    je 2f
    mov r8, rdx
    mov r9, rcx
    sub r9, rdx
2:  mov [rsp+40], r9
    mov rdx, [rsp+16]
    mov r12, [rsp]
    cmp r12, rdx
    cmovb r12, rdx
    sub r12, rdx
    add r9, rdx
    mov r13, [rsp+8]
    cmp r13, r9
    cmova r13, r9
    sub r13, rdx
    cmp r12, r13
    jge 4f
    add r12, r8
    add r13, r8
    mov [rsp+48], r12
    mov rcx, [rax]
    mov [rsp+80], rcx               # view: first row of the tensor part
    mov rcx, [rax+16]
    mov [rsp+64], rcx               # pairs left
    mov rcx, [rax+24]
    mov [rsp+72], rcx               # current pair
    mov rax, [rip+mv_kern_m]        # several activations and a kernel that takes them
    test rax, rax                   # together: one call, then the post-op per activation
    jz 3f
63:
.Lmv_63:
    mov r11, [rsp+64]
    cmp r11, 2
    jb 3f
    cmp qword ptr [rip+mv_type], GT_Q8R
    jne 60f
    cmp r11, Q8M_G                  # Q8R: only the first Q8M_G activations; more are
    jbe 61f                         # scheduled in further shared passes
    mov r11d, Q8M_G
    jmp 61f
60: cmp r11, 32                     # its frame holds 32 accumulators: more in groups of 32
    jbe 61f
    mov r11d, 32
61: mov [rsp+136], r11
    lea rbp, [rsp+80]
    mov r12, [rsp+48]
    mov r10, [rsp+72]
    call rax
    cmp qword ptr [rip+mv_post], 0
    jne 6f
    mov rax, [rsp+136]
    sub [rsp+64], rax
    shl rax, 5
    add [rsp+72], rax
    jmp 62f
6:  mov rcx, [rsp+72]
    mov rax, [rcx]
    mov [rsp+96], rax
    mov rax, [rcx+8]
    mov [rsp+104], rax
    mov rax, [rcx+16]
    mov [rsp+112], rax
    mov rax, [rcx+24]
    mov [rsp+120], rax
    lea rbp, [rsp+80]
    mov rsi, [rsp+48]
    mov rdx, r13
    mov [rsp+56], r13
    mov rcx, [rsp+72]               # pair identity for the LoRA post-op
    call [rip+mv_post]
    mov r13, [rsp+56]
    add qword ptr [rsp+72], 32
    dec qword ptr [rsp+64]
    dec qword ptr [rsp+136]
    jnz 6b
62: cmp qword ptr [rsp+64], 0
    je 4f
    cmp qword ptr [rip+mv_type], GT_Q8R
    je .Lq8c_pick                   # (Q8R: the rest in passes of their own)
    jmp .Lmv_again
    .skip 3, 0x90
3:
.Lmv_3:
    mov rcx, [rsp+72]
    mov rax, [rcx]
    mov [rsp+96], rax
    mov rax, [rcx+8]
    mov [rsp+104], rax
    mov rax, [rcx+16]
    mov [rsp+112], rax
    mov rax, [rcx+24]
    mov [rsp+120], rax
    lea rbp, [rsp+80]
    mov r12, [rsp+48]
    call [rip+mv_kern]
    mov rax, [rip+mv_post]
    test rax, rax
    jz 5f
    lea rbp, [rsp+80]
    mov rsi, [rsp+48]
    mov rdx, r13
    mov [rsp+56], r13
    mov rcx, [rsp+72]
    call rax
    mov r13, [rsp+56]
5:
    add qword ptr [rsp+72], 32
    dec qword ptr [rsp+64]
    jnz 3b
4:
.Lmv_4:
    mov rax, [rsp+40]
    add [rsp+16], rax
    add qword ptr [rsp+128], 32
    dec qword ptr [rsp+24]
    jnz 1b
    add rsp, 152
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

# Kernels: rbp = view (SEG_* fields), r12 = first row, r13 = end row (r12 < r13).  They may clobber
# every register except rbp, r13 and rsp.

# Any tensor type: dequantize the row on the stack, f32 dot product.
kern_float:
    sub rsp, 8192*4+8
    mov r14, [rip+mv_rb]
    imul r14, r12
    add r14, [rbp+SEG_W]
    mov r15, [rbp+SEG_Y]
1:  mov edi, [rip+mv_type]
    mov rsi, r14
    mov rdx, rsp
    mov rcx, [rip+mv_nin]
    call dequant
    mov rsi, rsp
    mov rdx, [rbp+SEG_Q]
    mov rcx, [rip+mv_nin]
    call dot_f32
    vmovss [r15+r12*4], xmm0
    add r14, [rip+mv_rb]
    inc r12
    cmp r12, r13
    jb 1b
    add rsp, 8192*4+8
    ret

# Any tensor type, several activations (r10 = pairs, r11 = their number): rows are
# dequantized once, a group of them at a time (KF_BYTES of f32, half of the second-level
# cache), and every activation is multiplied with the rows of the group while it lies in
# the first-level cache, two rows at a time (dot2_f32).  One row at a time, the
# activations of a batch (1 MB for 128 of 2,048 values) came from the third-level cache
# for every row (D59).  Each product is computed in the order and with the operations of
# kern_float.
.equ KF_BYTES, 1 << 17
.equ KF_L, KF_BYTES                 # frame: pairs, their number, rows a group, rows of this group, bytes a row
kern_float_m:
    sub rsp, KF_BYTES+40
    mov [rsp+KF_L], r10
    mov [rsp+KF_L+8], r11
    mov rcx, [rip+mv_nin]
    shl rcx, 2
    mov [rsp+KF_L+32], rcx
    mov eax, KF_BYTES
    xor edx, edx
    div rcx
    mov [rsp+KF_L+16], rax
    mov r14, [rip+mv_rb]
    imul r14, r12
    add r14, [rbp+SEG_W]
1:  mov rbx, r13
    sub rbx, r12
    cmp rbx, [rsp+KF_L+16]
    cmova rbx, [rsp+KF_L+16]
    mov [rsp+KF_L+24], rbx
    xor r15d, r15d
2:  mov edi, [rip+mv_type]
    mov rsi, r14
    mov rdx, r15
    imul rdx, [rsp+KF_L+32]
    add rdx, rsp
    mov rcx, [rip+mv_nin]
    call dequant
    add r14, [rip+mv_rb]
    inc r15
    cmp r15, rbx
    jb 2b
    mov r15, [rsp+KF_L]
    mov rbx, [rsp+KF_L+8]
3:  xor r8d, r8d                    # row of the group
    mov r9, rsp
4:  mov rax, [rsp+KF_L+24]
    sub rax, r8
    cmp rax, 2
    jb 5f
    mov rsi, r9
    mov rdi, r9
    add rdi, [rsp+KF_L+32]
    mov rdx, [r15+8]
    mov rcx, [rip+mv_nin]
    call dot2_f32
    mov rax, [r15]
    lea rcx, [r12+r8]
    vmovss [rax+rcx*4], xmm0
    vmovss [rax+rcx*4+4], xmm1
    mov rax, [rsp+KF_L+32]
    lea r9, [r9+rax*2]
    add r8, 2
    jmp 4b
5:  test rax, rax
    jz 6f
    mov rsi, r9
    mov rdx, [r15+8]
    mov rcx, [rip+mv_nin]
    call dot_f32
    mov rax, [r15]
    lea rcx, [r12+r8]
    vmovss [rax+rcx*4], xmm0
6:  add r15, 32
    dec rbx
    jnz 3b
    add r12, [rsp+KF_L+24]
    cmp r12, r13
    jb 1b
    add rsp, KF_BYTES+40
    ret

# dot_f32 for two rows and one activation: rsi, rdi = the rows, rdx = the activation,
# rcx = elements -> xmm0, xmm1, each with the operations of dot_f32 in its order.  The two
# sums wait for their own additions only, so the multiplier is busy every cycle.
# Clobbers rax, rcx, rdx, rsi, rdi, xmm2-xmm7.
dot2_f32:
    vxorps xmm0, xmm0, xmm0
    vxorps xmm1, xmm1, xmm1
    vxorps xmm4, xmm4, xmm4
    vxorps xmm5, xmm5, xmm5
    mov rax, rcx
    shr rax, 4
    jz 2f
1:  vmovups ymm6, [rdx]
    vmovups ymm7, [rdx+32]
    vmulps ymm2, ymm6, [rsi]
    vaddps ymm0, ymm0, ymm2
    vmulps ymm3, ymm7, [rsi+32]
    vaddps ymm1, ymm1, ymm3
    vmulps ymm2, ymm6, [rdi]
    vaddps ymm4, ymm4, ymm2
    vmulps ymm3, ymm7, [rdi+32]
    vaddps ymm5, ymm5, ymm3
    add rsi, 64
    add rdi, 64
    add rdx, 64
    dec rax
    jnz 1b
2:  vaddps ymm0, ymm0, ymm1
    vextractf128 xmm1, ymm0, 1
    vaddps xmm0, xmm0, xmm1
    vhaddps xmm0, xmm0, xmm0
    vhaddps xmm0, xmm0, xmm0
    vaddps ymm4, ymm4, ymm5
    vextractf128 xmm5, ymm4, 1
    vaddps xmm4, xmm4, xmm5
    vhaddps xmm4, xmm4, xmm4
    vhaddps xmm4, xmm4, xmm4
    and rcx, 15
    jz 4f
3:  vmovss xmm2, [rsi]
    vmulss xmm2, xmm2, [rdx]
    vaddss xmm0, xmm0, xmm2
    vmovss xmm3, [rdi]
    vmulss xmm3, xmm3, [rdx]
    vaddss xmm4, xmm4, xmm3
    add rsi, 4
    add rdi, 4
    add rdx, 4
    dec rcx
    jnz 3b
4:  vmovaps xmm1, xmm4
    vzeroupper
    ret
.skip PAD_FLM, 0xcc                 # keeps the code after it a multiple of 256 bytes from where it was measured

# Q8_0 weights (blocks of f16 scale + 32 int8), activation with one scale per 32.
kern_q8:
    mov r14, [rip+mv_rb]
    imul r14, r12
    add r14, [rbp+SEG_W]
    mov r15, [rbp+SEG_Y]
    mov rbx, [rip+mv_nin]
    shr rbx, 5
    vmovdqa xmm7, [rip+q_ones]
1:  mov r8, [rbp+SEG_Q]
    mov r9, [rbp+SEG_D]
    mov rcx, rbx
    vxorps xmm0, xmm0, xmm0
2:  movzx eax, word ptr [r14]
    vmovd xmm1, eax
    vcvtph2ps xmm1, xmm1
    vmulss xmm1, xmm1, [r9]
    vshufps xmm1, xmm1, xmm1, 0     # weight scale * activation scale
    vmovdqu xmm2, [r14+2]
    vmovdqu xmm3, [r14+18]
    vmovdqu xmm4, [r8]
    vmovdqu xmm5, [r8+16]
    vpsignb xmm4, xmm4, xmm2
    vpabsb xmm2, xmm2
    vpmaddubsw xmm2, xmm2, xmm4
    vpmaddwd xmm2, xmm2, xmm7
    vpsignb xmm5, xmm5, xmm3
    vpabsb xmm3, xmm3
    vpmaddubsw xmm3, xmm3, xmm5
    vpmaddwd xmm3, xmm3, xmm7
    vpaddd xmm2, xmm2, xmm3
    vcvtdq2ps xmm2, xmm2
    vmulps xmm2, xmm2, xmm1
    vaddps xmm0, xmm0, xmm2
    add r14, 34
    add r8, 32
    add r9, 4
    dec rcx
    jnz 2b
    vhaddps xmm0, xmm0, xmm0
    vhaddps xmm0, xmm0, xmm0
    vmovss [r15+r12*4], xmm0
    inc r12
    cmp r12, r13
    jb 1b
    ret

# Rearranged Q8_0 rows (GT_Q8R): all f16 block scales of the row, then all int8 values,
# those of every four blocks interleaved: four values of each block in turn, so that a
# vector of 16 holds four of each, and vpmaddubsw / vpmaddwd leave one sum per block in
# its four places.  The activation comes in the same order (act_q8r).  Eight blocks per
# step: the sums of the blocks by plain adds, then one scale multiply for the eight.
# (With the blocks one after the other the sums took six vphaddd a step: 18 operations
# and 9 cycles in the way of the multiply, where these take 6 and 3.)
kern_q8r:
    mov r14, [rip+mv_rb]
    imul r14, r12
    add r14, [rbp+SEG_W]
    mov r15, [rbp+SEG_Y]
    mov rbx, [rip+mv_nin]
    shr rbx, 5
    vmovdqa xmm7, [rip+q_ones]
1:  mov r8, [rbp+SEG_Q]
    mov r9, [rbp+SEG_D]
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
    vmovdqu xmm1, [r8+0]
    vpsignb xmm1, xmm1, [r11+0]
    vpabsb xmm2, [r11+0]
    vpmaddubsw xmm2, xmm2, xmm1
    vpmaddwd xmm2, xmm2, xmm7
    vmovdqu xmm1, [r8+16]
    vpsignb xmm1, xmm1, [r11+16]
    vpabsb xmm3, [r11+16]
    vpmaddubsw xmm3, xmm3, xmm1
    vpmaddwd xmm3, xmm3, xmm7
    vpaddd xmm8, xmm2, xmm3
    vmovdqu xmm1, [r8+32]
    vpsignb xmm1, xmm1, [r11+32]
    vpabsb xmm2, [r11+32]
    vpmaddubsw xmm2, xmm2, xmm1
    vpmaddwd xmm2, xmm2, xmm7
    vmovdqu xmm1, [r8+48]
    vpsignb xmm1, xmm1, [r11+48]
    vpabsb xmm3, [r11+48]
    vpmaddubsw xmm3, xmm3, xmm1
    vpmaddwd xmm3, xmm3, xmm7
    vpaddd xmm9, xmm2, xmm3
    vmovdqu xmm1, [r8+64]
    vpsignb xmm1, xmm1, [r11+64]
    vpabsb xmm2, [r11+64]
    vpmaddubsw xmm2, xmm2, xmm1
    vpmaddwd xmm2, xmm2, xmm7
    vmovdqu xmm1, [r8+80]
    vpsignb xmm1, xmm1, [r11+80]
    vpabsb xmm3, [r11+80]
    vpmaddubsw xmm3, xmm3, xmm1
    vpmaddwd xmm3, xmm3, xmm7
    vpaddd xmm10, xmm2, xmm3
    vmovdqu xmm1, [r8+96]
    vpsignb xmm1, xmm1, [r11+96]
    vpabsb xmm2, [r11+96]
    vpmaddubsw xmm2, xmm2, xmm1
    vpmaddwd xmm2, xmm2, xmm7
    vmovdqu xmm1, [r8+112]
    vpsignb xmm1, xmm1, [r11+112]
    vpabsb xmm3, [r11+112]
    vpmaddubsw xmm3, xmm3, xmm1
    vpmaddwd xmm3, xmm3, xmm7
    vpaddd xmm11, xmm2, xmm3
    vmovdqu xmm1, [r8+128]
    vpsignb xmm1, xmm1, [r11+128]
    vpabsb xmm2, [r11+128]
    vpmaddubsw xmm2, xmm2, xmm1
    vpmaddwd xmm2, xmm2, xmm7
    vmovdqu xmm1, [r8+144]
    vpsignb xmm1, xmm1, [r11+144]
    vpabsb xmm3, [r11+144]
    vpmaddubsw xmm3, xmm3, xmm1
    vpmaddwd xmm3, xmm3, xmm7
    vpaddd xmm12, xmm2, xmm3
    vmovdqu xmm1, [r8+160]
    vpsignb xmm1, xmm1, [r11+160]
    vpabsb xmm2, [r11+160]
    vpmaddubsw xmm2, xmm2, xmm1
    vpmaddwd xmm2, xmm2, xmm7
    vmovdqu xmm1, [r8+176]
    vpsignb xmm1, xmm1, [r11+176]
    vpabsb xmm3, [r11+176]
    vpmaddubsw xmm3, xmm3, xmm1
    vpmaddwd xmm3, xmm3, xmm7
    vpaddd xmm13, xmm2, xmm3
    vmovdqu xmm1, [r8+192]
    vpsignb xmm1, xmm1, [r11+192]
    vpabsb xmm2, [r11+192]
    vpmaddubsw xmm2, xmm2, xmm1
    vpmaddwd xmm2, xmm2, xmm7
    vmovdqu xmm1, [r8+208]
    vpsignb xmm1, xmm1, [r11+208]
    vpabsb xmm3, [r11+208]
    vpmaddubsw xmm3, xmm3, xmm1
    vpmaddwd xmm3, xmm3, xmm7
    vpaddd xmm14, xmm2, xmm3
    vmovdqu xmm1, [r8+224]
    vpsignb xmm1, xmm1, [r11+224]
    vpabsb xmm2, [r11+224]
    vpmaddubsw xmm2, xmm2, xmm1
    vpmaddwd xmm2, xmm2, xmm7
    vmovdqu xmm1, [r8+240]
    vpsignb xmm1, xmm1, [r11+240]
    vpabsb xmm3, [r11+240]
    vpmaddubsw xmm3, xmm3, xmm1
    vpmaddwd xmm3, xmm3, xmm7
    vpaddd xmm15, xmm2, xmm3
    vpaddd xmm8, xmm8, xmm9
    vpaddd xmm10, xmm10, xmm11
    vpaddd xmm8, xmm8, xmm10       # sums of blocks 0..3
    vpaddd xmm12, xmm12, xmm13
    vpaddd xmm14, xmm14, xmm15
    vpaddd xmm12, xmm12, xmm14     # sums of blocks 4..7
    vinsertf128 ymm8, ymm8, xmm12, 1
    vcvtdq2ps ymm8, ymm8
    vmulps ymm8, ymm8, ymm6
    vaddps ymm0, ymm0, ymm8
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

.skip 924, 0xcc                     # where kern_q8r_m was (now kern_q8r_w, at the end): keeps the code after it in its place

# Lossy 6-bit rows (GT_N6): all f16 block scales of the row, then per block of 32
# values 16 bytes of low nibbles (value j and value j + 16), then the high bits.
# Values are stored plus 32; the kernel subtracts 32 times the activation sum of the block.
kern_n6:
    sub rsp, 72
    mov r14, [rip+mv_rb]
    imul r14, r12
    add r14, [rbp+SEG_W]
    mov r15, [rbp+SEG_Y]
    mov rbx, [rip+mv_nin]
    shr rbx, 5
    vmovdqa xmm7, [rip+q_ones]
    vmovdqa xmm15, [rip+k_0f]
    vmovdqa xmm14, [rip+k_03]
1:  mov r8, [rbp+SEG_Q]
    mov r9, [rbp+SEG_D]
    mov rdi, [rbp+SEG_BS]
    mov r10, r14
    lea r11, [r14+rbx*2]
    mov rcx, rbx
    shr rcx, 3
    vxorps ymm0, ymm0, ymm0
2:  vcvtph2ps ymm6, xmmword ptr [r10]
    vmulps ymm6, ymm6, [r9]         # weight scale * activation scale, eight blocks
    vmovdqu xmm1, [r11+0]
    vpand xmm2, xmm1, xmm15
    vpsrlw xmm1, xmm1, 4
    vpand xmm3, xmm1, xmm15
    vmovq xmm1, qword ptr [r11+16]
    vpsrlw xmm4, xmm1, 2
    vpunpcklqdq xmm5, xmm1, xmm4
    vpand xmm5, xmm5, xmm14
    vpsllw xmm5, xmm5, 4
    vpor xmm2, xmm2, xmm5
    vpsrlw xmm4, xmm1, 4
    vpsrlw xmm1, xmm1, 6
    vpunpcklqdq xmm5, xmm4, xmm1
    vpand xmm5, xmm5, xmm14
    vpsllw xmm5, xmm5, 4
    vpor xmm3, xmm3, xmm5
    vpmaddubsw xmm2, xmm2, [r8+0]
    vpmaddwd xmm2, xmm2, xmm7
    vpmaddubsw xmm3, xmm3, [r8+16]
    vpmaddwd xmm3, xmm3, xmm7
    vpaddd xmm8, xmm2, xmm3
    vmovdqu xmm1, [r11+24]
    vpand xmm2, xmm1, xmm15
    vpsrlw xmm1, xmm1, 4
    vpand xmm3, xmm1, xmm15
    vmovq xmm1, qword ptr [r11+40]
    vpsrlw xmm4, xmm1, 2
    vpunpcklqdq xmm5, xmm1, xmm4
    vpand xmm5, xmm5, xmm14
    vpsllw xmm5, xmm5, 4
    vpor xmm2, xmm2, xmm5
    vpsrlw xmm4, xmm1, 4
    vpsrlw xmm1, xmm1, 6
    vpunpcklqdq xmm5, xmm4, xmm1
    vpand xmm5, xmm5, xmm14
    vpsllw xmm5, xmm5, 4
    vpor xmm3, xmm3, xmm5
    vpmaddubsw xmm2, xmm2, [r8+32]
    vpmaddwd xmm2, xmm2, xmm7
    vpmaddubsw xmm3, xmm3, [r8+48]
    vpmaddwd xmm3, xmm3, xmm7
    vpaddd xmm9, xmm2, xmm3
    vphaddd xmm8, xmm8, xmm9
    vmovdqu [rsp+0], xmm8
    vmovdqu xmm1, [r11+48]
    vpand xmm2, xmm1, xmm15
    vpsrlw xmm1, xmm1, 4
    vpand xmm3, xmm1, xmm15
    vmovq xmm1, qword ptr [r11+64]
    vpsrlw xmm4, xmm1, 2
    vpunpcklqdq xmm5, xmm1, xmm4
    vpand xmm5, xmm5, xmm14
    vpsllw xmm5, xmm5, 4
    vpor xmm2, xmm2, xmm5
    vpsrlw xmm4, xmm1, 4
    vpsrlw xmm1, xmm1, 6
    vpunpcklqdq xmm5, xmm4, xmm1
    vpand xmm5, xmm5, xmm14
    vpsllw xmm5, xmm5, 4
    vpor xmm3, xmm3, xmm5
    vpmaddubsw xmm2, xmm2, [r8+64]
    vpmaddwd xmm2, xmm2, xmm7
    vpmaddubsw xmm3, xmm3, [r8+80]
    vpmaddwd xmm3, xmm3, xmm7
    vpaddd xmm8, xmm2, xmm3
    vmovdqu xmm1, [r11+72]
    vpand xmm2, xmm1, xmm15
    vpsrlw xmm1, xmm1, 4
    vpand xmm3, xmm1, xmm15
    vmovq xmm1, qword ptr [r11+88]
    vpsrlw xmm4, xmm1, 2
    vpunpcklqdq xmm5, xmm1, xmm4
    vpand xmm5, xmm5, xmm14
    vpsllw xmm5, xmm5, 4
    vpor xmm2, xmm2, xmm5
    vpsrlw xmm4, xmm1, 4
    vpsrlw xmm1, xmm1, 6
    vpunpcklqdq xmm5, xmm4, xmm1
    vpand xmm5, xmm5, xmm14
    vpsllw xmm5, xmm5, 4
    vpor xmm3, xmm3, xmm5
    vpmaddubsw xmm2, xmm2, [r8+96]
    vpmaddwd xmm2, xmm2, xmm7
    vpmaddubsw xmm3, xmm3, [r8+112]
    vpmaddwd xmm3, xmm3, xmm7
    vpaddd xmm9, xmm2, xmm3
    vphaddd xmm8, xmm8, xmm9
    vmovdqu [rsp+16], xmm8
    vmovdqu xmm1, [r11+96]
    vpand xmm2, xmm1, xmm15
    vpsrlw xmm1, xmm1, 4
    vpand xmm3, xmm1, xmm15
    vmovq xmm1, qword ptr [r11+112]
    vpsrlw xmm4, xmm1, 2
    vpunpcklqdq xmm5, xmm1, xmm4
    vpand xmm5, xmm5, xmm14
    vpsllw xmm5, xmm5, 4
    vpor xmm2, xmm2, xmm5
    vpsrlw xmm4, xmm1, 4
    vpsrlw xmm1, xmm1, 6
    vpunpcklqdq xmm5, xmm4, xmm1
    vpand xmm5, xmm5, xmm14
    vpsllw xmm5, xmm5, 4
    vpor xmm3, xmm3, xmm5
    vpmaddubsw xmm2, xmm2, [r8+128]
    vpmaddwd xmm2, xmm2, xmm7
    vpmaddubsw xmm3, xmm3, [r8+144]
    vpmaddwd xmm3, xmm3, xmm7
    vpaddd xmm8, xmm2, xmm3
    vmovdqu xmm1, [r11+120]
    vpand xmm2, xmm1, xmm15
    vpsrlw xmm1, xmm1, 4
    vpand xmm3, xmm1, xmm15
    vmovq xmm1, qword ptr [r11+136]
    vpsrlw xmm4, xmm1, 2
    vpunpcklqdq xmm5, xmm1, xmm4
    vpand xmm5, xmm5, xmm14
    vpsllw xmm5, xmm5, 4
    vpor xmm2, xmm2, xmm5
    vpsrlw xmm4, xmm1, 4
    vpsrlw xmm1, xmm1, 6
    vpunpcklqdq xmm5, xmm4, xmm1
    vpand xmm5, xmm5, xmm14
    vpsllw xmm5, xmm5, 4
    vpor xmm3, xmm3, xmm5
    vpmaddubsw xmm2, xmm2, [r8+160]
    vpmaddwd xmm2, xmm2, xmm7
    vpmaddubsw xmm3, xmm3, [r8+176]
    vpmaddwd xmm3, xmm3, xmm7
    vpaddd xmm9, xmm2, xmm3
    vphaddd xmm8, xmm8, xmm9
    vmovdqu [rsp+32], xmm8
    vmovdqu xmm1, [r11+144]
    vpand xmm2, xmm1, xmm15
    vpsrlw xmm1, xmm1, 4
    vpand xmm3, xmm1, xmm15
    vmovq xmm1, qword ptr [r11+160]
    vpsrlw xmm4, xmm1, 2
    vpunpcklqdq xmm5, xmm1, xmm4
    vpand xmm5, xmm5, xmm14
    vpsllw xmm5, xmm5, 4
    vpor xmm2, xmm2, xmm5
    vpsrlw xmm4, xmm1, 4
    vpsrlw xmm1, xmm1, 6
    vpunpcklqdq xmm5, xmm4, xmm1
    vpand xmm5, xmm5, xmm14
    vpsllw xmm5, xmm5, 4
    vpor xmm3, xmm3, xmm5
    vpmaddubsw xmm2, xmm2, [r8+192]
    vpmaddwd xmm2, xmm2, xmm7
    vpmaddubsw xmm3, xmm3, [r8+208]
    vpmaddwd xmm3, xmm3, xmm7
    vpaddd xmm8, xmm2, xmm3
    vmovdqu xmm1, [r11+168]
    vpand xmm2, xmm1, xmm15
    vpsrlw xmm1, xmm1, 4
    vpand xmm3, xmm1, xmm15
    vmovq xmm1, qword ptr [r11+184]
    vpsrlw xmm4, xmm1, 2
    vpunpcklqdq xmm5, xmm1, xmm4
    vpand xmm5, xmm5, xmm14
    vpsllw xmm5, xmm5, 4
    vpor xmm2, xmm2, xmm5
    vpsrlw xmm4, xmm1, 4
    vpsrlw xmm1, xmm1, 6
    vpunpcklqdq xmm5, xmm4, xmm1
    vpand xmm5, xmm5, xmm14
    vpsllw xmm5, xmm5, 4
    vpor xmm3, xmm3, xmm5
    vpmaddubsw xmm2, xmm2, [r8+224]
    vpmaddwd xmm2, xmm2, xmm7
    vpmaddubsw xmm3, xmm3, [r8+240]
    vpmaddwd xmm3, xmm3, xmm7
    vpaddd xmm9, xmm2, xmm3
    vphaddd xmm8, xmm8, xmm9
    vmovdqu [rsp+48], xmm8
    vmovdqu xmm8, [rsp]             # block sums: pairs -> one value per block
    vphaddd xmm8, xmm8, [rsp+16]
    vmovdqu xmm9, [rsp+32]
    vphaddd xmm9, xmm9, [rsp+48]
    vpmovsxwd xmm1, qword ptr [rdi] # minus 32 * sum of the activation block
    vpslld xmm1, xmm1, 5
    vpsubd xmm8, xmm8, xmm1
    vpmovsxwd xmm1, qword ptr [rdi+8]
    vpslld xmm1, xmm1, 5
    vpsubd xmm9, xmm9, xmm1
    vinsertf128 ymm8, ymm8, xmm9, 1
    vcvtdq2ps ymm8, ymm8
    vmulps ymm8, ymm8, ymm6
    vaddps ymm0, ymm0, ymm8
    add r10, 16
    add r9, 32
    add r8, 256
    add rdi, 16
    add r11, 192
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
    add rsp, 72
    ret

# Lossy 5-bit rows (GT_N5): all f16 block scales of the row, then per block of 32
# values 16 bytes of low nibbles (value j and value j + 16), then the high bits.
# Values are stored plus 16; the kernel subtracts 16 times the activation sum of the block.
kern_n5:
    sub rsp, 72
    mov r14, [rip+mv_rb]
    imul r14, r12
    add r14, [rbp+SEG_W]
    mov r15, [rbp+SEG_Y]
    mov rbx, [rip+mv_nin]
    shr rbx, 5
    vmovdqa xmm7, [rip+q_ones]
    vmovdqa xmm15, [rip+k_0f]
    vmovdqa xmm14, [rip+n5_bit]
    vmovdqa xmm13, [rip+k_10]
1:  mov r8, [rbp+SEG_Q]
    mov r9, [rbp+SEG_D]
    mov rdi, [rbp+SEG_BS]
    mov r10, r14
    lea r11, [r14+rbx*2]
    mov rcx, rbx
    shr rcx, 3
    vxorps ymm0, ymm0, ymm0
2:  vcvtph2ps ymm6, xmmword ptr [r10]
    vmulps ymm6, ymm6, [r9]         # weight scale * activation scale, eight blocks
    vmovdqu xmm1, [r11+0]
    vpand xmm2, xmm1, xmm15
    vpsrlw xmm1, xmm1, 4
    vpand xmm3, xmm1, xmm15
    vmovd xmm1, dword ptr [r11+16]
    vpshufb xmm4, xmm1, [rip+n5_lo]
    vpand xmm4, xmm4, xmm14
    vpcmpeqb xmm4, xmm4, xmm14
    vpand xmm4, xmm4, xmm13
    vpor xmm2, xmm2, xmm4
    vpshufb xmm4, xmm1, [rip+n5_hi]
    vpand xmm4, xmm4, xmm14
    vpcmpeqb xmm4, xmm4, xmm14
    vpand xmm4, xmm4, xmm13
    vpor xmm3, xmm3, xmm4
    vpmaddubsw xmm2, xmm2, [r8+0]
    vpmaddwd xmm2, xmm2, xmm7
    vpmaddubsw xmm3, xmm3, [r8+16]
    vpmaddwd xmm3, xmm3, xmm7
    vpaddd xmm8, xmm2, xmm3
    vmovdqu xmm1, [r11+20]
    vpand xmm2, xmm1, xmm15
    vpsrlw xmm1, xmm1, 4
    vpand xmm3, xmm1, xmm15
    vmovd xmm1, dword ptr [r11+36]
    vpshufb xmm4, xmm1, [rip+n5_lo]
    vpand xmm4, xmm4, xmm14
    vpcmpeqb xmm4, xmm4, xmm14
    vpand xmm4, xmm4, xmm13
    vpor xmm2, xmm2, xmm4
    vpshufb xmm4, xmm1, [rip+n5_hi]
    vpand xmm4, xmm4, xmm14
    vpcmpeqb xmm4, xmm4, xmm14
    vpand xmm4, xmm4, xmm13
    vpor xmm3, xmm3, xmm4
    vpmaddubsw xmm2, xmm2, [r8+32]
    vpmaddwd xmm2, xmm2, xmm7
    vpmaddubsw xmm3, xmm3, [r8+48]
    vpmaddwd xmm3, xmm3, xmm7
    vpaddd xmm9, xmm2, xmm3
    vphaddd xmm8, xmm8, xmm9
    vmovdqu [rsp+0], xmm8
    vmovdqu xmm1, [r11+40]
    vpand xmm2, xmm1, xmm15
    vpsrlw xmm1, xmm1, 4
    vpand xmm3, xmm1, xmm15
    vmovd xmm1, dword ptr [r11+56]
    vpshufb xmm4, xmm1, [rip+n5_lo]
    vpand xmm4, xmm4, xmm14
    vpcmpeqb xmm4, xmm4, xmm14
    vpand xmm4, xmm4, xmm13
    vpor xmm2, xmm2, xmm4
    vpshufb xmm4, xmm1, [rip+n5_hi]
    vpand xmm4, xmm4, xmm14
    vpcmpeqb xmm4, xmm4, xmm14
    vpand xmm4, xmm4, xmm13
    vpor xmm3, xmm3, xmm4
    vpmaddubsw xmm2, xmm2, [r8+64]
    vpmaddwd xmm2, xmm2, xmm7
    vpmaddubsw xmm3, xmm3, [r8+80]
    vpmaddwd xmm3, xmm3, xmm7
    vpaddd xmm8, xmm2, xmm3
    vmovdqu xmm1, [r11+60]
    vpand xmm2, xmm1, xmm15
    vpsrlw xmm1, xmm1, 4
    vpand xmm3, xmm1, xmm15
    vmovd xmm1, dword ptr [r11+76]
    vpshufb xmm4, xmm1, [rip+n5_lo]
    vpand xmm4, xmm4, xmm14
    vpcmpeqb xmm4, xmm4, xmm14
    vpand xmm4, xmm4, xmm13
    vpor xmm2, xmm2, xmm4
    vpshufb xmm4, xmm1, [rip+n5_hi]
    vpand xmm4, xmm4, xmm14
    vpcmpeqb xmm4, xmm4, xmm14
    vpand xmm4, xmm4, xmm13
    vpor xmm3, xmm3, xmm4
    vpmaddubsw xmm2, xmm2, [r8+96]
    vpmaddwd xmm2, xmm2, xmm7
    vpmaddubsw xmm3, xmm3, [r8+112]
    vpmaddwd xmm3, xmm3, xmm7
    vpaddd xmm9, xmm2, xmm3
    vphaddd xmm8, xmm8, xmm9
    vmovdqu [rsp+16], xmm8
    vmovdqu xmm1, [r11+80]
    vpand xmm2, xmm1, xmm15
    vpsrlw xmm1, xmm1, 4
    vpand xmm3, xmm1, xmm15
    vmovd xmm1, dword ptr [r11+96]
    vpshufb xmm4, xmm1, [rip+n5_lo]
    vpand xmm4, xmm4, xmm14
    vpcmpeqb xmm4, xmm4, xmm14
    vpand xmm4, xmm4, xmm13
    vpor xmm2, xmm2, xmm4
    vpshufb xmm4, xmm1, [rip+n5_hi]
    vpand xmm4, xmm4, xmm14
    vpcmpeqb xmm4, xmm4, xmm14
    vpand xmm4, xmm4, xmm13
    vpor xmm3, xmm3, xmm4
    vpmaddubsw xmm2, xmm2, [r8+128]
    vpmaddwd xmm2, xmm2, xmm7
    vpmaddubsw xmm3, xmm3, [r8+144]
    vpmaddwd xmm3, xmm3, xmm7
    vpaddd xmm8, xmm2, xmm3
    vmovdqu xmm1, [r11+100]
    vpand xmm2, xmm1, xmm15
    vpsrlw xmm1, xmm1, 4
    vpand xmm3, xmm1, xmm15
    vmovd xmm1, dword ptr [r11+116]
    vpshufb xmm4, xmm1, [rip+n5_lo]
    vpand xmm4, xmm4, xmm14
    vpcmpeqb xmm4, xmm4, xmm14
    vpand xmm4, xmm4, xmm13
    vpor xmm2, xmm2, xmm4
    vpshufb xmm4, xmm1, [rip+n5_hi]
    vpand xmm4, xmm4, xmm14
    vpcmpeqb xmm4, xmm4, xmm14
    vpand xmm4, xmm4, xmm13
    vpor xmm3, xmm3, xmm4
    vpmaddubsw xmm2, xmm2, [r8+160]
    vpmaddwd xmm2, xmm2, xmm7
    vpmaddubsw xmm3, xmm3, [r8+176]
    vpmaddwd xmm3, xmm3, xmm7
    vpaddd xmm9, xmm2, xmm3
    vphaddd xmm8, xmm8, xmm9
    vmovdqu [rsp+32], xmm8
    vmovdqu xmm1, [r11+120]
    vpand xmm2, xmm1, xmm15
    vpsrlw xmm1, xmm1, 4
    vpand xmm3, xmm1, xmm15
    vmovd xmm1, dword ptr [r11+136]
    vpshufb xmm4, xmm1, [rip+n5_lo]
    vpand xmm4, xmm4, xmm14
    vpcmpeqb xmm4, xmm4, xmm14
    vpand xmm4, xmm4, xmm13
    vpor xmm2, xmm2, xmm4
    vpshufb xmm4, xmm1, [rip+n5_hi]
    vpand xmm4, xmm4, xmm14
    vpcmpeqb xmm4, xmm4, xmm14
    vpand xmm4, xmm4, xmm13
    vpor xmm3, xmm3, xmm4
    vpmaddubsw xmm2, xmm2, [r8+192]
    vpmaddwd xmm2, xmm2, xmm7
    vpmaddubsw xmm3, xmm3, [r8+208]
    vpmaddwd xmm3, xmm3, xmm7
    vpaddd xmm8, xmm2, xmm3
    vmovdqu xmm1, [r11+140]
    vpand xmm2, xmm1, xmm15
    vpsrlw xmm1, xmm1, 4
    vpand xmm3, xmm1, xmm15
    vmovd xmm1, dword ptr [r11+156]
    vpshufb xmm4, xmm1, [rip+n5_lo]
    vpand xmm4, xmm4, xmm14
    vpcmpeqb xmm4, xmm4, xmm14
    vpand xmm4, xmm4, xmm13
    vpor xmm2, xmm2, xmm4
    vpshufb xmm4, xmm1, [rip+n5_hi]
    vpand xmm4, xmm4, xmm14
    vpcmpeqb xmm4, xmm4, xmm14
    vpand xmm4, xmm4, xmm13
    vpor xmm3, xmm3, xmm4
    vpmaddubsw xmm2, xmm2, [r8+224]
    vpmaddwd xmm2, xmm2, xmm7
    vpmaddubsw xmm3, xmm3, [r8+240]
    vpmaddwd xmm3, xmm3, xmm7
    vpaddd xmm9, xmm2, xmm3
    vphaddd xmm8, xmm8, xmm9
    vmovdqu [rsp+48], xmm8
    vmovdqu xmm8, [rsp]             # block sums: pairs -> one value per block
    vphaddd xmm8, xmm8, [rsp+16]
    vmovdqu xmm9, [rsp+32]
    vphaddd xmm9, xmm9, [rsp+48]
    vpmovsxwd xmm1, qword ptr [rdi] # minus 16 * sum of the activation block
    vpslld xmm1, xmm1, 4
    vpsubd xmm8, xmm8, xmm1
    vpmovsxwd xmm1, qword ptr [rdi+8]
    vpslld xmm1, xmm1, 4
    vpsubd xmm9, xmm9, xmm1
    vinsertf128 ymm8, ymm8, xmm9, 1
    vcvtdq2ps ymm8, ymm8
    vmulps ymm8, ymm8, ymm6
    vaddps ymm0, ymm0, ymm8
    add r10, 16
    add r9, 32
    add r8, 256
    add rdi, 16
    add r11, 160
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
    add rsp, 72
    ret

# Lossy 4-bit rows (GT_N4): all f16 block scales of the row, then per block of 32
# values 16 bytes of low nibbles (value j and value j + 16).
# Values are stored plus 8; the kernel subtracts 8 times the activation sum of the block.
kern_n4:
    sub rsp, 72
    mov r14, [rip+mv_rb]
    imul r14, r12
    add r14, [rbp+SEG_W]
    mov r15, [rbp+SEG_Y]
    mov rbx, [rip+mv_nin]
    shr rbx, 5
    vmovdqa xmm7, [rip+q_ones]
    vmovdqa xmm15, [rip+k_0f]
1:  mov r8, [rbp+SEG_Q]
    mov r9, [rbp+SEG_D]
    mov rdi, [rbp+SEG_BS]
    mov r10, r14
    lea r11, [r14+rbx*2]
    mov rcx, rbx
    shr rcx, 3
    vxorps ymm0, ymm0, ymm0
2:  vcvtph2ps ymm6, xmmword ptr [r10]
    vmulps ymm6, ymm6, [r9]         # weight scale * activation scale, eight blocks
    vmovdqu xmm1, [r11+0]
    vpand xmm2, xmm1, xmm15
    vpsrlw xmm1, xmm1, 4
    vpand xmm3, xmm1, xmm15
    vpmaddubsw xmm2, xmm2, [r8+0]
    vpmaddwd xmm2, xmm2, xmm7
    vpmaddubsw xmm3, xmm3, [r8+16]
    vpmaddwd xmm3, xmm3, xmm7
    vpaddd xmm8, xmm2, xmm3
    vmovdqu xmm1, [r11+16]
    vpand xmm2, xmm1, xmm15
    vpsrlw xmm1, xmm1, 4
    vpand xmm3, xmm1, xmm15
    vpmaddubsw xmm2, xmm2, [r8+32]
    vpmaddwd xmm2, xmm2, xmm7
    vpmaddubsw xmm3, xmm3, [r8+48]
    vpmaddwd xmm3, xmm3, xmm7
    vpaddd xmm9, xmm2, xmm3
    vphaddd xmm8, xmm8, xmm9
    vmovdqu [rsp+0], xmm8
    vmovdqu xmm1, [r11+32]
    vpand xmm2, xmm1, xmm15
    vpsrlw xmm1, xmm1, 4
    vpand xmm3, xmm1, xmm15
    vpmaddubsw xmm2, xmm2, [r8+64]
    vpmaddwd xmm2, xmm2, xmm7
    vpmaddubsw xmm3, xmm3, [r8+80]
    vpmaddwd xmm3, xmm3, xmm7
    vpaddd xmm8, xmm2, xmm3
    vmovdqu xmm1, [r11+48]
    vpand xmm2, xmm1, xmm15
    vpsrlw xmm1, xmm1, 4
    vpand xmm3, xmm1, xmm15
    vpmaddubsw xmm2, xmm2, [r8+96]
    vpmaddwd xmm2, xmm2, xmm7
    vpmaddubsw xmm3, xmm3, [r8+112]
    vpmaddwd xmm3, xmm3, xmm7
    vpaddd xmm9, xmm2, xmm3
    vphaddd xmm8, xmm8, xmm9
    vmovdqu [rsp+16], xmm8
    vmovdqu xmm1, [r11+64]
    vpand xmm2, xmm1, xmm15
    vpsrlw xmm1, xmm1, 4
    vpand xmm3, xmm1, xmm15
    vpmaddubsw xmm2, xmm2, [r8+128]
    vpmaddwd xmm2, xmm2, xmm7
    vpmaddubsw xmm3, xmm3, [r8+144]
    vpmaddwd xmm3, xmm3, xmm7
    vpaddd xmm8, xmm2, xmm3
    vmovdqu xmm1, [r11+80]
    vpand xmm2, xmm1, xmm15
    vpsrlw xmm1, xmm1, 4
    vpand xmm3, xmm1, xmm15
    vpmaddubsw xmm2, xmm2, [r8+160]
    vpmaddwd xmm2, xmm2, xmm7
    vpmaddubsw xmm3, xmm3, [r8+176]
    vpmaddwd xmm3, xmm3, xmm7
    vpaddd xmm9, xmm2, xmm3
    vphaddd xmm8, xmm8, xmm9
    vmovdqu [rsp+32], xmm8
    vmovdqu xmm1, [r11+96]
    vpand xmm2, xmm1, xmm15
    vpsrlw xmm1, xmm1, 4
    vpand xmm3, xmm1, xmm15
    vpmaddubsw xmm2, xmm2, [r8+192]
    vpmaddwd xmm2, xmm2, xmm7
    vpmaddubsw xmm3, xmm3, [r8+208]
    vpmaddwd xmm3, xmm3, xmm7
    vpaddd xmm8, xmm2, xmm3
    vmovdqu xmm1, [r11+112]
    vpand xmm2, xmm1, xmm15
    vpsrlw xmm1, xmm1, 4
    vpand xmm3, xmm1, xmm15
    vpmaddubsw xmm2, xmm2, [r8+224]
    vpmaddwd xmm2, xmm2, xmm7
    vpmaddubsw xmm3, xmm3, [r8+240]
    vpmaddwd xmm3, xmm3, xmm7
    vpaddd xmm9, xmm2, xmm3
    vphaddd xmm8, xmm8, xmm9
    vmovdqu [rsp+48], xmm8
    vmovdqu xmm8, [rsp]             # block sums: pairs -> one value per block
    vphaddd xmm8, xmm8, [rsp+16]
    vmovdqu xmm9, [rsp+32]
    vphaddd xmm9, xmm9, [rsp+48]
    vpmovsxwd xmm1, qword ptr [rdi] # minus 8 * sum of the activation block
    vpslld xmm1, xmm1, 3
    vpsubd xmm8, xmm8, xmm1
    vpmovsxwd xmm1, qword ptr [rdi+8]
    vpslld xmm1, xmm1, 3
    vpsubd xmm9, xmm9, xmm1
    vinsertf128 ymm8, ymm8, xmm9, 1
    vcvtdq2ps ymm8, ymm8
    vmulps ymm8, ymm8, ymm6
    vaddps ymm0, ymm0, ymm8
    add r10, 16
    add r9, 32
    add r8, 256
    add rdi, 16
    add r11, 128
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
    add rsp, 72
    ret

# ---- K-quant weights: activation with one scale per block of 256 ----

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
k_bw2:      .byte 0,1,2,3,0,1,2,3,0,1,2,3,0,1,2,3       # pshufb: words 2g and 2g + 1 in turn
            .byte 4,5,6,7,4,5,6,7,4,5,6,7,4,5,6,7
            .byte 8,9,10,11,8,9,10,11,8,9,10,11,8,9,10,11
            .byte 12,13,14,15,12,13,14,15,12,13,14,15,12,13,14,15
k_wea:      .byte 0,1,-1,-1,4,5,-1,-1,8,9,-1,-1,12,13,-1,-1     # pshufb: the even words of a
k_web:      .byte -1,-1,0,1,-1,-1,4,5,-1,-1,8,9,-1,-1,12,13     # vector, and of a second one between them
k_woa:      .byte 2,3,-1,-1,6,7,-1,-1,10,11,-1,-1,14,15,-1,-1   # the odd words
k_wob:      .byte -1,-1,2,3,-1,-1,6,7,-1,-1,10,11,-1,-1,14,15
k_01:       .fill 16, 1, 0x01

.text
.globl act_q8k, act_q8kp, k_perm, kern_q4k, kern_q5k, kern_q6k, kern_q4k_m, kern_q5k_m, kern_q6k_m

# Quantize a vector to int8 with one scale per block of 256: d = max|x| / 127,
# q = round(x / d), and the sum of q over every 16 elements.  rsi = x, rcx = n (multiple
# of 256), rdi = int8 destination, rdx = scale destination, r8 = sum destination.
# Clobbers rax, rcx, rdx, rsi, rdi, r8, ymm0-ymm6.
act_q8k:
    shr rcx, 8
1:  vxorps ymm4, ymm4, ymm4
    xor eax, eax
2:  vmovups ymm0, [rsi+rax]
    vandps ymm0, ymm0, [rip+q_abs]
    vmaxps ymm4, ymm4, ymm0
    add eax, 32
    cmp eax, 1024
    jb 2b
    vextractf128 xmm5, ymm4, 1
    vmaxps xmm4, xmm4, xmm5
    vmovhlps xmm5, xmm5, xmm4
    vmaxps xmm4, xmm4, xmm5
    vshufps xmm5, xmm4, xmm4, 1
    vmaxss xmm4, xmm4, xmm5
    vdivss xmm5, xmm4, [rip+q_127]
    vmovss [rdx], xmm5
    vxorps xmm6, xmm6, xmm6
    vucomiss xmm4, xmm6
    je 3f
    vmovss xmm6, [rip+q_127]
    vdivss xmm6, xmm6, xmm4
3:  vshufps xmm6, xmm6, xmm6, 0
    vinsertf128 ymm6, ymm6, xmm6, 1
    xor eax, eax
4:  vmulps ymm0, ymm6, [rsi]
    vmulps ymm1, ymm6, [rsi+32]
    vcvtps2dq ymm0, ymm0
    vcvtps2dq ymm1, ymm1
    vextractf128 xmm4, ymm0, 1
    vpackssdw xmm0, xmm0, xmm4
    vextractf128 xmm4, ymm1, 1
    vpackssdw xmm1, xmm1, xmm4
    vpacksswb xmm0, xmm0, xmm1
    vmovdqu [rdi], xmm0
    vpxor xmm0, xmm0, [rip+k_80]    # sum of 16 signed bytes through psadbw
    vpxor xmm1, xmm1, xmm1
    vpsadbw xmm0, xmm0, xmm1
    vpshufd xmm1, xmm0, 0x4e
    vpaddw xmm0, xmm0, xmm1
    vpsubw xmm0, xmm0, [rip+k_bias]
    vpextrw [r8], xmm0, 0
    add rsi, 64
    add rdi, 16
    add r8, 2
    inc eax
    cmp eax, 16
    jb 4b
    add rdx, 4
    dec rcx
    jnz 1b
    vzeroupper
    ret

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

.pushsection .rodata
.balign 16
k_mask63: .fill 16,1,63
k_mask48: .fill 16,1,48
.popsection
# a,b store the first four scales and minima plus bits 4..5 of the
# second four. c stores both sets of low nibbles in the same bytes.
.macro K45_SCALE
    vmovq xmm1,[r14+4]
    vmovd xmm2,[r14+12]
    vpsrlw xmm3,xmm2,4
    vpunpckldq xmm2,xmm2,xmm3
    vpand xmm2,xmm2,xmm15
    vpsrlw xmm3,xmm1,2
    vpand xmm3,xmm3,[rip+k_mask48]
    vpor xmm2,xmm2,xmm3
    vpand xmm1,xmm1,[rip+k_mask63]
    vpunpckldq xmm1,xmm1,xmm2
    vpxor xmm3,xmm3,xmm3
    vpunpckhbw xmm2,xmm1,xmm3
    vpunpcklbw xmm1,xmm1,xmm3
.endm
.macro K45_HEAD
    K45_SCALE
    vpmaddwd xmm3, xmm2, [r10]      # activation sums per 32 (act_q8kp)
    vcvtdq2ps xmm3, xmm3
    vmovd xmm4,[r14]
    vcvtph2ps xmm4,xmm4
    vbroadcastss xmm5,dword ptr [r9]
    vmulps xmm4,xmm4,xmm5
    vshufps xmm5,xmm4,xmm4,0x55
    vshufps xmm4,xmm4,xmm4,0
    vmulps xmm3,xmm3,xmm5
    vsubps xmm0,xmm0,xmm3
.endm

# Q4_K weights (144 bytes per 256: d, dmin, 12 scale bytes, 128 nibble bytes).
kern_q4k:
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
    vpaddw xmm10, xmm10, xmm8       # even words: sub-block 2k, odd words: sub-block 2k + 1
    vpshufb xmm12, xmm1, [rip+k_bw2+16*\k]
    vpmaddwd xmm10, xmm10, xmm12
    vpaddd xmm6, xmm6, xmm10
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
.skip 66, 0xcc

# Q5_K weights (176 bytes per 256: d, dmin, 12 scale bytes, 32 high-bit bytes,
# 128 nibble bytes).
kern_q5k:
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
    vpaddw xmm10, xmm10, xmm8       # even words: sub-block 2k, odd words: sub-block 2k + 1
    vpshufb xmm12, xmm1, [rip+k_bw2+16*\k]
    vpmaddwd xmm10, xmm10, xmm12
    vpaddd xmm6, xmm6, xmm10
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
.skip 66, 0xcc

# One 16-element piece of a Q6_K block; with the second piece of a pair:
# xmm6 += scale_(j-1) * sum(q * x) of the first + scale_j * sum(q * x) of the second.
# lo = register with the low 4 bits, hi = register with the 2 high bits already at bit 4.
.macro K6_PIECE lo, hi, xoff, sreg, j
    vpor \lo, \lo, \hi
    .if (\j) & 1
    vpmaddubsw \lo, \lo, [r8+\xoff]
    vpaddw \lo, \lo, xmm13          # even words: sub-block j - 1, odd words: sub-block j
    vpshufb xmm12, \sreg, [rip+k_bw2+8*(\j-1)]
    vpmaddwd \lo, \lo, xmm12
    vpaddd xmm6, xmm6, \lo
    .else
    vpmaddubsw xmm13, \lo, [r8+\xoff]
    .endif
.endm

# Q6_K weights (210 bytes per 256: 128 low-nibble bytes, 64 high-bit bytes,
# 16 int8 scales, d).  Values are stored with an offset of 32.
kern_q6k:
    KJOB_ENTER
    # Directly place the two high bits in positions 4 and 5.
    vmovdqa xmm14, [rip+k_03]
    vpsllw xmm14, xmm14, 4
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
    vpsllw xmm11, xmm3, 4
    vpand xmm11, xmm11, xmm14
    .if \h == 0
    K6_PIECE xmm10, xmm11, 0, xmm1, 0
    .else
    K6_PIECE xmm10, xmm11, 128, xmm2, 0
    .endif
    vpand xmm10, xmm9, xmm15
    vpsllw xmm11, xmm4, 4
    vpand xmm11, xmm11, xmm14
    .if \h == 0
    K6_PIECE xmm10, xmm11, 16, xmm1, 1
    .else
    K6_PIECE xmm10, xmm11, 144, xmm2, 1
    .endif
    # q3: high nibbles of ql[0..31], high bits 4-5
    vpsrlw xmm10, xmm8, 4
    vpand xmm10, xmm10, xmm15
    vpand xmm11, xmm3, xmm14
    .if \h == 0
    K6_PIECE xmm10, xmm11, 64, xmm1, 4
    .else
    K6_PIECE xmm10, xmm11, 192, xmm2, 4
    .endif
    vpsrlw xmm10, xmm9, 4
    vpand xmm10, xmm10, xmm15
    vpand xmm11, xmm4, xmm14
    .if \h == 0
    K6_PIECE xmm10, xmm11, 80, xmm1, 5
    .else
    K6_PIECE xmm10, xmm11, 208, xmm2, 5
    .endif
    # q2: low nibbles of ql[32..63], high bits 2-3
    vmovdqu xmm8, [r14+64*\h+32]
    vmovdqu xmm9, [r14+64*\h+48]
    vpand xmm10, xmm8, xmm15
    vpsllw xmm11, xmm3, 2
    vpand xmm11, xmm11, xmm14
    .if \h == 0
    K6_PIECE xmm10, xmm11, 32, xmm1, 2
    .else
    K6_PIECE xmm10, xmm11, 160, xmm2, 2
    .endif
    vpand xmm10, xmm9, xmm15
    vpsllw xmm11, xmm4, 2
    vpand xmm11, xmm11, xmm14
    .if \h == 0
    K6_PIECE xmm10, xmm11, 48, xmm1, 3
    .else
    K6_PIECE xmm10, xmm11, 176, xmm2, 3
    .endif
    # q4: high nibbles of ql[32..63], high bits 6-7
    vpsrlw xmm10, xmm8, 4
    vpand xmm10, xmm10, xmm15
    vpsrlw xmm11, xmm3, 2
    vpand xmm11, xmm11, xmm14
    .if \h == 0
    K6_PIECE xmm10, xmm11, 96, xmm1, 6
    .else
    K6_PIECE xmm10, xmm11, 224, xmm2, 6
    .endif
    vpsrlw xmm10, xmm9, 4
    vpand xmm10, xmm10, xmm15
    vpsrlw xmm11, xmm4, 2
    vpand xmm11, xmm11, xmm14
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
.skip 112, 0xcc

# ---- K-quant kernels for a segment with several activations ----
# The single kernels above unpack a weight row once per activation.  These unpack every
# block of 256 once, into bytes and widened scales on the stack, and then run the integer
# dot product for each activation of the segment; the sums are formed in the same order,
# so the results are those of the single kernels bit for bit.
# rbp = view (SEG_W is read), r12 = first row, r13 = end row, r10 = the pairs of the
# segment (32 bytes each: y, q, d, bs), r11 = their number (1 .. 32).
# They may clobber every register except rbp, r13 and rsp.
.equ KM_TMP, 0                      # 256 unpacked weights of the block
.equ KM_SCL, 256                    # the scales of every two sub-blocks, a vector of 8 words (two scales in turn)
.equ KM_D4, 384                     # d of the block four times, then (Q4_K, Q5_K) dmin four times
.equ KM_ACC, 512                    # one float vector per activation
.equ KM_V1, 1024                    # Q6_K: -32 times scales 0..7 as words; Q4_K, Q5_K: the mins
.equ KM_V2, 1040                    # Q6_K: -32 times scales 8..15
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

.macro KM_PAIRS_BEGIN               # r9 = pair, rcx = pairs left, r15 = its accumulator,
    mov r9, [rsp+KM_PAIRS]          # r8 and r10 = where this block's q and bs lie in an activation
    mov rcx, [rsp+KM_NP]
    lea r15, [rsp+KM_ACC]
    mov r8, rbx
    shl r8, 8
    mov r10, rbx
    shl r10, 5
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
    K45_SCALE
.endm

# Head of a Q4_K / Q5_K block for all its activations: scales widened, mins, d, dmin.
.macro KM45_HEAD
    K45_UNPACK
    vmovdqu [rsp+KM_V1], xmm2
    .irp j, 0, 1, 2, 3
    vpshufb xmm3, xmm1, [rip+k_bw2+16*\j]
    vmovdqu [rsp+KM_SCL+16*\j], xmm3
    .endr
    vmovd xmm4,[r14]
    vcvtph2ps xmm4,xmm4
    vshufps xmm5,xmm4,xmm4,0x55
    vshufps xmm4,xmm4,xmm4,0
    vmovups [rsp+KM_D4],xmm4
    vmovups [rsp+KM_D4+16],xmm5
.endm

# The activations of a segment against the unpacked Q4_K / Q5_K block, in the order of the
# single kernel for each: the min term is taken off, then the scaled sums are added.  Two
# activations go through a step together (KM45_PAIR2): the unpacked weights of a vector are
# loaded once for both, since a step follows the number of its instructions (D72).  The
# float parts of the two (the min term off the accumulator; the sums to floats, times the
# scale, to the accumulator) are computed in the middle of the next step, where nothing
# waits behind them (D69): xmm4, xmm5 = the sums, xmm12, xmm13 = the scales, xmm0, xmm1 = the
# accumulators less the min terms of the two before, which lie 32 and 16 bytes below those
# of this step.  Before the first step of a block they store 0 below the accumulators.  An
# activation that is left over takes KM45_LAST.
.macro KM45_PIECE j                 # 64 weights of two sub-blocks, one activation: to xmm6
    vmovdqu xmm10, [rsp+KM_TMP+64*\j]
    vmovdqu xmm11, [rsp+KM_TMP+64*\j+16]
    vmovdqu xmm8, [rsp+KM_TMP+64*\j+32]
    vmovdqu xmm9, [rsp+KM_TMP+64*\j+48]
    vpmaddubsw xmm10, xmm10, [rsi+64*\j]
    vpmaddubsw xmm11, xmm11, [rsi+64*\j+16]
    vpmaddubsw xmm8, xmm8, [rsi+64*\j+32]
    vpmaddubsw xmm9, xmm9, [rsi+64*\j+48]
    vpaddw xmm10, xmm10, xmm11
    vpaddw xmm8, xmm8, xmm9
    vpaddw xmm10, xmm10, xmm8       # even words: sub-block 2j, odd words: sub-block 2j + 1
    .if \j
    vpmaddwd xmm10, xmm10, [rsp+KM_SCL+16*\j]
    vpaddd xmm6, xmm6, xmm10
    .else
    vpmaddwd xmm6, xmm10, [rsp+KM_SCL]
    .endif
.endm
.macro KM45_PIECE2 j                # the same for two activations (values at rsi and r11): to xmm6, xmm7
    vmovdqu xmm8, [rsp+KM_TMP+64*\j]
    vmovdqu xmm9, [rsp+KM_TMP+64*\j+16]
    vpmaddubsw xmm10, xmm8, [rsi+64*\j]
    vpmaddubsw xmm8, xmm8, [r11+64*\j]
    vpmaddubsw xmm11, xmm9, [rsi+64*\j+16]
    vpmaddubsw xmm9, xmm9, [r11+64*\j+16]
    vpaddw xmm10, xmm10, xmm11
    vpaddw xmm8, xmm8, xmm9
    vmovdqu xmm9, [rsp+KM_TMP+64*\j+32]
    vmovdqu xmm11, [rsp+KM_TMP+64*\j+48]
    vpmaddubsw xmm2, xmm9, [rsi+64*\j+32]
    vpmaddubsw xmm9, xmm9, [r11+64*\j+32]
    vpaddw xmm10, xmm10, xmm2
    vpaddw xmm8, xmm8, xmm9
    vpmaddubsw xmm2, xmm11, [rsi+64*\j+48]
    vpmaddubsw xmm11, xmm11, [r11+64*\j+48]
    vpaddw xmm10, xmm10, xmm2       # even words: sub-block 2j, odd words: sub-block 2j + 1
    vpaddw xmm8, xmm8, xmm11
    .if \j
    vpmaddwd xmm10, xmm10, [rsp+KM_SCL+16*\j]
    vpmaddwd xmm8, xmm8, [rsp+KM_SCL+16*\j]
    vpaddd xmm6, xmm6, xmm10
    vpaddd xmm7, xmm7, xmm8
    .else
    vpmaddwd xmm6, xmm10, [rsp+KM_SCL]
    vpmaddwd xmm7, xmm8, [rsp+KM_SCL]
    .endif
.endm
.macro KM45_MIN acc, scl, slot      # rdx = bs, rax = d of an activation: \acc = its accumulator less
    vmovdqu xmm3, [rsp+KM_V1]       # the min term, \scl = its scale for the sums
    vpmaddwd xmm3, xmm3, [rdx]      # the mins times the sums of the activation per 32
    vcvtdq2ps xmm3, xmm3
    vbroadcastss \scl, dword ptr [rax+rbx*4]    # the scale of the activation for this block
    vmulps xmm2, \scl, [rsp+KM_D4+16]
    vmulps \scl, \scl, [rsp+KM_D4]
    vmulps xmm3, xmm3, xmm2
    vmovups \acc, [\slot]
    vsubps \acc, \acc, xmm3
.endm
.macro KM45_TAIL2                   # the sums of the two activations before, to their accumulators
    vcvtdq2ps xmm4, xmm4
    vmulps xmm4, xmm4, xmm12
    vaddps xmm0, xmm0, xmm4
    vmovups [r15-32], xmm0
    vcvtdq2ps xmm5, xmm5
    vmulps xmm5, xmm5, xmm13
    vaddps xmm1, xmm1, xmm5
    vmovups [r15-16], xmm1
.endm
.macro KM45_FIRST2                  # no step before the first
    vxorps xmm0, xmm0, xmm0
    vxorps xmm1, xmm1, xmm1
    vpxor xmm4, xmm4, xmm4
    vpxor xmm5, xmm5, xmm5
    vxorps xmm12, xmm12, xmm12
    vxorps xmm13, xmm13, xmm13
.endm
.macro KM45_PAIR2                   # r9 = two pairs, r15 = their accumulators
    mov rsi, [r9+8]
    add rsi, r8
    mov r11, [r9+40]
    add r11, r8
    KM45_PIECE2 0
    KM45_PIECE2 1
    KM45_TAIL2                      # of the step before
    mov rdx, [r9+24]
    add rdx, r10
    mov rax, [r9+16]
    KM45_MIN xmm0, xmm12, r15
    mov rdx, [r9+56]
    add rdx, r10
    mov rax, [r9+48]
    KM45_MIN xmm1, xmm13, r15+16
    KM45_PIECE2 2
    KM45_PIECE2 3
    vmovdqa xmm4, xmm6
    vmovdqa xmm5, xmm7
    add r9, 64
    add r15, 32
.endm
.macro KM45_LAST                    # one activation: r9 = its pair, r15 = its accumulator
    mov rsi, [r9+8]
    add rsi, r8
    mov rdx, [r9+24]
    add rdx, r10
    mov rax, [r9+16]
    KM45_MIN xmm0, xmm12, r15
    KM45_PIECE 0
    KM45_PIECE 1
    KM45_PIECE 2
    KM45_PIECE 3
    vcvtdq2ps xmm6, xmm6
    vmulps xmm6, xmm6, xmm12
    vaddps xmm0, xmm0, xmm6
    vmovups [r15], xmm0
.endm
.macro KM45_PAIRS                   # all activations of the segment against the unpacked block
    KM_PAIRS_BEGIN
    KM45_FIRST2
    cmp rcx, 2
    jb 5f
3:  KM45_PAIR2
    sub rcx, 2
    cmp rcx, 2
    jae 3b
5:  KM45_TAIL2                      # of the last step
    test rcx, rcx
    jz 6f
    KM45_LAST
6:
.endm

kern_q4k_m:
    cmp r11,2
    je .Lpair4
    cmp r11,3
    je .Lshare4_3
    cmp r11,4
    je .Lshare4_4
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
    KM45_PAIRS
    add r14, 144
    inc rbx
    cmp rbx, [rsp+KM_NBLK]
    jb 2b
    KM_ROW_END
    cmp r12, r13
    jb 1b
    add rsp, KM_FRAME
    ret
.skip 294, 0xcc

kern_q5k_m:
    cmp r11,2
    je .Lpair5
    cmp r11,3
    je .Lshare5_3
    cmp r11,4
    je .Lshare5_4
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
    KM45_PAIRS
    add r14, 176
    inc rbx
    cmp rbx, [rsp+KM_NBLK]
    jb 2b
    KM_ROW_END
    cmp r12, r13
    jb 1b
    add rsp, KM_FRAME
    ret
.skip 294, 0xcc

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

.macro KM6_PIECE1 j                 # 32 weights of two sub-blocks, one activation: to xmm6
    vmovdqu xmm10, [rsp+KM_TMP+32*\j]
    vmovdqu xmm11, [rsp+KM_TMP+32*\j+16]
    vpmaddubsw xmm10, xmm10, [rsi+32*\j]
    vpmaddubsw xmm11, xmm11, [rsi+32*\j+16]
    vpaddw xmm10, xmm10, xmm11      # even words: sub-block 2j, odd words: sub-block 2j + 1
    vpmaddwd xmm10, xmm10, [rsp+KM_SCL+16*\j]
    vpaddd xmm6, xmm6, xmm10
.endm
.macro KM6_PIECE2 j                 # the same for two activations (values at rsi and r11): to xmm6, xmm7
    vmovdqu xmm8, [rsp+KM_TMP+32*\j]
    vmovdqu xmm9, [rsp+KM_TMP+32*\j+16]
    vpmaddubsw xmm10, xmm8, [rsi+32*\j]
    vpmaddubsw xmm8, xmm8, [r11+32*\j]
    vpmaddubsw xmm11, xmm9, [rsi+32*\j+16]
    vpmaddubsw xmm9, xmm9, [r11+32*\j+16]
    vpaddw xmm10, xmm10, xmm11      # even words: sub-block 2j, odd words: sub-block 2j + 1
    vpaddw xmm8, xmm8, xmm9
    vpmaddwd xmm10, xmm10, [rsp+KM_SCL+16*\j]
    vpmaddwd xmm8, xmm8, [rsp+KM_SCL+16*\j]
    vpaddd xmm6, xmm6, xmm10
    vpaddd xmm7, xmm7, xmm8
.endm
.macro KM6_OFFSET sum               # rdx = bs of an activation: \sum = its offset term,
    vmovdqu \sum, [rsp+KM_V1]       # sum(-32 * scale_j * bsum_j)
    vmovdqu xmm2, [rsp+KM_V2]
    vpmaddwd \sum, \sum, [rdx]
    vpmaddwd xmm2, xmm2, [rdx+16]
    vpaddd \sum, \sum, xmm2
.endm
.macro KM6_TAIL2                    # as KM45_TAIL2: xmm4, xmm5 = the sums, xmm12, xmm13 = the scales of
    vcvtdq2ps xmm4, xmm4            # the two activations before; before the first step of a block
    vmulps xmm4, xmm4, xmm12        # they add 0 to the 0 below the accumulators
    vaddps xmm4, xmm4, [r15-32]
    vmovups [r15-32], xmm4
    vcvtdq2ps xmm5, xmm5
    vmulps xmm5, xmm5, xmm13
    vaddps xmm5, xmm5, [r15-16]
    vmovups [r15-16], xmm5
.endm
.macro KM6_PAIR2                    # r9 = two pairs, r15 = their accumulators
    mov rsi, [r9+8]
    add rsi, r8
    mov r11, [r9+40]
    add r11, r8
    mov rdx, [r9+24]
    add rdx, r10
    KM6_OFFSET xmm6
    mov rdx, [r9+56]
    add rdx, r10
    KM6_OFFSET xmm7
    .irp j, 0, 1, 2, 3
    KM6_PIECE2 \j
    .endr
    KM6_TAIL2                       # of the step before
    mov rax, [r9+16]
    vbroadcastss xmm12, dword ptr [rax+rbx*4]
    vmulps xmm12, xmm12, [rsp+KM_D4]
    mov rax, [r9+48]
    vbroadcastss xmm13, dword ptr [rax+rbx*4]
    vmulps xmm13, xmm13, [rsp+KM_D4]
    .irp j, 4, 5, 6, 7
    KM6_PIECE2 \j
    .endr
    vmovdqa xmm4, xmm6
    vmovdqa xmm5, xmm7
    add r9, 64
    add r15, 32
.endm
.macro KM6_LAST                     # one activation: r9 = its pair, r15 = its accumulator
    mov rsi, [r9+8]
    add rsi, r8
    mov rdx, [r9+24]
    add rdx, r10
    KM6_OFFSET xmm6
    .irp j, 0, 1, 2, 3, 4, 5, 6, 7
    KM6_PIECE1 \j
    .endr
    mov rax, [r9+16]
    vbroadcastss xmm12, dword ptr [rax+rbx*4]
    vmulps xmm12, xmm12, [rsp+KM_D4]
    vcvtdq2ps xmm6, xmm6
    vmulps xmm6, xmm6, xmm12
    vaddps xmm6, xmm6, [r15]
    vmovups [r15], xmm6
.endm
kern_q6k_m:
    KM_ENTER
    vmovdqa xmm14, [rip+k_03]
    vxorps xmm0, xmm0, xmm0
    vmovups [rsp+KM_ACC-32], xmm0
    vmovups [rsp+KM_ACC-16], xmm0
1:  KM_ROW_BEGIN
2:  prefetcht0 [r14+PF_K]
    prefetcht0 [r14+PF_K+64]
    prefetcht0 [r14+PF_K+128]
    prefetcht0 [r14+PF_K+192]
    vpmovsxbw xmm1, qword ptr [r14+192]     # scales 0..7
    vpmovsxbw xmm2, qword ptr [r14+200]     # scales 8..15
    vpxor xmm4, xmm4, xmm4          # for the offset term: -32 times the scales
    vpsllw xmm3, xmm1, 5
    vpsubw xmm3, xmm4, xmm3
    vmovdqu [rsp+KM_V1], xmm3
    vpsllw xmm3, xmm2, 5
    vpsubw xmm3, xmm4, xmm3
    vmovdqu [rsp+KM_V2], xmm3
    .irp j, 0, 1, 2, 3
    vpshufb xmm3, xmm1, [rip+k_bw2+16*\j]
    vmovdqu [rsp+KM_SCL+16*\j], xmm3
    vpshufb xmm3, xmm2, [rip+k_bw2+16*\j]
    vmovdqu [rsp+KM_SCL+64+16*\j], xmm3
    .endr
    movzx eax, word ptr [r14+208]
    vmovd xmm5, eax
    vcvtph2ps xmm5, xmm5
    vshufps xmm5, xmm5, xmm5, 0
    vmovups [rsp+KM_D4], xmm5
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
    vpxor xmm4, xmm4, xmm4          # no step before the first
    vpxor xmm5, xmm5, xmm5
    vxorps xmm12, xmm12, xmm12
    vxorps xmm13, xmm13, xmm13
    cmp rcx, 2
    jb 5f
3:  KM6_PAIR2
    sub rcx, 2
    cmp rcx, 2
    jae 3b
5:  KM6_TAIL2                       # of the last step
    test rcx, rcx
    jz 6f
    KM6_LAST
6:
    add r14, 210
    inc rbx
    cmp rbx, [rsp+KM_NBLK]
    jb 2b
    KM_ROW_END
    cmp r12, r13
    jb 1b
    add rsp, KM_FRAME
    ret
.skip 278, 0xcc

# kern_q8r for rows that are in a cache (the passes of a batch after the first over a
# chunk).  A step of kern_q8r is as long as the results of its last multiply take to
# reach the float sum of the row (D68), so here the float part of a step is computed after
# the fourth block of the next step, where nothing waits for it, and nothing is prefetched.
# The sums and their order are those of kern_q8r: the same results bit for bit.  Before
# the first step of a row the float part adds 0 * 0.  mv_rows comes to .Lq8c_pick for the
# passes of a Q8R segment after the first: with Q8C_MAX bytes of rows or fewer in the call
# they go four activations at a time through kern_q8r_c4 (.Lq8c_four), three via kern_q8r_w,
# two via kern_q8r_c2 and one via this kernel. Larger segments re-enter the
# multi-activation dispatch so that each pass streams weights for up to four tokens.
.macro Q8C_BLK j, x
    vmovdqu xmm1, [r8+32*\j]
    vpsignb xmm1, xmm1, [r11+32*\j]
    vpabsb xmm2, [r11+32*\j]
    vpmaddubsw xmm2, xmm2, xmm1
    vpmaddwd xmm2, xmm2, xmm7
    vmovdqu xmm1, [r8+32*\j+16]
    vpsignb xmm1, xmm1, [r11+32*\j+16]
    vpabsb xmm3, [r11+32*\j+16]
    vpmaddubsw xmm3, xmm3, xmm1
    vpmaddwd xmm3, xmm3, xmm7
    vpaddd \x, xmm2, xmm3
.endm
.macro Q8C_TAIL
    vinsertf128 ymm4, ymm4, xmm5, 1
    vcvtdq2ps ymm4, ymm4
    vmulps ymm4, ymm4, ymm6
    vaddps ymm0, ymm0, ymm4
.endm
.Lmv_again:
    mov rax, [rip+mv_kern_m]
    jmp .Lmv_63
.Lq8c_pick:
    jmp .Lq8c_four
    .skip 23, 0x90
3:
.Lq8c_one:
    mov rcx, [rsp+72]               # as the loop of mv_rows for one activation a pass
    mov rax, [rcx]
    mov [rsp+96], rax
    mov rax, [rcx+8]
    mov [rsp+104], rax
    mov rax, [rcx+16]
    mov [rsp+112], rax
    mov rax, [rcx+24]
    mov [rsp+120], rax
    lea rbp, [rsp+80]
    mov r12, [rsp+48]
    call kern_q8r_c
    mov rax, [rip+mv_post]
    test rax, rax
    jz 5f
    lea rbp, [rsp+80]
    mov rsi, [rsp+48]
    mov rdx, r13
    mov [rsp+56], r13
    mov rcx, [rsp+72]
    call rax
    mov r13, [rsp+56]
5:  add qword ptr [rsp+72], 32
    dec qword ptr [rsp+64]
    jnz 3b
    jmp .Lmv_4
kern_q8r_c:
    mov r14, [rip+mv_rb]
    imul r14, r12
    add r14, [rbp+SEG_W]
    mov r15, [rbp+SEG_Y]
    mov rbx, [rip+mv_nin]
    shr rbx, 5
    vmovdqa xmm7, [rip+q_ones]
1:  mov r8, [rbp+SEG_Q]
    mov r9, [rbp+SEG_D]
    mov r10, r14
    lea r11, [r14+rbx*2]
    mov rcx, rbx
    shr rcx, 3
    vxorps ymm0, ymm0, ymm0
    vxorps ymm6, ymm6, ymm6
    vpxor xmm4, xmm4, xmm4
    vpxor xmm5, xmm5, xmm5
2:  Q8C_BLK 0, xmm8
    Q8C_BLK 1, xmm9
    Q8C_BLK 2, xmm10
    Q8C_BLK 3, xmm11
    Q8C_TAIL                        # of the step before
    vcvtph2ps ymm6, xmmword ptr [r10]
    vmulps ymm6, ymm6, [r9]         # weight scale * activation scale, eight blocks
    Q8C_BLK 4, xmm12
    Q8C_BLK 5, xmm13
    Q8C_BLK 6, xmm14
    Q8C_BLK 7, xmm15
    vpaddd xmm8, xmm8, xmm9
    vpaddd xmm10, xmm10, xmm11
    vpaddd xmm4, xmm8, xmm10        # sums of blocks 0..3
    vpaddd xmm12, xmm12, xmm13
    vpaddd xmm14, xmm14, xmm15
    vpaddd xmm5, xmm12, xmm14       # sums of blocks 4..7
    add r10, 16
    add r9, 32
    add r8, 256
    add r11, 256
    dec rcx
    jnz 2b
    Q8C_TAIL                        # of the last step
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
.skip 268, 0xcc

# ---- The private form of the K blocks ----
# Two sub-blocks whose products meet in one vector (Q4_K, Q5_K: sub-blocks 2k and 2k+1 of
# 32 weights; Q6_K: 2g and 2g+1 of 16) are stored with their weights interleaved: the
# words (pairs of bytes) of every vector hold weights of the first and of the second
# sub-block in turn, and the activation comes in the same order (act_q8kp).  vpmaddubsw
# then leaves the sums of the first sub-block in the even words and of the second in the
# odd words, the vectors of both can be added as words, and one vpmaddwd multiplies them by
# the two scales: a multiply fewer for every two sub-blocks.  Word m of a vector still
# holds elements 4m .. 4m+3 of its 16, as in the stored order, so each of the four sums
# of a block is the same integer and the results are the same bit for bit.  The sums of
# words stay below 2^15: 8 * 31 * 127 (Q5_K), 4 * 63 * 127 (Q6_K).
.macro K_WEAVE a, b, e, o           # e = the even words of a and b in turn, o = their odd words
    vpshufb \e, \a, [rip+k_wea]
    vpshufb xmm12, \b, [rip+k_web]
    vpor \e, \e, xmm12
    vpshufb \o, \a, [rip+k_woa]
    vpshufb xmm12, \b, [rip+k_wob]
    vpor \o, \o, xmm12
.endm

.macro K6_PACK x, lo, hb             # unpacked vectors x, x+32, x+64, x+96 -> 32 bytes of ql at lo, 16 of qh at hb
    vmovdqu xmm0, [rsp+KM_TMP+\x]
    vmovdqu xmm1, [rsp+KM_TMP+\x+32]
    vmovdqu xmm2, [rsp+KM_TMP+\x+64]
    vmovdqu xmm3, [rsp+KM_TMP+\x+96]
    vpand xmm4, xmm0, xmm15
    vpand xmm5, xmm2, xmm15
    vpsllw xmm5, xmm5, 4
    vpor xmm4, xmm4, xmm5
    vmovdqu [rdi+\lo], xmm4
    vpand xmm4, xmm1, xmm15
    vpand xmm5, xmm3, xmm15
    vpsllw xmm5, xmm5, 4
    vpor xmm4, xmm4, xmm5
    vmovdqu [rdi+\lo+32], xmm4
    vpsrlw xmm0, xmm0, 4
    vpand xmm0, xmm0, xmm14
    vpsrlw xmm1, xmm1, 4
    vpand xmm1, xmm1, xmm14
    vpsllw xmm1, xmm1, 2
    vpor xmm0, xmm0, xmm1
    vpsrlw xmm2, xmm2, 4
    vpand xmm2, xmm2, xmm14
    vpsllw xmm2, xmm2, 4
    vpor xmm0, xmm0, xmm2
    vpsrlw xmm3, xmm3, 4
    vpand xmm3, xmm3, xmm14
    vpsllw xmm3, xmm3, 6
    vpor xmm0, xmm0, xmm3
    vmovdqu [rdi+\hb], xmm0
.endm

# Blocks of a K tensor to their private form (model_localize).  rsi = source, rdi =
# destination, rcx = blocks (not 0), eax = GT_Q4KP, GT_Q5KP or GT_Q6KP.
# Clobbers rax, rcx, rsi, rdi, xmm0-xmm15.
k_perm:
    vmovdqa xmm15, [rip+k_0f]
    cmp eax, GT_Q5KP
    je 5f
    ja 6f
4:  vmovdqu xmm0, [rsi]             # d, dmin, scales and mins
    vmovdqu [rdi], xmm0
    .irp k, 0, 1, 2, 3
    vmovdqu xmm8, [rsi+16+32*\k]
    vmovdqu xmm9, [rsi+32+32*\k]
    vpand xmm0, xmm8, xmm15         # sub-block 2k: weights 0..15
    vpand xmm1, xmm9, xmm15         # 16..31
    vpsrlw xmm8, xmm8, 4
    vpand xmm2, xmm8, xmm15         # sub-block 2k+1: weights 0..15
    vpsrlw xmm9, xmm9, 4
    vpand xmm3, xmm9, xmm15         # 16..31
    K_WEAVE xmm0, xmm2, xmm4, xmm5
    K_WEAVE xmm1, xmm3, xmm6, xmm7
    vpsllw xmm6, xmm6, 4
    vpor xmm4, xmm4, xmm6
    vpsllw xmm7, xmm7, 4
    vpor xmm5, xmm5, xmm7
    vmovdqu [rdi+16+32*\k], xmm4
    vmovdqu [rdi+32+32*\k], xmm5
    .endr
    add rsi, 144
    add rdi, 144
    dec rcx
    jnz 4b
    ret
5:  vmovdqu xmm0, [rsi]
    vmovdqu [rdi], xmm0
    vmovdqu xmm13, [rsi+16]         # fifth bits of weights 0..15 of every sub-block
    vmovdqu xmm14, [rsi+32]         # and of 16..31
    vpxor xmm10, xmm10, xmm10       # those of the private form
    vpxor xmm11, xmm11, xmm11
    .irp k, 0, 1, 2, 3
    vmovdqu xmm8, [rsi+48+32*\k]
    vmovdqu xmm9, [rsi+64+32*\k]
    vpand xmm0, xmm8, xmm15
    vpand xmm1, xmm9, xmm15
    vpsrlw xmm8, xmm8, 4
    vpand xmm2, xmm8, xmm15
    vpsrlw xmm9, xmm9, 4
    vpand xmm3, xmm9, xmm15
    vmovdqa xmm7, [rip+k_bit+32*\k]
    vpand xmm12, xmm13, xmm7
    vpcmpeqb xmm12, xmm12, xmm7
    vpand xmm12, xmm12, [rip+k_10]
    vpor xmm0, xmm0, xmm12
    vpand xmm12, xmm14, xmm7
    vpcmpeqb xmm12, xmm12, xmm7
    vpand xmm12, xmm12, [rip+k_10]
    vpor xmm1, xmm1, xmm12
    vmovdqa xmm7, [rip+k_bit+32*\k+16]
    vpand xmm12, xmm13, xmm7
    vpcmpeqb xmm12, xmm12, xmm7
    vpand xmm12, xmm12, [rip+k_10]
    vpor xmm2, xmm2, xmm12
    vpand xmm12, xmm14, xmm7
    vpcmpeqb xmm12, xmm12, xmm7
    vpand xmm12, xmm12, [rip+k_10]
    vpor xmm3, xmm3, xmm12
    K_WEAVE xmm0, xmm2, xmm4, xmm5
    K_WEAVE xmm1, xmm3, xmm6, xmm7
    vpand xmm8, xmm4, xmm15
    vpand xmm9, xmm6, xmm15
    vpsllw xmm9, xmm9, 4
    vpor xmm8, xmm8, xmm9
    vmovdqu [rdi+48+32*\k], xmm8
    vpand xmm8, xmm5, xmm15
    vpand xmm9, xmm7, xmm15
    vpsllw xmm9, xmm9, 4
    vpor xmm8, xmm8, xmm9
    vmovdqu [rdi+64+32*\k], xmm8
    vpsrlw xmm4, xmm4, 4
    vpand xmm4, xmm4, [rip+k_01]
    vpsllw xmm4, xmm4, 2*\k
    vpor xmm10, xmm10, xmm4
    vpsrlw xmm5, xmm5, 4
    vpand xmm5, xmm5, [rip+k_01]
    vpsllw xmm5, xmm5, 2*\k
    vpor xmm11, xmm11, xmm5
    vpsrlw xmm6, xmm6, 4
    vpand xmm6, xmm6, [rip+k_01]
    vpsllw xmm6, xmm6, 2*\k+1
    vpor xmm10, xmm10, xmm6
    vpsrlw xmm7, xmm7, 4
    vpand xmm7, xmm7, [rip+k_01]
    vpsllw xmm7, xmm7, 2*\k+1
    vpor xmm11, xmm11, xmm7
    .endr
    vmovdqu [rdi+16], xmm10
    vmovdqu [rdi+32], xmm11
    add rsi, 176
    add rdi, 176
    dec rcx
    jnz 5b
    ret
6:  sub rsp, 256                    # the 256 weights of a block, as kern_q6k_m unpacks them
    vmovdqa xmm14, [rip+k_03]
7:  .irp h, 0, 1
    vmovdqu xmm3, [rsi+128+32*\h]
    vmovdqu xmm4, [rsi+144+32*\h]
    vmovdqu xmm8, [rsi+64*\h]
    vmovdqu xmm9, [rsi+64*\h+16]
    KM6_PIECE xmm8, 0, xmm3, 0, 128*\h
    KM6_PIECE xmm9, 0, xmm4, 0, 128*\h+16
    KM6_PIECE xmm8, 4, xmm3, 4, 128*\h+64
    KM6_PIECE xmm9, 4, xmm4, 4, 128*\h+80
    vmovdqu xmm8, [rsi+64*\h+32]
    vmovdqu xmm9, [rsi+64*\h+48]
    KM6_PIECE xmm8, 0, xmm3, 2, 128*\h+32
    KM6_PIECE xmm9, 0, xmm4, 2, 128*\h+48
    KM6_PIECE xmm8, 4, xmm3, 6, 128*\h+96
    KM6_PIECE xmm9, 4, xmm4, 6, 128*\h+112
    .endr
    .irp g, 0, 1, 2, 3, 4, 5, 6, 7  # sub-blocks 2g and 2g+1
    vmovdqu xmm0, [rsp+KM_TMP+32*\g]
    vmovdqu xmm1, [rsp+KM_TMP+32*\g+16]
    K_WEAVE xmm0, xmm1, xmm4, xmm5
    vmovdqu [rsp+KM_TMP+32*\g], xmm4
    vmovdqu [rsp+KM_TMP+32*\g+16], xmm5
    .endr
    K6_PACK 0, 0, 128               # the vectors that share bytes of the stored block
    K6_PACK 16, 16, 144
    K6_PACK 128, 64, 160
    K6_PACK 144, 80, 176
    vmovdqu xmm0, [rsi+192]         # scales, d
    vmovdqu [rdi+192], xmm0
    movzx eax, word ptr [rsi+208]
    mov [rdi+208], ax
    add rsi, 210
    add rdi, 210
    dec rcx
    jnz 7b
    add rsp, 256
    ret

# act_q8k for the private K blocks: the values in the order of their weights, and for
# Q4_K and Q5_K the sums of every 32 values where act_q8k leaves those of every 16.  Same
# arguments (rsi = x, rcx = n, rdi = q, rdx = scales, r8 = sums); clobbers what act_q8k
# clobbers.
.macro AK_WEAVE a, b, off
    vpshufb xmm4, \a, [rip+k_wea]
    vpshufb xmm5, \b, [rip+k_web]
    vpor xmm4, xmm4, xmm5
    vmovdqu [rdi+\off], xmm4
    vpshufb xmm4, \a, [rip+k_woa]
    vpshufb xmm5, \b, [rip+k_wob]
    vpor xmm4, xmm4, xmm5
    vmovdqu [rdi+\off+16], xmm4
.endm
act_q8kp:
    push rdi
    push rcx
    push r8
    call act_q8k
    pop r8
    pop rcx
    pop rdi
    cmp qword ptr [rip+mv_type], GT_Q6KP
    je 2f
    mov rax, rcx
    shr rax, 8
0:  vmovdqu xmm0, [r8]              # Q4_K, Q5_K: the sums per 32 in place of the first 8 per 16
    vphaddw xmm0, xmm0, [r8+16]
    vmovdqu [r8], xmm0
    add r8, 32
    dec rax
    jnz 0b
    shr rcx, 6
1:  vmovdqu xmm0, [rdi]
    vmovdqu xmm1, [rdi+16]
    vmovdqu xmm2, [rdi+32]
    vmovdqu xmm3, [rdi+48]
    AK_WEAVE xmm0, xmm2, 0
    AK_WEAVE xmm1, xmm3, 32
    add rdi, 64
    dec rcx
    jnz 1b
    ret
2:  shr rcx, 5
3:  vmovdqu xmm0, [rdi]
    vmovdqu xmm1, [rdi+16]
    AK_WEAVE xmm0, xmm1, 0
    add rdi, 32
    dec rcx
    jnz 3b
    ret
# kern_q8r_c for two activations a pass (the passes of a batch over a chunk in the cache,
# after the first).  The absolute values of 16 weights are taken once for both, and the
# sums of four blocks are kept running for each, so a step has fewer instructions for an
# activation, and the step of kern_q8r_c is bound by their number (D72).  The sums of an
# activation and their order are those of kern_q8r, so the results are the same bit for bit.
# rbp = view (SEG_W is read), r12 = first row, r13 = end row, r10 = two pairs (32 bytes
# each: y, q, d, bs).  May clobber every register except rbp, r13 and rsp.
.macro Q8C2_TAIL                    # the float part: ymm11, ymm12 = the sums of a step for the
    vcvtdq2ps ymm11, ymm11          # two activations, ymm13, ymm14 = their scales
    vmulps ymm11, ymm11, ymm13
    vaddps ymm0, ymm0, ymm11
    vcvtdq2ps ymm12, ymm12
    vmulps ymm12, ymm12, ymm14
    vaddps ymm1, ymm1, ymm12
.endm
    .skip 16, 0xcc
.Lq8c_two:                          # from .Lq8c_four: the activations it left, fewer than four
3:  cmp qword ptr [rsp+64], 3
    je .Lmv_again                  # single three-token pass instead of 2 + 1
    cmp qword ptr [rsp+64], 2
    jb .Lq8c_one                    # (one is left: there is at least one)
    lea rbp, [rsp+80]
    mov r12, [rsp+48]
    mov r10, [rsp+72]
    call kern_q8r_c2
    mov qword ptr [rsp+136], 2      # the post-op for each of the two
6:  mov rax, [rip+mv_post]
    test rax, rax
    jz 5f
    mov rcx, [rsp+72]
    mov rdx, [rcx]
    mov [rsp+96], rdx
    mov rdx, [rcx+8]
    mov [rsp+104], rdx
    mov rdx, [rcx+16]
    mov [rsp+112], rdx
    mov rdx, [rcx+24]
    mov [rsp+120], rdx
    lea rbp, [rsp+80]
    mov rsi, [rsp+48]
    mov rdx, r13
    mov [rsp+56], r13
    mov rcx, [rsp+72]
    call rax
    mov r13, [rsp+56]
5:  add qword ptr [rsp+72], 32
    dec qword ptr [rsp+64]
    dec qword ptr [rsp+136]
    jnz 6b
    cmp qword ptr [rsp+64], 0
    jne 3b
    jmp .Lmv_4
kern_q8r_c2:
    mov rax, r10
    mov r14, [rip+mv_rb]
    imul r14, r12
    add r14, [rbp+SEG_W]
    mov r15, [rax]                  # the results of the first activation
    mov rsi, [rax+32]               # and of the second
    mov rdx, [rax+40]
    sub rdx, [rax+8]                # from the q of the first to the q of the second
    mov rbx, [rip+mv_nin]
    shr rbx, 5
    vmovdqa xmm7, [rip+q_ones]
1:  mov r8, [rax+8]
    mov r9, [rax+16]
    mov rdi, [rax+48]
    mov r10, r14
    lea r11, [r14+rbx*2]
    mov rcx, rbx
    shr rcx, 3
    vxorps ymm0, ymm0, ymm0
    vxorps ymm1, ymm1, ymm1
    vxorps ymm11, ymm11, ymm11      # no step before the first: 0 * 0 is added
    vxorps ymm12, ymm12, ymm12
    vxorps ymm13, ymm13, ymm13
    vxorps ymm14, ymm14, ymm14
2:
    vpabsb xmm2, [r11+0]
    vmovdqu xmm3, [r8+0]
    vpsignb xmm3, xmm3, [r11+0]
    vpmaddubsw xmm3, xmm2, xmm3
    vpmaddwd xmm4, xmm3, xmm7
    vmovdqu xmm3, [r8+rdx+0]
    vpsignb xmm3, xmm3, [r11+0]
    vpmaddubsw xmm3, xmm2, xmm3
    vpmaddwd xmm8, xmm3, xmm7
    vpabsb xmm2, [r11+16]
    vmovdqu xmm3, [r8+16]
    vpsignb xmm3, xmm3, [r11+16]
    vpmaddubsw xmm3, xmm2, xmm3
    vpmaddwd xmm3, xmm3, xmm7
    vpaddd xmm4, xmm4, xmm3
    vmovdqu xmm3, [r8+rdx+16]
    vpsignb xmm3, xmm3, [r11+16]
    vpmaddubsw xmm3, xmm2, xmm3
    vpmaddwd xmm3, xmm3, xmm7
    vpaddd xmm8, xmm8, xmm3
    vpabsb xmm2, [r11+32]
    vmovdqu xmm3, [r8+32]
    vpsignb xmm3, xmm3, [r11+32]
    vpmaddubsw xmm3, xmm2, xmm3
    vpmaddwd xmm3, xmm3, xmm7
    vpaddd xmm4, xmm4, xmm3
    vmovdqu xmm3, [r8+rdx+32]
    vpsignb xmm3, xmm3, [r11+32]
    vpmaddubsw xmm3, xmm2, xmm3
    vpmaddwd xmm3, xmm3, xmm7
    vpaddd xmm8, xmm8, xmm3
    vpabsb xmm2, [r11+48]
    vmovdqu xmm3, [r8+48]
    vpsignb xmm3, xmm3, [r11+48]
    vpmaddubsw xmm3, xmm2, xmm3
    vpmaddwd xmm3, xmm3, xmm7
    vpaddd xmm4, xmm4, xmm3
    vmovdqu xmm3, [r8+rdx+48]
    vpsignb xmm3, xmm3, [r11+48]
    vpmaddubsw xmm3, xmm2, xmm3
    vpmaddwd xmm3, xmm3, xmm7
    vpaddd xmm8, xmm8, xmm3
    vpabsb xmm2, [r11+64]
    vmovdqu xmm3, [r8+64]
    vpsignb xmm3, xmm3, [r11+64]
    vpmaddubsw xmm3, xmm2, xmm3
    vpmaddwd xmm3, xmm3, xmm7
    vpaddd xmm4, xmm4, xmm3
    vmovdqu xmm3, [r8+rdx+64]
    vpsignb xmm3, xmm3, [r11+64]
    vpmaddubsw xmm3, xmm2, xmm3
    vpmaddwd xmm3, xmm3, xmm7
    vpaddd xmm8, xmm8, xmm3
    vpabsb xmm2, [r11+80]
    vmovdqu xmm3, [r8+80]
    vpsignb xmm3, xmm3, [r11+80]
    vpmaddubsw xmm3, xmm2, xmm3
    vpmaddwd xmm3, xmm3, xmm7
    vpaddd xmm4, xmm4, xmm3
    vmovdqu xmm3, [r8+rdx+80]
    vpsignb xmm3, xmm3, [r11+80]
    vpmaddubsw xmm3, xmm2, xmm3
    vpmaddwd xmm3, xmm3, xmm7
    vpaddd xmm8, xmm8, xmm3
    vpabsb xmm2, [r11+96]
    vmovdqu xmm3, [r8+96]
    vpsignb xmm3, xmm3, [r11+96]
    vpmaddubsw xmm3, xmm2, xmm3
    vpmaddwd xmm3, xmm3, xmm7
    vpaddd xmm4, xmm4, xmm3
    vmovdqu xmm3, [r8+rdx+96]
    vpsignb xmm3, xmm3, [r11+96]
    vpmaddubsw xmm3, xmm2, xmm3
    vpmaddwd xmm3, xmm3, xmm7
    vpaddd xmm8, xmm8, xmm3
    vpabsb xmm2, [r11+112]
    vmovdqu xmm3, [r8+112]
    vpsignb xmm3, xmm3, [r11+112]
    vpmaddubsw xmm3, xmm2, xmm3
    vpmaddwd xmm3, xmm3, xmm7
    vpaddd xmm4, xmm4, xmm3
    vmovdqu xmm3, [r8+rdx+112]
    vpsignb xmm3, xmm3, [r11+112]
    vpmaddubsw xmm3, xmm2, xmm3
    vpmaddwd xmm3, xmm3, xmm7
    vpaddd xmm8, xmm8, xmm3
    Q8C2_TAIL                       # of the step before
    vpabsb xmm2, [r11+128]
    vmovdqu xmm3, [r8+128]
    vpsignb xmm3, xmm3, [r11+128]
    vpmaddubsw xmm3, xmm2, xmm3
    vpmaddwd xmm5, xmm3, xmm7
    vmovdqu xmm3, [r8+rdx+128]
    vpsignb xmm3, xmm3, [r11+128]
    vpmaddubsw xmm3, xmm2, xmm3
    vpmaddwd xmm9, xmm3, xmm7
    vpabsb xmm2, [r11+144]
    vmovdqu xmm3, [r8+144]
    vpsignb xmm3, xmm3, [r11+144]
    vpmaddubsw xmm3, xmm2, xmm3
    vpmaddwd xmm3, xmm3, xmm7
    vpaddd xmm5, xmm5, xmm3
    vmovdqu xmm3, [r8+rdx+144]
    vpsignb xmm3, xmm3, [r11+144]
    vpmaddubsw xmm3, xmm2, xmm3
    vpmaddwd xmm3, xmm3, xmm7
    vpaddd xmm9, xmm9, xmm3
    vpabsb xmm2, [r11+160]
    vmovdqu xmm3, [r8+160]
    vpsignb xmm3, xmm3, [r11+160]
    vpmaddubsw xmm3, xmm2, xmm3
    vpmaddwd xmm3, xmm3, xmm7
    vpaddd xmm5, xmm5, xmm3
    vmovdqu xmm3, [r8+rdx+160]
    vpsignb xmm3, xmm3, [r11+160]
    vpmaddubsw xmm3, xmm2, xmm3
    vpmaddwd xmm3, xmm3, xmm7
    vpaddd xmm9, xmm9, xmm3
    vpabsb xmm2, [r11+176]
    vmovdqu xmm3, [r8+176]
    vpsignb xmm3, xmm3, [r11+176]
    vpmaddubsw xmm3, xmm2, xmm3
    vpmaddwd xmm3, xmm3, xmm7
    vpaddd xmm5, xmm5, xmm3
    vmovdqu xmm3, [r8+rdx+176]
    vpsignb xmm3, xmm3, [r11+176]
    vpmaddubsw xmm3, xmm2, xmm3
    vpmaddwd xmm3, xmm3, xmm7
    vpaddd xmm9, xmm9, xmm3
    vpabsb xmm2, [r11+192]
    vmovdqu xmm3, [r8+192]
    vpsignb xmm3, xmm3, [r11+192]
    vpmaddubsw xmm3, xmm2, xmm3
    vpmaddwd xmm3, xmm3, xmm7
    vpaddd xmm5, xmm5, xmm3
    vmovdqu xmm3, [r8+rdx+192]
    vpsignb xmm3, xmm3, [r11+192]
    vpmaddubsw xmm3, xmm2, xmm3
    vpmaddwd xmm3, xmm3, xmm7
    vpaddd xmm9, xmm9, xmm3
    vpabsb xmm2, [r11+208]
    vmovdqu xmm3, [r8+208]
    vpsignb xmm3, xmm3, [r11+208]
    vpmaddubsw xmm3, xmm2, xmm3
    vpmaddwd xmm3, xmm3, xmm7
    vpaddd xmm5, xmm5, xmm3
    vmovdqu xmm3, [r8+rdx+208]
    vpsignb xmm3, xmm3, [r11+208]
    vpmaddubsw xmm3, xmm2, xmm3
    vpmaddwd xmm3, xmm3, xmm7
    vpaddd xmm9, xmm9, xmm3
    vpabsb xmm2, [r11+224]
    vmovdqu xmm3, [r8+224]
    vpsignb xmm3, xmm3, [r11+224]
    vpmaddubsw xmm3, xmm2, xmm3
    vpmaddwd xmm3, xmm3, xmm7
    vpaddd xmm5, xmm5, xmm3
    vmovdqu xmm3, [r8+rdx+224]
    vpsignb xmm3, xmm3, [r11+224]
    vpmaddubsw xmm3, xmm2, xmm3
    vpmaddwd xmm3, xmm3, xmm7
    vpaddd xmm9, xmm9, xmm3
    vpabsb xmm2, [r11+240]
    vmovdqu xmm3, [r8+240]
    vpsignb xmm3, xmm3, [r11+240]
    vpmaddubsw xmm3, xmm2, xmm3
    vpmaddwd xmm3, xmm3, xmm7
    vpaddd xmm5, xmm5, xmm3
    vmovdqu xmm3, [r8+rdx+240]
    vpsignb xmm3, xmm3, [r11+240]
    vpmaddubsw xmm3, xmm2, xmm3
    vpmaddwd xmm3, xmm3, xmm7
    vpaddd xmm9, xmm9, xmm3
    vcvtph2ps ymm6, xmmword ptr [r10]
    vmulps ymm13, ymm6, [r9]        # weight scale * activation scale, eight blocks
    vmulps ymm14, ymm6, [rdi]
    vinsertf128 ymm11, ymm4, xmm5, 1
    vinsertf128 ymm12, ymm8, xmm9, 1
    add r10, 16
    add r9, 32
    add rdi, 32
    add r8, 256
    add r11, 256
    dec rcx
    jnz 2b
    Q8C2_TAIL                       # of the last step
    vextractf128 xmm2, ymm0, 1
    vaddps xmm0, xmm0, xmm2
    vhaddps xmm0, xmm0, xmm0
    vhaddps xmm0, xmm0, xmm0
    vmovss [r15+r12*4], xmm0
    vextractf128 xmm2, ymm1, 1
    vaddps xmm1, xmm1, xmm2
    vhaddps xmm1, xmm1, xmm1
    vhaddps xmm1, xmm1, xmm1
    vmovss [rsi+r12*4], xmm1
    add r14, [rip+mv_rb]
    inc r12
    cmp r12, r13
    jb 1b
    ret
# Rearranged Q8_0 rows for a segment with several activations.  kern_q8r run once per
# activation reads the rows of a thread's part once from memory and then again from
# whatever cache still holds them, and that second reading is not hidden behind the wait
# for memory.  Here every step of eight blocks is done for all activations while its 256
# weights are in the first-level cache.  The absolute values of 16 weights are taken once
# for all of them (a step follows the number of its instructions, D72), and the sums of
# four blocks are kept running for each activation; the sums of an activation, its float
# operations and their order are those of kern_q8r, so the results are the same bit for bit.
# rbp = view (SEG_W is read), r12 = first row, r13 = end row, r10 = the pairs of the
# segment (32 bytes each: y, q, d, bs), r11 = their number (2 .. Q8M_G; Q8M_G is at most
# 4).  May clobber every register except rbp, r13 and rsp.
.if Q8M_G > 4
.error "kern_q8r_w takes at most four activations"
.endif
.equ Q8M_ACC, 0                     # one float vector of 8 per activation
.equ Q8M_NP, 128
.equ Q8M_NSTEP, 136                 # steps of a row times 32 (the bytes of activation scales a step)
.equ Q8M_NB2, 144                   # bytes of the scales of a row
.equ Q8M_Y, 152                     # where the results of the activations go
.equ Q8M_FRAME, 184
.macro Q8W_ACT q, off, g, first     # an activation (its values at q) against 16 weights with their
    vmovdqu xmm3, [\q+\off]         # absolute values in xmm2; g = its sums of four blocks
    vpsignb xmm3, xmm3, xmm4
    vpmaddubsw xmm3, xmm2, xmm3
    .if \first
    vpmaddwd \g, xmm3, xmm7
    .else
    vpmaddwd xmm3, xmm3, xmm7
    vpaddd \g, \g, xmm3
    .endif
.endm
.macro Q8W_HALF off, first, np, g0, g1, g2, g3   # the values of the activations at r8, rsi, rdx,
    vmovdqu xmm4, [r11+\off]       # share signed weights across activations
    vpabsb xmm2, xmm4                      # rcx + 8 * rdi
    Q8W_ACT r8+rdi*8, \off, \g0, \first
    Q8W_ACT rsi+rdi*8, \off, \g1, \first
    .if \np > 2
    Q8W_ACT rdx+rdi*8, \off, \g2, \first
    .endif
    .if \np > 3
    Q8W_ACT rcx+rdi*8, \off, \g3, \first
    .endif
.endm
.macro Q8W_TAIL a, d, lo, hi        # the float part of activation a (its scales at d): its sums of
    vmulps ymm1, ymm5, [\d+rdi]     # blocks 0..3 and 4..7; weight scale * activation scale
    vinsertf128 ymm0, \lo, \hi, 1
    vcvtdq2ps ymm0, ymm0
    vmulps ymm0, ymm0, ymm1
    vmovups ymm1, [rsp+Q8M_ACC+32*\a]
    vaddps ymm1, ymm1, ymm0
    vmovups [rsp+Q8M_ACC+32*\a], ymm1
.endm
.macro Q8W_STEP np                  # a step of 256 weights with np activations
    vcvtph2ps ymm5, xmmword ptr [r10]
    prefetcht0 [r11+PF_D]           # the hardware stream stops at every 4 KiB page
    prefetcht0 [r11+PF_D+64]
    prefetcht0 [r11+PF_D+128]
    prefetcht0 [r11+PF_D+192]
    Q8W_HALF 0, 1, \np, xmm8, xmm10, xmm12, xmm14
    .irp off, 16, 32, 48, 64, 80, 96, 112
    Q8W_HALF \off, 0, \np, xmm8, xmm10, xmm12, xmm14
    .endr
    Q8W_HALF 128, 1, \np, xmm9, xmm11, xmm13, xmm15
    .irp off, 144, 160, 176, 192, 208, 224, 240
    Q8W_HALF \off, 0, \np, xmm9, xmm11, xmm13, xmm15
    .endr
    Q8W_TAIL 0, rax, ymm8, xmm9
    Q8W_TAIL 1, r9, ymm10, xmm11
    .if \np > 2
    Q8W_TAIL 2, r15, ymm12, xmm13
    .endif
    .if \np > 3
    Q8W_TAIL 3, rbx, ymm14, xmm15
    .endif
    add r10, 16
    add r11, 256
    add rdi, 32
    cmp rdi, [rsp+Q8M_NSTEP]
.endm
.macro Q8W_END a                    # the sum of the row for activation a to its result
    vmovups ymm0, [rsp+Q8M_ACC+32*\a]
    vextractf128 xmm1, ymm0, 1
    vaddps xmm0, xmm0, xmm1
    vhaddps xmm0, xmm0, xmm0
    vhaddps xmm0, xmm0, xmm0
    mov r10, [rsp+Q8M_Y+8*\a]
    vmovss [r10+r12*4], xmm0
.endm
kern_q8r_w:
    sub rsp, Q8M_FRAME
    mov [rsp+Q8M_NP], r11
    mov r14, [rip+mv_rb]
    imul r14, r12
    add r14, [rbp+SEG_W]
    mov rax, [rip+mv_nin]
    shr rax, 5                      # blocks of a row
    lea rcx, [rax*4]
    mov [rsp+Q8M_NSTEP], rcx
    add rax, rax
    mov [rsp+Q8M_NB2], rax
    vmovdqa xmm7, [rip+q_ones]
    mov r8, [r10+8]                 # activations 0 and 1: values, scales, results
    mov rsi, [r10+40]
    mov r9, [r10+48]
    mov rax, [r10]
    mov [rsp+Q8M_Y], rax
    mov rax, [r10+32]
    mov [rsp+Q8M_Y+8], rax
    cmp r11, 3
    jb 6f
    mov rdx, [r10+72]               # activation 2
    mov r15, [r10+80]
    mov rax, [r10+64]
    mov [rsp+Q8M_Y+16], rax
    je 6f
    mov rcx, [r10+104]              # activation 3
    mov rbx, [r10+112]
    mov rax, [r10+96]
    mov [rsp+Q8M_Y+24], rax
6:  mov rax, [r10+16]
1:  vxorps ymm0, ymm0, ymm0         # a row: clear the accumulators
    vmovups [rsp+Q8M_ACC], ymm0
    vmovups [rsp+Q8M_ACC+32], ymm0
    vmovups [rsp+Q8M_ACC+64], ymm0
    vmovups [rsp+Q8M_ACC+96], ymm0
    mov r10, r14                    # scales of the row
    mov r11, [rsp+Q8M_NB2]
    add r11, r14                    # its values
    xor edi, edi
    cmp qword ptr [rsp+Q8M_NP], 3
    jb 2f
    je 3f
4:  Q8W_STEP 4
    jb 4b
    jmp 5f
3:  Q8W_STEP 3
    jb 3b
    jmp 5f
2:  Q8W_STEP 2
    jb 2b
5:  Q8W_END 0                       # sums of the row to the results
    Q8W_END 1
    cmp qword ptr [rsp+Q8M_NP], 3
    jb 7f
    Q8W_END 2                       # (the flags stay: nothing here sets them)
    je 7f
    Q8W_END 3
7:  add r14, [rip+mv_rb]
    inc r12
    cmp r12, r13
    jb 1b
    add rsp, Q8M_FRAME
    ret
.skip 96, 0xcc

# Four activations a pass over cached rows: as kern_q8r_w, the absolute values of 16 weights
# are taken once for the four and the sums of four blocks are kept running for each, and a
# step has fewer instructions for an activation than that of kern_q8r_c2 (D72).  Nothing is
# prefetched; the values of an activation are addressed by the step, its scales through a
# register of their own, and its accumulator is the second operand of the addition (the
# other kernels add the product to it: the same sum, and the same bits unless both are
# NaN, when the NaN kept may differ).  The sums of an activation, its float operations and
# their order are those of kern_q8r, so the results are the same bit for bit.
# rbp = view (SEG_W is read), r12 = first row, r13 = end row, r10 = four pairs (32 bytes
# each: y, q, d, bs).  May clobber every register except rbp, r13 and rsp.
.equ Q8C4_ACC, 0                    # one float vector of 8 per activation
.equ Q8C4_Y, 128                    # where the results of the four go
.equ Q8C4_NB2, 160                  # bytes of the scales of a row
.equ Q8C4_NSTEP, 168                # steps of a row times 32 (the bytes of activation scales a step)
.equ Q8C4_RBP, 176
.equ Q8C4_RSP, 184
.equ Q8C4_FRAME, 192
.macro Q8C4_HALF off, first, g0, g1, g2, g3
    vmovdqu xmm4, [r11+\off]       # share signed weights across activations
    vpabsb xmm2, xmm4
    Q8W_ACT r8+rdi*8, \off, \g0, \first
    Q8W_ACT rsi+rdi*8, \off, \g1, \first
    Q8W_ACT rdx+rdi*8, \off, \g2, \first
    Q8W_ACT rcx+rdi*8, \off, \g3, \first
.endm
.macro Q8C4_TAIL a, d, lo, hi       # the float part of activation a: its sums of blocks 0..3 and 4..7
    vmulps ymm1, ymm5, [\d+rdi]     # weight scale * activation scale, eight blocks
    vinsertf128 ymm0, \lo, \hi, 1
    vcvtdq2ps ymm0, ymm0
    vmulps ymm0, ymm0, ymm1
    vaddps ymm0, ymm0, [rsp+Q8C4_ACC+32*\a]
    vmovups [rsp+Q8C4_ACC+32*\a], ymm0
.endm
.Lq8c_four:                         # mv_rows: the passes of a Q8R segment after the first
    mov rax, r13
    sub rax, [rsp+48]
    imul rax, [rip+mv_rb]
    cmp rax, Q8C_MAX
    ja .Lmv_again                    # reuse W kernel on large tails, up to four at once
3:  cmp qword ptr [rsp+64], 4
    jb .Lq8c_two                    # (fewer are left: there is at least one)
    lea rbp, [rsp+80]
    mov r12, [rsp+48]
    mov r10, [rsp+72]
    call kern_q8r_c4
    mov qword ptr [rsp+136], 4      # the post-op for each of the four
6:  mov rax, [rip+mv_post]
    test rax, rax
    jz 5f
    mov rcx, [rsp+72]
    mov rdx, [rcx]
    mov [rsp+96], rdx
    mov rdx, [rcx+8]
    mov [rsp+104], rdx
    mov rdx, [rcx+16]
    mov [rsp+112], rdx
    mov rdx, [rcx+24]
    mov [rsp+120], rdx
    lea rbp, [rsp+80]
    mov rsi, [rsp+48]
    mov rdx, r13
    mov [rsp+56], r13
    mov rcx, [rsp+72]
    call rax
    mov r13, [rsp+56]
5:  add qword ptr [rsp+72], 32
    dec qword ptr [rsp+64]
    dec qword ptr [rsp+136]
    jnz 6b
    cmp qword ptr [rsp+64], 0
    jne 3b
    jmp .Lmv_4
kern_q8r_c4:
    mov rax, rsp
    sub rsp, Q8C4_FRAME
    and rsp, -32                    # the accumulators in one cache line each
    mov [rsp+Q8C4_RSP], rax
    mov [rsp+Q8C4_RBP], rbp
    mov r14, [rip+mv_rb]
    imul r14, r12
    add r14, [rbp+SEG_W]
    mov rax, [rip+mv_nin]
    shr rax, 5                      # blocks of a row
    lea rcx, [rax*4]
    mov [rsp+Q8C4_NSTEP], rcx
    add rax, rax
    mov [rsp+Q8C4_NB2], rax
    vmovdqa xmm7, [rip+q_ones]
    .irp a, 0, 1, 2, 3
    mov rax, [r10+32*\a]
    mov [rsp+Q8C4_Y+8*\a], rax
    .endr
    mov r8, [r10+8]                 # the values of the activations
    mov rsi, [r10+40]
    mov rdx, [r10+72]
    mov rcx, [r10+104]
    mov rax, [r10+16]               # and their scales
    mov r9, [r10+48]
    mov r15, [r10+80]
    mov rbx, [r10+112]
1:  vxorps ymm0, ymm0, ymm0         # a row: clear the accumulators
    vmovups [rsp+Q8C4_ACC], ymm0
    vmovups [rsp+Q8C4_ACC+32], ymm0
    vmovups [rsp+Q8C4_ACC+64], ymm0
    vmovups [rsp+Q8C4_ACC+96], ymm0
    mov r10, r14                    # scales of the row
    mov r11, [rsp+Q8C4_NB2]
    add r11, r14                    # its values
    xor edi, edi
4:  vcvtph2ps ymm5, xmmword ptr [r10]
    Q8C4_HALF 0, 1, xmm8, xmm10, xmm12, xmm14
    .irp off, 16, 32, 48, 64, 80, 96, 112
    Q8C4_HALF \off, 0, xmm8, xmm10, xmm12, xmm14
    .endr
    Q8C4_HALF 128, 1, xmm9, xmm11, xmm13, xmm15
    .irp off, 144, 160, 176, 192, 208, 224, 240
    Q8C4_HALF \off, 0, xmm9, xmm11, xmm13, xmm15
    .endr
    Q8C4_TAIL 0, rax, ymm8, xmm9
    Q8C4_TAIL 1, r9, ymm10, xmm11
    Q8C4_TAIL 2, r15, ymm12, xmm13
    Q8C4_TAIL 3, rbx, ymm14, xmm15
    add r10, 16
    add r11, 256
    add rdi, 32
    cmp rdi, [rsp+Q8C4_NSTEP]
    jb 4b
    .irp a, 0, 1, 2, 3              # sums of the row to the results
    vmovups ymm0, [rsp+Q8C4_ACC+32*\a]
    vextractf128 xmm1, ymm0, 1
    vaddps xmm0, xmm0, xmm1
    vhaddps xmm0, xmm0, xmm0
    vhaddps xmm0, xmm0, xmm0
    mov rbp, [rsp+Q8C4_Y+8*\a]
    vmovss [rbp+r12*4], xmm0
    .endr
    add r14, [rip+mv_rb]
    inc r12
    cmp r12, r13
    jb 1b
    mov rbp, [rsp+Q8C4_RBP]
    mov rsp, [rsp+Q8C4_RSP]
    ret
.skip 180, 0xcc

.text
# Main Q6KP head. Unpack the high bits directly into bits 4..5.
# Keep four independent integer sums per weight block. The final
# three activations use the shared three-way tail, then pair or scalar for smaller counts.
# Each activation retains the original lane and block reduction order.
.globl kern_head_quad
.macro HP_PIECE lsrc, lsh, hsrc, hsh, xoff
    .if \lsh
    vpsrlw xmm10, \lsrc, 4
    vpand xmm10, xmm10, xmm15
    .else
    vpand xmm10, \lsrc, xmm15
    .endif
    .if \hsh < 4
    vpsllw xmm11, \hsrc, 4-\hsh
    vpand xmm11, xmm11, xmm14
    .elseif \hsh == 4
    vpand xmm11, \hsrc, xmm14
    .else
    vpsrlw xmm11, \hsrc, \hsh-4
    vpand xmm11, xmm11, xmm14
    .endif
    vpor xmm10, xmm10, xmm11
    vmovdqu [rsp+KM_TMP+\xoff], xmm10
.endm


.macro HP_INIT acc, off, reg
    mov \reg, [r9+8+\off]
    add \reg, r8
    mov rdx, [r9+24+\off]
    add rdx, r10
    vpmaddwd \acc, xmm12, [rdx]
    vpmaddwd xmm8, xmm13, [rdx+16]
    vpaddd \acc, \acc, xmm8
.endm
.macro HP_STEP acc, reg, j
    vpmaddubsw xmm8, xmm0, [\reg+32*\j]
    vpmaddubsw xmm9, xmm1, [\reg+32*\j+16]
    vpaddw xmm8, xmm8, xmm9
    vpmaddwd xmm8, xmm8, xmm2
    vpaddd \acc, \acc, xmm8
.endm
.macro HP_END acc, off
    mov rax, [r9+16+2*\off]
    vbroadcastss xmm8, dword ptr [rax+rbx*4]
    vmulps xmm8, xmm8, [rsp+KM_D4]
    vcvtdq2ps \acc, \acc
    vmulps \acc, \acc, xmm8
    vaddps \acc, \acc, [r15+\off]
    vmovups [r15+\off], \acc
.endm

.balign 64
kern_head_quad:
    KM_ENTER
    vmovdqa xmm14, [rip+k_03]
    vpsllw xmm14, xmm14, 4
    vxorps xmm0, xmm0, xmm0
    vmovups [rsp+KM_ACC-32], xmm0
    vmovups [rsp+KM_ACC-16], xmm0
1:  KM_ROW_BEGIN
2:  prefetcht0 [r14+PF_K]
    prefetcht0 [r14+PF_K+64]
    prefetcht0 [r14+PF_K+128]
    prefetcht0 [r14+PF_K+192]
    vpmovsxbw xmm1, qword ptr [r14+192]     # scales 0..7
    vpmovsxbw xmm2, qword ptr [r14+200]     # scales 8..15
    vpxor xmm4, xmm4, xmm4          # for the offset term: -32 times the scales
    vpsllw xmm3, xmm1, 5
    vpsubw xmm3, xmm4, xmm3
    vmovdqu [rsp+KM_V1], xmm3
    vpsllw xmm3, xmm2, 5
    vpsubw xmm3, xmm4, xmm3
    vmovdqu [rsp+KM_V2], xmm3
    .irp j, 0, 1, 2, 3
    vpshufb xmm3, xmm1, [rip+k_bw2+16*\j]
    vmovdqu [rsp+KM_SCL+16*\j], xmm3
    vpshufb xmm3, xmm2, [rip+k_bw2+16*\j]
    vmovdqu [rsp+KM_SCL+64+16*\j], xmm3
    .endr
    movzx eax, word ptr [r14+208]
    vmovd xmm5, eax
    vcvtph2ps xmm5, xmm5
    vshufps xmm5, xmm5, xmm5, 0
    vmovups [rsp+KM_D4], xmm5
    .irp h, 0, 1
    vmovdqu xmm3, [r14+128+32*\h]           # high bits for elements l = 0..15
    vmovdqu xmm4, [r14+144+32*\h]           # l = 16..31
    vmovdqu xmm8, [r14+64*\h]
    vmovdqu xmm9, [r14+64*\h+16]
    HP_PIECE xmm8, 0, xmm3, 0, 128*\h
    HP_PIECE xmm9, 0, xmm4, 0, 128*\h+16
    HP_PIECE xmm8, 4, xmm3, 4, 128*\h+64
    HP_PIECE xmm9, 4, xmm4, 4, 128*\h+80
    vmovdqu xmm8, [r14+64*\h+32]
    vmovdqu xmm9, [r14+64*\h+48]
    HP_PIECE xmm8, 0, xmm3, 2, 128*\h+32
    HP_PIECE xmm9, 0, xmm4, 2, 128*\h+48
    HP_PIECE xmm8, 4, xmm3, 6, 128*\h+96
    HP_PIECE xmm9, 4, xmm4, 6, 128*\h+112
    .endr
    KM_PAIRS_BEGIN
    # Specialize the common verification widths without splitting at four.
    cmp rcx,5
    jb .Lhp_small
    je .Lhp5
    cmp rcx,7
    jb .Lhp6
    je .Lhp7
    cmp rcx,8
    je .Lhp8
.Lhp_small:
    cmp rcx, 4
    jb 8f
    vmovdqu xmm12, [rsp+KM_V1]
    vmovdqu xmm13, [rsp+KM_V2]
7:  HP_INIT xmm4, 0, rsi
    HP_INIT xmm5, 32, r11
    HP_INIT xmm6, 64, rdi
    HP_INIT xmm7, 96, rax
    .irp j, 0,1,2,3,4,5,6,7
    vmovdqu xmm0, [rsp+KM_TMP+32*\j]
    vmovdqu xmm1, [rsp+KM_TMP+32*\j+16]
    vmovdqu xmm2, [rsp+KM_SCL+16*\j]
    HP_STEP xmm4, rsi, \j
    HP_STEP xmm5, r11, \j
    HP_STEP xmm6, rdi, \j
    HP_STEP xmm7, rax, \j
    .endr
    HP_END xmm4, 0
    HP_END xmm5, 16
    HP_END xmm6, 32
    HP_END xmm7, 48
    add r9, 128
    add r15, 64
    sub rcx, 4
    jz 6f
    cmp rcx, 4
    jae 7b
8:  cmp rcx, 3                      # reuse each unpacked row for a three-token tail
    jne .Lhp_pair
    vmovdqu xmm12, [rsp+KM_V1]
    vmovdqu xmm13, [rsp+KM_V2]
    HP_INIT xmm4, 0, rsi
    HP_INIT xmm5, 32, r11
    HP_INIT xmm6, 64, rdi
    .irp j, 0,1,2,3,4,5,6,7
    vmovdqu xmm0, [rsp+KM_TMP+32*\j]
    vmovdqu xmm1, [rsp+KM_TMP+32*\j+16]
    vmovdqu xmm2, [rsp+KM_SCL+16*\j]
    HP_STEP xmm4, rsi, \j
    HP_STEP xmm5, r11, \j
    HP_STEP xmm6, rdi, \j
    .endr
    HP_END xmm4, 0
    HP_END xmm5, 16
    HP_END xmm6, 32
    jmp 6f
.Lhp_pair:
    # Specialize one- and two-token tails after complete groups of four.
    vmovdqu xmm12,[rsp+KM_V1]
    vmovdqu xmm13,[rsp+KM_V2]
    HP_INIT xmm4,0,rsi
    cmp rcx,2
    jb .Lhp_one
    HP_INIT xmm5,32,r11
    .irp j,0,1,2,3,4,5,6,7
    vmovdqu xmm0,[rsp+KM_TMP+32*\j]
    vmovdqu xmm1,[rsp+KM_TMP+32*\j+16]
    vmovdqu xmm2,[rsp+KM_SCL+16*\j]
    HP_STEP xmm4,rsi,\j
    HP_STEP xmm5,r11,\j
    .endr
    HP_END xmm4,0
    HP_END xmm5,16
    jmp 6f
.Lhp_one:
    .irp j,0,1,2,3,4,5,6,7
    vmovdqu xmm0,[rsp+KM_TMP+32*\j]
    vmovdqu xmm1,[rsp+KM_TMP+32*\j+16]
    vmovdqu xmm2,[rsp+KM_SCL+16*\j]
    HP_STEP xmm4,rsi,\j
    .endr
    HP_END xmm4,0
.Lhp_finish:
6:
    add r14, 210
    inc rbx
    cmp rbx, [rsp+KM_NBLK]
    jb 2b
    KM_ROW_END
    cmp r12, r13
    jb 1b
    add rsp, KM_FRAME
    ret

.text
.balign 32

# Pair of activations of one expert. Each unpacked group goes straight
# to both dot products without the KM_TMP store and reload.
.macro PAIR_PART bits, w, hi, k, offset, part
    .if \bits == 5
    vmovdqa xmm3,[rip+k_bit+32*\k+16*(\part/2)]
    vpand xmm2,\hi,xmm3
    vpcmpeqb xmm2,xmm2,xmm3
    vpand xmm2,xmm2,[rip+k_10]
    vpor \w,\w,xmm2
    .endif
    .if \part == 0
    vpmaddubsw xmm4,\w,[rsi+\offset]
    vpmaddubsw xmm5,\w,[r11+\offset]
    .else
    vpmaddubsw xmm2,\w,[rsi+\offset]
    vpmaddubsw xmm3,\w,[r11+\offset]
    vpaddw xmm4,xmm4,xmm2
    vpaddw xmm5,xmm5,xmm3
    .endif
.endm
.irp bits,4,5
.balign 32
.Lpair\bits:
    KM_ENTER
1:  KM_ROW_BEGIN
2:  prefetcht0 [r14+PF_K]
    prefetcht0 [r14+PF_K+64]
    prefetcht0 [r14+PF_K+128]
    KM45_HEAD
    KM_PAIRS_BEGIN
    mov rsi,[r9+8]
    add rsi,r8
    mov r11,[r9+40]
    add r11,r8

    .if \bits == 5
    vmovdqu xmm13,[r14+16]
    vmovdqu xmm14,[r14+32]
    .endif
    .irp k,0,1,2,3
    vmovdqu xmm8,[r14+16+32*(\bits-4)+32*\k]
    vmovdqu xmm9,[r14+32+32*(\bits-4)+32*\k]
    vpand xmm10,xmm8,xmm15
    vpand xmm11,xmm9,xmm15
    vpsrlw xmm8,xmm8,4
    vpand xmm8,xmm8,xmm15
    vpsrlw xmm9,xmm9,4
    vpand xmm9,xmm9,xmm15
    PAIR_PART \bits,xmm10,xmm13,\k,64*\k,0
    PAIR_PART \bits,xmm11,xmm14,\k,64*\k+16,1
    PAIR_PART \bits,xmm8,xmm13,\k,64*\k+32,2
    PAIR_PART \bits,xmm9,xmm14,\k,64*\k+48,3
    .if \k
    vpmaddwd xmm4,xmm4,[rsp+KM_SCL+16*\k]
    vpmaddwd xmm5,xmm5,[rsp+KM_SCL+16*\k]
    vpaddd xmm6,xmm6,xmm4
    vpaddd xmm7,xmm7,xmm5
    .else
    vpmaddwd xmm6,xmm4,[rsp+KM_SCL]
    vpmaddwd xmm7,xmm5,[rsp+KM_SCL]
    .endif
    .endr
    mov rdx,[r9+24]
    add rdx,r10
    mov rax,[r9+16]
    KM45_MIN xmm0, xmm12, r15
    mov rdx,[r9+56]
    add rdx,r10
    mov rax,[r9+48]
    KM45_MIN xmm1, xmm13, r15+16
    vcvtdq2ps xmm6,xmm6
    vcvtdq2ps xmm7,xmm7
    vmulps xmm6,xmm6,xmm12
    vmulps xmm7,xmm7,xmm13
    vaddps xmm0,xmm0,xmm6
    vaddps xmm1,xmm1,xmm7
    vmovups [r15],xmm0
    vmovups [r15+16],xmm1
    add r14,144+32*(\bits-4)
    inc rbx
    cmp rbx,[rsp+KM_NBLK]
    jb 2b
    KM_ROW_END
    cmp r12,r13
    jb 1b
    add rsp,KM_FRAME
    ret
.endr

# Share unpacked values across three or four expert products. Use one unpack and
# one scale load for each 64-element group across all participating tokens.
.macro SHARE_DOT a, ptr, w, off, part
    .if \part == 0
    vpmaddubsw \a, \w, [\ptr+\off]
    .else
    vpmaddubsw xmm2, \w, [\ptr+\off]
    vpaddw \a, \a, xmm2
    .endif
.endm
.macro SHARE_PART bits, n, w, hi, k, off, part
    .if \bits == 5
    vmovdqa xmm3,[rip+k_bit+32*\k+16*(\part/2)]
    vpand xmm2,\hi,xmm3
    vpcmpeqb xmm2,xmm2,xmm3
    vpand xmm2,xmm2,[rip+k_10]
    vpor \w,\w,xmm2
    .endif
    SHARE_DOT xmm4,rsi,\w,\off,\part
    SHARE_DOT xmm5,r11,\w,\off,\part
    SHARE_DOT xmm6,rdi,\w,\off,\part
    .if \n == 4
    SHARE_DOT xmm7,rcx,\w,\off,\part
    .endif
.endm
.macro SHARE_SUM acc, temp, k
    vpmaddwd \temp,\temp,xmm3
    .if \k
    vpaddd \acc,\acc,\temp
    .else
    vmovdqa \acc,\temp
    .endif
.endm
.macro SHARE_END acc, i
    mov rdx,[r9+24+32*\i]
    add rdx,r10
    mov rax,[r9+16+32*\i]
    KM45_MIN xmm4,xmm5,r15+16*\i
    vcvtdq2ps \acc,\acc
    vmulps \acc,\acc,xmm5
    vaddps xmm4,xmm4,\acc
    vmovups [r15+16*\i],xmm4
.endm
.irp bits,4,5
.irp n,3,4
.balign 32
.Lshare\bits\()_\n:
    KM_ENTER
1:  KM_ROW_BEGIN
2:  prefetcht0 [r14+PF_K]
    prefetcht0 [r14+PF_K+64]
    prefetcht0 [r14+PF_K+128]
    KM45_HEAD
    KM_PAIRS_BEGIN
    mov rsi,[r9+8]
    add rsi,r8
    mov r11,[r9+40]
    add r11,r8
    mov rdi,[r9+72]
    add rdi,r8
    .if \n == 4
    mov rcx,[r9+104]
    add rcx,r8
    .endif
    .if \bits == 5
    vmovdqu xmm13,[r14+16]
    vmovdqu xmm14,[r14+32]
    .endif
    .irp k,0,1,2,3
    vmovdqu xmm8,[r14+16+32*(\bits-4)+32*\k]
    vmovdqu xmm9,[r14+32+32*(\bits-4)+32*\k]
    vpand xmm10,xmm8,xmm15
    vpand xmm11,xmm9,xmm15
    vpsrlw xmm8,xmm8,4
    vpand xmm8,xmm8,xmm15
    vpsrlw xmm9,xmm9,4
    vpand xmm9,xmm9,xmm15
    SHARE_PART \bits,\n,xmm10,xmm13,\k,64*\k,0
    SHARE_PART \bits,\n,xmm11,xmm14,\k,64*\k+16,1
    SHARE_PART \bits,\n,xmm8,xmm13,\k,64*\k+32,2
    SHARE_PART \bits,\n,xmm9,xmm14,\k,64*\k+48,3
    vmovdqu xmm3,[rsp+KM_SCL+16*\k]
    SHARE_SUM xmm0,xmm4,\k
    SHARE_SUM xmm1,xmm5,\k
    SHARE_SUM xmm12,xmm6,\k
    .if \n == 4
    .if \k
    vmovdqu xmm11,[rsp+KM_TMP]
    .endif
    SHARE_SUM xmm11,xmm7,\k
    vmovdqu [rsp+KM_TMP],xmm11
    .endif
    .endr
    SHARE_END xmm0,0
    SHARE_END xmm1,1
    SHARE_END xmm12,2
    .if \n == 4
    SHARE_END xmm11,3
    .endif
    add r14,144+32*(\bits-4)
    inc rbx
    cmp rbx,[rsp+KM_NBLK]
    jb 2b
    KM_ROW_END
    cmp r12,r13
    jb 1b
    add rsp,KM_FRAME
    ret
.endr
.endr

.section .rodata
.balign 4
fq_one: .float 1.0
.text
.globl rms_q8_4
# rms_norm4 whose scaling loop also quantizes: rdi, rdx(out) as rms_norm4; rsi = x, rcx = n (multiple of 32),
# r8 = g, xmm0 = eps; r12 = int8 out, r13 = scales, r14 = block sums (four vectors one after the other).
rms_q8_4:
    vmovaps xmm7, xmm0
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
    call 5f
    vmovapd ymm1, ymm10
    vmovapd ymm2, ymm11
    call 5f
    vmovapd ymm1, ymm12
    vmovapd ymm2, ymm13
    call 5f
    vmovapd ymm1, ymm14
    vmovapd ymm2, ymm15
    call 5f
    vzeroupper
    ret
5:  vaddpd ymm1, ymm1, ymm2
    vextractf128 xmm2, ymm1, 1
    vaddpd xmm1, xmm1, xmm2
    vhaddpd xmm1, xmm1, xmm1
    vcvtsi2sd xmm2, xmm2, rcx
    vdivsd xmm1, xmm1, xmm2
    vcvtsd2ss xmm1, xmm1, xmm1
    vaddss xmm1, xmm1, xmm7
    vsqrtss xmm1, xmm1, xmm1
    vmovss xmm0, [rip+fq_one]
    vdivss xmm0, xmm0, xmm1
    vshufps xmm1, xmm0, xmm0, 0
    vinsertf128 ymm8, ymm1, xmm1, 1
    mov rax, rcx
    shr rax, 5
    mov rdi, rax
6:  vmulps ymm0, ymm8, [rsi]
    vmulps ymm1, ymm8, [rsi+32]
    vmulps ymm2, ymm8, [rsi+64]
    vmulps ymm3, ymm8, [rsi+96]
    vmulps ymm0, ymm0, [r8]
    vmulps ymm1, ymm1, [r8+32]
    vmulps ymm2, ymm2, [r8+64]
    vmulps ymm3, ymm3, [r8+96]
    vmovups [rdx], ymm0
    vmovups [rdx+32], ymm1
    vmovups [rdx+64], ymm2
    vmovups [rdx+96], ymm3
    vandps ymm4, ymm0, [rip+q_abs]
    vandps ymm5, ymm1, [rip+q_abs]
    vmaxps ymm4, ymm4, ymm5
    vandps ymm5, ymm2, [rip+q_abs]
    vmaxps ymm4, ymm4, ymm5
    vandps ymm5, ymm3, [rip+q_abs]
    vmaxps ymm4, ymm4, ymm5
    vextractf128 xmm5, ymm4, 1
    vmaxps xmm4, xmm4, xmm5
    vmovhlps xmm5, xmm5, xmm4
    vmaxps xmm4, xmm4, xmm5
    vshufps xmm5, xmm4, xmm4, 1
    vmaxss xmm4, xmm4, xmm5         # max |x|
    vdivss xmm5, xmm4, [rip+q_127]
    vmovss [r13], xmm5              # d
    vxorps xmm6, xmm6, xmm6
    vucomiss xmm4, xmm6
    je 92f
    vmovss xmm6, [rip+q_127]
    vdivss xmm6, xmm6, xmm4
92: vshufps xmm6, xmm6, xmm6, 0
    vinsertf128 ymm6, ymm6, xmm6, 1
    vmulps ymm0, ymm0, ymm6
    vmulps ymm1, ymm1, ymm6
    vmulps ymm2, ymm2, ymm6
    vmulps ymm3, ymm3, ymm6
    vcvtps2dq ymm0, ymm0
    vcvtps2dq ymm1, ymm1
    vcvtps2dq ymm2, ymm2
    vcvtps2dq ymm3, ymm3
    vextractf128 xmm4, ymm0, 1
    vpackssdw xmm0, xmm0, xmm4
    vextractf128 xmm4, ymm1, 1
    vpackssdw xmm1, xmm1, xmm4
    vpacksswb xmm0, xmm0, xmm1
    vmovdqu [r12], xmm0
    vextractf128 xmm4, ymm2, 1
    vpackssdw xmm2, xmm2, xmm4
    vextractf128 xmm4, ymm3, 1
    vpackssdw xmm3, xmm3, xmm4
    vpacksswb xmm2, xmm2, xmm3
    vmovdqu [r12+16], xmm2
    vpxor xmm0, xmm0, [rip+k_80]    # sum of the 32 signed bytes through psadbw
    vpxor xmm2, xmm2, [rip+k_80]
    vpxor xmm1, xmm1, xmm1
    vpsadbw xmm0, xmm0, xmm1
    vpsadbw xmm2, xmm2, xmm1
    vpaddw xmm0, xmm0, xmm2
    vpshufd xmm1, xmm0, 0x4e
    vpaddw xmm0, xmm0, xmm1
    vpsubw xmm0, xmm0, [rip+k_bias]
    vpsubw xmm0, xmm0, [rip+k_bias]
    vpextrw [r14], xmm0, 0
    add rsi, 128
    add rdx, 128
    add r8, 128
    add r12, 32
    add r13, 4
    add r14, 2
    dec rdi
    jnz 6b
    ret


.text
.balign 32
.Lhp5:
    vmovdqu xmm12,[rsp+KM_V1]
    vmovdqu xmm13,[rsp+KM_V2]
    HP_INIT xmm4,0,rsi
    HP_INIT xmm5,32,r11
    HP_INIT xmm6,64,rdi
    HP_INIT xmm7,96,rax
    HP_INIT xmm3,128,rcx
    .irp j,0,1,2,3,4,5,6,7
    vmovdqu xmm0,[rsp+KM_TMP+32*\j]
    vmovdqu xmm1,[rsp+KM_TMP+32*\j+16]
    vmovdqu xmm2,[rsp+KM_SCL+16*\j]
    HP_STEP xmm4,rsi,\j
    HP_STEP xmm5,r11,\j
    HP_STEP xmm6,rdi,\j
    HP_STEP xmm7,rax,\j
    HP_STEP xmm3,rcx,\j
    .endr
    HP_END xmm4,0
    HP_END xmm5,16
    HP_END xmm6,32
    HP_END xmm7,48
    HP_END xmm3,64
    jmp .Lhp_finish

.text
.balign 32
.Lhp6:
    mov [rsp+KM_D4+32],rbp
    vmovdqu xmm12,[rsp+KM_V1]
    vmovdqu xmm13,[rsp+KM_V2]
    HP_INIT xmm4,0,rsi
    HP_INIT xmm5,32,r11
    HP_INIT xmm6,64,rdi
    HP_INIT xmm7,96,rax
    HP_INIT xmm3,128,rcx
    HP_INIT xmm10,160,rbp
    .irp j,0,1,2,3,4,5,6,7
    vmovdqu xmm0,[rsp+KM_TMP+32*\j]
    vmovdqu xmm1,[rsp+KM_TMP+32*\j+16]
    vmovdqu xmm2,[rsp+KM_SCL+16*\j]
    HP_STEP xmm4,rsi,\j
    HP_STEP xmm5,r11,\j
    HP_STEP xmm6,rdi,\j
    HP_STEP xmm7,rax,\j
    HP_STEP xmm3,rcx,\j
    HP_STEP xmm10,rbp,\j
    .endr
    HP_END xmm4,0
    HP_END xmm5,16
    HP_END xmm6,32
    HP_END xmm7,48
    HP_END xmm3,64
    HP_END xmm10,80
    mov rbp,[rsp+KM_D4+32]
    jmp .Lhp_finish

.text
.balign 32
.Lhp7:
    mov [rsp+KM_D4+32],rbp
    mov [rsp+KM_D4+40],r12
    vmovdqu xmm12,[rsp+KM_V1]
    vmovdqu xmm13,[rsp+KM_V2]
    HP_INIT xmm4,0,rsi
    HP_INIT xmm5,32,r11
    HP_INIT xmm6,64,rdi
    HP_INIT xmm7,96,rax
    HP_INIT xmm3,128,rcx
    HP_INIT xmm10,160,rbp
    HP_INIT xmm11,192,r12
    .irp j,0,1,2,3,4,5,6,7
    vmovdqu xmm0,[rsp+KM_TMP+32*\j]
    vmovdqu xmm1,[rsp+KM_TMP+32*\j+16]
    vmovdqu xmm2,[rsp+KM_SCL+16*\j]
    HP_STEP xmm4,rsi,\j
    HP_STEP xmm5,r11,\j
    HP_STEP xmm6,rdi,\j
    HP_STEP xmm7,rax,\j
    HP_STEP xmm3,rcx,\j
    HP_STEP xmm10,rbp,\j
    HP_STEP xmm11,r12,\j
    .endr
    HP_END xmm4,0
    HP_END xmm5,16
    HP_END xmm6,32
    HP_END xmm7,48
    HP_END xmm3,64
    HP_END xmm10,80
    HP_END xmm11,96
    mov rbp,[rsp+KM_D4+32]
    mov r12,[rsp+KM_D4+40]
    jmp .Lhp_finish

.text
.balign 32
.Lhp8:
    mov [rsp+KM_D4+32],rbp
    mov [rsp+KM_D4+40],r12
    mov [rsp+KM_D4+48],r13
    vmovdqu xmm12,[rsp+KM_V1]
    vmovdqu xmm13,[rsp+KM_V2]
    HP_INIT xmm4,0,rsi
    HP_INIT xmm5,32,r11
    HP_INIT xmm6,64,rdi
    HP_INIT xmm7,96,rax
    HP_INIT xmm3,128,rcx
    HP_INIT xmm10,160,rbp
    HP_INIT xmm11,192,r12
    HP_INIT xmm12,224,r13
    .irp j,0,1,2,3,4,5,6,7
    vmovdqu xmm0,[rsp+KM_TMP+32*\j]
    vmovdqu xmm1,[rsp+KM_TMP+32*\j+16]
    vmovdqu xmm2,[rsp+KM_SCL+16*\j]
    HP_STEP xmm4,rsi,\j
    HP_STEP xmm5,r11,\j
    HP_STEP xmm6,rdi,\j
    HP_STEP xmm7,rax,\j
    HP_STEP xmm3,rcx,\j
    HP_STEP xmm10,rbp,\j
    HP_STEP xmm11,r12,\j
    HP_STEP xmm12,r13,\j
    .endr
    HP_END xmm4,0
    HP_END xmm5,16
    HP_END xmm6,32
    HP_END xmm7,48
    HP_END xmm3,64
    HP_END xmm10,80
    HP_END xmm11,96
    HP_END xmm12,112
    mov rbp,[rsp+KM_D4+32]
    mov r12,[rsp+KM_D4+40]
    mov r13,[rsp+KM_D4+48]
    jmp .Lhp_finish
