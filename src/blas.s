# Vector kernels and the matrix-vector product on quantized tensors.
.include "defs.inc"

.bss
.balign 32
.lcomm slot_x, N_SLOT*8              # f32 vector of every activation slot
.globl prof, prof2
.data
.balign 8
mv_small:   .quad 1 << 18           # bytes: below this one chunk per thread
node_split: .quad 128               # of 256: rows of a matrix below mv_static that node 0 takes
mv_static:  .quad 4 << 20           # bytes: below this a fixed share per thread (pool_rows)
mv_big:     .quad 1 << 19          # bytes: from this on four chunks per thread (the last
                                    # chunks of the threads end apart; smaller ones cut that wait)
.bss
.lcomm prof2, 32*24
.lcomm prof, 16*8                   # section timer, see defs.inc
.equ WARM_JOBS, 4096
.equ WARM_E, 160                    # bytes per product: a word (0: nothing noted; bit 16 and
                                    # the value for warm_cnt), then four regions
.globl mv_jobno
.lcomm mv_jobno, 8                  # products since the start of the pass (set by the caller)
.globl t_split, mv_split, node_split, mv_static, seg_split
.lcomm t_split, MAX_TENSORS*8       # per tensor: rows of a matrix on node 0 (model_localize)
.lcomm mv_split, MAX_SEG*8           # per segment of the product: its rows on node 0
.lcomm warm_new, 8                  # regions of the list being built
.lcomm warm_tab, WARM_JOBS*WARM_E       # per product of a pass: start and bytes of its first
                                    # tensor on each node, as warm_p has them

.section .rodata
e_wide:     .asciz "q4asm: a matrix row is longer than 8192 elements\n"
e_seg:      .asciz "q4asm: too many segments in one product\n"
# per ggml type: elements per block, bytes per block (0 = type not supported)
.balign 4
blk_elems:  .long 1, 1, 0, 0, 0, 0, 0, 0, 32, 0, 0, 0, 256, 256, 256, 256, 256, 256, 0, 0, 32
            .long 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 32, 32, 32, 32
blk_bytes:  .long 4, 2, 0, 0, 0, 0, 0, 0, 34, 0, 0, 0, 144, 176, 210, 144, 176, 210, 0, 0, 18
            .long 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 34, 26, 22, 18

.equ PAD_FLG, 174
.text
.globl blk_elems, blk_bytes
.globl dot_f32, type_row_bytes, linear, linear_at, mv_begin, mv_act, mv_seg, mv_pair, mv_run, warm_begin, warm_add, warm_publish

# xmm0 = sum of a[i]*b[i].  rsi = a, rdx = b, rcx = n.  Clobbers rax, rcx, rdx, rsi, ymm1-ymm3.
dot_f32:
    vxorps xmm0, xmm0, xmm0
    vxorps xmm1, xmm1, xmm1
    mov rax, rcx
    shr rax, 4
    jz 2f
1:  vmovups ymm2, [rsi]
    vmulps ymm2, ymm2, [rdx]
    vaddps ymm0, ymm0, ymm2
    vmovups ymm3, [rsi+32]
    vmulps ymm3, ymm3, [rdx+32]
    vaddps ymm1, ymm1, ymm3
    add rsi, 64
    add rdx, 64
    dec rax
    jnz 1b
2:  vaddps ymm0, ymm0, ymm1
    vextractf128 xmm1, ymm0, 1
    vaddps xmm0, xmm0, xmm1
    vhaddps xmm0, xmm0, xmm0
    vhaddps xmm0, xmm0, xmm0
    and rcx, 15
    jz 4f
3:  vmovss xmm1, [rsi]
    vmulss xmm1, xmm1, [rdx]
    vaddss xmm0, xmm0, xmm1
    add rsi, 4
    add rdx, 4
    dec rcx
    jnz 3b
4:  vzeroupper
    ret

# edi = ggml type, rsi = elements in a row -> rax = bytes in a row.  Clobbers rcx, rdx.
type_row_bytes:
    lea rcx, [rip+blk_bytes]
    mov eax, [rcx+rdi*4]
    imul rax, rsi
    lea rcx, [rip+blk_elems]
    mov ecx, [rcx+rdi*4]
    xor edx, edx
    div rcx
    ret

# y = W x for a whole 2-D tensor.  rdi = tensor entry [n_in, n_out], rsi = x (n_in), rdx = y (n_out).
# Clobbers all caller-saved registers.
linear:
    xor ecx, ecx
    mov r8, [rdi+T_DIMS+8]
    # fall through
# y[r] = dot(row(first + r), x), r = 0 .. count-1.  Rows are counted across all higher
# dimensions, so expert e of a [n_in, n_out, n_expert] tensor starts at row e * n_out.
# rdi = tensor entry, rsi = x, rdx = y, rcx = first row, r8 = row count.
# Clobbers all caller-saved registers.
linear_at:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov r12, rdi
    mov r13, rsi
    mov r14, rdx
    mov rbx, r8
    mov r15, rcx
    PROF_ON P_MATVEC
    mov rdi, r12
    call mv_begin
    mov rsi, r13
    xor edi, edi
    call mv_act
    mov rdi, r12
    mov rsi, r15
    mov rdx, rbx
    call mv_seg
    xor edi, edi
    mov rsi, r14
    call mv_pair
    call mv_run
    PROF_OFF P_MATVEC
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

# Start a product over rows of tensors shaped and typed like this one: picks the kernel.
# rdi = tensor entry.  Clobbers rax, rcx, rdx, rsi.
mv_begin:
    mov qword ptr [rip+lora_any], 0
    mov qword ptr [rip+mv_nseg], 0
    mov qword ptr [rip+mv_post], 0
    mov qword ptr [rip+mv_npair], 0
    mov qword ptr [rip+mv_total], 0
    mov qword ptr [rip+mv_total+8], 0
    mov rsi, [rdi+T_DIMS]
    mov [rip+mv_nin], rsi
    mov eax, [rdi+T_TYPE]
    mov [rip+mv_type], rax
    lea rdx, [rip+kern_float]
    mov qword ptr [rip+mv_kern_m], 0
    test rsi, 255
    jnz 1f
    push r8
    push r9
    xor r8d, r8d                    # the kernel for several activations, where there is one
    lea rcx, [rip+kern_q4k]
    lea r9, [rip+kern_q4k_m]
    cmp eax, GT_Q4KP
    cmove rdx, rcx
    cmove r8, r9
    lea rcx, [rip+kern_q5k]
    lea r9, [rip+kern_q5k_m]
    cmp eax, GT_Q5KP
    cmove rdx, rcx
    cmove r8, r9
    lea rcx, [rip+kern_q6k]
    lea r9, [rip+kern_q6k_m]
    cmp eax, GT_Q6KP
    cmove rdx, rcx
    cmove r8, r9
    lea rcx, [rip+kern_q4k_f]       # laptop: rows that are read from the mapped file (the
    lea r9, [rip+kern_q4k_fm]       # expert stacks, which model_localize does not copy here)
    cmp eax, GT_Q4_K                # have the K forms of the file: the kernels of qdotf.s
    cmove rdx, rcx
    cmove r8, r9
    lea rcx, [rip+kern_q5k_f]
    lea r9, [rip+kern_q5k_fm]
    cmp eax, GT_Q5_K
    cmove rdx, rcx
    cmove r8, r9
    lea rcx, [rip+kern_q6k_f]
    lea r9, [rip+kern_q6k_fm]
    cmp eax, GT_Q6_K
    cmove rdx, rcx
    cmove r8, r9
    lea r9, [rip+kern_q8r_w]
    cmp eax, GT_Q8R
    cmove r8, r9
    lea r9, [rip+kern_float_m]
    cmp eax, GT_F32
    cmove r8, r9
    cmp eax, GT_F16
    cmove r8, r9
    cmp eax, GT_BF16
    cmove r8, r9
    cmp eax, GT_Q6KP
    jne .Lstore_multi
    cmp qword ptr [rip+prof_sec], P_HEAD
    jne .Lstore_multi
    lea r8, [rip+kern_head_quad]
.Lstore_multi:
    mov [rip+mv_kern_m], r8
    pop r9
    pop r8
    lea rcx, [rip+kern_q8r]
    cmp eax, GT_Q8R
    cmove rdx, rcx
    lea rcx, [rip+kern_n6]
    cmp eax, GT_N6
    cmove rdx, rcx
    lea rcx, [rip+kern_n5]
    cmp eax, GT_N5
    cmove rdx, rcx
    lea rcx, [rip+kern_n4]
    cmp eax, GT_N4
    cmove rdx, rcx
1:  test rsi, 31
    jnz 2f
    lea rcx, [rip+kern_q8]
    cmp eax, GT_Q8_0
    cmove rdx, rcx
2:  mov [rip+mv_kern], rdx
    cmp rsi, 8192
    ja 3f
    push rdi
    mov edi, eax
    call type_row_bytes
    mov [rip+mv_rb], rax
    pop rdi
    ret
3:  lea rsi, [rip+e_wide]
    jmp die

# act_q8 for the rows of GT_Q8R: the values in the order of those rows, four of each of
# four blocks in turn (value i of block k of a group at 16 * (i / 4) + 4 * k + i % 4).
# Registers as act_q8.
act_q8r:
    push rdi
    push rcx
    call act_q8
    pop rcx
    pop rdi
    shr rcx, 7
1:  vmovdqu xmm0, [rdi]             # the first halves of the four blocks, transposed
    vmovdqu xmm1, [rdi+32]
    vmovdqu xmm2, [rdi+64]
    vmovdqu xmm3, [rdi+96]
    vpunpckldq xmm4, xmm0, xmm1
    vpunpckhdq xmm0, xmm0, xmm1
    vpunpckldq xmm5, xmm2, xmm3
    vpunpckhdq xmm2, xmm2, xmm3
    vpunpcklqdq xmm1, xmm4, xmm5
    vpunpckhqdq xmm4, xmm4, xmm5
    vpunpcklqdq xmm3, xmm0, xmm2
    vpunpckhqdq xmm0, xmm0, xmm2
    vmovdqu [rdi], xmm1
    vmovdqu xmm1, [rdi+16]          # the second halves, before their places are written
    vmovdqu xmm2, [rdi+48]
    vmovdqu xmm5, [rdi+80]
    vmovdqu xmm6, [rdi+112]
    vmovdqu [rdi+16], xmm4
    vmovdqu [rdi+32], xmm3
    vmovdqu [rdi+48], xmm0
    vpunpckldq xmm0, xmm1, xmm2
    vpunpckhdq xmm1, xmm1, xmm2
    vpunpckldq xmm3, xmm5, xmm6
    vpunpckhdq xmm5, xmm5, xmm6
    vpunpcklqdq xmm2, xmm0, xmm3
    vpunpckhqdq xmm0, xmm0, xmm3
    vmovdqu [rdi+64], xmm2
    vmovdqu [rdi+80], xmm0
    vpunpcklqdq xmm2, xmm1, xmm5
    vpunpckhqdq xmm1, xmm1, xmm5
    vmovdqu [rdi+96], xmm2
    vmovdqu [rdi+112], xmm1
    add rdi, 128
    dec rcx
    jnz 1b
    ret
.skip 56, 0xcc                     # (the code after it stands 22 bytes on since D86, and was measured there)

# Prepare an activation for the kernel of the current product.
# rsi = x (f32, mv_nin elements), rdi = slot (0 .. 319).
# Clobbers rax, rcx, rdx, rsi, rdi, r8, ymm0-ymm6.
mv_act:
    lea rax, [rip+slot_x]
    mov [rax+rdi*8], rsi
    mov rcx, [rip+mv_nin]
    mov rax, [rip+mv_kern]
    lea rdx, [rip+kern_float]
    cmp rax, rdx
    je 2f
    mov rdx, rdi
    shl rdx, 10
    lea r8, [rip+act_bs]
    add r8, rdx
    lea rax, [rip+act_d]
    add rdx, rax
    shl rdi, 13
    lea rax, [rip+act_q]
    add rdi, rax
    mov rax, [rip+mv_kern]
    lea r9, [rip+kern_q8]
    cmp rax, r9
    je act_q8
    lea r9, [rip+kern_q8r]
    cmp rax, r9
    je act_q8r
    cmp qword ptr [rip+mv_type], GT_N6
    jae act_q8
    cmp qword ptr [rip+mv_type], GT_Q6_K
    jbe act_q8k                     # laptop: the K forms of the file (qdotf.s)
    jmp act_q8kp                    # (the kernels that are left read the private K forms)
2:  ret

# Open a segment of the current product: rows first .. first + count - 1 of a tensor.
# rdi = tensor entry, rsi = first row, rdx = row count.  Clobbers rax, rcx, rsi.
mv_seg:
    cmp qword ptr [rip+lora_count], 0
    je 1f
    push rdi
    push rsi
    push rdx
    call lora_segment
    pop rdx
    pop rsi
    pop rdi
1:  mov rax, [rip+mv_nseg]
    cmp rax, MAX_SEG
    jae 3f
    mov rcx, rax
    shl rcx, 5
    inc rax
    mov [rip+mv_nseg], rax
    lea rax, [rip+mv_segs]
    add rcx, rax
    imul rsi, [rip+mv_rb]
    add rsi, [rdi+T_DATA]
    mov [rcx], rsi
    mov [rcx+8], rdx
    mov qword ptr [rcx+16], 0
    mov rax, [rip+mv_npair]
    shl rax, 5
    lea rsi, [rip+mv_pairs]
    add rax, rsi
    mov [rcx+24], rax
    push rcx
    call seg_split
    pop rcx
    lea rsi, [rip+mv_segs]
    sub rcx, rsi
    shr rcx, 2
    lea rsi, [rip+mv_split]
    mov [rsi+rcx], rax
    add [rip+mv_total], rax
    neg rax
    add rax, rdx
    add [rip+mv_total+8], rax
    ret

# Rows of a segment that node 0 takes: for a whole matrix what model_localize placed there,
# else half.  rdi = tensor entry, rdx = rows of the segment -> rax.  Clobbers rcx.
seg_split:
    mov rax, rdx
    shr rax, 1
    cmp rdx, [rdi+T_DIMS+8]
    jne 1f
    mov rax, rdi
    lea rcx, [rip+tensors]
    sub rax, rcx
    shr rax, T_SHIFT
    lea rcx, [rip+t_split]
    mov rax, [rcx+rax*8]
1:  ret
3:  lea rsi, [rip+e_seg]
    jmp die

# Add an activation / result pair to the segment opened last:
# y[r] = row(first + r) . activation of the slot.  rdi = slot, rsi = y.
# Clobbers rax, rcx, rdx, r8.
mv_pair:
    mov rax, [rip+mv_npair]
    cmp rax, MAX_PAIR
    jae 3f
    mov rcx, rax
    shl rcx, 5
    inc rax
    mov [rip+mv_npair], rax
    lea rax, [rip+mv_pairs]
    add rcx, rax
    mov [rcx], rsi
    mov rax, rdi
    shl rax, 13
    lea rdx, [rip+act_q]
    add rax, rdx
    mov rdx, [rip+mv_kern]
    lea r8, [rip+kern_float]
    cmp rdx, r8
    jne 1f
    lea rdx, [rip+slot_x]
    mov rax, [rdx+rdi*8]
1:  mov [rcx+8], rax
    mov rax, rdi
    shl rax, 10
    lea rdx, [rip+act_d]
    add rdx, rax
    mov [rcx+16], rdx
    lea rdx, [rip+act_bs]
    add rdx, rax
    mov [rcx+24], rdx
    mov rax, [rip+mv_nseg]
    shl rax, 5
    lea rdx, [rip+mv_segs-32]
    inc qword ptr [rdx+rax+16]
    cmp qword ptr [rip+lora_count], 0
    je 2f
    push rsi
    push rdi
    lea rax, [rip+slot_x]
    mov rdi, [rax+rdi*8]
    mov rsi, [rip+mv_npair]
    dec rsi
    call lora_record
    pop rdi
    pop rsi
2:  ret
3:  lea rsi, [rip+e_seg]
    jmp die

# A list of regions for the idle threads (thread.s): warm_begin, then warm_add per region,
# then warm_publish.  warm_add: rdi = tensor entry, rsi = first row, rdx = rows; the rows
# are split between the nodes as mv_seg splits them.  They clobber rax, rcx, rdx, rsi, r8,
# r9; a region past the 16th is dropped.
warm_begin:
    mov qword ptr [rip+warm_new], 0
    ret
warm_add:
    mov r8, [rip+warm_new]
    cmp r8, 16
    jae 1f
    inc qword ptr [rip+warm_new]
    shl r8, 5
    lea rax, [rip+warm_list]
    add r8, rax
    mov r9, rdx                     # rows
    push rdi
    push rsi
    mov rsi, [rdi+T_DIMS]
    mov edi, [rdi+T_TYPE]
    call type_row_bytes             # rax = bytes per row
    pop rsi
    pop rdi
    imul rsi, rax
    add rsi, [rdi+T_DATA]
    mov [r8], rsi
    push rax
    mov rdx, r9
    call seg_split
    mov rcx, rax
    pop rax
    sub r9, rcx
    imul rcx, rax
    imul r9, rax
    mov [r8+16], rcx
    add rsi, rcx
    mov [r8+8], rsi
    mov [r8+24], r9
1:  ret
warm_publish:
    mov rax, [rip+warm_new]
    test rax, rax
    jz 1f
    mov [rip+warm_cnt], rax
    inc qword ptr [rip+warm_seq]
1:  ret

# Run the current product on all threads.  Clobbers all caller-saved registers.
# Also keeps cycles, bytes and calls per element type in prof2 (24 bytes per type).
mv_run:
    push rbx
    cmp qword ptr [rip+lora_any], 0
    je 4f
    call lora_prepare
4:
    mov rax, [rip+mv_jobno]         # The products of a pass come in the same order every
    inc qword ptr [rip+mv_jobno]    # pass.  Tell the idle threads what the next product
    cmp rax, WARM_JOBS-2            # read in the pass before (thread.s), and note what
    jae 5f                          # this one reads.
    imul rax, rax, WARM_E
    lea r9, [rip+warm_tab]
    add r9, rax
    mov r10, [r9+WARM_E]            # (nothing noted for the next one: a list set by the
    test r10, r10                   # caller stays)
    jz 6f
    vmovups ymm0, [r9+WARM_E+32]
    vmovups ymm1, [r9+WARM_E+64]
    vmovups ymm2, [r9+WARM_E+96]
    vmovups ymm3, [r9+WARM_E+128]
    vmovups [rip+warm_list], ymm0
    vmovups [rip+warm_list+32], ymm1
    vmovups [rip+warm_list+64], ymm2
    vmovups [rip+warm_list+96], ymm3
    vzeroupper
    movzx r10d, r10w
    mov [rip+warm_cnt], r10
    inc qword ptr [rip+warm_seq]
6:  mov qword ptr [r9], 0
    mov rcx, [rip+mv_nseg]          # (many segments: experts, chosen anew every pass)
    cmp rcx, 4
    ja 5f
    test rcx, rcx
    jz 5f
    mov r8, [rip+mv_rb]
    lea rsi, [rip+mv_segs]
    lea rdi, [r9+32]
    mov r10, rcx
    lea rbx, [rip+mv_split]
61: mov r11, [rsi+8]                # per segment: its part on node 0, on node 1
    mov rax, [rbx]
    add rbx, 8
    sub r11, rax
    imul rax, r8
    imul r11, r8
    mov rdx, [rsi]
    mov [rdi], rdx
    add rdx, rax
    mov [rdi+8], rdx
    mov [rdi+16], rax
    mov [rdi+24], r11
    add rsi, 32
    add rdi, 32
    dec r10
    jnz 61b
    mov rax, [rip+mv_total]
    add rax, [rip+mv_total+8]
    imul rax, r8
    mov edx, 0x10000                # chunks will be handed out: the first tensor, by chunks
    cmp qword ptr [rip+pool_n], 2
    jb 62f
    cmp rax, [rip+mv_static]
    jae 62f
    lea edx, [rcx+0x10100]          # fixed shares: every thread its share of the segments
62: mov [r9], rdx
5:
    mov rbx, [rip+mv_type]
    lea rax, [rbx-20]               # the lossy types 32 .. 34 are counted in the slots of the
    cmp rbx, 32                     # file's K types, 12 .. 14 (laptop: where the expert
    cmovae rbx, rax                 # stacks are counted too; the timers of -q then mix them)
    imul rbx, rbx, 24
    lea rax, [rip+prof2]
    add rbx, rax
    mov rax, [rip+mv_total]
    add rax, [rip+mv_total+8]
    imul rax, [rip+mv_rb]
    add [rbx+8], rax
    inc qword ptr [rbx+16]
    rdtsc
    shl rdx, 32
    or rax, rdx
    sub [rbx], rax
    mov rsi, [rip+mv_total]
    mov rdx, [rip+mv_total+8]
    lea rax, [rsi+rdx]
    mov rcx, [rip+pool_n]
    mov r8, rax                     # chunks per thread by the size of the job: small jobs
    imul r8, [rip+mv_rb]            # pay more for handing out chunks than they gain
    xor ecx, ecx                    # (a fixed share needs a thread on either node)
    cmp qword ptr [rip+pool_n], 2
    jb 7f
    mov r9, [rip+mv_nseg]           # a product of a prompt batch (16 activations a segment
    shl r9, 4                       # or more): one chunk a thread, whole.  The parts of a
                                    # fixed share are a few rows, and every part takes the
                                    # activations of the batch through the caches again;
                                    # the few of a round of drafts stay with the shares
    cmp [rip+mv_npair], r9
    jb 70f
    mov rcx, [rip+pool_n]
    jmp 2f
    .skip PAD_FLG, 0xcc             # keeps the code after it a multiple of 256 bytes from where it was measured
70: cmp r8, [rip+mv_static]
    jb 1f
7:  mov rcx, [rip+pool_n]
    cmp r8, [rip+mv_small]
    jb 2f
    shl rcx, 1
    cmp r8, [rip+mv_big]
    jb 2f
    shl rcx, 1
2:  push rdx
    xor edx, edx
    div rcx
    pop rdx
    lea rcx, [rax+1]                # about four chunks per thread
    mov rax, [rip+mv_npair]
    cmp rax, [rip+mv_nseg]
    je 1f
    push rdx                        # several activations per row: chunks that stay in L2
    mov eax, 98304
    xor edx, edx
    div qword ptr [rip+mv_rb]
    pop rdx
    inc rax
    cmp rcx, rax
    cmova rcx, rax
1:
    test rcx, rcx                   # chunks of a prompt batch (16 activations a segment or
    jz 11f                          # more): guided, see dyn_worker
    mov r9, [rip+mv_nseg]
    shl r9, 4
    cmp [rip+mv_npair], r9
    jb 11f
    bts rcx, 32
11:
    lea rdi, [rip+mv_rows]
    call pool_rows
    rdtsc
    shl rdx, 32
    or rax, rdx
    add [rbx], rax
    pop rbx
    ret
