# Vector kernels and the matrix-vector product on quantized tensors.  AArch64; follows
# src/blas.s, with its calls into the adapters (lora.s).  mv_begin picks the kernels the
# port has (Q8_0 rows, K-quant rows in the form of the file, float rows); what src/ does
# for its server between two products is left out: the list of
# what the idle threads fetch, the timers per element type, the choice of chunks by the
# size of the job (a row is the same whichever thread computes it).
.include "defs.inc"

.bss
.balign 32
.lcomm slot_x, N_SLOT*8              // f32 vector of every activation slot
.globl t_split, mv_split
.lcomm t_split, MAX_TENSORS*8       // per tensor: rows of a matrix on node 0 (model_localize)
.lcomm mv_split, MAX_SEG*8           // per segment of the product: its rows on node 0

.section .rodata
e_wide:     .asciz "q4asm: a matrix row is longer than 8192 elements\n"
e_seg:      .asciz "q4asm: too many segments in one product\n"
.balign 4
.globl blk_elems, blk_bytes
# Elements and bytes of a block, by ggml type.  As in src/blas.s but for the private types
# 15 .. 17 and 31 .. 34, which model_localize writes there and nothing writes here yet.
blk_elems:  .long 1, 1, 0, 0, 0, 0, 0, 0, 32, 0, 0, 0, 256, 256, 256, 0, 0, 0, 0, 0, 32
            .long 0, 0, 0, 0, 0, 0, 0, 0, 0, 1
blk_bytes:  .long 4, 2, 0, 0, 0, 0, 0, 0, 34, 0, 0, 0, 144, 176, 210, 0, 0, 0, 0, 0, 18
            .long 0, 0, 0, 0, 0, 0, 0, 0, 0, 2

.text
.globl dot_f32, type_row_bytes, linear, linear_at, mv_begin, mv_act, mv_seg, mv_pair, mv_run

# s0 = sum of a[i]*b[i].  rsi = a, rdx = b, rcx = n.  Clobbers rax, rcx, rdx, rsi, v1-v7.
# Sixteen products a step in two sums of eight, as src/ has them in ymm0 and ymm1 (here
# v0, v1 and v2, v3), added in its order at the end, then the rest one by one.
dot_f32:
    movi v0.4s, #0
    movi v1.4s, #0
    movi v2.4s, #0
    movi v3.4s, #0
    lsr rax, rcx, #4
    cbz rax, 2f
1:  ldp q4, q5, [rsi]
    ldp q6, q7, [rdx]
    fmul v4.4s, v4.4s, v6.4s
    fmul v5.4s, v5.4s, v7.4s
    fadd v0.4s, v0.4s, v4.4s
    fadd v1.4s, v1.4s, v5.4s
    ldp q4, q5, [rsi, #32]
    ldp q6, q7, [rdx, #32]
    fmul v4.4s, v4.4s, v6.4s
    fmul v5.4s, v5.4s, v7.4s
    fadd v2.4s, v2.4s, v4.4s
    fadd v3.4s, v3.4s, v5.4s
    add rsi, rsi, #64
    add rdx, rdx, #64
    subs rax, rax, #1
    b.ne 1b
2:  fadd v0.4s, v0.4s, v2.4s
    fadd v1.4s, v1.4s, v3.4s
    fadd v0.4s, v0.4s, v1.4s
    faddp v0.4s, v0.4s, v0.4s
    faddp s0, v0.2s
    ands rcx, rcx, #15
    b.eq 4f
3:  ldr s1, [rsi], #4
    ldr s2, [rdx], #4
    fmul s1, s1, s2
    fadd s0, s0, s1
    subs rcx, rcx, #1
    b.ne 3b
4:  ret

# edi = ggml type, rsi = elements in a row -> rax = bytes in a row.  Clobbers rcx, rdx.
type_row_bytes:
    LA rcx, blk_bytes
    ldr eax, [rcx, rdi, lsl #2]
    mul rax, rax, rsi
    LA rcx, blk_elems
    ldr ecx, [rcx, rdi, lsl #2]
    udiv rax, rax, rcx
    ret

# y = W x for a whole 2-D tensor.  rdi = tensor entry [n_in, n_out], rsi = x (n_in), rdx = y (n_out).
# Clobbers all caller-saved registers.
linear:
    mov rcx, #0
    ldr r8, [rdi, #T_DIMS+8]
    // fall through
# y[r] = dot(row(first + r), x), r = 0 .. count-1.  Rows are counted across all higher
# dimensions, so expert e of a [n_in, n_out, n_expert] tensor starts at row e * n_out.
# rdi = tensor entry, rsi = x, rdx = y, rcx = first row, r8 = row count.
# Clobbers all caller-saved registers.
linear_at:
    sub sp, sp, #48
    stp x30, rbx, [sp]
    stp r12, r13, [sp, #16]
    stp r14, r15, [sp, #32]
    mov r12, rdi
    mov r13, rsi
    mov r14, rdx
    mov rbx, r8
    mov r15, rcx
    mov rdi, r12
    bl mv_begin
    mov rsi, r13
    mov rdi, #0
    bl mv_act
    mov rdi, r12
    mov rsi, r15
    mov rdx, rbx
    bl mv_seg
    mov rdi, #0
    mov rsi, r14
    bl mv_pair
    bl mv_run
    ldp r14, r15, [sp, #32]
    ldp r12, r13, [sp, #16]
    ldp x30, rbx, [sp]
    add sp, sp, #48
    ret

# Start a product over rows of tensors shaped and typed like this one: picks the kernel.
# rdi = tensor entry.  Clobbers rax, rcx, rdx, rsi.
mv_begin:
    stp x30, rdi, [sp, #-16]!
    LA t0, lora_any
    str xzr, [t0]
    LA t0, mv_nseg
    str xzr, [t0]
    LA t0, mv_post
    str xzr, [t0]
    LA t0, mv_npair
    str xzr, [t0]
    LA t0, mv_total
    stp xzr, xzr, [t0]
    ldr rsi, [rdi, #T_DIMS]
    LA t0, mv_nin
    str rsi, [t0]
    ldr eax, [rdi, #T_TYPE]
    LA t0, mv_type
    str rax, [t0]
    LA rdx, kern_float
    mov t2, #0                      // the kernel for several activations, where there is one
    tst rsi, #255
    b.ne 1f
    LA rcx, kern_q4k_f              // rows of K-quant blocks are read in the form of the
    LA t1, kern_q4k_fm              // model file: the kernels of qdotf.s
    cmp eax, #GT_Q4_K
    csel rdx, rcx, rdx, eq
    csel t2, t1, t2, eq
    LA rcx, kern_q5k_f
    LA t1, kern_q5k_fm
    cmp eax, #GT_Q5_K
    csel rdx, rcx, rdx, eq
    csel t2, t1, t2, eq
    LA rcx, kern_q6k_f
    LA t1, kern_q6k_fm
    cmp eax, #GT_Q6_K
    csel rdx, rcx, rdx, eq
    csel t2, t1, t2, eq
    LA t1, kern_float_m
    cmp eax, #GT_F32
    csel t2, t1, t2, eq
    cmp eax, #GT_F16
    csel t2, t1, t2, eq
    cmp eax, #GT_BF16
    csel t2, t1, t2, eq
1:  tst rsi, #31
    b.ne 2f
    LA rcx, kern_q8
    cmp eax, #GT_Q8_0
    csel rdx, rcx, rdx, eq
2:  LA t0, mv_kern
    str rdx, [t0]
    LA t0, mv_kern_m
    str t2, [t0]
    cmp rsi, #8192
    b.hi 3f
    mov edi, eax
    bl type_row_bytes
    LA t0, mv_rb
    str rax, [t0]
    ldp x30, rdi, [sp], #16
    ret
3:  LA rsi, e_wide
    b die

# Prepare an activation for the kernel of the current product.
# rsi = x (f32, mv_nin elements), rdi = slot.  The float kernel reads x itself.
# Clobbers rax, rcx, rdx, rsi, rdi, r8, t0, v0-v7, v16-v22.
mv_act:
    LA rax, slot_x
    str rsi, [rax, rdi, lsl #3]
    LA t0, mv_nin
    ldr rcx, [t0]
    LA t0, mv_kern
    ldr rax, [t0]
    LA rdx, kern_float
    cmp rax, rdx
    b.eq 2f
    LA r8, act_bs
    add r8, r8, rdi, lsl #10
    LA rdx, act_d
    add rdx, rdx, rdi, lsl #10
    LA t0, act_q
    add rdi, t0, rdi, lsl #13
    LA t0, kern_q8
    cmp rax, t0
    b.eq act_q8
    b act_q8k                       // (the kernels that are left read the K forms of the file)
2:  ret

# Open a segment of the current product: rows first .. first + count - 1 of a tensor.
# rdi = tensor entry, rsi = first row, rdx = row count.  Clobbers rax, rcx, rsi.
mv_seg:
    PUSH x30
    LA t0, lora_count
    ldr t0, [t0]
    cbz t0, 1f
    sub sp, sp, #32
    stp rdi, rsi, [sp]
    str rdx, [sp, #16]
    bl lora_segment
    ldr rdx, [sp, #16]
    ldp rdi, rsi, [sp]
    add sp, sp, #32
1:  LA t0, mv_nseg
    ldr rax, [t0]
    cmp rax, #MAX_SEG
    b.hs 3f
    lsl rcx, rax, #5
    add rax, rax, #1
    str rax, [t0]
    LA rax, mv_segs
    add rcx, rcx, rax
    LA t0, mv_rb
    ldr t0, [t0]
    mul rsi, rsi, t0
    ldr t0, [rdi, #T_DATA]
    add rsi, rsi, t0
    str rsi, [rcx]
    str rdx, [rcx, #8]
    str xzr, [rcx, #16]
    LA t0, mv_npair
    ldr rax, [t0]
    LA rsi, mv_pairs
    add rax, rsi, rax, lsl #5
    str rax, [rcx, #24]
    PUSH rcx
    bl seg_split
    POP rcx
    LA rsi, mv_segs
    sub rcx, rcx, rsi
    lsr rcx, rcx, #2
    LA rsi, mv_split
    str rax, [rsi, rcx]
    LA t0, mv_total
    ldr t1, [t0]
    add t1, t1, rax
    str t1, [t0]
    sub rax, rdx, rax
    ldr t1, [t0, #8]
    add t1, t1, rax
    str t1, [t0, #8]
    POP x30
    ret
3:  LA rsi, e_seg
    b die

# Rows of a segment that node 0 takes: for a whole matrix what model_localize placed there,
# else half.  rdi = tensor entry, rdx = rows of the segment -> rax.  Clobbers rcx.
seg_split:
    lsr rax, rdx, #1
    ldr rcx, [rdi, #T_DIMS+8]
    cmp rdx, rcx
    b.ne 1f
    LA rcx, tensors
    sub rax, rdi, rcx
    lsr rax, rax, #T_SHIFT
    LA rcx, t_split
    ldr rax, [rcx, rax, lsl #3]
1:  ret

# Add an activation / result pair to the segment opened last:
# y[r] = row(first + r) . activation of the slot.  rdi = slot, rsi = y.
# Clobbers rax, rcx, rdx, r8.
mv_pair:
    LA t0, mv_npair
    ldr rax, [t0]
    cmp rax, #MAX_PAIR
    b.hs 3f
    lsl rcx, rax, #5
    add rax, rax, #1
    str rax, [t0]
    LA rax, mv_pairs
    add rcx, rcx, rax
    str rsi, [rcx]
    LA rdx, act_q
    add rax, rdx, rdi, lsl #13
    LA t0, mv_kern
    ldr rdx, [t0]
    LA t1, kern_float
    cmp rdx, t1
    b.ne 1f
    LA rdx, slot_x                  // (the float kernel: the f32 vector)
    ldr rax, [rdx, rdi, lsl #3]
1:  str rax, [rcx, #8]
    LA rdx, act_d
    add rdx, rdx, rdi, lsl #10
    str rdx, [rcx, #16]
    LA rdx, act_bs
    add rdx, rdx, rdi, lsl #10
    str rdx, [rcx, #24]
    LA t0, mv_nseg
    ldr rax, [t0]
    LA rdx, mv_segs
    add rdx, rdx, rax, lsl #5
    ldr t1, [rdx, #16-32]
    add t1, t1, #1
    str t1, [rdx, #16-32]
    LA t0, lora_count
    ldr t0, [t0]
    cbz t0, 2f
    sub sp, sp, #32
    stp x30, rsi, [sp]
    str rdi, [sp, #16]
    LA rax, slot_x
    ldr rdi, [rax, rdi, lsl #3]
    LA t0, mv_npair
    ldr rsi, [t0]
    sub rsi, rsi, #1
    bl lora_record
    ldr rdi, [sp, #16]
    ldp x30, rsi, [sp]
    add sp, sp, #32
2:  ret
3:  LA rsi, e_seg
    b die

# Run the current product on all threads.  Clobbers all caller-saved registers.
mv_run:
    PUSH x30
    LA t0, lora_any
    ldr t0, [t0]
    cbz t0, 4f
    bl lora_prepare
4:  LA t0, mv_total
    ldp rsi, rdx, [t0]
    add rax, rsi, rdx
    LA t0, pool_n
    ldr t0, [t0]
    lsl t0, t0, #2
    udiv rcx, rax, t0
    add rcx, rcx, #1                // about four chunks a thread
    LA rdi, mv_rows
    bl pool_rows
    POP x30
    ret
