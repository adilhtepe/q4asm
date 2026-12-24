# The row job of a product and its kernels.  AArch64; follows src/qdot.s.  So far: the
# variables of a product, mv_rows for kernels that take one activation at a time, and the
# float kernel.  The integer kernels are not ported yet (docs/arm64.md).
.include "defs.inc"

.bss
.balign 64
.globl mv_post, mv_segs, mv_nseg, mv_pairs, mv_npair, mv_total, mv_rb, mv_nin, mv_kern, mv_kern_m, mv_type
.lcomm mv_segs, MAX_SEG*32
.lcomm mv_pairs, MAX_PAIR*32
.lcomm mv_nseg, 8
.lcomm mv_npair, 8
.lcomm mv_total, 16                 // rows of node 0, of node 1, over all segments
.lcomm mv_rb, 8                     // bytes per row
.lcomm mv_nin, 8                    // elements per row
.lcomm mv_kern, 8                   // kernel: rbp = view, r12 = first row, r13 = end row
.lcomm mv_kern_m, 8                 // 0, or the kernel for all activations of a segment at once
.lcomm mv_post, 8                   // 0, or a routine run on every finished part of a result
.lcomm mv_type, 8                   // ggml type of the rows (float kernel)

.text
.globl mv_rows, kern_float

# Row job of every product: runs the kernel on the part of each segment that falls into
# rows first .. end of a node, once per activation of the segment.  Node 0 owns the first
# part of the rows of every segment (mv_split), node 1 the rest.
# rdi = node, rsi = first row, rdx = end row.
# The frame: 0 first, 8 end, 16 rows of this node before the current segment, 24 segments
# left, 32 node, 40 rows of this node in the segment, 48 first row for the kernel, 56 r13
# while the post-op runs, 64 pairs left, 72 the pair, 80 .. 127 the view, 128 the segment.
mv_rows:
    sub sp, sp, #224
    stp x30, rbx, [sp, #160]
    stp rbp, r12, [sp, #176]
    stp r13, r14, [sp, #192]
    str r15, [sp, #208]
    str rsi, [sp]
    str rdx, [sp, #8]
    str xzr, [sp, #16]
    LA t0, mv_nseg
    ldr rax, [t0]
    str rax, [sp, #24]
    str rdi, [sp, #32]
    LA rax, mv_segs
    str rax, [sp, #128]
1:  ldr rax, [sp, #128]
    ldr rcx, [rax, #8]
    LA rdx, mv_segs
    sub r9, rax, rdx
    lsr r9, r9, #2
    LA rdx, mv_split
    ldr rdx, [rdx, r9]              // rows of node 0 in the segment
    mov r8, #0                      // first row of this node in the segment
    mov r9, rdx                     // rows of this node in the segment
    ldr t0, [sp, #32]
    cbz t0, 2f
    mov r8, rdx
    sub r9, rcx, rdx
2:  str r9, [sp, #40]
    ldr rdx, [sp, #16]
    ldr r12, [sp]
    cmp r12, rdx
    csel r12, rdx, r12, lo
    sub r12, r12, rdx
    add r9, r9, rdx
    ldr r13, [sp, #8]
    cmp r13, r9
    csel r13, r9, r13, hi
    sub r13, r13, rdx
    cmp r12, r13
    b.ge 4f
    add r12, r12, r8
    add r13, r13, r8
    str r12, [sp, #48]
    ldr rcx, [rax]
    str rcx, [sp, #80]              // view: first row of the tensor part
    ldr rcx, [rax, #16]
    str rcx, [sp, #64]              // pairs left
    ldr rcx, [rax, #24]
    str rcx, [sp, #72]              // current pair
3:  ldr rcx, [sp, #72]
    ldp t0, t1, [rcx]
    stp t0, t1, [sp, #96]
    ldp t0, t1, [rcx, #16]
    stp t0, t1, [sp, #112]
    add rbp, sp, #80
    ldr r12, [sp, #48]
    LA t0, mv_kern
    ldr t0, [t0]
    blr t0
    LA t0, mv_post
    ldr rax, [t0]
    cbz rax, 5f
    add rbp, sp, #80
    ldr rsi, [sp, #48]
    mov rdx, r13
    str r13, [sp, #56]
    ldr rcx, [sp, #72]              // pair identity for the LoRA post-op
    blr rax
    ldr r13, [sp, #56]
5:  ldr t0, [sp, #72]
    add t0, t0, #32
    str t0, [sp, #72]
    ldr t0, [sp, #64]
    subs t0, t0, #1
    str t0, [sp, #64]
    b.ne 3b
4:  ldr rax, [sp, #40]
    ldr t0, [sp, #16]
    add t0, t0, rax
    str t0, [sp, #16]
    ldr t0, [sp, #128]
    add t0, t0, #32
    str t0, [sp, #128]
    ldr t0, [sp, #24]
    subs t0, t0, #1
    str t0, [sp, #24]
    b.ne 1b
    ldr r15, [sp, #208]
    ldp r13, r14, [sp, #192]
    ldp rbp, r12, [sp, #176]
    ldp x30, rbx, [sp, #160]
    add sp, sp, #224
    ret

# Kernels: rbp = view (SEG_* fields), r12 = first row, r13 = end row (r12 < r13).  They may clobber
# every register except rbp, r13 and sp.

# Any tensor type: dequantize the row on the stack, f32 dot product.
kern_float:
    sub sp, sp, #8, lsl #12         // 8192 floats
    str x30, [sp, #-16]!
    LA t0, mv_rb
    ldr r14, [t0]
    mul r14, r14, r12
    ldr t0, [rbp, #SEG_W]
    add r14, r14, t0
    ldr r15, [rbp, #SEG_Y]
1:  LA t0, mv_type
    ldr edi, [t0]
    mov rsi, r14
    add rdx, sp, #16
    LA t0, mv_nin
    ldr rcx, [t0]
    bl dequant
    add rsi, sp, #16
    ldr rdx, [rbp, #SEG_Q]
    LA t0, mv_nin
    ldr rcx, [t0]
    bl dot_f32
    str s0, [r15, r12, lsl #2]
    LA t0, mv_rb
    ldr t0, [t0]
    add r14, r14, t0
    add r12, r12, #1
    cmp r12, r13
    b.lo 1b
    ldr x30, [sp], #16
    add sp, sp, #8, lsl #12
    ret
