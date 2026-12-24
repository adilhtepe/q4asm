# Native GGUF LoRA. Matrix products use the original f32 activation, one
# low-rank projection per pair, then add the delta before the base post-op.
# AArch64; follows src/lora.s.  The dot products add in the order of src/ (dot_f32's).
.include "defs.inc"
.equ L_A, 0
.equ L_B, 8
.equ L_IN, 16
.equ L_RANK, 24
.equ L_OUT, 32
.equ L_SCALE, 40
.equ L_AT, 44
.equ L_BT, 48
.equ L_ASTEP, 56
.equ L_BSTEP, 64
.equ L_NEXT, 72
.equ L_EXPERTS, 80
.equ L_KIND, 88
.equ L_SIZE, 96
.equ L_MAX_ADAPTERS, 8
.equ L_MAX_RANK, 8192
.equ LP_ENTRY, 0
.equ LP_FIRST, 8
.equ LP_MAP, 16
.equ LP_X, 24

.bss
.globl lora_count, lora_any
.lcomm lora_count, 8
.lcomm lora_paths, L_MAX_ADAPTERS*8
.lcomm lora_scales, L_MAX_ADAPTERS*4
.lcomm lora_scale, 4
.lcomm lora_heads, MAX_TENSORS*8
.lcomm lora_tails, MAX_TENSORS*8
.lcomm lora_maps, MAX_TENSORS*8
.lcomm lora_seen, MAX_TENSORS
.lcomm lora_ranks, MAX_TENSORS*8
.lcomm lora_entries, L_MAX_ADAPTERS*MAX_TENSORS*L_SIZE
.lcomm lora_used, 8
.lcomm lora_name, 128
.lcomm lora_alpha, 4
.lcomm lora_stride, 8
.lcomm lora_scratch, 8
.lcomm lora_pairs, MAX_PAIR*32
.lcomm lora_seg, 24
.lcomm lora_any, 8
.lcomm lora_post, 8

.section .rodata
l_alpha_key: .ascii "adapter.lora.alpha"
l_arch_key: .ascii "general.architecture"
l_type_key: .ascii "adapter.type"
l_error: .asciz "q4asm: invalid or unsupported LoRA adapter (tensor name, shape, type, rank or metadata)\n"
l_limit: .asciz "q4asm: at most eight LoRA adapters may be loaded\n"
l_loaded: .ascii "q4asm: LoRA adapter loaded\n"
l_loaded_end:

.text
# Compare the \len bytes at rsi with those at \key (repe cmpsb): the flags say "equal".
# Clobbers t0-t3.
.macro KEYCMP key, len
    LA t3, \key
    mov t0, #0
77: ldrb t1w, [rsi, t0]
    ldrb t2w, [t3, t0]
    cmp t1w, t2w
    b.ne 78f
    add t0, t0, #1
    cmp t0, #\len
    b.lo 77b
    cmp t0, t0
78:
.endm

# rdi = path, s0 = finite user scale. Registers callee-saved preserved.
.globl lora_register
lora_register:
    LA t0, lora_count
    ldr rax, [t0]
    cmp rax, #L_MAX_ADAPTERS
    b.hs .Llimit
    LA rcx, lora_paths
    str rdi, [rcx, rax, lsl #3]
    LA rcx, lora_scales
    str s0, [rcx, rax, lsl #2]
    add rax, rax, #1
    str rax, [t0]
    ret
.Llimit:
    LA rsi, l_limit
    b die

# Load all adapters after the base and draft GGUF files. The base tables and
# their metadata counts are restored after each file, mapped data remain valid.
# The persisted sequence identity includes the order and scales of adapters.
.globl lora_load
lora_load:
    LA t0, lora_count
    ldr t0, [t0]
    cbz t0, .Lload_ret
    stp x30, rbx, [sp, #-16]!
    mov rbx, #0
1:  LA rax, lora_paths
    ldr rdi, [rax, rbx, lsl #3]
    LA rax, lora_scales
    ldr eax, [rax, rbx, lsl #2]
    LA t0, lora_scale
    str eax, [t0]
    bl .Lload_one
    LA t0, lora_scale
    ldr eax, [t0]
    LA t0, gguf_id
    ldr rcx, [t0]
    mov t1, #0x4243                 // 1000003
    movk t1, #0xf, lsl #16
    mul rcx, rcx, t1
    eor rcx, rcx, rax
    str rcx, [t0]
    add rbx, rbx, #1
    LA t0, lora_count
    ldr t0, [t0]
    cmp rbx, t0
    b.lo 1b
    LA t0, lora_stride
    ldr rax, [t0]
    add rax, rax, #15
    and rax, rax, #-16
    lsl rax, rax, #2
    str rax, [t0]
    mov t1, #MAX_PAIR
    mul rdi, rax, t1
    cbz rdi, 2f
    bl alloc
    LA t0, lora_scratch
    str rax, [t0]
2:  bl .Lmerge_convs
    ldp x30, rbx, [sp], #16
.Lload_ret:
    ret

# One adapter file.  rdi = path.  The frame: 0 the index of the base tensor, 8 the kind of
# the pair at work.
.Lload_one:
    sub sp, sp, #80
    stp x30, rbx, [sp, #16]
    stp rbp, r12, [sp, #32]
    stp r13, r14, [sp, #48]
    str r15, [sp, #64]
    LA t0, lora_seen
    mov t1, #MAX_TENSORS/8
3:  str xzr, [t0], #8
    subs t1, t1, #1
    b.ne 3b
    LA t0, lora_alpha
    str wzr, [t0]
    LA t0, n_tensors
    ldr r14, [t0]
    LA t0, n_kvs
    ldr r15, [t0]
    bl gguf_load
    // Inspect only the adapter metadata.
    mov r12, r15
    mov r13d, #0
.Lmeta:
    LA t0, n_kvs
    ldr t0, [t0]
    cmp r12, t0
    b.hs .Lmeta_done
    LA rax, kvs
    add rbx, rax, r12, lsl #K_SHIFT
    ldr rsi, [rbx, #K_KEY]
    ldr t4, [rbx, #K_KLEN]
    cmp t4, #18
    b.ne .Larch
    KEYCMP l_alpha_key, 18
    b.ne .Lmeta_next
    ldr t0, [rbx, #K_TYPE]
    cmp t0, #6
    b.ne .Lbad
    ldr rax, [rbx, #K_VAL]
    ldr eax, [rax]
    tbnz eax, #31, .Lbad
    mov t0w, #0x7f800000
    cmp eax, t0w
    b.hs .Lbad
    LA t0, lora_alpha
    str eax, [t0]
    orr r13d, r13d, #1
    b .Lmeta_next
.Larch:
    cmp t4, #20
    b.ne .Ltype
    KEYCMP l_arch_key, 20
    b.ne .Lmeta_next
    ldr t0, [rbx, #K_TYPE]
    cmp t0, #8
    b.ne .Lbad
    ldr rax, [rbx, #K_VAL]
    ldr t0, [rax]
    cmp t0, #8
    b.ne .Lbad
    ldr rcx, =0x707865346e657771    // qwen4exp
    ldr t0, [rax, #8]
    cmp t0, rcx
    b.ne .Lbad
    orr r13d, r13d, #2
    b .Lmeta_next
.Ltype:
    cmp t4, #12
    b.ne .Lmeta_next
    KEYCMP l_type_key, 12
    b.ne .Lmeta_next
    ldr t0, [rbx, #K_TYPE]
    cmp t0, #8
    b.ne .Lbad
    ldr rax, [rbx, #K_VAL]
    ldr t0, [rax]
    cmp t0, #4
    b.ne .Lbad
    ldr t0w, [rax, #8]
    mov t1w, #0x6f6c                // lora
    movk t1w, #0x6172, lsl #16
    cmp t0w, t1w
    b.ne .Lbad
    orr r13d, r13d, #4
.Lmeta_next:
    add r12, r12, #1
    b .Lmeta
.Lmeta_done:
    and r13d, r13d, #6              // absent/zero alpha uses user scale
    cmp r13d, #6
    b.ne .Lbad
    mov r12, r14
    mov rbp, #0
.Lpair:
    LA t0, n_tensors
    ldr t0, [t0]
    cmp r12, t0
    b.hs .Ldone
    LA rax, tensors
    add rbx, rax, r12, lsl #T_SHIFT
    ldr rcx, [rbx, #T_NLEN]
    cmp rcx, #16
    b.lo .Lbad
    cmp rcx, #120
    b.hi .Lbad
    LA rdi, lora_name
    ldr rsi, [rbx, #T_NAME]
4:  ldrb t0w, [rsi], #1             // rep movsb
    strb t0w, [rdi], #1
    subs rcx, rcx, #1
    b.ne 4b
    strb wzr, [rdi]
    // Both A and B names must end in .lora_a / .lora_b.
    ldur t0w, [rdi, #-7]
    mov t1w, #0x6c2e                // ".lor"
    movk t1w, #0x726f, lsl #16
    cmp t0w, t1w
    b.ne .Lbad
    ldurh t0w, [rdi, #-3]
    mov t1w, #0x5f61                // "a_"
    cmp t0w, t1w
    b.ne .Lbad
    ldurb t0w, [rdi, #-1]
    cmp t0w, #98                    // 'b'
    b.eq .Lnext
    cmp t0w, #97                    // 'a'
    b.ne .Lbad
    mov t0w, #98
    sturb t0w, [rdi, #-1]
    LA rsi, lora_name
    bl find_tensor
    cbz rax, .Lbad
    mov r13, rax                    // B
    LA rdx, tensors
    sub rax, rax, rdx
    lsr rax, rax, #T_SHIFT
    cmp rax, r14
    b.lo .Lbad
    ldr rcx, [rbx, #T_NLEN]
    LA rsi, lora_name
    add t0, rsi, rcx
    sturb wzr, [t0, #-7]
    bl find_tensor
    cbz rax, .Lbad
    // Base tensor must precede the adapter.
    LA rdx, tensors
    sub rax, rax, rdx
    lsr rax, rax, #T_SHIFT
    cmp rax, r14
    b.hs .Lbad
    // rax = base tensor index; reject duplicate targets in this adapter.
    LA rdx, lora_seen
    ldrb t0w, [rdx, rax]
    cbnz t0w, .Lbad
    mov t0w, #1
    strb t0w, [rdx, rax]
    str rax, [sp]
    LA rsi, lora_name
    bl model_lora_kind
    cbz eax, .Lbad
    str rax, [sp, #8]               // lookup, convolution, or matmul
    LA t0, lora_used
    ldr rax, [t0]
    mov t1, #L_MAX_ADAPTERS*MAX_TENSORS
    cmp rax, t1
    b.hs .Lbad
    add t1, rax, #1
    str t1, [t0]
    mov t1, #L_SIZE
    mul rax, rax, t1
    LA rdi, lora_entries
    add rdi, rdi, rax
    ldr rax, [sp, #8]
    str rax, [rdi, #L_KIND]
    ldr rax, [sp]
    LA rdx, tensors
    add rax, rdx, rax, lsl #T_SHIFT // base descriptor
    ldr t0w, [rax, #T_NDIM]
    cmp t0w, #3
    b.hi .Lbad
    ldr t0w, [rbx, #T_NDIM]
    cmp t0w, #3
    b.hi .Lbad
    ldr t0w, [r13, #T_NDIM]
    cmp t0w, #3
    b.hi .Lbad
    ldr rcx, [rax, #T_DIMS+16]
    cbz rcx, .Lbad
    ldr t0, [rbx, #T_DIMS+16]
    cmp rcx, t0
    b.ne .Lbad
    ldr t0, [r13, #T_DIMS+16]
    cmp rcx, t0
    b.ne .Lbad
    str rcx, [rdi, #L_EXPERTS]
    ldr t0, [rdi, #L_KIND]
    cmp t0, #3
    b.ne 1f
    cmp rcx, #1
    b.ne .Lbad
1:  ldr rcx, [rax, #T_DIMS]
    cbz rcx, .Lbad
    cmp rcx, #8192
    b.hi .Lbad
    str rcx, [rdi, #L_IN]
    ldr rdx, [rax, #T_DIMS+8]
    cbz rdx, .Lbad
    str rdx, [rdi, #L_OUT]
    ldr t0, [rdi, #L_KIND]
    cmp t0, #2
    b.eq .Llookup_shape
    ldr t0, [rbx, #T_DIMS]
    cmp rcx, t0
    b.ne .Lbad
    ldr t0, [r13, #T_DIMS+8]
    cmp rdx, t0
    b.ne .Lbad
    ldr rcx, [rbx, #T_DIMS+8]       // A [in, rank, experts]
    b .Lrank
.Llookup_shape:                     // embedding A [rank, vocab], B [rank, width]
    ldr t0, [rdi, #L_EXPERTS]
    cmp t0, #1
    b.ne .Lbad
    ldr t0, [r13, #T_DIMS+8]
    cmp rcx, t0
    b.ne .Lbad
    ldr t0, [rbx, #T_DIMS+8]
    cmp rdx, t0
    b.ne .Lbad
    ldr rcx, [rbx, #T_DIMS]
.Lrank:
    cbz rcx, .Lbad
    cmp rcx, #L_MAX_RANK
    b.hi .Lbad
    ldr t0, [r13, #T_DIMS]
    cmp rcx, t0
    b.ne .Lbad
    str rcx, [rdi, #L_RANK]
    LA t0, lora_scale
    ldr s1, [t0]
    LA t0, lora_alpha
    ldr edx, [t0]
    cbz edx, 1f
    scvtf s0, rcx
    fmov s2, edx
    fmul s1, s1, s2
    fdiv s1, s1, s0
1:  fmov edx, s1
    and edx, edx, #0x7fffffff
    mov t0w, #0x7f800000
    cmp edx, t0w
    b.hs .Lbad
    str s1, [rdi, #L_SCALE]
    // Keep native F16/BF16/F32 mappings: no duplicate expert weight arrays.
    ldr eax, [rbx, #T_TYPE]
    bl .Ltype_size
    str eax, [rdi, #L_AT]
    ldr t0, [rbx, #T_DIMS]
    mul rdx, rdx, t0
    str rdx, [rdi, #L_ASTEP]
    ldr rax, [rbx, #T_DATA]
    str rax, [rdi, #L_A]
    ldr eax, [r13, #T_TYPE]
    bl .Ltype_size
    str eax, [rdi, #L_BT]
    ldr t0, [r13, #T_DIMS]
    mul rdx, rdx, t0
    str rdx, [rdi, #L_BSTEP]
    ldr rax, [r13, #T_DATA]
    str rax, [rdi, #L_B]
    ldr rax, [sp]                   // base index
    // Append in argument order, skip a zero-scaled delta without changing logits.
    ldr edx, [rdi, #L_SCALE]
    ands edx, edx, #0x7fffffff
    b.eq .Lcount
    LA rcx, lora_tails
    ldr rdx, [rcx, rax, lsl #3]
    str rdi, [rcx, rax, lsl #3]
    cbz rdx, 2f
    str rdi, [rdx, #L_NEXT]
    b 3f
2:  LA rcx, lora_heads
    str rdi, [rcx, rax, lsl #3]
3:  LA rcx, lora_ranks
    ldr rdx, [rdi, #L_RANK]
    ldr t0, [rcx, rax, lsl #3]
    add rdx, rdx, t0
    str rdx, [rcx, rax, lsl #3]
    LA t0, lora_stride
    ldr t1, [t0]
    cmp rdx, t1
    b.ls .Lcount
    str rdx, [t0]
.Lcount:
    add rbp, rbp, #1
.Lnext:
    add r12, r12, #1
    b .Lpair
.Ldone:
    cbz rbp, .Lbad
    add rax, r14, rbp, lsl #1
    LA t0, n_tensors
    ldr t1, [t0]
    cmp rax, t1
    b.ne .Lbad
    str r14, [t0]
    LA t0, n_kvs
    str r15, [t0]
    LA rsi, l_loaded
    mov rdx, #l_loaded_end-l_loaded
    mov rdi, #2
    SYSCALL SYS_write
    ldr r15, [sp, #64]
    ldp r13, r14, [sp, #48]
    ldp rbp, r12, [sp, #32]
    ldp x30, rbx, [sp, #16]
    add sp, sp, #80
    ret
.ltorg

# eax = float type -> rdx = bytes per value, eax preserved.
.Ltype_size:
    mov rdx, #4
    cmp eax, #GT_F32
    b.eq 1f
    mov rdx, #2
    cmp eax, #GT_F16
    b.eq 1f
    cmp eax, #GT_BF16
    b.ne .Lbad
1:  ret
.Lbad:
    LA rsi, l_error
    b die

# rdi = base tensor descriptor -> rax = head of its adapter list or 0.
# Clobbers rax, rdx only (and t0).
.globl lora_entry
lora_entry:
    mov rax, #0
    LA t0, lora_count
    ldr t0, [t0]
    cbz t0, 1f
    LA rdx, tensors
    sub rax, rdi, rdx
    cmp rax, #MAX_TENSORS << T_SHIFT
    b.hs 2f
    lsr rax, rax, #T_SHIFT
    LA rdx, lora_heads
    ldr rax, [rdx, rax, lsl #3]
1:  ret
2:  mov rax, #0
    ret

# rdi = derived tensor, rsi = original tensor, rdx = u32 row -> original row.
# Share the original output adapter with dynamically remapped draft heads.
# Clobbers caller-saved registers.
.globl lora_alias
lora_alias:
    sub sp, sp, #32
    stp x30, rdi, [sp]
    str rdx, [sp, #16]
    mov rdi, rsi
    bl lora_entry
    ldr rdx, [sp, #16]
    ldp x30, rdi, [sp]
    add sp, sp, #32
    LA rcx, tensors
    sub rdi, rdi, rcx
    lsr rdi, rdi, #T_SHIFT
    LA rcx, lora_heads
    str rax, [rcx, rdi, lsl #3]
    LA rcx, lora_maps
    str rdx, [rcx, rdi, lsl #3]
    ret

# Dot of f32 activation (rsi) with stored float weight row (rdx).
# edi = type, rcx = length, s0 = result. Handles unaligned tails.
# Clobbers caller-saved registers, v1-v7, v16-v19.
lora_dot:
    cmp edi, #GT_F32
    b.eq dot_f32
    // Match dot_f32's accumulation order, including the scalar tail.
    movi v0.4s, #0
    movi v1.4s, #0
    movi v2.4s, #0
    movi v3.4s, #0
    lsr rax, rcx, #4
    cbz rax, 3f
    cmp edi, #GT_F16
    b.ne 2f
1:  ldp q4, q5, [rdx], #32
    fcvtl v16.4s, v4.4h
    fcvtl2 v17.4s, v4.8h
    fcvtl v18.4s, v5.4h
    fcvtl2 v19.4s, v5.8h
    ldp q4, q5, [rsi]
    ldp q6, q7, [rsi, #32]
    fmul v16.4s, v16.4s, v4.4s
    fmul v17.4s, v17.4s, v5.4s
    fmul v18.4s, v18.4s, v6.4s
    fmul v19.4s, v19.4s, v7.4s
    fadd v0.4s, v0.4s, v16.4s
    fadd v1.4s, v1.4s, v17.4s
    fadd v2.4s, v2.4s, v18.4s
    fadd v3.4s, v3.4s, v19.4s
    add rsi, rsi, #64
    subs rax, rax, #1
    b.ne 1b
    b 3f
2:  ldp q4, q5, [rdx], #32
    shll v16.4s, v4.4h, #16
    shll2 v17.4s, v4.8h, #16
    shll v18.4s, v5.4h, #16
    shll2 v19.4s, v5.8h, #16
    ldp q4, q5, [rsi]
    ldp q6, q7, [rsi, #32]
    fmul v16.4s, v16.4s, v4.4s
    fmul v17.4s, v17.4s, v5.4s
    fmul v18.4s, v18.4s, v6.4s
    fmul v19.4s, v19.4s, v7.4s
    fadd v0.4s, v0.4s, v16.4s
    fadd v1.4s, v1.4s, v17.4s
    fadd v2.4s, v2.4s, v18.4s
    fadd v3.4s, v3.4s, v19.4s
    add rsi, rsi, #64
    subs rax, rax, #1
    b.ne 2b
3:  fadd v0.4s, v0.4s, v2.4s
    fadd v1.4s, v1.4s, v3.4s
    fadd v0.4s, v0.4s, v1.4s
    faddp v0.4s, v0.4s, v0.4s
    faddp s0, v0.2s
    ands ecx, ecx, #15
    b.eq 6f
4:  ldrh eax, [rdx], #2
    cmp edi, #GT_F16
    b.ne 5f
    fmov s1, eax
    fcvt s1, h1
    b 51f
5:  lsl eax, eax, #16
    fmov s1, eax
51: ldr s2, [rsi], #4
    fmul s1, s1, s2
    fadd s0, s0, s1
    subs ecx, ecx, #1
    b.ne 4b
6:  ret

# rdi = one adapter, rsi = x, rdx = scratch, rcx = expert number.
# h = A[expert] * x. Clobbers caller-saved registers.
lora_project:
    sub sp, sp, #48
    stp x30, rbx, [sp]
    stp rbp, r12, [sp, #16]
    stp r13, r14, [sp, #32]
    mov rbx, rdi
    mov rbp, rsi
    mov r12, rdx
    ldr t0, [rbx, #L_RANK]
    mul rcx, rcx, t0
    ldr t0, [rbx, #L_ASTEP]
    mul rcx, rcx, t0
    ldr r13, [rbx, #L_A]
    add r13, r13, rcx
    mov r14, #0
1:  mov rsi, rbp
    mov rdx, r13
    ldr rcx, [rbx, #L_IN]
    ldr edi, [rbx, #L_AT]
    bl lora_dot
    str s0, [r12, r14, lsl #2]
    ldr t0, [rbx, #L_ASTEP]
    add r13, r13, t0
    add r14, r14, #1
    ldr t0, [rbx, #L_RANK]
    cmp r14, t0
    b.lo 1b
    ldp r13, r14, [sp, #32]
    ldp rbp, r12, [sp, #16]
    ldp x30, rbx, [sp]
    add sp, sp, #48
    ret

# rdi = tensor, rsi = first row, rdx = row count.
# Called at mv_seg before it destroys the first row. Clobbers caller-saved registers.
.globl lora_segment
lora_segment:
    stp x30, rdx, [sp, #-16]!
    LA t0, lora_seg
    str rsi, [t0, #8]
    bl lora_entry
    ldp x30, rdx, [sp], #16
    LA t0, lora_seg
    str rax, [t0]
    cbz rax, 1f
    ldr t1, [rax, #L_KIND]
    cmp t1, #1
    b.ne .Lbad
    ldr t1, [rax, #L_EXPERTS]
    cmp t1, #1
    b.eq 1f
    mov rcx, rax
    ldr t1, [rcx, #L_OUT]
    udiv rax, rsi, t1               // the matrix of the stack, and the row in it
    msub t2, rax, t1, rsi
    ldr t3, [rcx, #L_EXPERTS]
    cmp rax, t3
    b.hs .Lbad
    adds t2, t2, rdx
    b.cs .Lbad
    cmp t2, t1
    b.hi .Lbad
1:  LA rax, tensors
    sub rdi, rdi, rax
    lsr rdi, rdi, #T_SHIFT
    LA rax, lora_maps
    ldr rax, [rax, rdi, lsl #3]
    LA t0, lora_seg
    str rax, [t0, #16]
    ret

# rdi = original f32 activation, rsi = pair index. Copies the segment metadata.
# Clobbers rax, rcx, rdx, rsi.
.globl lora_record
lora_record:
    LA rcx, lora_pairs
    add rcx, rcx, rsi, lsl #5
    LA t0, lora_seg
    ldr rax, [t0]
    str rax, [rcx, #LP_ENTRY]
    cbz rax, 1f
    LA t1, lora_any
    mov t2, #1
    str t2, [t1]
    ldr rdx, [t0, #8]
    str rdx, [rcx, #LP_FIRST]
    ldr rdx, [t0, #16]
    str rdx, [rcx, #LP_MAP]
    str rdi, [rcx, #LP_X]
1:  ret

# A projection job for one pair (pool_pair index in rdi).
lora_project_pair:
    sub sp, sp, #48
    stp x30, rbx, [sp]
    stp r12, r13, [sp, #16]
    str r14, [sp, #32]
    LA rax, lora_pairs
    add r12, rax, rdi, lsl #5
    ldr rbx, [r12, #LP_ENTRY]
    cbz rbx, 2f
    LA t0, lora_stride
    ldr t0, [t0]
    mul rdi, rdi, t0
    LA t0, lora_scratch
    ldr t0, [t0]
    add r13, rdi, t0
    mov r14, #0
    ldr t0, [rbx, #L_EXPERTS]
    cmp t0, #1
    b.eq 1f
    ldr rax, [r12, #LP_FIRST]
    ldr t0, [rbx, #L_OUT]
    udiv r14, rax, t0
1:  mov rdi, rbx
    ldr rsi, [r12, #LP_X]
    mov rdx, r13
    mov rcx, r14
    bl lora_project
    ldr rax, [rbx, #L_RANK]
    add r13, r13, rax, lsl #2
    ldr rbx, [rbx, #L_NEXT]
    cbnz rbx, 1b
2:  ldr r14, [sp, #32]
    ldp r12, r13, [sp, #16]
    ldp x30, rbx, [sp]
    add sp, sp, #48
    ret

# Called once before the existing matmul row job. Prepare A*x and install the
# delta callback, retaining the model's nonlinear/recurrent callback.
# Clobbers caller-saved registers.
.globl lora_prepare
lora_prepare:
    LA t0, lora_any
    ldr t0, [t0]
    cbz t0, 2f
    PUSH x30
    LA t0, mv_npair
    ldr rsi, [t0]
    cmp rsi, #1
    b.ne 1f
    mov rdi, #0
    bl lora_project_pair
    b 3f
1:  LA rdi, lora_project_pair
    bl pool_pair
3:  LA t0, mv_post
    ldr rax, [t0]
    LA t1, lora_post
    str rax, [t1]
    LA rax, lora_after
    str rax, [t0]
    POP x30
2:  ret

# rbp = kernel view, rcx = pair pointer, rsi = first local row, rdx = end.
# Add the delta, then invoke the original post-op with the same bounds.
# The frame: 0 x30, 8 rsi (the first row), 16 rdx, 24 .. the registers kept.
lora_after:
    sub sp, sp, #80
    stp x30, rsi, [sp]
    stp rdx, rbx, [sp, #16]
    stp r12, r13, [sp, #32]
    stp r14, r15, [sp, #48]
    LA rax, mv_pairs
    sub rcx, rcx, rax
    LA rax, lora_pairs
    add r12, rax, rcx
    ldr rbx, [r12, #LP_ENTRY]
    cbz rbx, 4f
    lsr rcx, rcx, #5
    LA t0, lora_stride
    ldr t0, [t0]
    mul rcx, rcx, t0
    LA t0, lora_scratch
    ldr t0, [t0]
    add r13, rcx, t0
    mov r15, rdx
1:  ldr r14, [sp, #8]               // original first row
2:  ldr rax, [r12, #LP_FIRST]
    add rax, rax, r14
    ldr rcx, [r12, #LP_MAP]
    cbz rcx, 3f
    ldr eax, [rcx, rax, lsl #2]
3:  ldr t0, [rbx, #L_BSTEP]
    mul rax, rax, t0
    ldr rdx, [rbx, #L_B]
    add rdx, rdx, rax
    mov rsi, r13
    ldr rcx, [rbx, #L_RANK]
    ldr edi, [rbx, #L_BT]
    bl lora_dot
    ldr s1, [rbx, #L_SCALE]
    fmul s0, s0, s1
    ldr rax, [rbp, #SEG_Y]
    ldr s1, [rax, r14, lsl #2]
    fadd s0, s0, s1
    str s0, [rax, r14, lsl #2]
    add r14, r14, #1
    cmp r14, r15
    b.lo 2b
    ldr rax, [rbx, #L_RANK]
    add r13, r13, rax, lsl #2
    ldr rbx, [rbx, #L_NEXT]
    cbnz rbx, 1b
4:  ldp r14, r15, [sp, #48]
    ldp r12, r13, [sp, #32]
    ldp rdx, rbx, [sp, #16]
    ldp x30, rsi, [sp]
    add sp, sp, #80
    LA t0, lora_post
    ldr rax, [t0]
    cbnz rax, 5f
    ret
5:  br rax

# Read one native float value at rdx with edi = type -> s0.
# Clobbers eax, s0 only.
.Lread:
    cmp edi, #GT_F32
    b.ne 1f
    ldr s0, [rdx]
    ret
1:  ldrh eax, [rdx]
    cmp edi, #GT_F16
    b.ne 2f
    fmov s0, eax
    fcvt s0, h0
    ret
2:  lsl eax, eax, #16
    fmov s0, eax
    ret

# rdi = lookup tensor, rsi = row, rdx = dequantized base embedding.
# Apply A[row] * B^T to that embedding. Clobbers caller-saved registers.
.globl lora_lookup
lora_lookup:
    sub sp, sp, #64
    stp x30, rbx, [sp]
    stp rbp, r12, [sp, #16]
    stp r13, r14, [sp, #32]
    str r15, [sp, #48]
    mov r12, rsi
    mov r13, rdx
    bl lora_entry
    mov rbx, rax
    cbz rbx, 5f
    ldr t0, [rbx, #L_KIND]
    cmp t0, #2
    b.ne .Lbad
    mov rbp, sp
1:  ldr rax, [rbx, #L_RANK]
    lsl rax, rax, #2
    add rax, rax, #15               // (the stack pointer stays a multiple of 16)
    and rax, rax, #-16
    sub sp, sp, rax
    ldr t0, [rbx, #L_ASTEP]
    mul r14, r12, t0
    ldr t0, [rbx, #L_A]
    add r14, r14, t0
    ldr edi, [rbx, #L_AT]
    mov eax, edi
    bl .Ltype_size
    mov r15, rdx
    mov rcx, #0
2:  mov rdx, r14
    bl .Lread
    str s0, [sp, rcx, lsl #2]
    add r14, r14, r15
    add rcx, rcx, #1
    ldr t0, [rbx, #L_RANK]
    cmp rcx, t0
    b.lo 2b
    mov r14, #0
    ldr r15, [rbx, #L_B]
3:  ldr edi, [rbx, #L_BT]
    mov rsi, sp
    mov rdx, r15
    ldr rcx, [rbx, #L_RANK]
    bl lora_dot
    ldr s1, [rbx, #L_SCALE]
    fmul s0, s0, s1
    ldr s1, [r13, r14, lsl #2]
    fadd s0, s0, s1
    str s0, [r13, r14, lsl #2]
    ldr t0, [rbx, #L_BSTEP]
    add r15, r15, t0
    add r14, r14, #1
    ldr t0, [rbx, #L_IN]
    cmp r14, t0
    b.lo 3b
    mov sp, rbp
    ldr rbx, [rbx, #L_NEXT]
    cbnz rbx, 1b
5:  ldr r15, [sp, #48]
    ldp r13, r14, [sp, #32]
    ldp rbp, r12, [sp, #16]
    ldp x30, rbx, [sp]
    add sp, sp, #64
    ret

# Materialize only the tiny depthwise convolution matrices at load time.
# The convolution consumes raw weights instead of the matmul API.
.Lmerge_convs:
    sub sp, sp, #80                 // 64 .. 79: one unit vector of four
    stp x30, rbx, [sp]
    stp rbp, r12, [sp, #16]
    stp r13, r14, [sp, #32]
    str r15, [sp, #48]
    mov r12, #0
1:  LA t0, n_tensors
    ldr t0, [t0]
    cmp r12, t0
    b.hs 9f
    LA rax, lora_heads
    ldr rbx, [rax, r12, lsl #3]
    cbz rbx, 8f
    ldr t0, [rbx, #L_KIND]
    cmp t0, #3
    b.ne 8f
    LA rax, tensors
    add rbp, rax, r12, lsl #T_SHIFT
    ldr t0, [rbx, #L_IN]
    cmp t0, #4
    b.ne .Lbad
    mov rdi, rbp
    bl tensor_count
    str rax, [sp, #56]
    lsl rdi, rax, #2
    bl alloc
    ldr rcx, [sp, #56]
    mov r13, rax
    mov rdx, rax
    ldr rsi, [rbp, #T_DATA]
    ldr edi, [rbp, #T_TYPE]
    bl dequant
    str r13, [rbp, #T_DATA]
    mov t0w, #GT_F32
    str t0w, [rbp, #T_TYPE]
    mov r14, #0
2:  stp xzr, xzr, [sp, #64]
    mov t0w, #0x3f800000
    add t1, sp, #64
    str t0w, [t1, r14, lsl #2]
    mov rdi, rbx
    add rsi, sp, #64
    LA t0, lora_scratch
    ldr rdx, [t0]
    mov rcx, #0
    bl lora_project
    mov r15, #0
3:  ldr t0, [rbx, #L_BSTEP]
    mul rdx, r15, t0
    ldr t0, [rbx, #L_B]
    add rdx, rdx, t0
    LA t0, lora_scratch
    ldr rsi, [t0]
    ldr edi, [rbx, #L_BT]
    ldr rcx, [rbx, #L_RANK]
    bl lora_dot
    ldr s1, [rbx, #L_SCALE]
    fmul s0, s0, s1
    add rax, r13, r15, lsl #4
    ldr s1, [rax, r14, lsl #2]
    fadd s0, s0, s1
    str s0, [rax, r14, lsl #2]
    add r15, r15, #1
    ldr t0, [rbx, #L_OUT]
    cmp r15, t0
    b.lo 3b
    add r14, r14, #1
    cmp r14, #4
    b.lo 2b
    ldr rbx, [rbx, #L_NEXT]
    cbz rbx, 4f
    mov r14, #0
    b 2b
4:  LA rax, lora_heads
    str xzr, [rax, r12, lsl #3]
8:  add r12, r12, #1
    b 1b
9:  ldr r15, [sp, #48]
    ldp r13, r14, [sp, #32]
    ldp rbp, r12, [sp, #16]
    ldp x30, rbx, [sp]
    add sp, sp, #80
    ret
