# Native GGUF LoRA. Matrix products use the original f32 activation, one
# low-rank projection per pair, then add the delta before the base post-op.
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
# rdi = path, xmm0 = finite user scale. Registers callee-saved preserved.
.globl lora_register
lora_register:
    mov rax, [rip+lora_count]
    cmp rax, L_MAX_ADAPTERS
    jae .Llimit
    lea rcx, [rip+lora_paths]
    mov [rcx+rax*8], rdi
    lea rcx, [rip+lora_scales]
    vmovss [rcx+rax*4], xmm0
    inc qword ptr [rip+lora_count]
    ret
.Llimit:
    lea rsi, [rip+l_limit]
    jmp die

# Load all adapters after the base and draft GGUF files. The base tables and
# their metadata counts are restored after each file, mapped data remain valid.
# The persisted sequence identity includes the order and scales of adapters.
.globl lora_load
lora_load:
    cmp qword ptr [rip+lora_count], 0
    je .Lload_ret
    push rbx
    xor ebx, ebx
1:  lea rax, [rip+lora_paths]
    mov rdi, [rax+rbx*8]
    lea rax, [rip+lora_scales]
    mov eax, [rax+rbx*4]
    mov [rip+lora_scale], eax
    call .Lload_one
    mov eax, [rip+lora_scale]
    imul rcx, [rip+gguf_id], 1000003
    xor rcx, rax
    mov [rip+gguf_id], rcx
    inc rbx
    cmp rbx, [rip+lora_count]
    jb 1b
    mov rax, [rip+lora_stride]
    add rax, 15
    and rax, -16
    shl rax, 2
    mov [rip+lora_stride], rax
    imul rdi, rax, MAX_PAIR
    test rdi, rdi
    jz 2f
    call alloc
    mov [rip+lora_scratch], rax
2:  call .Lmerge_convs
    pop rbx
.Lload_ret:
    ret

.Lload_one:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    push rdi
    lea rdi, [rip+lora_seen]
    xor eax, eax
    mov ecx, MAX_TENSORS/8
    rep stosq
    pop rdi
    mov dword ptr [rip+lora_alpha], 0
    mov r14, [rip+n_tensors]
    mov r15, [rip+n_kvs]
    call gguf_load
    # Inspect only the adapter metadata.
    mov r12, r15
    xor r13d, r13d
.Lmeta:
    cmp r12, [rip+n_kvs]
    jae .Lmeta_done
    mov rbx, r12
    shl rbx, K_SHIFT
    lea rax, [rip+kvs]
    add rbx, rax
    mov rsi, [rbx+K_KEY]
    cmp qword ptr [rbx+K_KLEN], 18
    jne .Larch
    lea rdi, [rip+l_alpha_key]
    mov ecx, 18
    repe cmpsb
    jne .Lmeta_next
    cmp qword ptr [rbx+K_TYPE], 6
    jne .Lbad
    mov rax, [rbx+K_VAL]
    mov eax, [rax]
    test eax, eax
    js .Lbad
    cmp eax, 0x7f800000
    jae .Lbad
    mov [rip+lora_alpha], eax
    or r13d, 1
    jmp .Lmeta_next
.Larch:
    cmp qword ptr [rbx+K_KLEN], 20
    jne .Ltype
    lea rdi, [rip+l_arch_key]
    mov ecx, 20
    repe cmpsb
    jne .Lmeta_next
    cmp qword ptr [rbx+K_TYPE], 8
    jne .Lbad
    mov rax, [rbx+K_VAL]
    cmp qword ptr [rax], 8
    jne .Lbad
    mov rcx, 0x707865346e657771 # qwen4exp
    cmp [rax+8], rcx
    jne .Lbad
    or r13d, 2
    jmp .Lmeta_next
.Ltype:
    cmp qword ptr [rbx+K_KLEN], 12
    jne .Lmeta_next
    lea rdi, [rip+l_type_key]
    mov ecx, 12
    repe cmpsb
    jne .Lmeta_next
    cmp qword ptr [rbx+K_TYPE], 8
    jne .Lbad
    mov rax, [rbx+K_VAL]
    cmp qword ptr [rax], 4
    jne .Lbad
    cmp dword ptr [rax+8], 0x61726f6c # lora
    jne .Lbad
    or r13d, 4
.Lmeta_next:
    inc r12
    jmp .Lmeta
.Lmeta_done:
    and r13d, 6                     # absent/zero alpha uses user scale
    cmp r13d, 6
    jne .Lbad
    mov r12, r14
    xor ebp, ebp
.Lpair:
    cmp r12, [rip+n_tensors]
    jae .Ldone
    mov rbx, r12
    shl rbx, T_SHIFT
    lea rax, [rip+tensors]
    add rbx, rax
    mov rcx, [rbx+T_NLEN]
    cmp rcx, 16
    jb .Lbad
    cmp rcx, 120
    ja .Lbad
    lea rdi, [rip+lora_name]
    mov rsi, [rbx+T_NAME]
    rep movsb
    mov byte ptr [rdi], 0
    # Both A and B names must end in .lora_a / .lora_b.
    cmp dword ptr [rdi-7], 0x726f6c2e
    jne .Lbad
    cmp word ptr [rdi-3], 0x5f61
    jne .Lbad
    cmp byte ptr [rdi-1], 'b'
    je .Lnext
    cmp byte ptr [rdi-1], 'a'
    jne .Lbad
    mov byte ptr [rdi-1], 'b'
    lea rsi, [rip+lora_name]
    call find_tensor
    test rax, rax
    jz .Lbad
    mov r13, rax                    # B
    lea rdx, [rip+tensors]
    sub rax, rdx
    shr rax, T_SHIFT
    cmp rax, r14
    jb .Lbad
    mov rcx, [rbx+T_NLEN]
    lea rsi, [rip+lora_name]
    mov byte ptr [rsi+rcx-7], 0
    call find_tensor
    test rax, rax
    jz .Lbad
    # Base tensor must precede the adapter.
    lea rdx, [rip+tensors]
    sub rax, rdx
    shr rax, T_SHIFT
    cmp rax, r14
    jae .Lbad
    # rax = base tensor index; reject duplicate targets in this adapter.
    lea rdx, [rip+lora_seen]
    cmp byte ptr [rdx+rax], 0
    jne .Lbad
    mov byte ptr [rdx+rax], 1
    push rax
    lea rsi, [rip+lora_name]
    call model_lora_kind
    test eax, eax
    jz .Lbad
    push rax                        # lookup, convolution, or matmul
    mov rax, [rip+lora_used]
    cmp rax, L_MAX_ADAPTERS*MAX_TENSORS
    jae .Lbad
    inc qword ptr [rip+lora_used]
    imul rax, L_SIZE
    lea rdi, [rip+lora_entries]
    add rdi, rax
    pop rax
    mov [rdi+L_KIND], rax
    mov rax, [rsp]
    shl rax, T_SHIFT
    lea rdx, [rip+tensors]
    add rax, rdx                    # base descriptor
    cmp dword ptr [rax+T_NDIM], 3
    ja .Lbad
    cmp dword ptr [rbx+T_NDIM], 3
    ja .Lbad
    cmp dword ptr [r13+T_NDIM], 3
    ja .Lbad
    mov rcx, [rax+T_DIMS+16]
    test rcx, rcx
    jz .Lbad
    cmp rcx, [rbx+T_DIMS+16]
    jne .Lbad
    cmp rcx, [r13+T_DIMS+16]
    jne .Lbad
    mov [rdi+L_EXPERTS], rcx
    cmp qword ptr [rdi+L_KIND], 3
    jne 1f
    cmp rcx, 1
    jne .Lbad
1:  mov rcx, [rax+T_DIMS]
    test rcx, rcx
    jz .Lbad
    cmp rcx, 8192
    ja .Lbad
    mov [rdi+L_IN], rcx
    mov rdx, [rax+T_DIMS+8]
    test rdx, rdx
    jz .Lbad
    mov [rdi+L_OUT], rdx
    cmp qword ptr [rdi+L_KIND], 2
    je .Llookup_shape
    cmp rcx, [rbx+T_DIMS]
    jne .Lbad
    cmp rdx, [r13+T_DIMS+8]
    jne .Lbad
    mov rcx, [rbx+T_DIMS+8]           # A [in, rank, experts]
    jmp .Lrank
.Llookup_shape:                     # embedding A [rank, vocab], B [rank, width]
    cmp qword ptr [rdi+L_EXPERTS], 1
    jne .Lbad
    cmp rcx, [r13+T_DIMS+8]
    jne .Lbad
    cmp rdx, [rbx+T_DIMS+8]
    jne .Lbad
    mov rcx, [rbx+T_DIMS]
.Lrank:
    test rcx, rcx
    jz .Lbad
    cmp rcx, L_MAX_RANK
    ja .Lbad
    cmp rcx, [r13+T_DIMS]
    jne .Lbad
    mov [rdi+L_RANK], rcx
    vmovss xmm1, [rip+lora_scale]
    mov edx, [rip+lora_alpha]
    test edx, edx
    jz 1f
    vcvtsi2ss xmm0, xmm0, rcx
    vmovd xmm2, edx
    vmulss xmm1, xmm1, xmm2
    vdivss xmm1, xmm1, xmm0
1:  vmovd edx, xmm1
    and edx, 0x7fffffff
    cmp edx, 0x7f800000
    jae .Lbad
    vmovss [rdi+L_SCALE], xmm1
    # Keep native F16/BF16/F32 mappings: no duplicate expert weight arrays.
    mov eax, [rbx+T_TYPE]
    call .Ltype_size
    mov [rdi+L_AT], eax
    imul rdx, [rbx+T_DIMS]
    mov [rdi+L_ASTEP], rdx
    mov rax, [rbx+T_DATA]
    mov [rdi+L_A], rax
    mov eax, [r13+T_TYPE]
    call .Ltype_size
    mov [rdi+L_BT], eax
    imul rdx, [r13+T_DIMS]
    mov [rdi+L_BSTEP], rdx
    mov rax, [r13+T_DATA]
    mov [rdi+L_B], rax
    pop rax                         # base index
    # Append in argument order, skip a zero-scaled delta without changing logits.
    mov edx, [rdi+L_SCALE]
    and edx, 0x7fffffff
    jz .Lcount
    lea rcx, [rip+lora_tails]
    mov rdx, [rcx+rax*8]
    mov [rcx+rax*8], rdi
    test rdx, rdx
    jz 2f
    mov [rdx+L_NEXT], rdi
    jmp 3f
2:  lea rcx, [rip+lora_heads]
    mov [rcx+rax*8], rdi
3:  lea rcx, [rip+lora_ranks]
    mov rdx, [rdi+L_RANK]
    add [rcx+rax*8], rdx
    mov rdx, [rcx+rax*8]
    cmp rdx, [rip+lora_stride]
    jbe .Lcount
    mov [rip+lora_stride], rdx
.Lcount:
    inc rbp
.Lnext:
    inc r12
    jmp .Lpair
.Ldone:
    test rbp, rbp
    jz .Lbad
    lea rax, [rbp+rbp]
    add rax, r14
    cmp rax, [rip+n_tensors]
    jne .Lbad
    mov [rip+n_tensors], r14
    mov [rip+n_kvs], r15
    lea rsi, [rip+l_loaded]
    mov edx, l_loaded_end-l_loaded
    mov edi, 2
    mov eax, SYS_write
    syscall
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

# eax = float type -> rdx = bytes per value, eax preserved.
.Ltype_size:
    mov edx, 4
    cmp eax, GT_F32
    je 1f
    mov edx, 2
    cmp eax, GT_F16
    je 1f
    cmp eax, GT_BF16
    jne .Lbad
1:  ret
.Lbad:
    lea rsi, [rip+l_error]
    jmp die

# rdi = base tensor descriptor -> rax = head of its adapter list or 0.
# Clobbers rax, rdx only.
.globl lora_entry
lora_entry:
    xor eax, eax
    cmp qword ptr [rip+lora_count], 0
    je 1f
    lea rdx, [rip+tensors]
    mov rax, rdi
    sub rax, rdx
    cmp rax, MAX_TENSORS << T_SHIFT
    jae 2f
    shr rax, T_SHIFT
    lea rdx, [rip+lora_heads]
    mov rax, [rdx+rax*8]
1:  ret
2:  xor eax, eax
    ret

# rdi = derived tensor, rsi = original tensor, rdx = u32 row -> original row.
# Share the original output adapter with dynamically remapped draft heads.
# Clobbers caller-saved registers.
.globl lora_alias
lora_alias:
    push rdi
    push rdx
    mov rdi, rsi
    call lora_entry
    pop rdx
    pop rdi
    lea rcx, [rip+tensors]
    sub rdi, rcx
    shr rdi, T_SHIFT
    lea rcx, [rip+lora_heads]
    mov [rcx+rdi*8], rax
    lea rcx, [rip+lora_maps]
    mov [rcx+rdi*8], rdx
    ret

# Dot of f32 activation (rsi) with stored float weight row (rdx).
# edi = type, rcx = length, xmm0 = result. AVX/F16C; handles unaligned tails.
# Clobbers caller-saved registers.
lora_dot:
    cmp edi, GT_F32
    je dot_f32
    # Common GGUF ranks: use the two F16C accumulators without the generic loop.
    cmp edi, GT_F16
    jne .Ldot_generic
    cmp ecx, 16
    je .Ldot_16
    cmp ecx, 32
    je .Ldot_32
.Ldot_generic:
    # Match dot_f32's accumulation order, including the scalar tail.
    vxorps xmm0, xmm0, xmm0
    vxorps xmm1, xmm1, xmm1
    mov rax, rcx
    shr rax, 4
    jz 3f
    cmp edi, GT_F16
    jne 2f
1:  vcvtph2ps ymm2, xmmword ptr [rdx]
    vcvtph2ps ymm3, xmmword ptr [rdx+16]
    vmulps ymm2, ymm2, [rsi]
    vmulps ymm3, ymm3, [rsi+32]
    vaddps ymm0, ymm0, ymm2
    vaddps ymm1, ymm1, ymm3
    add rdx, 32
    add rsi, 64
    dec rax
    jnz 1b
    jmp 3f
2:  vpmovzxwd xmm2, qword ptr [rdx]
    vpmovzxwd xmm3, qword ptr [rdx+8]
    vpmovzxwd xmm4, qword ptr [rdx+16]
    vpmovzxwd xmm5, qword ptr [rdx+24]
    vpslld xmm2, xmm2, 16
    vpslld xmm3, xmm3, 16
    vpslld xmm4, xmm4, 16
    vpslld xmm5, xmm5, 16
    vinsertf128 ymm2, ymm2, xmm3, 1
    vinsertf128 ymm4, ymm4, xmm5, 1
    vmulps ymm2, ymm2, [rsi]
    vmulps ymm4, ymm4, [rsi+32]
    vaddps ymm0, ymm0, ymm2
    vaddps ymm1, ymm1, ymm4
    add rdx, 32
    add rsi, 64
    dec rax
    jnz 2b
3:  vaddps ymm0, ymm0, ymm1
    vextractf128 xmm1, ymm0, 1
    vaddps xmm0, xmm0, xmm1
    vhaddps xmm0, xmm0, xmm0
    vhaddps xmm0, xmm0, xmm0
    and ecx, 15
    jz 6f
4:  movzx eax, word ptr [rdx]
    cmp edi, GT_F16
    jne 5f
    vmovd xmm1, eax
    vcvtph2ps xmm1, xmm1
    jmp 51f
5:  shl eax, 16
    vmovd xmm1, eax
51: vmulss xmm1, xmm1, [rsi]
    vaddss xmm0, xmm0, xmm1
    add rdx, 2
    add rsi, 4
    dec ecx
    jnz 4b
6:  vzeroupper
    ret

.Ldot_32:
    vcvtph2ps ymm0, xmmword ptr [rdx]
    vcvtph2ps ymm1, xmmword ptr [rdx+16]
    vcvtph2ps ymm2, xmmword ptr [rdx+32]
    vcvtph2ps ymm3, xmmword ptr [rdx+48]
    vmulps ymm0, ymm0, [rsi]
    vmulps ymm1, ymm1, [rsi+32]
    vmulps ymm2, ymm2, [rsi+64]
    vmulps ymm3, ymm3, [rsi+96]
    vxorps ymm4, ymm4, ymm4
    vaddps ymm0, ymm4, ymm0
    vaddps ymm1, ymm4, ymm1
    vaddps ymm0, ymm0, ymm2
    vaddps ymm1, ymm1, ymm3
    jmp .Ldot_short_reduce
.Ldot_16:
    vcvtph2ps ymm0, xmmword ptr [rdx]
    vcvtph2ps ymm1, xmmword ptr [rdx+16]
    vmulps ymm0, ymm0, [rsi]
    vmulps ymm1, ymm1, [rsi+32]
    vxorps ymm4, ymm4, ymm4
    vaddps ymm0, ymm4, ymm0
    vaddps ymm1, ymm4, ymm1
.Ldot_short_reduce:
    vaddps ymm0, ymm0, ymm1
    vextractf128 xmm1, ymm0, 1
    vaddps xmm0, xmm0, xmm1
    vhaddps xmm0, xmm0, xmm0
    vhaddps xmm0, xmm0, xmm0
    vzeroupper
    ret

# rdi = one adapter, rsi = x, rdx = scratch, rcx = expert number.
# h = A[expert] * x. Clobbers caller-saved registers.
lora_project:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    mov rbx, rdi
    mov rbp, rsi
    mov r12, rdx
    imul rcx, [rbx+L_RANK]
    imul rcx, [rbx+L_ASTEP]
    mov r13, [rbx+L_A]
    add r13, rcx
    xor r14d, r14d
1:  mov rsi, rbp
    mov rdx, r13
    mov rcx, [rbx+L_IN]
    mov edi, [rbx+L_AT]
    call lora_dot
    vmovss [r12+r14*4], xmm0
    add r13, [rbx+L_ASTEP]
    inc r14
    cmp r14, [rbx+L_RANK]
    jb 1b
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

# rdi = tensor, rsi = first row, rdx = row count.
# Called at mv_seg before it destroys the first row. Clobbers caller-saved registers.
.globl lora_segment
lora_segment:
    mov [rip+lora_seg+8], rsi
    push rdx
    call lora_entry
    pop rdx
    mov [rip+lora_seg], rax
    test rax, rax
    jz 1f
    cmp qword ptr [rax+L_KIND], 1
    jne .Lbad
    cmp qword ptr [rax+L_EXPERTS], 1
    je 1f
    push rdi
    mov rcx, rax
    mov rdi, rdx
    mov rax, rsi
    xor edx, edx
    div qword ptr [rcx+L_OUT]
    cmp rax, [rcx+L_EXPERTS]
    jae .Lbad
    add rdx, rdi
    jc .Lbad
    cmp rdx, [rcx+L_OUT]
    ja .Lbad
    pop rdi
1:  lea rax, [rip+tensors]
    sub rdi, rax
    shr rdi, T_SHIFT
    lea rax, [rip+lora_maps]
    mov rax, [rax+rdi*8]
    mov [rip+lora_seg+16], rax
    ret

# rdi = original f32 activation, rsi = pair index. Copies the segment metadata.
# Clobbers rax, rcx, rdx, rsi.
.globl lora_record
lora_record:
    shl rsi, 5
    lea rcx, [rip+lora_pairs]
    add rcx, rsi
    mov rax, [rip+lora_seg]
    mov [rcx+LP_ENTRY], rax
    test rax, rax
    jz 1f
    mov qword ptr [rip+lora_any], 1
    mov rdx, [rip+lora_seg+8]
    mov [rcx+LP_FIRST], rdx
    mov rdx, [rip+lora_seg+16]
    mov [rcx+LP_MAP], rdx
    mov [rcx+LP_X], rdi
1:  ret

# A projection job for one pair (pool_pair index in rdi).
lora_project_pair:
    push rbx
    push r12
    push r13
    push r14
    mov r12, rdi
    shl r12, 5
    lea rax, [rip+lora_pairs]
    add r12, rax
    mov rbx, [r12+LP_ENTRY]
    test rbx, rbx
    jz 2f
    imul rdi, [rip+lora_stride]
    add rdi, [rip+lora_scratch]
    mov r13, rdi
    xor r14d, r14d
    cmp qword ptr [rbx+L_EXPERTS], 1
    je 1f
    mov rax, [r12+LP_FIRST]
    xor edx, edx
    div qword ptr [rbx+L_OUT]
    mov r14, rax
1:  mov rdi, rbx
    mov rsi, [r12+LP_X]
    mov rdx, r13
    mov rcx, r14
    call lora_project
    mov rax, [rbx+L_RANK]
    lea r13, [r13+rax*4]
    mov rbx, [rbx+L_NEXT]
    test rbx, rbx
    jnz 1b
2:  pop r14
    pop r13
    pop r12
    pop rbx
    ret

# Called once before the existing matmul row job. Prepare A*x and install the
# delta callback, retaining the model's nonlinear/recurrent callback.
# Clobbers caller-saved registers.
.globl lora_prepare
lora_prepare:
    cmp qword ptr [rip+lora_any], 0
    je 2f
    mov rsi, [rip+mv_npair]
    cmp rsi, 1
    jne 1f
    xor edi, edi
    call lora_project_pair
    jmp 3f
1:  lea rdi, [rip+lora_project_pair]
    call pool_pair
3:  mov rax, [rip+mv_post]
    mov [rip+lora_post], rax
    lea rax, [rip+lora_after]
    mov [rip+mv_post], rax
2:  ret

# rbp = kernel view, rcx = pair pointer, rsi = first local row, rdx = end.
# Add the delta, then invoke the original post-op with the same bounds.
lora_after:
    push rsi
    push rdx
    push rbx
    push r12
    push r13
    push r14
    push r15
    lea rax, [rip+mv_pairs]
    sub rcx, rax
    lea rax, [rip+lora_pairs]
    lea r12, [rax+rcx]
    mov rbx, [r12+LP_ENTRY]
    test rbx, rbx
    jz 4f
    shr rcx, 5
    imul rcx, [rip+lora_stride]
    add rcx, [rip+lora_scratch]
    mov r13, rcx
    mov r15, rdx
1:  mov r14, [rsp+6*8]             # original first row
2:  mov rax, [r12+LP_FIRST]
    add rax, r14
    mov rcx, [r12+LP_MAP]
    test rcx, rcx
    jz 3f
    mov eax, [rcx+rax*4]
3:  imul rax, [rbx+L_BSTEP]
    mov rdx, [rbx+L_B]
    add rdx, rax
    mov rsi, r13
    mov rcx, [rbx+L_RANK]
    mov edi, [rbx+L_BT]
    call lora_dot
    vmulss xmm0, xmm0, [rbx+L_SCALE]
    mov rax, [rbp+SEG_Y]
    vaddss xmm0, xmm0, [rax+r14*4]
    vmovss [rax+r14*4], xmm0
    inc r14
    cmp r14, r15
    jb 2b
    mov rax, [rbx+L_RANK]
    lea r13, [r13+rax*4]
    mov rbx, [rbx+L_NEXT]
    test rbx, rbx
    jnz 1b
4:  pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    pop rdx
    pop rsi
    mov rax, [rip+lora_post]
    test rax, rax
    jnz 5f
    ret
5:  jmp rax

# Read one native float value at rdx with edi = type -> xmm0.
# Clobbers eax, xmm0 only.
.Lread:
    cmp edi, GT_F32
    jne 1f
    vmovss xmm0, [rdx]
    ret
1:  movzx eax, word ptr [rdx]
    cmp edi, GT_F16
    jne 2f
    vmovd xmm0, eax
    vcvtph2ps xmm0, xmm0
    ret
2:  shl eax, 16
    vmovd xmm0, eax
    ret

# rdi = lookup tensor, rsi = row, rdx = dequantized base embedding.
# Apply A[row] * B^T to that embedding. Clobbers caller-saved registers.
.globl lora_lookup
lora_lookup:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    mov r12, rsi
    mov r13, rdx
    call lora_entry
    mov rbx, rax
    test rbx, rbx
    jz 5f
    cmp qword ptr [rbx+L_KIND], 2
    jne .Lbad
    mov rbp, rsp
1:  mov rax, [rbx+L_RANK]
    shl rax, 2
    sub rsp, rax
    mov r14, r12
    imul r14, [rbx+L_ASTEP]
    add r14, [rbx+L_A]
    mov edi, [rbx+L_AT]
    mov eax, edi
    call .Ltype_size
    mov r15, rdx
    xor ecx, ecx
2:  mov rdx, r14
    call .Lread
    vmovss [rsp+rcx*4], xmm0
    add r14, r15
    inc rcx
    cmp rcx, [rbx+L_RANK]
    jb 2b
    xor r14d, r14d
    mov r15, [rbx+L_B]
3:  mov edi, [rbx+L_BT]
    mov rsi, rsp
    mov rdx, r15
    mov rcx, [rbx+L_RANK]
    call lora_dot
    vmulss xmm0, xmm0, [rbx+L_SCALE]
    vaddss xmm0, xmm0, [r13+r14*4]
    vmovss [r13+r14*4], xmm0
    add r15, [rbx+L_BSTEP]
    inc r14
    cmp r14, [rbx+L_IN]
    jb 3b
    mov rsp, rbp
    mov rbx, [rbx+L_NEXT]
    test rbx, rbx
    jnz 1b
5:  pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

# Materialize only the tiny depthwise convolution matrices at load time.
# The convolution consumes raw weights instead of the matmul API.
.Lmerge_convs:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    xor r12d, r12d
1:  cmp r12, [rip+n_tensors]
    jae 9f
    lea rax, [rip+lora_heads]
    mov rbx, [rax+r12*8]
    test rbx, rbx
    jz 8f
    cmp qword ptr [rbx+L_KIND], 3
    jne 8f
    mov rbp, r12
    shl rbp, T_SHIFT
    lea rax, [rip+tensors]
    add rbp, rax
    cmp qword ptr [rbx+L_IN], 4
    jne .Lbad
    mov rdi, rbp
    call tensor_count
    lea rdi, [rax*4]
    push rax
    call alloc
    pop rcx
    mov r13, rax
    mov rdx, rax
    mov rsi, [rbp+T_DATA]
    mov edi, [rbp+T_TYPE]
    call dequant
    mov [rbp+T_DATA], r13
    mov dword ptr [rbp+T_TYPE], GT_F32
    sub rsp, 16
    xor r14d, r14d
2:  vxorps xmm0, xmm0, xmm0
    vmovups [rsp], xmm0
    mov dword ptr [rsp+r14*4], 0x3f800000
    mov rdi, rbx
    mov rsi, rsp
    mov rdx, [rip+lora_scratch]
    xor ecx, ecx
    call lora_project
    xor r15d, r15d
3:  mov rdx, r15
    imul rdx, [rbx+L_BSTEP]
    add rdx, [rbx+L_B]
    mov rsi, [rip+lora_scratch]
    mov edi, [rbx+L_BT]
    mov rcx, [rbx+L_RANK]
    call lora_dot
    vmulss xmm0, xmm0, [rbx+L_SCALE]
    mov rax, r15
    shl rax, 4
    lea rax, [rax+r13]
    vaddss xmm0, xmm0, [rax+r14*4]
    vmovss [rax+r14*4], xmm0
    inc r15
    cmp r15, [rbx+L_OUT]
    jb 3b
    inc r14
    cmp r14, 4
    jb 2b
    mov rbx, [rbx+L_NEXT]
    test rbx, rbx
    jz 4f
    xor r14d, r14d
    jmp 2b
4:  add rsp, 16
    lea rax, [rip+lora_heads]
    mov qword ptr [rax+r12*8], 0
8:  inc r12
    jmp 1b
9:  pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret
