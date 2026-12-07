# Vector kernels and the matrix-vector product on quantized tensors.
.include "defs.inc"

.bss
.balign 32
.lcomm rowbuf, 16384*4              # one dequantized weight row

.section .rodata
# per ggml type: elements per block, bytes per block (0 = type not supported)
.balign 4
blk_elems:  .long 1, 1, 0, 0, 0, 0, 0, 0, 32, 0, 0, 0, 256, 256, 256, 0, 0, 0, 0, 0, 32
            .long 0, 0, 0, 0, 0, 0, 0, 0, 0, 1
blk_bytes:  .long 4, 2, 0, 0, 0, 0, 0, 0, 34, 0, 0, 0, 144, 176, 210, 0, 0, 0, 0, 0, 18
            .long 0, 0, 0, 0, 0, 0, 0, 0, 0, 2

.text
.globl dot_f32, type_row_bytes, linear, linear_at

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
linear:
    xor ecx, ecx
    mov r8, [rdi+T_DIMS+8]
    # fall through

# y[r] = dot(row(first + r), x), r = 0 .. count-1.  Rows are counted across all higher
# dimensions, so expert e of a [n_in, n_out, n_expert] tensor starts at row e * n_out.
# rdi = tensor entry, rsi = x, rdx = y, rcx = first row, r8 = row count.
linear_at:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    mov r12, rdi
    mov r13, rsi
    mov r14, rdx
    mov rbx, r8
    mov r15, rcx
    mov edi, [r12+T_TYPE]
    mov rsi, [r12+T_DIMS]
    call type_row_bytes
    mov rbp, rax
    imul r15, rbp
    add r15, [r12+T_DATA]
1:  test rbx, rbx
    jz 2f
    mov edi, [r12+T_TYPE]
    mov rsi, r15
    lea rdx, [rip+rowbuf]
    mov rcx, [r12+T_DIMS]
    call dequant
    lea rsi, [rip+rowbuf]
    mov rdx, r13
    mov rcx, [r12+T_DIMS]
    call dot_f32
    vmovss [r14], xmm0
    add r14, 4
    add r15, rbp
    dec rbx
    jmp 1b
2:  pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret
