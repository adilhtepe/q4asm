# Dequantization of the tensor formats used by the model to f32.
# Element order and arithmetic order follow ggml (dequantize_row_* in ggml-quants.c).
# AArch64; follows src/dequant.s.  The vectors are four floats or four words wide, as there
# (xmm0 .. xmm7 are v0 .. v7 here); a shift to the right by a variable count is a shift
# to the left by its negative (ushl).  Every float operation is the one of src/, in its
# order, and none is fused, so the values are the same bit for bit.
.include "defs.inc"

.section .rodata
.balign 16
iq4nl_tab:  .byte -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
e_dqtype:   .asciz "q4asm: no dequantizer for this tensor type\n"

.text
.globl dequant

# edi = ggml type, rsi = source, rdx = destination (f32), rcx = element count.
# The count must be a multiple of the block size of the type (256 covers all of them).
# Clobbers rax, rcx, rdx, rsi, rdi, r8-r11, v0-v7, v16-v21.
dequant:
    cmp edi, #GT_F32
    b.eq dq_f32
    cmp edi, #GT_F16
    b.eq dq_f16
    cmp edi, #GT_BF16
    b.eq dq_bf16
    cmp edi, #GT_Q8_0
    b.eq dq_q8_0
    cmp edi, #GT_Q4_K
    b.eq dq_q4_k
    cmp edi, #GT_Q5_K
    b.eq dq_q5_k
    cmp edi, #GT_Q6_K
    b.eq dq_q6_k
    cmp edi, #GT_IQ4_NL
    b.eq dq_iq4_nl
    LA rsi, e_dqtype
    b die

dq_f32:
    mov rdi, rdx
    cbz rcx, 2f
1:  ldr t0w, [rsi], #4
    str t0w, [rdi], #4
    subs rcx, rcx, #1
    b.ne 1b
2:  ret

dq_f16:
    lsr rcx, rcx, #3
    cbz rcx, 2f
1:  ldr q0, [rsi], #16
    fcvtl2 v1.4s, v0.8h
    fcvtl v0.4s, v0.4h
    stp q0, q1, [rdx], #32
    subs rcx, rcx, #1
    b.ne 1b
2:  ret

# bf16 is the upper half of an f32
dq_bf16:
    lsr rcx, rcx, #2
    cbz rcx, 2f
1:  ldr d0, [rsi], #8
    shll v0.4s, v0.4h, #16
    str q0, [rdx], #16
    subs rcx, rcx, #1
    b.ne 1b
2:  ret

# block of 32: f16 d, int8 q[32]            x = d * q
dq_q8_0:
    lsr rcx, rcx, #5
    cbz rcx, 3f
1:  ldr h6, [rsi]
    fcvt s6, h6
    dup v6.4s, v6.s[0]
    mov eax, #0
2:  add t0, rsi, rax
    ldur s0, [t0, #2]
    sxtl v0.8h, v0.8b
    sxtl v0.4s, v0.4h
    scvtf v0.4s, v0.4s
    fmul v0.4s, v0.4s, v6.4s
    add t0, rdx, rax, lsl #2
    str q0, [t0]
    add eax, eax, #4
    cmp eax, #32
    b.lo 2b
    add rsi, rsi, #34
    add rdx, rdx, #128
    subs rcx, rcx, #1
    b.ne 1b
3:  ret

# Scale and minimum of sub-block j (0..7) from the 12 packed bytes at r8.
# in: r10d = j   out: eax = scale, r11d = minimum   clobbers edi
k4_scale_min:
    add t0, r8, r10
    cmp r10d, #4
    b.hs 1f
    ldrb eax, [t0]
    and eax, eax, #63
    ldrb r11d, [t0, #4]
    and r11d, r11d, #63
    ret
1:  ldrb eax, [t0, #4]
    mov r11d, eax
    and eax, eax, #15
    lsr r11d, r11d, #4
    ldurb edi, [t0, #-4]
    lsr edi, edi, #6
    lsl edi, edi, #4
    orr eax, eax, edi
    ldrb edi, [t0]
    lsr edi, edi, #6
    lsl edi, edi, #4
    orr r11d, r11d, edi
    ret

# block of 256: f16 d, f16 dmin, u8 scales[12], u8 qs[128]
# 8 sub-blocks of 32:  x = (d * sc) * q - (dmin * m),  q = 4-bit
dq_q4_k:
    lsr rcx, rcx, #8
    cbz rcx, 4f
    PUSH x30
    movi v16.4s, #15
1:  ldr h6, [rsi]
    fcvt s6, h6
    ldr h7, [rsi, #2]
    fcvt s7, h7
    add r8, rsi, #4
    mov r10d, #0
2:  bl k4_scale_min
    scvtf s0, eax
    fmul s0, s0, s6
    dup v0.4s, v0.s[0]
    scvtf s1, r11d
    fmul s1, s1, s7
    dup v1.4s, v1.s[0]
    lsr eax, r10d, #1
    lsl eax, eax, #5
    add r9, rsi, rax
    add r9, r9, #16                 // the 32 bytes shared by sub-blocks 2i and 2i+1
    and eax, r10d, #1
    lsl eax, eax, #2
    neg t0w, eax
    dup v5.4s, t0w                  // low nibble for even j, high nibble for odd j
    mov eax, #0
3:  ldr s2, [r9, rax]
    uxtl v2.8h, v2.8b
    uxtl v2.4s, v2.4h
    ushl v2.4s, v2.4s, v5.4s
    and v2.16b, v2.16b, v16.16b
    scvtf v2.4s, v2.4s
    fmul v2.4s, v2.4s, v0.4s
    fsub v2.4s, v2.4s, v1.4s
    add t0, rdx, rax, lsl #2
    str q2, [t0]
    add eax, eax, #4
    cmp eax, #32
    b.lo 3b
    add rdx, rdx, #128
    add r10d, r10d, #1
    cmp r10d, #8
    b.lo 2b
    add rsi, rsi, #144
    subs rcx, rcx, #1
    b.ne 1b
    POP x30
4:  ret

# block of 256: f16 d, f16 dmin, u8 scales[12], u8 qh[32], u8 qs[128]
# as Q4_K with a fifth bit: bit j of qh[l] for sub-block j
dq_q5_k:
    lsr rcx, rcx, #8
    cbz rcx, 4f
    PUSH x30
    movi v16.4s, #15
    movi v17.4s, #1
1:  ldr h6, [rsi]
    fcvt s6, h6
    ldr h7, [rsi, #2]
    fcvt s7, h7
    add r8, rsi, #4
    mov r10d, #0
2:  bl k4_scale_min
    scvtf s0, eax
    fmul s0, s0, s6
    dup v0.4s, v0.s[0]
    scvtf s1, r11d
    fmul s1, s1, s7
    dup v1.4s, v1.s[0]
    lsr eax, r10d, #1
    lsl eax, eax, #5
    add r9, rsi, rax
    add r9, r9, #48
    and eax, r10d, #1
    lsl eax, eax, #2
    neg t0w, eax
    dup v5.4s, t0w
    neg t0w, r10d
    dup v4.4s, t0w                  // bit number inside qh
    add t1, rsi, #16                // qh
    mov eax, #0
3:  ldr s2, [r9, rax]
    uxtl v2.8h, v2.8b
    uxtl v2.4s, v2.4h
    ushl v2.4s, v2.4s, v5.4s
    and v2.16b, v2.16b, v16.16b
    ldr s3, [t1, rax]
    uxtl v3.8h, v3.8b
    uxtl v3.4s, v3.4h
    ushl v3.4s, v3.4s, v4.4s
    and v3.16b, v3.16b, v17.16b
    shl v3.4s, v3.4s, #4
    orr v2.16b, v2.16b, v3.16b
    scvtf v2.4s, v2.4s
    fmul v2.4s, v2.4s, v0.4s
    fsub v2.4s, v2.4s, v1.4s
    add t0, rdx, rax, lsl #2
    str q2, [t0]
    add eax, eax, #4
    cmp eax, #32
    b.lo 3b
    add rdx, rdx, #128
    add r10d, r10d, #1
    cmp r10d, #8
    b.lo 2b
    add rsi, rsi, #176
    subs rcx, rcx, #1
    b.ne 1b
    POP x30
4:  ret

# block of 256: u8 ql[128], u8 qh[64], int8 scales[16], f16 d
# 16 sub-blocks of 16:  x = (d * sc[j]) * (q - 32),  q = 6-bit
# sub-block j: c = j>>3, jj = j&7, k = jj>>1, h = jj&1
#   low 4 bits : ql[64c + 16h + 32(k&1) + t] >> 4(k>>1)
#   high 2 bits: qh[32c + 16h + t] >> 2k
dq_q6_k:
    lsr rcx, rcx, #8
    cbz rcx, 4f
    movi v16.4s, #15
    movi v18.4s, #3
    movi v19.4s, #32
1:  ldr h6, [rsi, #208]
    fcvt s6, h6
    mov r10d, #0
2:  add t0, rsi, r10
    ldrsb eax, [t0, #192]
    scvtf s0, eax
    fmul s0, s0, s6
    dup v0.4s, v0.s[0]
    lsr r8d, r10d, #3               // c
    and r9d, r10d, #7               // jj
    and r11d, r9d, #1
    lsl r11d, r11d, #4              // 16h
    lsr r9d, r9d, #1                // k
    lsl eax, r8d, #5
    add eax, eax, r11d
    add rdi, rsi, rax
    add rdi, rdi, #128              // qh bytes
    lsl eax, r8d, #6
    add eax, eax, r11d
    and r8d, r9d, #1
    lsl r8d, r8d, #5
    add eax, eax, r8d
    add r8, rsi, rax                // ql bytes
    lsr eax, r9d, #1
    lsl eax, eax, #2
    neg t0w, eax
    dup v5.4s, t0w                  // nibble shift
    lsl eax, r9d, #1
    neg t0w, eax
    dup v4.4s, t0w                  // qh shift
    mov eax, #0
3:  ldr s2, [r8, rax]
    uxtl v2.8h, v2.8b
    uxtl v2.4s, v2.4h
    ushl v2.4s, v2.4s, v5.4s
    and v2.16b, v2.16b, v16.16b
    ldr s3, [rdi, rax]
    uxtl v3.8h, v3.8b
    uxtl v3.4s, v3.4h
    ushl v3.4s, v3.4s, v4.4s
    and v3.16b, v3.16b, v18.16b
    shl v3.4s, v3.4s, #4
    orr v2.16b, v2.16b, v3.16b
    sub v2.4s, v2.4s, v19.4s
    scvtf v2.4s, v2.4s
    fmul v2.4s, v2.4s, v0.4s
    add t0, rdx, rax, lsl #2
    str q2, [t0]
    add eax, eax, #4
    cmp eax, #16
    b.lo 3b
    add rdx, rdx, #64
    add r10d, r10d, #1
    cmp r10d, #16
    b.lo 2b
    add rsi, rsi, #210
    subs rcx, rcx, #1
    b.ne 1b
4:  ret

# block of 32: f16 d, u8 qs[16]     x[i] = d * tab[qs[i] & 15], x[16+i] = d * tab[qs[i] >> 4]
dq_iq4_nl:
    lsr rcx, rcx, #5
    cbz rcx, 4f
    LA t0, iq4nl_tab
    ldr q7, [t0]
    movi v20.16b, #15
    movi v21.16b, #0
1:  ldr h6, [rsi]
    fcvt s6, h6
    dup v6.4s, v6.s[0]
    ldur q2, [rsi, #2]
    and v3.16b, v2.16b, v20.16b
    tbl v3.16b, {v7.16b}, v3.16b    // values of the low nibbles
    ushr v4.16b, v2.16b, #4
    tbl v4.16b, {v7.16b}, v4.16b    // values of the high nibbles
    mov eax, #0
2:  sxtl v0.8h, v3.8b
    sxtl v0.4s, v0.4h
    scvtf v0.4s, v0.4s
    fmul v0.4s, v0.4s, v6.4s
    add t0, rdx, rax, lsl #2
    str q0, [t0]
    sxtl v0.8h, v4.8b
    sxtl v0.4s, v0.4h
    scvtf v0.4s, v0.4s
    fmul v0.4s, v0.4s, v6.4s
    str q0, [t0, #64]
    ext v3.16b, v3.16b, v21.16b, #4
    ext v4.16b, v4.16b, v21.16b, #4
    add eax, eax, #4
    cmp eax, #16
    b.lo 2b
    add rsi, rsi, #18
    add rdx, rdx, #128
    subs rcx, rcx, #1
    b.ne 1b
4:  ret
