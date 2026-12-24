# The model.  AArch64; follows src/model.s.  So far only the names of its tensors and
# model_lora_kind, which the adapters need; the forward pass is A6 (docs/arm64.md).
.include "defs.inc"

.equ N_SFX, 43
.equ X_HAN, 0
.equ X_HAD, 1
.equ X_HAU, 2
.equ X_HFN, 3
.equ X_HFD, 4
.equ X_HFU, 5
.equ X_FGI, 6
.equ X_FGIS, 7
.equ X_FGE, 8
.equ X_FUE, 9
.equ X_FDE, 10
.equ X_FGS, 11
.equ X_FUS, 12
.equ X_FDS, 13
.equ X_QKVG, 14
.equ X_CONV, 15
.equ X_DTB, 16
.equ X_SSA, 17
.equ X_BA, 18
.equ X_SSN, 19
.equ X_SSO, 20
.equ X_AQ, 21
.equ X_AK, 22
.equ X_AV, 23
.equ X_AO, 24
.equ X_AQN, 25
.equ X_AKN, 26
.equ X_PK, 27
.equ X_PV, 28
.equ X_PNK, 29
.equ X_PNQ, 30
.equ X_PNC, 31
.equ X_PCONV, 32
.equ X_IQP, 33
.equ X_IKP, 34
.equ X_IQN, 35
.equ X_IKN, 36
.equ X_NEH, 37
.equ X_NEN, 38
.equ X_NHN, 39
.equ X_NHCN, 40
.equ X_NHCD, 41
.equ X_NHCU, 42
.equ LORA_HC, (1<<X_HAD)|(1<<X_HAU)|(1<<X_HFD)|(1<<X_HFU)
.equ LORA_FFN, (1<<X_FGI)|(1<<X_FGIS)|(1<<X_FGE)|(1<<X_FUE)|(1<<X_FDE)|(1<<X_FGS)|(1<<X_FUS)|(1<<X_FDS)
.equ LORA_ATTN, (1<<X_QKVG)|(1<<X_BA)|(1<<X_SSO)|(1<<X_AQ)|(1<<X_AK)|(1<<X_AV)|(1<<X_AO)|(1<<X_IQP)|(1<<X_IKP)
.equ LORA_PLE_MTP, (1<<X_PK)|(1<<X_PV)|(1<<X_NEH)|(1<<X_NHCD)|(1<<X_NHCU)
.equ LORA_MATS, LORA_HC|LORA_FFN|LORA_ATTN|LORA_PLE_MTP

.section .rodata
sx0:  .asciz "hc_attn_norm.weight"
sx1:  .asciz "hc_attn_down_inject.weight"
sx2:  .asciz "hc_attn_up.weight"
sx3:  .asciz "hc_ffn_norm.weight"
sx4:  .asciz "hc_ffn_down_inject.weight"
sx5:  .asciz "hc_ffn_up.weight"
sx6:  .asciz "ffn_gate_inp.weight"
sx7:  .asciz "ffn_gate_inp_shexp.weight"
sx8:  .asciz "ffn_gate_exps.weight"
sx9:  .asciz "ffn_up_exps.weight"
sx10: .asciz "ffn_down_exps.weight"
sx11: .asciz "ffn_gate_shexp.weight"
sx12: .asciz "ffn_up_shexp.weight"
sx13: .asciz "ffn_down_shexp.weight"
sx14: .asciz "attn_qkv_gate.weight"
sx15: .asciz "ssm_conv1d.weight"
sx16: .asciz "ssm_dt.bias"
sx17: .asciz "ssm_a"
sx18: .asciz "ssm_beta_alpha.weight"
sx19: .asciz "ssm_norm.weight"
sx20: .asciz "ssm_out.weight"
sx21: .asciz "attn_q.weight"
sx22: .asciz "attn_k.weight"
sx23: .asciz "attn_v.weight"
sx24: .asciz "attn_output.weight"
sx25: .asciz "attn_q_norm.weight"
sx26: .asciz "attn_k_norm.weight"
sx27: .asciz "ple_key.weight"
sx28: .asciz "ple_value.weight"
sx29: .asciz "ple_norm_key.weight"
sx30: .asciz "ple_norm_query.weight"
sx31: .asciz "ple_norm_conv.weight"
sx32: .asciz "ple_conv1d.weight"
sx33: .asciz "indexer.q_proj.weight"
sx34: .asciz "indexer.k_proj.weight"
sx35: .asciz "indexer.q_norm.weight"
sx36: .asciz "indexer.k_norm.weight"
sx37: .asciz "nextn.eh_proj.weight"
sx38: .asciz "nextn.enorm.weight"
sx39: .asciz "nextn.hnorm.weight"
sx40: .asciz "nextn.hc_head_norm.weight"
sx41: .asciz "nextn.hc_head_down.weight"
sx42: .asciz "nextn.hc_head_up.weight"
.balign 8
sfx_tab:    .quad sx0, sx1, sx2, sx3, sx4, sx5, sx6, sx7, sx8, sx9, sx10, sx11, sx12, sx13
            .quad sx14, sx15, sx16, sx17, sx18, sx19, sx20, sx21, sx22, sx23, sx24, sx25, sx26
            .quad sx27, sx28, sx29, sx30, sx31, sx32, sx33, sx34, sx35, sx36
            .quad sx37, sx38, sx39, sx40, sx41, sx42
# global tensors, in the order of the g_* slots
gn0:  .asciz "token_embd.weight"
gn1:  .asciz "output.weight"
gn2:  .asciz "output_hc_norm.weight"
gn3:  .asciz "output_hc_down.weight"
gn4:  .asciz "output_hc_up.weight"
gn5:  .asciz "per_layer_token_embd.weight"
.balign 8
gn_tab:     .quad gn0, gn1, gn2, gn3, gn4, gn5

.text
# rsi = adapter target name (NUL-terminated).
# eax = 1 matmul, 2 embedding lookup, 3 convolution, 0 unsupported.
# Clobbers caller-saved registers.
.globl model_lora_kind
model_lora_kind:
    stp x30, rbx, [sp, #-32]!
    str r12, [sp, #16]
    mov r12, rsi
    mov ebx, #0
1:  LA rax, gn_tab
    ldr rdi, [rax, rbx, lsl #3]
    mov rsi, r12
    bl str_eq
    b.eq 2f
    add ebx, ebx, #1
    cmp ebx, #6
    b.lo 1b
    b 3f
2:  mov eax, #2
    cbz ebx, 9f
    cmp ebx, #5
    b.eq 9f
    mov eax, #0
    cmp ebx, #2
    b.eq 9f
    mov eax, #1
    b 9f
3:  mov rsi, r12
    ldr t0w, [rsi]
    mov t1w, #0x6c62                // "blk."
    movk t1w, #0x2e6b, lsl #16
    cmp t0w, t1w
    b.ne 8f
    add rsi, rsi, #4
    ldrb eax, [rsi]
    sub eax, eax, #48
    cmp eax, #9
    b.hi 8f
    mov ecx, #0
    mov t1w, #10
4:  ldrb eax, [rsi]
    sub eax, eax, #48
    cmp eax, #9
    b.hi 5f
    madd ecx, ecx, t1w, eax
    cmp ecx, #40
    b.hi 8f
    add rsi, rsi, #1
    b 4b
5:  ldrb t0w, [rsi]
    cmp t0w, #46                    // '.'
    b.ne 8f
    add r12, rsi, #1
    mov ebx, #0
6:  LA rax, sfx_tab
    ldr rdi, [rax, rbx, lsl #3]
    mov rsi, r12
    bl str_eq
    b.eq 7f
    add ebx, ebx, #1
    cmp ebx, #N_SFX
    b.lo 6b
    b 8f
7:  mov eax, #3
    cmp ebx, #X_CONV
    b.eq 9f
    cmp ebx, #X_PCONV
    b.eq 9f
    ldr rax, =LORA_MATS
    lsr rax, rax, rbx
    and eax, eax, #1
    b 9f
8:  mov eax, #0
9:  ldr r12, [sp, #16]
    ldp x30, rbx, [sp], #32
    ret
.ltorg
