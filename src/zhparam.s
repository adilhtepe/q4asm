# The numbers of the model that the engine has as constants of its source (SPEC.md 0.2,
# 7.1 and 10: widths, counts of heads, experts and blocks, which blocks have full
# attention, the constants of rope and of the PLE hash), against the metadata of the
# model file.  The forward pass computes with the constants whatever the file says, so a
# file that states another number would be run with the wrong one: model_init comes here
# first, and the program stops at the first key of hp_tab whose value differs, naming
# the key, what the file has and what the engine is built for (R4).
#
# A key that the file does not have is not checked: the file then states nothing that
# the engine contradicts, and its tensors still have to have the engine's shapes
# (model_init).  A number may have any integer type of GGUF; a float must be a float32
# and the architecture a string.  Not in the table: context_length (the engine has a
# limit of its own, MAX_CTX, below the model's), general.sampling.* and
# ple.image_token_id (not used for text, SPEC.md 13).
#
# The table is a second copy of the numbers: only N_BLK and the three tables of the PLE
# hash are the ones the forward pass uses.  A constant that is changed in model.s has to
# be changed here too; that the forward pass has the right ones, T-FWD shows.
#
# The table holds of every key the FNV-1a hash of its bytes (32 bits) and not its text:
# the text is in the file, and what lies behind the code of the program is kept short,
# since the constants and variables of every file move by a page when that code reaches
# the next one (this file, ztok.s and zzio.s together did, D90).  A key of
# the file is one of the table when the hashes are equal (another key has the hash of
# one of the 38 with a chance of 1 in 10^8, and the program then stops with a message
# that names it); the macros below compute the hash from the key as it is written here.
#
# The code and its constants lie in a section of their own, which the linker puts behind
# .text: the name of this file sorts before zk_*.s, and in .text it would move their
# kernels (see zenv.s on where code may lie).  No variables: the message is built on the
# stack.
.include "defs.inc"

.equ N_BLK, 41                      # as in model.s: the blocks, the draft block (40) among them
.equ HPK_INT, 1                     # kinds of entries of hp_tab; from HPK_F32 on the entry
.equ HPK_BLK, 2                     # holds the place of the engine's value in hp_dat
.equ HPK_F32, 3
.equ HPK_STR, 4
.equ HPK_A8, 5
.equ HPK_A64, 6

# The codes of the characters a key is written with, for the hash.
.set .Lhp_n, 'a'
.irpc c, abcdefghijklmnopqrstuvwxyz
    .set .Lhp_c_\c, .Lhp_n
    .set .Lhp_n, .Lhp_n + 1
.endr
.set .Lhp_n, '0'
.irpc c, 0123456789
    .set .Lhp_c_\c, .Lhp_n
    .set .Lhp_n, .Lhp_n + 1
.endr
.set .Lhp_c_., '.'
.set .Lhp_c__, '_'

# An entry of hp_tab (8 bytes): the hash of the key, the kind, three bytes of the kind.
.macro HP_ENT kind, key, b0, b1=0, b2=0
    .set .Lhp_h, 2166136261
    .irpc c, \key
        .set .Lhp_h, ((.Lhp_h ^ .Lhp_c_\c) * 16777619) & 0xffffffff
    .endr
    .long .Lhp_h
    .byte \kind, \b0, \b1, \b2
.endm
# A whole number below 2^24.
.macro HP_INT key, want
    HP_ENT HPK_INT, "\key", (\want)&255, ((\want)>>8)&255, (\want)>>16
.endm
# An array with a whole number below 256 for each of the N_BLK blocks: lin for a block
# with linear attention, att for one with full attention (block i with i mod 4 = 3, and
# the draft block: the rule of model_init).
.macro HP_BLK key, lin, att
    HP_ENT HPK_BLK, "\key", \lin, \att
.endm
# The other kinds: at is the engine's value in hp_dat.  HPK_F32: a float32.  HPK_STR: a
# zero-terminated string.  HPK_A8: an array of whole numbers below 256, their number in a
# byte and then the numbers.  HPK_A64: an array of whole numbers of 64 bits, their number
# in a byte and then the distance (32 bits) from there to the numbers (in model.s).
.macro HP_AT kind, key, at
    HP_ENT \kind, "\key", \at-hp_dat
.endm

# Append one of the texts of this file's messages.
.macro SAY text
    mov al, \text-hp_head
    call hp_say
.endm

.section zcode,"ax",@progbits
hp_head:    .asciz "q4asm: the model file has "
hp_is:      .asciz " = "
hp_for:     .asciz ", this engine is built for "
hp_with:    .asciz " with "
hp_vals:    .asciz " values"
hp_type:    .asciz " of GGUF type "
hp_noread:  .asciz ", a type this engine does not read for it"
hp_nan:     .asciz "no finite number"
hp_size:    .byte 1, 129, 2, 130, 4, 132, 0, 1, 0, 0, 8, 136   # bytes of the GGUF types 0 .. 11;
                                    # 128 more: signed; 0: no whole number (7 is bool)
hp_dat:
hp_arch:    .asciz "qwen4exp"
hp_eps:     .float 1.0e-6                       # f_eps of model.s
hp_base:    .float 1.0e7                        # f_theta of model.s is powf(1e7, -2/64)
hp_sect:    .byte 4, 11, 11, 10, 0              # SPEC.md 10
hp_lay:     .byte 1, 1                          # the PLE is in block 1
hp_mul:     .byte 3
            .long ple_mul - .
hp_off:     .byte 16
            .long ple_off - .
hp_voc:     .byte 16
            .long ple_voc - .

hp_tab:
    HP_AT  HPK_STR, "general.architecture", hp_arch
    HP_INT "qwen4exp.block_count", N_BLK
    HP_INT "qwen4exp.nextn_predict_layers", 1   # the draft block is the last block
    HP_INT "qwen4exp.embedding_length", 2048    # D
    HP_INT "qwen4exp.embedding_length_per_layer_input", 128
    HP_INT "qwen4exp.full_attention_interval", 4
    HP_INT "qwen4exp.expert_count", 256
    HP_INT "qwen4exp.expert_used_count", 8
    HP_INT "qwen4exp.expert_feed_forward_length", 512
    HP_INT "qwen4exp.expert_shared_feed_forward_length", 512
    HP_INT "qwen4exp.attention.head_count", 16
    HP_INT "qwen4exp.attention.head_count_kv", 2
    HP_INT "qwen4exp.attention.key_length", 256
    HP_INT "qwen4exp.attention.value_length", 256
    HP_AT  HPK_F32, "qwen4exp.attention.layer_norm_rms_epsilon", hp_eps
    HP_BLK "qwen4exp.attention.recurrent_layers", 1, 0
    HP_BLK "qwen4exp.attention.compress_ratios", 0, 4
    HP_INT "qwen4exp.attention.indexer.head_count", 4
    HP_INT "qwen4exp.attention.indexer.key_length", 128
    HP_INT "qwen4exp.attention.indexer.top_k", 2048
    HP_INT "qwen4exp.rope.dimension_count", 64
    HP_AT  HPK_A8, "qwen4exp.rope.dimension_sections", hp_sect
    HP_AT  HPK_F32, "qwen4exp.rope.freq_base", hp_base
    HP_INT "qwen4exp.ssm.conv_kernel", 4
    HP_INT "qwen4exp.ssm.state_size", 128
    HP_INT "qwen4exp.ssm.group_count", 16
    HP_INT "qwen4exp.ssm.time_step_rank", 32
    HP_INT "qwen4exp.ssm.inner_size", 4096
    HP_INT "qwen4exp.hyper_connection.count", 4
    HP_INT "qwen4exp.hyper_connection.low_rank", 256
    HP_AT  HPK_A8, "qwen4exp.ple.layers", hp_lay
    HP_INT "qwen4exp.ple.ngram_size", 3
    HP_INT "qwen4exp.ple.heads_per_ngram", 8
    HP_INT "qwen4exp.ple.conv_kernel", 4
    HP_INT "qwen4exp.ple.eos_token_id", 248044  # PLE_EOS
    HP_AT  HPK_A64, "qwen4exp.ple.layer_multipliers", hp_mul
    HP_AT  HPK_A64, "qwen4exp.ple.head_offsets", hp_off
    HP_AT  HPK_A64, "qwen4exp.ple.head_vocab_sizes", hp_voc
hp_end:

.globl hp_check

# From model_init (model.s), in the place of its "push rbx", "push r12", "push r13".
# Takes the metadata table of the loaded files (kvs, n_kvs of gguf.s): compares the value
# of every key in it that is in hp_tab with the engine's and ends the program through
# die at the first that differs, or goes on at model_init_go with the three registers
# pushed.  Keeps the callee-saved registers; clobbers the others, as model_init does.
hp_check:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp, 256                        # the message: under 200 bytes
    lea rbx, [rip+kvs-(1<<K_SHIFT)]     # rbx = an entry of the metadata table
    mov r15, [rip+n_kvs]
    inc r15
.Lnext:
    add rbx, 1 << K_SHIFT
    dec r15
    jz .Lpass
    mov rcx, [rbx+K_KLEN]
    lea rax, [rcx-1]
    cmp rax, 62                         # the keys of the table have 1 to 63 bytes
    ja .Lnext
    mov rsi, [rbx+K_KEY]
    mov edx, 2166136261                 # the hash of the key
1:  movzx eax, byte ptr [rsi]
    inc rsi
    xor edx, eax
    imul edx, edx, 16777619
    dec ecx
    jnz 1b
    lea rax, [rip+hp_tab]
    mov ecx, (hp_end-hp_tab)/8
2:  cmp edx, [rax]
    je 3f
    add rax, 8
    dec ecx
    jnz 2b
    jmp .Lnext                          # a key the engine has no number for
3:  mov r12d, [rax+4]
    movzx ebp, r12b                     # ebp = the kind
    shr r12d, 8                         # r12 = the engine's number, or where its value is
    cmp ebp, HPK_F32
    jb 4f
    lea rax, [rip+hp_dat]
    add r12, rax
4:  mov rdi, rsp                        # the message as far as the key
    SAY hp_head
    mov rsi, [rbx+K_KEY]
    mov rcx, [rbx+K_KLEN]
    rep movsb
    mov ecx, [rbx+K_TYPE]               # ecx = the GGUF type of the value, rsi = the value
    mov rsi, [rbx+K_VAL]
    cmp ebp, HPK_INT
    je .Lint
    cmp ebp, HPK_F32
    je .Lf32
    cmp ebp, HPK_STR
    je .Lstr
    cmp ecx, 9                          # an array: the type of its elements (u32), their
    jne .Ltype                          # number (u64), the elements
    mov ecx, [rsi]
    mov r13, [rsi+4]
    add rsi, 12
    mov r14d, N_BLK                     # r14 = the number of elements the engine has
    cmp ebp, HPK_BLK
    je 5f
    movzx r14d, byte ptr [r12]
    inc r12
    cmp ebp, HPK_A64
    jne 5f
    movsxd rax, dword ptr [r12]
    add r12, rax                        # r12 = the engine's elements
5:  cmp r13, r14
    jne .Lcount
    xor r13d, r13d                      # r13 = element
.Lel:
    call hp_int
    jc .Ltype
    cmp ebp, HPK_A64
    je 8f
    cmp ebp, HPK_BLK
    jne 7f
    movzx edx, r12b                     # a block with linear attention
    lea r9d, [r13+1]
    test r9d, 3
    jz 6f
    cmp r13d, N_BLK-1
    jne 9f
6:  mov edx, r12d                       # one with full attention
    shr edx, 8
    jmp 9f
7:  movzx edx, byte ptr [r12+r13]
    jmp 9f
8:  mov rdx, [r12+r13*8]
9:  cmp rax, rdx
    jne .Lelem
    inc r13
    cmp r13, r14
    jb .Lel
    jmp .Lnext

.Lelem:                                 # element r13 is rax, the engine has rdx
    mov r12, rax
    mov r14, rdx
    mov al, '['
    stosb
    mov rax, r13
    call hp_dec
    mov al, ']'
    stosb
    jmp 1f
.Lint:
    call hp_int
    jc .Ltype
    cmp rax, r12
    je .Lnext
    mov r14, r12
    mov r12, rax
1:  lea rbp, [rip+hp_num]
.Lval:                                  # the file has r12, the engine r14; rbp = the routine
    SAY hp_is                           # that writes such a value
    mov rax, r12
    call rbp
.Lwant:
    SAY hp_for
    mov rax, r14
    call rbp
.Ldie:
    mov word ptr [rdi], 10              # a line feed and the end of the message
    mov rsi, rsp
    jmp die

.Lcount:                                # the array has r13 elements, the engine r14
    SAY hp_with
    mov rax, r13
    lea rbp, [rip+hp_dec]
    call rbp
    SAY hp_vals
    jmp .Lwant

.Ltype:                                 # the value, or the elements of the array, have the
    mov r13d, ecx                       # type ecx, which is not one the engine reads here
    SAY hp_type
    mov eax, r13d
    call hp_dec
    SAY hp_noread
    jmp .Ldie

.Lf32:
    cmp ecx, 6
    jne .Ltype
    mov r14d, [r12]
    mov r12d, [rsi]
    cmp r12d, r14d                      # the same bits
    je .Lnext
    lea rbp, [rip+hp_flt]
    jmp .Lval

.Lstr:
    cmp ecx, 8
    jne .Ltype
    mov r13, [rsi]                      # the length of the file's string (u64), its bytes
    lea r14, [rsi+8]
    xor ecx, ecx
1:  movzx eax, byte ptr [r12+rcx]       # a byte of the engine's, 0 at its end
    cmp rcx, r13
    jae 2f
    test eax, eax
    jz 3f
    cmp al, [r14+rcx]
    jne 3f
    inc rcx
    jmp 1b
2:  test eax, eax                       # both end here
    jz .Lnext
3:  SAY hp_is
    mov ecx, 48                         # of the file's string at most 48 bytes, and "?" for
    cmp r13, rcx                        # a byte that is no printable ASCII
    cmova r13, rcx
    test r13, r13
    jz 6f
4:  mov al, [r14]
    inc r14
    lea edx, [rax-32]
    cmp dl, 95
    jb 5f
    mov al, '?'
5:  stosb
    dec r13
    jnz 4b
6:  SAY hp_for
    mov rsi, r12
    call hp_cat
    jmp .Ldie

.Lpass:
    call lossy_id                       # (zpark.s) -q enters the id of the weights
    add rsp, 256
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    push rbx                            # what the jump of model_init took the place of
    push r12
    push r13
    jmp model_init_go

# Append at rdi the zero-terminated text rsi, for hp_say the text of this file that
# begins al bytes behind hp_head.  -> rdi = at the 0 it wrote, rsi = behind the 0 of the
# text.  Clobbers rax (hp_cat: al only).
hp_say:
    movzx eax, al
    lea rsi, [rip+hp_head]
    add rsi, rax
hp_cat:
    lodsb
    stosb
    test al, al
    jnz hp_cat
    dec rdi
    ret

# rax = a number -> its decimal digits at rdi, rdi = behind them.  hp_sdec takes the
# number as a signed one and writes "-" before a negative one; hp_num does so if r8d is
# not 0 (hp_int).  Clobbers rax, rcx, rdx, rsi.
hp_num:
    test r8d, r8d
    jz hp_dec
hp_sdec:
    test rax, rax
    jns hp_dec
    mov byte ptr [rdi], '-'
    inc rdi
    neg rax
hp_dec:
    mov ecx, 10
    xor esi, esi
1:  xor edx, edx
    div rcx
    add edx, '0'
    push rdx
    inc esi
    test rax, rax
    jnz 1b
2:  pop rax
    stosb
    dec esi
    jnz 2b
    ret

# rsi = a value of the GGUF type ecx -> rax = the number in 64 bits, rsi = behind the
# value, r8d = 1: the type is signed, CF clear; CF set and nothing read: the type is no
# whole number.  Keeps rcx; clobbers rdx, r9.
hp_int:
    cmp ecx, 11
    ja 3f
    lea rdx, [rip+hp_size]
    movzx edx, byte ptr [rdx+rcx]
    xor r8d, r8d
    xor eax, eax
    btr edx, 7
    jnc 1f
    inc r8d
    movsx rax, byte ptr [rsi+rdx-1]     # the sign in every bit
    sar rax, 7
1:  test edx, edx
    jz 3f
    add rsi, rdx
    mov r9, rsi
2:  dec r9                              # byte by byte from the highest, so that nothing
    shl rax, 8                          # behind the value is read
    mov al, [r9]
    dec edx
    jnz 2b
    clc
    ret
3:  stc
    ret

# eax = the bits of a float32 -> its value at rdi as d.dddddddde and the power of ten
# (nine digits tell any two float32 apart), or 0, rdi = behind it.
# Clobbers rax, rcx, rdx, rsi, r9, xmm0 - xmm3.
hp_flt:
    mov edx, eax
    shl edx, 1                          # the sign goes out
    jnc 1f
    mov byte ptr [rdi], '-'
    lea rdi, [rdi+1]
1:  jnz 2f
    mov al, '0'
    stosb
    ret
2:  cmp edx, 0xff000000
    jb 3f
    mov al, hp_nan-hp_head
    jmp hp_say
3:  shr edx, 1
    vmovd xmm0, edx
    vcvtss2sd xmm0, xmm0, xmm0
    mov ecx, 10
    vcvtsi2sd xmm1, xmm1, ecx           # 10
    mov eax, 100000000
    vcvtsi2sd xmm2, xmm2, eax           # 1e8
    vmulsd xmm3, xmm2, xmm1             # 1e9
    mov r9d, 8                          # r9d = the power of ten
4:  vucomisd xmm0, xmm3                 # x * 10^(8 - r9d) into 1e8 <= .. < 1e9
    jb 5f
    vdivsd xmm0, xmm0, xmm1
    inc r9d
    jmp 4b
5:  vucomisd xmm0, xmm2
    jae 6f
    vmulsd xmm0, xmm0, xmm1
    dec r9d
    jmp 5b
6:  vcvtsd2si rax, xmm0                 # the nine digits as a whole number, rounded
    cmp eax, 1000000000
    jb 7f
    mov eax, 100000000
    inc r9d
7:  inc rdi                             # the digits one place on, then the first before
    call hp_dec                         # the point
    mov al, [rdi-9]
    mov [rdi-10], al
    mov byte ptr [rdi-9], '.'
    mov al, 'e'
    stosb
    movsxd rax, r9d
    jmp hp_sdec
