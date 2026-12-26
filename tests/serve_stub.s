# The part of T-STUB in assembly (tests/serve_stub_check.py builds it into a program of its
# own): a model and a tokenizer that are none, under the real chat.o, http.o, gen.o,
# fiber.o, zserve.o and the small files they need.  Not a part of the engine.
#
#   serve_stub <port> <delay> <ka> <speed>
#       delay   microseconds every pass takes
#       ka      ka_ms of zserve.s: a stream hears of its request every so many ms, 0 = as built
#       speed   http.s sees a clock that runs so many times as fast (its time slices)
#
# Tokenizer: a byte is the token of its number; the seven control tokens are 256 to 262.
# Model: the state of a sequence is a hash h of its ids, h' = (rol(h, 7) ^ id) * MUL, and
# the cache holds h' at the token's position.  The logits after a token have one maximum: a
# letter made of h and of a digest of the whole cache up to there, so that an answer shows
# every id before it, and that state and cache belong together.  A pass checks its state
# (its length, and that all of it was copied); where it finds a fault, or where logits are
# read that were not asked for (head_last), the answer has a '!'.
# Every pass writes a line to stdout:
#   P <fiber> <n_past> <tokens> <the lengths and then the ages of the kept sequences>
#   J ... the same for each of the two sequences of a pass for both
.include "defs.inc"

.equ VOC, 512
.equ ST_N, 4096                     # bytes of a state; its last word is its first
.equ O_LOG, 64
.equ WS, O_LOG + VOC*4 + 64
.equ H0, 0x1234567

.data
.globl n_vocab, state_size, ws_size, o_logits, ctx_size, mtp_rows, mtp_ids
n_vocab:    .quad VOC
state_size: .quad ST_N
ws_size:    .quad WS
o_logits:   .quad O_LOG
ctx_size:   .quad MAX_CTX*8
mtp_rows:   .quad 0
mtp_ids:    .quad 0
.globl n_past, ws_base
.balign 64
mx:                                 # what a sequence has in the model; model_swap: with mx1
s_state:    .quad 0                 # its state: h, tokens, ..., h
s_cache:    .quad 0                 # h after every token
s_pend:     .quad 0                 # h after every token of the last batch
n_past:     .quad 0
ws_base:    .quad 0
.equ MX_N, (. - mx)/8
mx1:        .fill MX_N, 8, 0

.bss
.globl head_last, lora_count, gguf_id, mv_type, req_dir, tensors, n_tensors, lossy_bits, SET_SIZE
.equ SET_SIZE, 0                     # zpark.s: set_copy and lossy_id, which nothing calls here
.lcomm lossy_bits, 8
.lcomm head_last, 8
.lcomm lora_count, 8
.lcomm gguf_id, 8
.lcomm mv_type, 8
.lcomm req_dir, 8
.lcomm tensors, 8
.lcomm n_tensors, 8
.lcomm ws0, WS*TMAX
.lcomm delay, 8
.lcomm speed, 8
.lcomm t0, 8
.lcomm line, 512
.lcomm bytes, 256

.section .rodata
specials:   .asciz "<|im_start|>"
            .asciz "<|im_end|>"
            .asciz "<|endoftext|>"
            .asciz "<think>"
            .asciz "</think>"
            .asciz "<tool_call>"
            .asciz "</tool_call>"
            .byte 0

.text
.globl _start
_start:
    lea rbp, [rsp+8]
    mov rsi, [rbp+16]
    call parse_u64
    mov [rip+delay], rax
    mov rsi, [rbp+24]
    call parse_u64
    .weak ka_ms                     # (a build before zserve.s has none)
    mov rcx, offset ka_ms
    test rcx, rcx
    jz 1f
    mov [rcx], rax
1:  mov rsi, [rbp+32]
    call parse_u64
    mov [rip+speed], rax
    cmp qword ptr [rbp+40], 0       # a fifth word: the directory of -L
    je 2f
    mov rax, [rbp+40]
    mov [rip+req_dir], rax
2:  call now_ms
    mov [rip+t0], rax
    xor ecx, ecx
    lea rdi, [rip+bytes]
3:  mov [rdi+rcx], cl
    inc ecx
    cmp ecx, 256
    jb 3b
    call mx_new
    call model_swap
    call mx_new
    call model_swap
    call chat_init
    call gen_init
    mov rsi, [rbp+8]
    call parse_u64
    mov rdi, rax
    call serve

mx_new:
    mov edi, ST_N
    call alloc
    mov [rip+s_state], rax
    mov edi, MAX_CTX*8
    call alloc
    mov [rip+s_cache], rax
    mov edi, TMAX*8
    call alloc
    mov [rip+s_pend], rax
    jmp model_reset

# http.s is linked with this clock: speed times as fast since the start.
.globl stub_now
stub_now:
    call now_ms
    mov rcx, [rip+t0]
    sub rax, rcx
    imul rax, [rip+speed]
    add rax, rcx
    ret

# ---- the tokenizer ----
.globl tok_find, tok_piece, tok_encode
tok_find:                           # only the control tokens are asked for
    mov ecx, 256
    lea rdi, [rip+specials]
1:  xor r8d, r8d
2:  mov al, [rdi+r8]
    test al, al
    jz 3f
    cmp r8, rdx
    jae 4f
    cmp al, [rsi+r8]
    jne 4f
    inc r8
    jmp 2b
3:  cmp r8, rdx
    jne 4f
    mov eax, ecx
    ret
4:  cmp byte ptr [rdi], 0           # to the next name
    lea rdi, [rdi+1]
    jne 4b
    inc ecx
    cmp byte ptr [rdi], 0
    jne 1b
    mov rax, -1
    ret
tok_piece:
    cmp rdi, 256
    jae 1f
    lea rax, [rip+bytes]
    add rax, rdi
    mov edx, 1
    ret
1:  lea rax, [rip+specials]
    mov edx, 7                      # (no text a check reads has one)
    ret
tok_encode:
    xor eax, eax
1:  cmp rax, rdx
    jae 2f
    cmp rax, rcx
    jae 2f
    movzx r8d, byte ptr [rsi+rax]
    mov [rdi+rax*4], r8d
    inc rax
    jmp 1b
2:  ret

# ---- the state and the caches ----
.globl model_reset, model_swap, state_save, state_restore, ctx_save, ctx_load, par_copy
model_reset:
    mov qword ptr [rip+n_past], 0
    mov eax, H0
    xor ecx, ecx
# rax = h, rcx = tokens: the state.  Clobbers rdi.
put_state:
    mov rdi, [rip+s_state]
    mov [rdi], rax
    mov [rdi+8], rcx
    mov [rdi+ST_N-8], rax
    ret
model_swap:
    lea rsi, [rip+mx]
    lea rdi, [rip+mx1]
    mov ecx, offset MX_N
1:  mov rax, [rsi]
    xchg rax, [rdi]
    mov [rsi], rax
    add rsi, 8
    add rdi, 8
    dec ecx
    jnz 1b
    ret
state_save:
    mov rsi, [rip+s_state]
    mov ecx, ST_N/8
    rep movsq
    ret
state_restore:
    mov rdi, [rip+s_state]
    mov ecx, ST_N/8
    rep movsq
    ret
ctx_save:
    mov rsi, [rip+s_cache]
    mov rcx, rdx
    rep movsq
    ret
ctx_load:
    mov rdi, [rip+s_cache]
    mov rcx, rdx
    rep movsq
    ret
par_copy:
    rep movsb
    ret

# ---- the passes ----
.globl fwd_batch, fwd_batch2, fwd_commit
fwd_batch:
    lea rax, [rip+ws0]
    mov [rip+ws_base], rax
    mov dl, 'P'
    call pass
    jmp nap
fwd_batch2:
    lea rax, [rsi-1]                # each 1 to 16 tokens, or model.s ends the program
    cmp rax, 15
    ja 9f
    lea rax, [rcx-1]
    cmp rax, 15
    ja 9f
    push rdx
    push rcx
    push rsi
    lea rax, [rip+ws0]
    mov [rip+ws_base], rax
    mov dl, 'J'
    call pass
    call model_swap
    pop rax
    pop rsi
    pop rdi
    imul rax, rax, WS
    lea rcx, [rip+ws0]
    add rax, rcx
    mov [rip+ws_base], rax
    mov dl, 'J'
    call pass
    call model_swap
    jmp nap
9:  ud2
nap:
    sub rsp, 24
    mov rax, [rip+delay]
    xor edx, edx
    mov ecx, 1000000
    div rcx
    mov [rsp], rax
    imul rdx, rdx, 1000
    mov [rsp+8], rdx
    mov eax, 35                     # nanosleep
    mov rdi, rsp
    xor esi, esi
    syscall
    add rsp, 24
    ret

# The tokens of one sequence: rdi = ids, rsi = number, dl = the letter of the line.
pass:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    mov r12, rdi
    mov r13, rsi
    call trace
    mov rsi, [rip+s_state]
    mov r14, [rsi]                  # h
    xor ebp, ebp                    # 1: a fault
    mov rax, [rip+n_past]
    cmp [rsi+8], rax
    jne 1f
    cmp [rsi+ST_N-8], r14
    je 2f
1:  mov ebp, 1
2:  xor r15d, r15d                  # the digest of the cache so far
    mov rsi, [rip+s_cache]
    mov rcx, [rip+n_past]
    xor eax, eax
3:  cmp rax, rcx
    jae 4f
    rol r15, 5
    xor r15, [rsi+rax*8]
    inc rax
    jmp 3b
4:  xor ebx, ebx
5:  mov eax, [r12+rbx*4]
    rol r14, 7
    xor r14, rax
    mov rax, 0x9e3779b97f4a7c15
    imul r14, rax
    mov rcx, [rip+n_past]
    add rcx, rbx
    mov rdi, [rip+s_cache]
    mov [rdi+rcx*8], r14
    mov rdi, [rip+s_pend]
    mov [rdi+rbx*8], r14
    rol r15, 5
    xor r15, r14
    mov r8d, '!'                    # the logits
    test ebp, ebp
    jnz 6f
    mov rax, [rip+head_last]
    test rax, rax
    jz 51f
    cmp rax, 1
    jne 6f
    lea rcx, [rbx+1]
    cmp rcx, r13
    jne 6f
51: mov rax, r14
    xor rax, r15
    shr rax, 40
    xor edx, edx
    mov ecx, 26
    div rcx
    lea r8d, [rdx+'a']
6:  imul rdi, rbx, WS
    add rdi, [rip+ws_base]
    add rdi, O_LOG
    mov rdx, rdi
    xor eax, eax
    mov ecx, VOC
    rep stosd
    mov dword ptr [rdx+r8*4], 0x3f800000
    inc rbx
    cmp rbx, r13
    jb 5b
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

# The draft step rsi for what follows the token rdi -> eax, xmm0 = 0.99.  The first draft is
# the token the model will give, or, for about every second one, another; the further ones
# are always 'e'.  So rounds of every kind occur: the answers must not show it.
.globl mtp_draft
mtp_draft:
    mov eax, 0x3f7d70a4
    vmovd xmm0, eax
    mov eax, 'e'
    test rsi, rsi
    jnz 3f
    mov rsi, [rip+s_cache]
    mov rcx, [rip+n_past]
    xor r9d, r9d                    # the digest, as in pass
    xor eax, eax
1:  cmp rax, rcx
    jae 2f
    rol r9, 5
    xor r9, [rsi+rax*8]
    inc rax
    jmp 1b
2:  mov rsi, [rip+s_state]
    mov r8, [rsi]
    rol r8, 7
    xor r8, rdi
    mov rax, 0x9e3779b97f4a7c15
    imul r8, rax
    rol r9, 5
    xor r9, r8
    mov rax, r8
    xor rax, r9
    shr rax, 40
    xor edx, edx
    mov ecx, 26
    div rcx
    lea eax, [rdx+'a']
    or eax, 1                       # every second letter becomes the next one
3:  ret

fwd_commit:
    mov rsi, [rip+s_pend]
    mov rax, [rsi+rdi*8-8]
    add [rip+n_past], rdi
    mov rcx, [rip+n_past]
    jmp put_state

trace:
    lea rdi, [rip+line]
    mov [rdi], dl
    inc rdi
    mov rax, [rip+fb_cur]
    call 3f
    mov rax, [rip+n_past]
    call 3f
    mov rax, r13
    call 3f
    xor ebx, ebx
1:  lea rax, [rip+park_n]
    mov rax, [rax+rbx*8]
    call 3f
    inc rbx
    cmp rbx, [rip+n_park]
    jb 1b
    xor ebx, ebx
2:  lea rax, [rip+park_age]
    mov rax, [rax+rbx*8]
    call 3f
    inc rbx
    cmp rbx, [rip+n_park]
    jb 2b
    mov byte ptr [rdi], 10
    lea rsi, [rip+line]
    lea rdx, [rdi+1]
    sub rdx, rsi
    mov eax, SYS_write
    mov edi, 1
    syscall
    ret
3:  mov byte ptr [rdi], ' '
    inc rdi
    jmp fmt_u64

# ---- what is never reached, or has nothing to do ----
.globl mtp_follow, mtp_fill, mtp_commit, mtp_draft_end, transpose_q8r
transpose_q8r:
    ud2
mtp_follow:
mtp_fill:
mtp_commit:
mtp_draft_end:
    ret
