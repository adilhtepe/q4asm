# The part of T-KEEP in assembly (tests/keep_check.py builds it into a program of its own,
# with the objects of the engine): in main.o the call of expf from `q4asm test-exp` goes to
# keep_test, so the options of the command line are read as always; in gen.o the calls of
# the model (state_save, state_restore, ctx_save, ctx_load, model_reset) go to the stand-ins
# below, which keep one number each for the state and for the caches.  Not a part of the
# engine.
#
# keep_test reads orders from stdin, in 8-byte words, and writes what they are asked for to
# stderr (stdout has the engine's own messages):
#   1 n tag pe_pos ck_pos[16] ck_age[16] ids..   the current sequence: n ids (u32, filled to
#                 8 bytes); its state, caches, logits and checkpoints get values made from tag
#   2 n shared ids..     park_switch with a prompt
#   3                    gen_park
#   4                    keep_write
#   5                    keep_read
#   6                    writes the places and the current sequence (see keep_check.py)
#   7 dirty              keep_dirty = dirty, then keep_stop
#   8 id                 gguf_id = id, then lossy_id; writes gguf_id
#   9                    state_save and state_restore of model.s; writes 1 when both copied
#                        every byte
#   10                   writes the first id in the memory of place 0 and of place N_PARK,
#                        whether a sequence is there or not
.include "defs.inc"
.equ N_CK, 16
.equ STATE, 4096                    # state_size here
.equ VOCAB, 64                      # n_vocab here
.bss
.lcomm k_in, 8
.lcomm k_end, 8
.lcomm k_ret, 8                     # what park_switch returned
.lcomm k_state, 8                   # the state of the model, one number
.lcomm k_ctx, 8                     # its caches, one number
.lcomm k_size, 8                    # the engine's state_size
.lcomm k_src, 8
.lcomm k_dst, 8
.text
.globl keep_test, kt_state_save, kt_state_restore, kt_ctx_save, kt_ctx_load, kt_model_reset

keep_test:
    mov rax, [rip+state_size]
    mov [rip+k_size], rax
    mov qword ptr [rip+state_size], STATE
    mov qword ptr [rip+n_vocab], VOCAB
    mov edi, VOCAB*4
    call alloc
    mov [rip+pe_logits], rax
    call gen_init
    mov edi, 1 << 30
    call alloc
    mov [rip+k_in], rax
    mov rbx, rax
1:  xor eax, eax                    # all of stdin
    xor edi, edi
    mov rsi, rbx
    mov edx, 1 << 20
    syscall
    test rax, rax
    js bad
    jz 2f
    add rbx, rax
    jmp 1b
2:  mov [rip+k_end], rbx
    mov rbx, [rip+k_in]             # rbx = the next word

next:
    cmp rbx, [rip+k_end]
    jae 9f
    mov rax, [rbx]
    add rbx, 8
    cmp rax, 1
    je set
    cmp rax, 2
    je switch
    lea rcx, [rip+next]
    push rcx
    cmp rax, 3
    je gen_park
    cmp rax, 4
    je keep_write
    cmp rax, 5
    je keep_read
    pop rcx
    cmp rax, 6
    je dump
    cmp rax, 7
    je stop
    cmp rax, 8
    je ident
    cmp rax, 9
    je copies
    cmp rax, 10
    je touched
bad:
    mov edi, 3
    mov eax, SYS_exit
    syscall
9:  call out_flush
    jmp exit_ok

set:
    mov r12, [rbx]                  # n
    mov r13, [rbx+8]                # tag
    mov rax, [rbx+16]
    mov [rip+pe_pos], rax
    mov [rip+seq_n], r12
    mov [rip+k_state], r13
    lea rax, [r13+1000000]
    mov [rip+k_ctx], rax
    lea rsi, [rbx+24]
    lea rdi, [rip+ck_pos]
    mov ecx, N_CK
    rep movsq
    lea rdi, [rip+ck_age]
    mov ecx, N_CK
    rep movsq
    lea rdi, [rip+seq]
    lea rcx, [r12+1]
    shr rcx, 1
    rep movsq
    mov rbx, rsi
    mov rdi, [rip+pe_logits]
    mov eax, r13d
    mov ecx, VOCAB
    rep stosd
    mov rdi, [rip+ck_mem]
    xor edx, edx
1:  lea rax, [r13+rdx+2000000]      # the state of checkpoint rdx
    mov ecx, STATE/8
    rep stosq
    inc edx
    cmp edx, N_CK
    jb 1b
    jmp next

switch:
    mov rdx, [rbx]
    mov rcx, [rbx+8]
    lea rsi, [rbx+16]
    lea rax, [rdx+1]
    shr rax, 1
    lea rbx, [rsi+rax*8]
    call park_switch
    mov [rip+k_ret], rax
    jmp next

stop:
    mov rax, [rbx]
    add rbx, 8
    mov [rip+keep_dirty], rax
    call keep_stop
    jmp next

ident:
    mov rax, [rbx]
    add rbx, 8
    mov [rip+gguf_id], rax
    call lossy_id
    lea rsi, [rip+gguf_id]
    mov edx, 8
    call put
    jmp next

touched:
    .irp p, 0, N_PARK*8
    mov rcx, [rip+park_mem+\p]
    mov eax, [rcx]
    call put_rax
    .endr
    jmp next

# n_park, then of the places 0 .. N_PARK: the lengths, the ages, the prompt ends, the first
# id and the first value of the logits; then of the current sequence: its length, prompt
# end, park_resumed, state, caches, the first value of its logits, what park_switch
# returned, keep_ok; ck_pos, ck_age, the first word of every checkpoint; the ids.
dump:
    lea rsi, [rip+n_park]
    mov edx, 8
    call put
    .irp t, park_n, park_age, parked_pos
    lea rsi, [rip+\t]
    mov edx, (N_PARK+1)*8
    call put
    .endr
    xor r12d, r12d
1:  xor eax, eax
    lea rcx, [rip+park_n]
    cmp qword ptr [rcx+r12*8], 0
    je 2f
    lea rcx, [rip+park_mem]
    mov rcx, [rcx+r12*8]
    mov eax, [rcx]
2:  call put_rax
    inc r12d
    cmp r12d, N_PARK+1
    jb 1b
    xor r12d, r12d
3:  imul rax, r12, VOCAB*4
    add rax, [rip+parked_logits]
    mov eax, [rax]
    call put_rax
    inc r12d
    cmp r12d, N_PARK+1
    jb 3b
    .irp t, seq_n, pe_pos, park_resumed, k_state, k_ctx
    mov rax, [rip+\t]
    call put_rax
    .endr
    mov rax, [rip+pe_logits]
    mov eax, [rax]
    call put_rax
    mov rax, [rip+k_ret]
    call put_rax
    mov rax, [rip+keep_ok]
    call put_rax
    .irp t, ck_pos, ck_age
    lea rsi, [rip+\t]
    mov edx, N_CK*8
    call put
    .endr
    xor r12d, r12d
4:  imul rax, r12, STATE
    add rax, [rip+ck_mem]
    mov rax, [rax+STATE-8]
    call put_rax
    inc r12d
    cmp r12d, N_CK
    jb 4b
    lea rsi, [rip+seq]
    mov rdx, [rip+seq_n]
    inc rdx
    and rdx, -2
    shl rdx, 2
    call put
    jmp next

# state_save lays one behind the other: the state set, the raw indexer keys of the blocks
# 3, 7, .. 39 and 40, the hidden state, the two ids.  Here all of these lie one behind the
# other in the model too, so the saved state must be a copy of one piece of memory.
copies:
    mov rdi, [rip+k_size]
    call alloc
    mov [rip+k_src], rax
    mov [rip+sets], rax
    mov rcx, rax
    add rcx, offset SET_SIZE
    lea rdx, [rip+st_r]
    mov r8d, 3
1:  mov [rdx+r8*8], rcx
    add rcx, 32*128*4
    add r8d, 4
    cmp r8d, 40
    jb 1b
    mov [rdx+40*8], rcx
    add rcx, 32*128*4
    mov [rip+mtp_h], rcx
    mov rdi, [rip+k_size]
    call alloc
    mov [rip+k_dst], rax
    call pattern
    mov rdi, [rip+k_src]
    add rdi, [rip+k_size]
    mov rax, [rdi-16]
    mov [rip+prev1], rax
    mov rax, [rdi-8]
    mov [rip+prev2], rax
    mov rdi, [rip+k_dst]
    call state_save
    call same
    jne 8f
    mov rdi, [rip+k_src]            # and back, over zeros
    mov rcx, [rip+k_size]
    shr rcx, 3
    xor eax, eax
    rep stosq
    mov [rip+prev1], rax
    mov [rip+prev2], rax
    mov rsi, [rip+k_dst]
    call state_restore
    mov rdi, [rip+k_src]
    add rdi, [rip+k_size]
    mov rax, [rip+prev1]
    mov [rdi-16], rax
    mov rax, [rip+prev2]
    mov [rdi-8], rax
    call same
    jne 8f
    call pattern                    # (that the copy was not of zeros)
    call same
    jne 8f
    mov eax, 1
    call put_rax
    jmp next
8:  xor eax, eax
    call put_rax
    jmp next
pattern:                            # k_src gets other numbers in every word
    mov rdi, [rip+k_src]
    mov rcx, [rip+k_size]
    shr rcx, 3
    mov rax, 0x9e3779b97f4a7c15
    mov rdx, rax
1:  mov [rdi], rax
    add rax, rdx
    add rdi, 8
    dec rcx
    jnz 1b
    ret
same:                               # ZF: k_dst = k_src
    mov rsi, [rip+k_src]
    mov rdi, [rip+k_dst]
    mov rcx, [rip+k_size]
    shr rcx, 3
    repe cmpsq
    ret

put_rax:                            # rax to stderr
    push rax
    mov rsi, rsp
    mov edx, 8
    call put
    pop rax
    ret
put:                                # rdx bytes at rsi to stderr
    test rdx, rdx
    jz 2f
    mov eax, SYS_write
    mov edi, 2
    syscall
    test rax, rax
    jle bad
    add rsi, rax
    sub rdx, rax
    jmp put
2:  ret

# The stand-ins for the model.
kt_state_save:                      # to rdi, STATE bytes
    mov rax, [rip+k_state]
    mov ecx, STATE/8
    rep stosq
    ret
kt_state_restore:                   # from rsi: every word must be the same number
    mov rax, [rsi]
    xor ecx, ecx
1:  cmp [rsi+rcx*8], rax
    jne bad
    inc ecx
    cmp ecx, STATE/8
    jb 1b
    mov [rip+k_state], rax
    ret
kt_bytes:                           # -> rcx = the bytes ctx_save packs for rdx positions
    lea rcx, [rdx+3]
    shr rcx, 2
    shl rcx, 9
    mov rax, rdx
    shl rax, 11
    add rcx, rax
    imul rcx, rcx, 11
    ret
kt_ctx_save:                        # to rdi: the first and the last word of them
    call kt_bytes
    mov rax, [rip+k_ctx]
    mov [rdi], rax
    mov [rdi+rcx-8], rax
    ret
kt_ctx_load:
    call kt_bytes
    mov rax, [rsi]
    cmp [rsi+rcx-8], rax
    jne bad
    mov [rip+k_ctx], rax
    ret
kt_model_reset:
    mov qword ptr [rip+k_state], 0
    mov qword ptr [rip+k_ctx], 0
    ret
