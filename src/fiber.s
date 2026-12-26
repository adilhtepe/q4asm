# q4asm - two requests at a time.
#
# The server computes on one thread of control, and everything a request has is in
# static memory: its connection and buffers (http.s, chat.s), its sequence with the
# checkpoints and the state of its drafts (gen.s), and what the sequence has in the model
# (mcx in model.s).  So that two requests can run, all of that exists twice and there are
# two fibers, each with a stack of its own.  The statics of the fiber that runs are in
# their place; those of the other lie in a copy (the twin), and fb_switch exchanges them
# together with the stacks.  A fiber gives way at one place only, fwd_run, where it needs
# a pass of the model: there the passes of both are merged when both generate
# (fwd_batch2), and taken in turn otherwise.
#
# Fiber 0 is the program as it starts: the loop of serve.  Fiber 1 (f1_main in http.s)
# takes a request from the queue when it is woken.  What must be per fiber is declared in
# the sections fbss and fdata of chat.s, gen.s and http.s; the linker gives their bounds.

.intel_syntax noprefix
.include "defs.inc"

.equ FB_STACK, 8 << 20
.equ FB_OWN, 8                      # passes of its own a generation runs before it lets a prompt go on

.bss
.balign 64
.globl fb_on, fb_state, fb_joint
.globl fb_cur, fb_n, fb_twin_b      # zserve.s
.lcomm fb_on, 8                     # there are two fibers (the server); else fwd_run is fwd_batch
.lcomm fb_cur, 8                    # the fiber that runs: 0 or 1
.lcomm fb_state, 16                 # of the fiber that does not run: 0 = has no request,
                                    # 1 = waits for a pass, 2 = its pass was run for it,
                                    # 4 = waits for the prompt the other reads (sv_switch
                                    # in zserve.s; to fwd_run as 1, its fb_n is TMAX)
.lcomm fb_rsp, 16                   # its stack pointer
.lcomm fb_n, 16                     # the pass it waits for: tokens,
.lcomm fb_idbuf, 2*32*4             # and their ids when they are few enough to share a pass
.lcomm fb_twin_b, 8                 # the other fiber's fbss and fdata
.lcomm fb_twin_d, 8
.lcomm fb_own, 8                    # see FB_OWN
.lcomm fb_joint, 8                  # passes that carried two requests (since the program started)

.text
.globl fb_init, fb_switch, fwd_run, fb_feed_max

# Tokens a batch of a prompt may have -> rax: TMAX (128), or 32 while the other fiber has a
# request, which then waits for half as long for its next pass.  Clobbers rcx, rdx.
fb_feed_max:
    mov eax, TMAX
    cmp qword ptr [rip+fb_on], 0
    je 9f
    mov rcx, [rip+fb_cur]
    xor rcx, 1
    lea rdx, [rip+fb_state]
    test byte ptr [rdx+rcx*8], 3    # (not for one that waits for this very prompt: state 4)
    nop                             # as long as the comparison with 0 it replaced
    je 9f
    mov eax, 32
9:  ret

# Make fiber 1: its twin memory, its stack, and its buffers and sequence (the routines that
# made those of fiber 0 run again, on its statics).  Call once, when fiber 0 is ready.
# Clobbers all caller-saved registers.
fb_init:
    lea rdi, [rip+__stop_fbss]
    lea rax, [rip+__start_fbss]
    sub rdi, rax
    call alloc
    mov [rip+fb_twin_b], rax
    lea rdi, [rip+__stop_fdata]
    lea rax, [rip+__start_fdata]
    sub rdi, rax
    push rdi
    call alloc
    mov [rip+fb_twin_d], rax
    pop rcx                         # the settings start as those of fiber 0
    mov rdi, rax
    lea rsi, [rip+__start_fdata]
    rep movsb
    mov edi, FB_STACK
    call alloc
    lea rax, [rax+FB_STACK-64]      # the frame fb_switch pops: six registers, then f1_main
    lea rcx, [rip+f1_main]
    mov [rax+48], rcx
    mov [rip+fb_rsp+8], rax
    call fb_swap
    call chat_init
    call gen_init2
    call fb_swap
    mov qword ptr [rip+fb_on], 1
    ret

# Exchange the statics of the two fibers.  Clobbers rax, rcx, rdx, rsi, rdi.
fb_swap:
    lea rsi, [rip+__start_fbss]
    lea rdx, [rip+__stop_fbss]
    mov rdi, [rip+fb_twin_b]
    call fb_xchg
    lea rsi, [rip+__start_fdata]
    lea rdx, [rip+__stop_fdata]
    mov rdi, [rip+fb_twin_d]
    call fb_xchg
    jmp model_swap
fb_xchg:
1:  lea rax, [rsi+32]
    cmp rax, rdx
    ja 2f
    vmovups ymm0, [rsi]
    vmovups ymm1, [rdi]
    vmovups [rdi], ymm0
    vmovups [rsi], ymm1
    add rsi, 32
    add rdi, 32
    jmp 1b
2:  cmp rsi, rdx
    jae 3f
    mov al, [rsi]
    mov cl, [rdi]
    mov [rdi], al
    mov [rsi], cl
    inc rsi
    inc rdi
    jmp 2b
3:  vzeroupper
    ret

# The other fiber runs; this call returns when it switches back.  The caller has set its
# own entry of fb_state.  Clobbers all caller-saved registers.
fb_switch:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    mov rax, [rip+fb_cur]
    lea rcx, [rip+fb_rsp]
    mov [rcx+rax*8], rsp
    xor eax, 1
    mov [rip+fb_cur], rax
    call fb_swap
    mov rax, [rip+fb_cur]
    lea rcx, [rip+fb_rsp]
    mov rsp, [rcx+rax*8]
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

# A pass for the running fiber: rdi = ids, rsi = count, as fwd_batch, and with the same
# result for the caller.  The rules, with "it" the other fiber:
# - its pass was run and it has not gone on: it goes on first (its logits are in the
#   workspaces);
# - it has no request: this pass alone; but a request that waits in the queue is its
#   to take, so it is woken first;
# - it waits for a pass too: one pass for both when each has at most N_SETS - 1 tokens
#   (generation), and its part is left for it; else in turn: a prompt lets it on after
#   every batch, a generation after FB_OWN passes of its own.
# Clobbers all caller-saved registers.
fwd_run:
    cmp qword ptr [rip+fb_on], 0
    je fwd_batch
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov r12, rdi
    mov r13, rsi
    mov r14, [rip+head_last]        # a setting of the caller that the other fiber changes
    mov rbx, [rip+fb_cur]
    xor r15d, r15d                  # 1: the other fiber has just let this one on
1:  mov rcx, rbx
    xor rcx, 1
    lea rax, [rip+fb_state]
    mov rax, [rax+rcx*8]
    cmp rax, 2
    je 5f
    test rax, rax
    jnz 2f
    cmp qword ptr [rip+pq_n], 0
    jne 5f
    jmp 4f
2:  cmp r13, 16                     # both wait for a pass
    ja 3f
    lea rax, [rip+fb_n]
    cmp qword ptr [rax+rcx*8], 16
    ja 3f
    mov r8, [rax+rcx*8]             # together
    lea rax, [rip+fb_state]
    mov qword ptr [rax+rcx*8], 2
    shl rcx, 7
    lea rdx, [rip+fb_idbuf]
    add rdx, rcx
    mov rcx, r8
    mov rdi, r12
    mov rsi, r13
    mov qword ptr [rip+head_last], 0
    call fwd_batch2
    mov [rip+head_last], r14
    inc qword ptr [rip+fb_joint]
    jmp 9f
3:  test r15, r15                   # in turn: this one's turn when it was just let on
    jnz 4f
    cmp r13, 16
    ja 5f
    inc qword ptr [rip+fb_own]
    cmp qword ptr [rip+fb_own], FB_OWN
    jae 5f
4:  mov [rip+head_last], r14        # alone
    mov rdi, r12
    mov rsi, r13
    call fwd_batch
    jmp 9f
5:  mov qword ptr [rip+fb_own], 0   # the other fiber goes on; this one waits for its pass
    lea rax, [rip+fb_n]
    mov [rax+rbx*8], r13
    cmp r13, 16
    ja 7f
    mov rdi, rbx
    shl rdi, 7
    lea rax, [rip+fb_idbuf]
    add rdi, rax
    xor ecx, ecx
6:  mov eax, [r12+rcx*4]
    mov [rdi+rcx*4], eax
    inc rcx
    cmp rcx, r13
    jb 6b
7:  lea rax, [rip+fb_state]
    mov qword ptr [rax+rbx*8], 1
    call fb_switch
    mov r15d, 1
    lea rax, [rip+fb_state]
    cmp qword ptr [rax+rbx*8], 2
    mov qword ptr [rax+rbx*8], 0
    jne 1b
    mov [rip+head_last], r14        # the pass was run for this fiber
9:  pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret
