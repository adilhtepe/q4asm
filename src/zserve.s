# Requests that wait: what http.s, chat.s and fiber.s gained for them after their code had
# its place.
#
#   rq_*        what is remembered of a request from its first start to its end, also while
#               it lies in the queue again because it gave way to a short one (feed_check)
#   ka_*        a stream gets its head and empty chunks while its prompt is read, so that a
#               client that waits a limited time for the next byte does not give up
#   sv_chat     a request whose client left while it was in the queue is not begun
#   sv_switch   a request that begins like the one the other fiber reads waits for that
#               reading and goes on from a copy of it (the fork)
#
# The file is linked behind the kernels (its name sorts behind zk_vnni.s), so that no code
# before it moves (docs/agent-engineering.md, Code placement).  The other files reach it
# through instructions of the same length; at every such place below stands what the code
# around it needs kept.  The variables are in zvars, behind .bss.
.include "defs.inc"

.equ KA_MS, 10000                   # a chunk every so many milliseconds while a prompt is read
.equ CK_STEP, 256                   # as in gen.s: gen_feed takes a checkpoint at its multiples
.equ SV_WAIT, 1024                  # tokens of reading a wait must save,
.equ SV_FORK, 512                   # and a copy of what the other fiber holds
.equ SV_ST, 4                       # fb_state of a fiber that waits in sv_switch (fiber.s)

.equ RQ_KEY, 0                      # an entry of rq_tab: the buffer of the request (req), 0 = none yet
.equ RQ_FLAG, 8                     # bits, see below; 0 = the request in that buffer has not begun
.equ RQ_T0, 16                      # t_start of its first start,
.equ RQ_MADE, 24                    # created of its first start,
.equ RQ_CACHED, 32                  # n_cached and
.equ RQ_SHARED, 40                  # n_shared as they were when it was first matched,
.equ RQ_SENT, 48                    # now_ms when the last chunk without text was sent (first: RQ_T0)
.equ RQ_SIZE, 64
.equ RQB_BEGUN, 0                   # RQ_T0, RQ_MADE and RQ_SENT are set
.equ RQB_SAVED, 1                   # it was saved for -L, RQ_SHARED is set
.equ RQB_COUNTED, 2                 # RQ_CACHED is set
.equ RQB_HEAD, 3                    # the head of its response was sent

.section zvars,"aw",@nobits
.balign 8
.globl ka_ms
ka_ms:      .skip 8                 # not 0: in the place of KA_MS (tests/serve_stub.s)
rq_tab:     .skip RQ_N*RQ_SIZE      # one entry for every request buffer of http.s

.text
sv_m1:      .asciz "q4asm: a request that waited was dropped, its client had left ("
sv_m2:      .asciz " bytes)\n"
sv_m3:      .asciz "q4asm: went on from "
sv_m4:      .asciz " tokens that were read for another request, after a wait of "
sv_m5:      .asciz " ms\n"
.balign 16
.globl rq_new, rq_free, rq_start, rq_save, rq_cached, ka_check, ka_head, sv_chat, sv_switch

# ---- what is remembered of a request ----

# -> rax = the entry of the request in the buffer req.  The buffers are made once (serve in
# http.s, PQ_N + 3 of them, which http.s compares with RQ_N), so every one has an entry
# from its first use on.  Clobbers rcx.
rq_ent:
    mov rcx, [rip+req]
    lea rax, [rip+rq_tab]
1:  cmp [rax+RQ_KEY], rcx
    je 3f
    cmp qword ptr [rax+RQ_KEY], 0
    je 2f
    add rax, RQ_SIZE
    jmp 1b
2:  mov [rax+RQ_KEY], rcx
3:  ret

# In handle (http.s), in the place of the load of rsi before the read of a new request's
# bytes: -> rsi = req, and nothing is known of the request.  Keeps all registers but rcx
# (the system call that follows clobbers it): rax and rdi are arguments of that call.
rq_new:
    push rax
    call rq_ent
    mov qword ptr [rax+RQ_FLAG], 0
    pop rax
    mov rsi, [rip+req]
    ret

# In serve and f1_main (http.s), where the buffer of a request that has ended goes back to
# the free ones, in the place of the load of rdx: -> rdx = req, and its entry is empty.
# Keeps all other registers (rax and rcx are in use there).
rq_free:
    push rax
    push rcx
    call rq_ent
    mov qword ptr [rax+RQ_FLAG], 0
    pop rcx
    pop rax
    mov rdx, [rip+req]
    ret

# In chat_complete, in the place of the store of created: rax = the wall clock in seconds.
# A request that begins again keeps created and t_start of its first start: the chunks of
# one stream name one time, and the log line counts from there (so the time of its prompt
# has the pauses in it).  Clobbers rax, rcx, rdx (nothing is held in a register there but
# rdi, which is saved in body, and the callee-saved ones).
rq_start:
    mov rdx, rax
    call rq_ent
    mov rcx, [rax+RQ_T0]
    bts qword ptr [rax+RQ_FLAG], RQB_BEGUN
    jc 1f
    mov rcx, [rip+t_start]
    mov [rax+RQ_T0], rcx
    mov [rax+RQ_SENT], rcx
    mov [rax+RQ_MADE], rdx
1:  mov [rip+t_start], rcx
    mov rdx, [rax+RQ_MADE]
    mov [rip+created], rdx
    ret

# In chat_complete, in the place of the call of req_save; n_shared has just been set.  A
# request is saved for -L once, and what it shared with a sequence when it was first
# matched stays its n_shared: later the sequence is what it computed itself.
# Keeps rbx, r12-r15 (as req_save); clobbers the other registers.
rq_save:
    call rq_ent
    bts qword ptr [rax+RQ_FLAG], RQB_SAVED
    jc 1f
    mov rcx, [rip+n_shared]
    mov [rax+RQ_SHARED], rcx
    jmp req_save
1:  mov rcx, [rax+RQ_SHARED]
    mov [rip+n_shared], rcx
    ret

# In chat_complete, in the place of the store of n_cached: rbx = the tokens the prompt goes
# on from.  What a request that begins again finds beyond its first number is its own work
# and not reported as cached.  Clobbers rax, rcx (neither is in use there; rbx and r12 are).
rq_cached:
    call rq_ent
    mov rcx, rbx
    bts qword ptr [rax+RQ_FLAG], RQB_COUNTED
    jnc 1f
    cmp rcx, [rax+RQ_CACHED]
    cmova rcx, [rax+RQ_CACHED]
1:  mov [rax+RQ_CACHED], rcx
    mov [rip+n_cached], rcx
    ret

# ---- a stream while its prompt is read ----

# In feed_check (http.s), in the place of its call of client_check, so before every batch of
# a prompt and in every round of a wait (sv_switch): client_check, and for a stream that
# got nothing for KA_MS a chunk with an empty delta, the first behind the head of the
# response.  Feeding begins behind the last error with a status of its own (chat_complete:
# no messages, a prompt that is too long), so no other head can be due.
# -> rax = client_gone as it is after the sending.  Clobbers all caller-saved registers, as
# client_check does but for rax; the response buffer is empty before and after.
ka_check:
    call client_check
    test rax, rax
    jnz 9f
    cmp qword ptr [rip+f_stream], 0
    je 9f                           # rax = 0
    call now_ms
    mov rdx, rax
    call rq_ent
    mov rcx, [rip+ka_ms]
    test rcx, rcx
    jnz 1f
    mov ecx, KA_MS
1:  mov r8, rdx
    sub r8, [rax+RQ_SENT]
    cmp r8, rcx
    jb 8f
    mov [rax+RQ_SENT], rdx
    bts qword ptr [rax+RQ_FLAG], RQB_HEAD
    jc 2f
    lea rsi, [rip+lit33]
    call rb_cstr
2:  call sse_begin
    xor esi, esi
    call sse_end
8:  mov rax, [rip+client_gone]
9:  ret

# In chat_complete, in the place of the call of rb_cstr that writes the head of a stream
# (rsi = lit33): nothing when the head was sent while the prompt was read.
# Clobbers rax, rcx, rsi, rdi (sse_begin follows, which takes nothing in a register).
ka_head:
    call rq_ent
    bt qword ptr [rax+RQ_FLAG], RQB_HEAD
    jnc rb_cstr
    ret

# ---- a request whose client has left ----

# In handle (http.s), in the place of its call of chat_complete: rdi = the document.  A
# request that comes out of the queue (h_mode 2) is not begun when its client has left or
# the server is to end: rendering it, and going to the sequence it continues, would cost
# time and could cost a kept conversation.  The same for one that gave way and whose client
# left before its next turn: what it had read is among the kept sequences, and this line is
# its only one on stderr.  The caller frees the buffer (rq_free).  Clobbers all caller-saved registers, as chat_complete.
sv_chat:
    cmp qword ptr [rip+h_mode], 2
    jne chat_complete
    push rdi
    call client_check
    pop rdi
    test rax, rax
    jz chat_complete
    cmp qword ptr [rip+quit], 0
    jne 1f
    call rb_reset
    lea rsi, [rip+sv_m1]
    call rb_cstr
    mov rax, [rip+h_len]
    call rb_u64
    lea rsi, [rip+sv_m2]
    call sv_log
1:  ret

# The response buffer and the text rsi behind it to stderr; the buffer is empty afterwards.
# Clobbers rax, rcx, rdx, rsi, rdi, r11.
sv_log:
    call rb_cstr
    mov eax, SYS_write
    mov edi, 2
    mov rsi, [rip+rbuf]
    mov rdx, [rip+rb_p]
    sub rdx, rsi
    syscall
    jmp rb_reset

# ---- two requests with the same beginning ----

# The address of a variable of the other fiber (its fbss lies in the twin, fiber.s):
# r15 = fb_twin_b - __start_fbss.
.macro OTHER reg, name
    lea \reg, [rip+\name]
    add \reg, r15
.endm

# The first index from rcx on, below rdx, where the ids at rsi and rdi differ -> rcx; rdx
# when there is none (rcx when rcx >= rdx).  Clobbers rax.
sv_common:
1:  cmp rcx, rdx
    jae 2f
    mov eax, [rsi+rcx*4]
    cmp eax, [rdi+rcx*4]
    jne 2f
    inc rcx
    jmp 1b
2:  ret

# In chat_complete, in the place of its call of park_switch, with the same arguments (rsi =
# the ids of the prompt, rdx = their number, rcx = what it shares with the current
# sequence) and results (rax = 1: the current sequence is another one, match again).
#
# park_switch sees the current sequence of its own fiber and the kept ones.  Here the
# sequence of the other fiber is looked at too.  In this order:
# - it reads a prompt that begins like this one, and will pass a checkpoint this prompt can
#   go on from, SV_WAIT tokens or more behind all that is there for this prompt: wait.
#   Nothing is saved, loaded or changed before or during the wait, so the kept sequences
#   and the own one stay as they are.  After every batch of the reader everything is
#   looked at again, so whatever happened meanwhile (the reader was cut and its sequence
#   kept, it gave way, it ended) is met by the same rules.  This fiber never waits for one
#   that waits: only state 1 or 2 is a reader.  The wait ends, because the reader either
#   goes on to the checkpoint or stops reading.
# - it has a checkpoint within the common part, SV_FORK tokens or more behind all that is
#   there: a copy of its sequence up to there becomes the current one, and the current one
#   is kept first where park_switch would keep it.  -> 1.  When chat_complete comes back,
#   the prompt shares more with the current sequence than with any kept one, so that
#   park_switch has nothing to do and no second copy is made.
# - else: park_switch.
# While it waits, a request does what one does that reads: before every look feed_check
# (the client left; it gives way to a short request, on the first fiber; the chunks of
# ka_check).  When that ends the request, this routine does not return but leaves
# chat_complete the way .Lgone there does.
# Clobbers all caller-saved registers.
sv_switch:
    cmp qword ptr [rip+fb_on], 0
    je park_switch
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    mov r12, rsi
    mov r13, rdx
    mov r14, rcx
    xor ebp, ebp                    # now_ms when the wait began, 0 = no wait
    mov r15, [rip+fb_twin_b]
    lea rax, [rip+__start_fbss]
    sub r15, rax
.Lsv_look:
    mov rbx, r14                    # the longest part that is there for this prompt: of the own
    xor r8d, r8d                    # sequence, of the kept ones
1:  lea rax, [rip+park_n]
    mov rdx, [rax+r8*8]
    cmp rdx, r13
    cmova rdx, r13
    lea rax, [rip+park_mem]
    mov rdi, [rax+r8*8]             # (the ids come first: PK_IDS = 0)
    mov rsi, r12
    xor ecx, ecx
    call sv_common
    cmp rcx, rbx
    cmova rbx, rcx
    inc r8
    cmp r8, offset N_PARK
    jb 1b
    OTHER rax, seq_n
    mov r9, [rax]                   # r9 = tokens the other fiber's sequence has
    mov rdx, r9
    cmp rdx, r13
    cmova rdx, r13
    OTHER rdi, seq
    mov rsi, r12
    xor ecx, ecx
    call sv_common
    mov r10, rcx                    # r10 = what the prompt shares with it
    cmp rcx, r9                     # does it read, and what it has is all in this prompt?
    jne 3f
    mov rcx, [rip+fb_cur]
    xor ecx, 1
    lea rax, [rip+fb_state]
    mov rax, [rax+rcx*8]
    dec rax
    cmp rax, 1
    ja 3f                           # neither 1 nor 2: it has no request, or it waits itself
    OTHER rax, n_ids
    mov r11, [rax]
    cmp r9, r11
    jae 3f                          # its prompt is read
    mov rdx, r11
    cmp rdx, r13
    cmova rdx, r13
    OTHER rdi, ids
    mov rdi, [rdi]
    mov rcx, r10
    call sv_common                  # rcx = what the two prompts share
    dec r11                         # its last checkpoint in there: at a multiple of CK_STEP,
    cmp rcx, r11                    # with more of its prompt behind it, and one token of this
    cmova rcx, r11                  # prompt or more left to read
    lea rax, [r13-1]
    cmp rcx, rax
    cmova rcx, rax
    and rcx, -CK_STEP
    cmp r9, rcx
    jae 3f                          # it is past it
    cmp rbx, r9
    ja 3f                           # this prompt is ahead of it
    lea rax, [rbx+SV_WAIT]
    cmp rcx, rax
    jb 3f
    test rbp, rbp                   # wait: the other fiber goes on
    jnz 2f
    call now_ms
    mov rbp, rax
2:  mov rcx, [rip+fb_cur]
    lea rax, [rip+fb_n]             # no pass of the other is merged with this fiber's
    mov qword ptr [rax+rcx*8], TMAX
    lea rax, [rip+fb_state]
    mov qword ptr [rax+rcx*8], SV_ST
    call fb_switch
    mov rcx, [rip+fb_cur]
    lea rax, [rip+fb_state]
    mov qword ptr [rax+rcx*8], 0
    mov qword ptr [rip+head_last], 0    # (the other's setting: one variable for both)
    call feed_check
    test rax, rax
    jz .Lsv_look
    pop r15                         # the request ends here, or gave way
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    add rsp, 8                      # not back into chat_complete, but out of it
    cmp qword ptr [rip+yielded], 0
    jne 22f                         # it runs again: no log line yet
    call now_ms
    mov [rip+t_prompt], rax
    call rq_ent                     # the counts of its first start, 0 when it was not matched yet
    xor ecx, ecx
    bt qword ptr [rax+RQ_FLAG], RQB_COUNTED
    cmovc rcx, [rax+RQ_CACHED]
    mov [rip+n_cached], rcx
    mov ecx, 0
    bt qword ptr [rax+RQ_FLAG], RQB_SAVED
    cmovc rcx, [rax+RQ_SHARED]
    mov [rip+n_shared], rcx
    call log_request
22: pop r15                         # what chat_complete saved
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

3:  lea rax, [r13-1]                # no wait: its last checkpoint within the common part
    cmp r10, rax
    cmova r10, rax
    OTHER rsi, ck_pos
    xor edx, edx
    xor ecx, ecx
4:  mov rax, [rsi+rcx*8]
    cmp rax, r10                    # (-1, unused, is above every position)
    ja 5f
    cmp rax, rdx
    cmova rdx, rax
5:  inc rcx
    cmp rcx, offset N_CK
    jb 4b
    lea rax, [rbx+SV_FORK]
    cmp rdx, rax
    jae .Lsv_fork
    mov rsi, r12
    mov rdx, r13
    mov rcx, r14
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    jmp park_switch

# The first rdx tokens of the other fiber's sequence, where it has a checkpoint, become the
# current sequence.  Read are its ids, its checkpoints up to there and its caches below
# that position, none of which a pass that is under way changes; not its present state.
# So this is what gen_rewind to that checkpoint would leave of it.
.Lsv_fork:
    mov rbx, rdx
    mov rax, [rip+seq_n]            # the current sequence is kept first (see park_switch)
    sub rax, r14
    cmp rax, offset PARK_MIN
    jb 1f
    call park_keep
1:  OTHER rsi, seq
    lea rdi, [rip+seq]
    mov rcx, rbx
    rep movsd
    xor r12d, r12d
2:  OTHER rax, ck_pos
    mov rax, [rax+r12*8]
    cmp rax, rbx                    # beyond it, or unused (-1)
    jbe 3f
    mov rax, -1
3:  lea rcx, [rip+ck_pos]
    mov [rcx+r12*8], rax
    cmp rax, -1
    je 4f
    OTHER rax, ck_age               # with the marks: the end of a prompt, a pin
    mov rax, [rax+r12*8]
    lea rcx, [rip+ck_age]
    mov [rcx+r12*8], rax
    mov rcx, [rip+state_size]
    mov rax, rcx
    imul rax, r12
    OTHER rsi, ck_mem
    mov rsi, [rsi]
    add rsi, rax
    mov rdi, [rip+ck_mem]
    add rdi, rax
    call par_copy
4:  inc r12
    cmp r12, offset N_CK
    jb 2b
    mov ecx, offset N_PARK          # the caches, by way of the place that holds the current
    lea rax, [rip+park_mem]         # sequence while the file of -k is written (keep_write
    mov r12, [rax+rcx*8]            # fills it anew every time).  Without -k its memory is
                                    # used only here and by park_leave (zpark.s): the caches
                                    # of rbx positions, and kept
    add r12, [rip+pk_ctx]
    call model_swap
    mov rdi, r12
    mov rdx, rbx
    call ctx_save
    call model_swap
    mov rsi, r12
    mov rdx, rbx
    call ctx_load
    mov qword ptr [rip+pe_pos], 0   # the kept logits belong to the sequence that was there
    mov rdi, rbx
    call gen_rewind
    call rb_reset
    lea rsi, [rip+sv_m3]
    call rb_cstr
    mov rax, rbx
    call rb_u64
    lea rsi, [rip+sv_m4]
    call rb_cstr
    xor eax, eax
    test rbp, rbp
    jz 5f
    call now_ms
    sub rax, rbp
5:  call rb_u64
    lea rsi, [rip+sv_m5]
    call sv_log
    mov qword ptr [rip+park_resumed], 0
    mov eax, 1
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret
