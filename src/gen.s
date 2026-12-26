# Sequence state, prompt feeding and the sampler.
.include "defs.inc"

.equ TOPK_MAX, 256
.equ N_CK, 16                       # state checkpoints kept
.equ PARK_MIN, 256                  # a sequence is kept when a prompt would overwrite this many
                                    # of its tokens or more (keeping costs a second or two, as
                                    # much as processing 100 tokens)
.equ PK_IDS, 0                      # a kept sequence: its ids,
.equ PK_CKPOS, MAX_CTX*4            # its checkpoint tables,
.equ PK_CKAGE, PK_CKPOS + N_CK*8
.equ PK_STATE, PK_CKAGE + N_CK*8    # its committed state; then (pk_ck) the N_CK checkpoints
                                    # and (pk_ctx) the caches indexed by position
.equ CK_STEP, 256                   # one every so many tokens while a prompt is fed
.equ CK_KEEP, 1                     # the most recent checkpoints, which always stay (ck_victim)
.equ CK_KEEPEND, 6                  # and the ends of the most recent prompts (ck_end)
.equ CK_PIN, 62                     # bit of a checkpoint's age: pinned, it does not give way (ck_pin)
.equ CK_END, 61                     # bit of a checkpoint's age: taken at the end of a prompt
.equ PIN_NEAR, 1024                 # a pin this close before a new one serves both
.equ POL_SIZE, 24                   # bytes of a profile of policy_auto

.section fdata,"aw",@progbits       # per fiber, see fiber.s: the settings of a request
.balign 8
.globl smp_temp, smp_top_p, smp_min_p, smp_top_k, rng
smp_temp:   .float 1.0              # <= 0: greedy
smp_top_p:  .float 0.95
smp_min_p:  .float 0.0
smp_top_k:  .long 20                # 1 .. 256; other values mean 256
rng:        .quad 0x9e3779b97f4a7c15
spec_on:    .quad 1                 # speculative decoding with the MTP block
.globl ban_id, jc_on, jc_end1, jc_end2, jc_spec, jc_reset, tg_reset, tg_forced
ban_id:     .quad -1                # a token sample never gives, or -1
jc_on:      .quad 0                 # the tokens sample gives form one JSON object (see jc_step)
jc_end1:    .quad -1                # the tokens that end an answer: allowed when the object is complete
jc_end2:    .quad -1
jc_spec:    .quad -1                # ids from here on are special tokens: never part of the object
.globl sp_depth, sp_chain
sp_depth:   .quad 3                 # most drafts per round (1 .. 3; -s 4: 4; -s auto: up to 8)
sp_chain:   .float 0.95             # a further draft only after one at least this probable
                                    # (-s gain: gn_cp, the mark of a round that follows an earlier place)
sp_min:     .float 0.55             # a first draft below this probability is dropped
sp_min2:    .float 0.45             # a further draft below this probability is left out
sp_low:     .float 0.40             # running acceptance below this pauses drafting
sp_ema:     .float 0.8              # running share of rounds whose first draft was right
sp_hi:      .float 0.80             # a third and later draft only from this share on
sp_retry:   .float 2.0              # after a round that was not all accepted: a further draft only
                                    # after one at least this probable (above 1: none, D42)
                                    # (-s gain: gn_q, the share of the chain so far)
.globl sp_mode, sp_low
sp_mode:    .long 0                 # 1: the values above follow sp_ema round by round (-s auto, D81)
                                    # 2: the rule behind policy_auto decides the drafts (-s gain, D84)
sp_copy:    .long 4                 # drafts of a new copy

.section .rodata
.balign 4
g_one:      .float 1.0
g_09:       .float 0.9
g_01:       .float 0.1
g_06:       .float 0.6
g_2m24:     .float 5.9604644775390625e-8

.bss
.section fbss,"aw",@nobits        # per fiber, see fiber.s
.balign 64
.globl tg_on, tg_min, tg_par, tg_tab, tg_nt, tg_np, tg_nn
tg_on:  .space 8                    # tool calls are sampled under the grammar (tg_feed)
tg_min: .space 8                    # the answer must have a call (tool_choice required or named)
tg_par: .space 8                    # further calls may follow the first
tg_tab: .space 8                    # the table of the tools (defs.inc, TG_*), allocated per fiber
tg_nt:  .space 8                    # tools, parameters and bytes of names in it
tg_np:  .space 8
tg_nn:  .space 8
.balign 8
tg_st:  .space TS_SIZE              # the reader of the answer so far
tg_tmp: .space TS_SIZE              # a copy to try a token on
.section tabvars,"aw",@nobits       # after .bss: nothing there moves
tg_fs:  .space 32                   # tg_first: the bytes the reader takes next
tg_fs_on: .space 8                  # sample_from asks tg_fs first
tok_fb: .space 8                    # -> the first byte of every token
.globl smp_plain
smp_plain: .space 8                 # -G: the sampler asks about every token, one by one (for tests)
.section fbss,"aw",@nobits
.balign 8
pend_x: .space 8                    # a sampled token that is not processed yet, or -1
.balign 8
oq: .space 16*4                     # accepted, processed tokens to hand out
.balign 8
oq_n: .space 8
.balign 8
sp_rng: .space 8                    # copy of the random state for drawing drafts
.balign 8
sp_p: .space 8
.balign 8
sp_cool: .space 8                   # tokens left of a pause without drafts
.balign 8
sp_ok: .space 8                     # the last round accepted all its drafts
.balign 8
oq_i: .space 8
.balign 8
seq: .space (MAX_CTX+16)*4          # ids of the committed tokens
.balign 8
seq_n: .space 8
.balign 8
cur_logits: .space 8                # logits after the last committed token, or 0
.balign 8
ck_pos: .space N_CK*8               # position of every checkpoint, -1 = unused
.balign 8
ck_age: .space N_CK*8               # counter value when it was taken
.balign 8
ck_mem: .space 8                    # N_CK saved states
.balign 8
park_resumed: .space 8              # length of the kept sequence the last park_switch went back to, or 0
.balign 8
ng_tab: .space (1 << NG_BITS)*4     # copy drafts: hash of 4 tokens -> index after their last occurrence
.balign 8
ng_done: .space 8                   # the sequence is in ng_tab up to here
.balign 8
cp_src: .space 8                    # a copy is running: index of the token the next one must equal; -1 = none
.balign 8
cp_len: .space 8                    # drafts of its last round
.balign 8
cp_base: .space 8                   # index the drafts of this round were copied from
.balign 8
cp_round: .space 8                  # the drafts of this round are copies
.balign 8
cp_corp: .space 8                   # the running copy reads there, not in the sequence
.balign 8
ext_ids: .space 64*4                # tokens the caller expects next (chat.s: the frame of a tool call)
.balign 8
ext_n: .space 8                     # their number; taken once by gen_next
.balign 8
ext_round: .space 8                 # the drafts of this round are of that kind
.balign 8
feed_hook: .space 8                 # called before every batch of gen_feed, see there
.balign 8
jc_st: .space 56                    # state of the JSON reader after the tokens sampled so far
.balign 8
jc_chk: .space 8                    # sample_from asks jc_ok about every token it would take
gn_at:   .space 8                   # -s gain: seq_n where the round after a checked round that held
                                    # starts, or -1 (none: gen_begin sets that)
gn_from: .space 8                   # -s gain: seq_n at the start of the checked round
gn_run:  .space 8                   # -s gain: tokens the copy has held for
gn_pl:   .space 8                   # -s gain: the place (in the sequence) of the next round's first draft if the copy
                                    # goes on
gn_k:    .space 8                   # -s gain: drafts that followed the place before the chain left it
gn_d:    .space 8                   # -s gain: of 256: the doubt in copy rounds (of the sequence) without draft steps
                                    # (kept from request to request: it is what the copies so far were worth)
short_head: .space 4
runner_id: .space 4
runner_next: .space 4
pending_pair: .space 4
         .space 4096-64             # (a page with them: what stands behind moves by a page, D84)
.bss
.balign 64
.globl seq, seq_n, cur_logits, spec_on, sp_drafts, sp_accepts
.lcomm sp_drafts, 8                 # drafts made, drafts accepted (since the program started)
.lcomm sp_accepts, 8
.lcomm ck_clock, 8
.lcomm park_was1, 5*8               # (the tables of the kept sequences lay here; they are in
.lcomm park_was2, 5*8               # zpark.s since there can be N_PARK of them, and these bytes
.lcomm park_was3, 5*8               # keep the variables behind them in their place)
.lcomm pk_ck, 8                     # offsets in a kept sequence, see PK_STATE
.lcomm pk_ctx, 8
.globl park_resumed, keep_path, keep_secs, keep_dirty, keep_idle, keep_ok, keep_poll
.lcomm keep_secs, 8                 # -K: the file is also written when the server was idle that long, 0 = not
.lcomm keep_dirty, 8                # a request ran since the file was written
.lcomm keep_idle, 8                 # this writing is one of an idle server: it gives way to a connection
.lcomm keep_ok, 8                   # the last keep_write wrote the file
.lcomm keep_abort, 8                # it gave way
.lcomm keep_poll, 8                 # routine that says whether a connection waits (rax != 0)
.lcomm keep_path, 8                 # -k: file the kept sequences are written to at the end, or 0
.lcomm keep_fd, 8
.lcomm keep_tmp, 1024
.equ NG_BITS, 17
.equ CORP_BITS, 20
.lcomm corp, 8                      # the tokens generated so far, in all conversations (1 << CORP_BITS of them, then
.lcomm corp_n, 8                    # from the start again), and how many
.lcomm corp_tab, 8                  # hash of 4 tokens -> index after their last occurrence there
.globl ext_ids, ext_n
.globl feed_hook
.lcomm jc_tmp, 56                   # and a copy to try a token on
.lcomm cand_l, TOPK_MAX*4
.lcomm cand_i, TOPK_MAX*4
.lcomm cand_p, TOPK_MAX*4

.text
.globl gen_reset, gen_feed, sample, gen_init, ck_take, ck_pin, ck_end, gen_rewind, gen_begin, gen_next, park_switch
.globl keep_write, keep_read, gen_init2, gen_park
.globl park_fill, keep_head, keep_io, keep_seq, parked_logits    # zpark.s
.globl pk_ctx, ck_pos, ck_age, ck_mem, N_CK, PARK_MIN     # zserve.s

# Allocate the checkpoint memory.  Call once, after model_init.
# In-memory prompt logits per parking slot, never serialized (their positions: parked_pos
# in zpark.s; one slot more than N_PARK for park_leave).
.lcomm park_was4, 4*8
.lcomm parked_logits, 8
gen_init:
    imul rdi, [rip+n_vocab], N_PARK*4+4
    call alloc
    mov [rip+parked_logits], rax
    mov rdi, [rip+state_size]
    imul rdi, rdi, N_CK
    call alloc
    mov [rip+ck_mem], rax
    mov edi, (1 << CORP_BITS)*4+64
    call alloc
    mov [rip+corp], rax
    mov edi, (1 << CORP_BITS)*4
    call alloc
    mov [rip+corp_tab], rax
    mov rax, [rip+state_size]       # memory of the kept sequences (used as they grow)
    add rax, PK_STATE
    mov [rip+pk_ck], rax
    mov rcx, [rip+state_size]
    imul rcx, rcx, N_CK
    add rax, rcx
    mov [rip+pk_ctx], rax
    push rbx
    xor ebx, ebx
1:  mov rdi, [rip+pk_ctx]
    add rdi, [rip+ctx_size]
    call park_alloc                 # (zpark.s) alloc for the places that -c allows
    lea rcx, [rip+park_mem]
    mov [rcx+rbx*8], rax
    inc ebx
    cmp ebx, N_PARK+1
    jb 1b
    pop rbx
    # fall through
# The same for the second fiber (fiber.s), with its statics in place: its checkpoints.
gen_init2:
    mov rdi, [rip+state_size]
    imul rdi, rdi, N_CK
    call alloc
    mov [rip+ck_mem], rax
    jmp gen_reset

# The end of a request of the second fiber: its sequence goes to the kept ones, where a
# later request finds it whichever fiber takes it, and the fiber has none.
# Clobbers all caller-saved registers.
gen_park:
    cmp qword ptr [rip+seq_n], PARK_MIN
    jb 1f
    mov rdi, -1
    call park_keep                  # (zpark.s)
1:  jmp gen_reset

# Forget the sequence and its checkpoints.  Clobbers rax, rcx, rdi.
gen_reset:
    mov qword ptr [rip+pe_pos], 0
    call model_reset
    mov qword ptr [rip+ng_done], 0
    mov qword ptr [rip+seq_n], 0
    mov qword ptr [rip+cur_logits], 0
    lea rdi, [rip+ck_pos]
    mov rax, -1
    mov ecx, N_CK
    rep stosq
    ret

# Save the committed state as a checkpoint at the current position: in the slot of this
# position (which keeps its pin), else a free one, else the one chosen by ck_victim.
# Clobbers all caller-saved registers (state_save).
ck_take:
    lea rsi, [rip+ck_pos]
    lea rdi, [rip+ck_age]
    mov rax, [rip+seq_n]
    xor r8d, r8d                    # the pin of a checkpoint taken again in its place
    xor ecx, ecx
1:  cmp [rsi+rcx*8], rax
    je 30f
    inc ecx
    cmp ecx, N_CK
    jb 1b
    xor ecx, ecx
2:  cmp qword ptr [rsi+rcx*8], -1
    je 3f
    inc ecx
    cmp ecx, N_CK
    jb 2b
    call ck_victim
    xor r8d, r8d
    jmp 3f
30: mov r8, [rdi+rcx*8]
    shr r8, CK_PIN
    and r8d, 1
    shl r8, CK_PIN
3:  mov [rsi+rcx*8], rax
    mov rax, [rip+ck_clock]
    inc rax
    mov [rip+ck_clock], rax
    or rax, r8
    mov [rdi+rcx*8], rax
    mov rdi, [rip+state_size]
    imul rdi, rcx
    add rdi, [rip+ck_mem]
    jmp state_save

# The checkpoint that gives way when all are in use -> ecx.  The CK_KEEP most recent ones
# stay, and the ends of the CK_KEEPEND most recent prompts: the next request most likely
# continues the last one, or parts at the end of an earlier turn (an agent framework
# that goes back a few turns, D52).  Of the others, the one whose loss leaves the
# smallest gap between the checkpoints before and after it: so the checkpoints spread
# over the whole sequence, and
# a new conversation that begins like an earlier long one (the same system prompt and
# tools) goes back to a checkpoint near the end of what they share, where dropping the
# oldest kept only the last 4,000 tokens of a long prompt (D49).  The latest checkpoint
# by position always stays, and so does a pinned one (ck_pin).  rsi = ck_pos, rdi =
# ck_age, all slots in use.
# Clobbers rdx, r8.
ck_victim:
    push rbx
    push r9
    push r10
    push r11
    push r12
    push r13
    mov r12, -1                     # smallest gap so far
    xor edx, edx                    # its slot
    xor ecx, ecx
1:  mov r8, [rdi+rcx*8]             # newer checkpoints than this one, and newer prompt ends
    bt r8, CK_PIN                   # (a pinned one stays, and is not counted)
    jc 8f
    btr r8, CK_END
    xor r9d, r9d
    xor r13d, r13d
    xor ebx, ebx
2:  mov r10, [rdi+rbx*8]
    bt r10, CK_PIN
    jc 3f
    mov r11, r10
    btr r11, CK_END
    cmp r11, r8
    jbe 3f
    inc r9
    bt r10, CK_END
    jnc 3f
    inc r13
3:  inc ebx
    cmp ebx, N_CK
    jb 2b
    cmp r9, CK_KEEP
    jb 8f
    bt qword ptr [rdi+rcx*8], CK_END
    jnc 31f
    cmp r13, CK_KEEPEND
    jb 8f
31:
    mov r8, [rsi+rcx*8]             # its neighbours by position
    xor r10d, r10d                  # before it (or the start)
    mov r11, -1                     # after it (or none)
    xor ebx, ebx
4:  mov r9, [rsi+rbx*8]
    cmp r9, r8
    jae 5f
    cmp r9, r10
    cmova r10, r9
    jmp 6f
5:  je 6f
    cmp r9, r11
    cmovb r11, r9
6:  inc ebx
    cmp ebx, N_CK
    jb 4b
    cmp r11, -1
    je 8f
    sub r11, r10
    cmp r11, r12
    jae 8f
    mov r12, r11
    mov edx, ecx
8:  inc ecx
    cmp ecx, N_CK
    jb 1b
    mov ecx, edx
    pop r13
    pop r12
    pop r11
    pop r10
    pop r9
    pop rbx
    ret

# ck_take, the checkpoint marked as the end of a prompt (ck_victim keeps the last
# CK_KEEPEND of them).  Clobbers all caller-saved registers.
ck_end:
    call ck_take
    lea rsi, [rip+ck_pos]
    lea rdi, [rip+ck_age]
    mov rax, [rip+seq_n]
    xor ecx, ecx
1:  cmp [rsi+rcx*8], rax
    je 2f
    inc ecx
    cmp ecx, N_CK
    jb 1b
    ret
2:  bts qword ptr [rdi+rcx*8], CK_END
    ret

# Pin the checkpoint at the current position, which ck_take has just saved: ck_victim
# passes over it.  The server pins a point a little before where a new conversation parts
# from the one it shares its beginning with (the same system prompt and tools, then
# something of its own), so that the next new conversation goes back there instead of to
# a checkpoint thousands of tokens before it (D50).  One pin per sequence: a pin at or
# before this position and less than PIN_NEAR tokens before it stays, as it serves
# both; else it is let go.  Clobbers rax, rcx, rdx, rsi, rdi.
ck_pin:
    lea rsi, [rip+ck_pos]
    lea rdi, [rip+ck_age]
    mov rax, [rip+seq_n]
    xor ecx, ecx
1:  bt qword ptr [rdi+rcx*8], CK_PIN
    jnc 2f
    mov rdx, rax
    sub rdx, [rsi+rcx*8]
    cmp rdx, PIN_NEAR               # unsigned: the pin is at or before here, and near
    jb 9f
    btr qword ptr [rdi+rcx*8], CK_PIN
2:  inc ecx
    cmp ecx, N_CK
    jb 1b
    xor ecx, ecx
3:  cmp [rsi+rcx*8], rax
    je 4f
    inc ecx
    cmp ecx, N_CK
    jb 3b
    ret
4:  bts qword ptr [rdi+rcx*8], CK_PIN
9:  ret

# Go back to the latest checkpoint at or before position rdi; later checkpoints are
# dropped.  Without one the sequence is reset.  Returns rax = the new length of the
# sequence.  Clobbers all caller-saved registers.
gen_rewind:
    lea rsi, [rip+ck_pos]
    mov rax, -1                     # best position
    xor edx, edx
    xor ecx, ecx
1:  mov r8, [rsi+rcx*8]
    cmp r8, -1
    je 3f
    cmp r8, rdi
    jbe 2f
    mov qword ptr [rsi+rcx*8], -1   # beyond the point where the sequences part
    jmp 3f
2:  cmp rax, -1
    je 21f
    cmp r8, rax
    jbe 3f
21: mov rax, r8
    mov edx, ecx
3:  inc ecx
    cmp ecx, N_CK
    jb 1b
    cmp rax, -1
    jne 4f
    call gen_reset
    xor eax, eax
    ret
4:  push rax
    mov rsi, [rip+state_size]
    imul rsi, rdx
    add rsi, [rip+ck_mem]
    call state_restore
    pop rax
    mov [rip+seq_n], rax
    mov [rip+n_past], rax
    mov qword ptr [rip+cur_logits], 0
    mov qword ptr [rip+ng_done], 0  # see ng_sync
    ret

# ---- kept sequences ----
# A server that talks to several conversations in turn would process each prompt from the
# start again, because a prompt that does not continue the current sequence overwrites it.
# So up to n_park sequences (-c, zpark.s) are kept besides the current one, each with its
# ids, its committed state, its checkpoints and its part of the caches indexed by position:
# a copy of everything, and going back to it is a copy back, so the model computes exactly
# what it would have computed had the sequence never been left.

# Before a prompt is matched against the current sequence.  rsi = its ids, rdx = their
# number, rcx = the length of the part it shares with the current sequence.  If a kept
# sequence shares more, that one becomes the current sequence: -> rax = 1, and the caller
# matches again.  The current sequence is kept first when the prompt (or the sequence
# coming back) would overwrite PARK_MIN of its tokens or more; which kept one gives way,
# park_keep in zpark.s says.  -> rax = 0: the current sequence stays.  Clobbers all
# caller-saved registers.
park_switch:
    push rbx
    push r12
    push r13
    mov r12, rcx
    mov qword ptr [rip+park_resumed], 0
    mov rbx, -1                     # the kept sequence with the longest common part
    xor r13d, r13d
    xor r8d, r8d
1:  lea r9, [rip+park_n]
    mov r10, [r9+r8*8]
    test r10, r10
    jz 3f
    cmp r10, rdx
    cmova r10, rdx
    lea r9, [rip+park_mem]
    mov r9, [r9+r8*8]
    xor r11d, r11d
2:  cmp r11, r10
    jae 21f
    mov edi, [rsi+r11*4]
    cmp edi, [r9+r11*4]
    jne 21f
    inc r11
    jmp 2b
21: cmp r11, r13
    jbe 3f
    # Full continuation can use committed state. For a short shared prefix
    # require a reachable checkpoint before copying a parked conversation.
    cmp r11, 1024
    jae .Lpark_usable
    lea rax, [rip+park_n]
    cmp r11, [rax+r8*8]
    je .Lpark_usable
    lea rax, [rip+parked_pos]
    cmp r11, [rax+r8*8]
    je .Lpark_usable
    xor ecx, ecx
.Lpark_ck:
    mov rax, [r9+PK_CKPOS+rcx*8]
    cmp rax, rdx
    jae .Lpark_next
    cmp rax, r11
    jbe .Lpark_usable
.Lpark_next:
    inc ecx
    cmp ecx, N_CK
    jb .Lpark_ck
    jmp 3f
.Lpark_usable:
    mov r13, r11
    mov rbx, r8
3:  inc r8
    cmp r8, N_PARK
    jb 1b
    cmp r13, r12
    ja 4f
    mov rbx, -1                     # none shares more: the current sequence stays
4:  mov rax, [rip+seq_n]
    sub rax, r12
    cmp rax, PARK_MIN
    jb 5f
    mov rdi, rbx
    call park_leave                 # (zpark.s) may change rbx: the sequence coming back moves
5:  xor eax, eax
    cmp rbx, -1
    je 6f
    mov rdi, rbx
    call park_load
    mov eax, 1
6:  pop r13
    pop r12
    pop rbx
    ret

# Not called any more: the choice of the place is made by park_keep in zpark.s, which goes
# on in park_fill.  The instructions up to .Lpark_fill stay so that those behind them do.
# (They kept the current sequence in a free place, else in the oldest one, never in place rdi.)
park_save:
    push rbx
    push r12
    push r13
    mov r12, rdi
    mov rbx, -1
    mov r8, -1
    xor ecx, ecx
1:  cmp rcx, r12
    je 3f
    lea rax, [rip+park_n]
    cmp qword ptr [rax+rcx*8], 0
    jne 2f
    mov rbx, rcx
    jmp 4f
2:  lea rax, [rip+park_age]
    mov rdx, [rax+rcx*8]
    cmp rdx, r8
    jae 3f
    mov r8, rdx
    mov rbx, rcx
3:  inc rcx
    cmp rcx, N_PARK
    jb 1b
4:
.Lpark_fill:
    cmp rbx, N_PARK                 # extra slot only used for disk snapshots
    jae .Lskip_pe_save
    mov rax, [rip+pe_pos]
    lea rcx, [rip+parked_pos]
    mov [rcx+rbx*8], rax
    test rax, rax
    jz .Lskip_pe_save
    mov rcx, [rip+n_vocab]
    mov rsi, [rip+pe_logits]
    imul rdi, rbx, 4
    imul rdi, rcx
    add rdi, [rip+parked_logits]
    rep movsd
.Lskip_pe_save:
    lea rax, [rip+park_mem]
    mov r13, [rax+rbx*8]
    lea rsi, [rip+seq]
    lea rdi, [r13+PK_IDS]
    mov rcx, [rip+seq_n]
    rep movsd
    lea rsi, [rip+ck_pos]
    lea rdi, [r13+PK_CKPOS]
    mov ecx, N_CK
    rep movsq
    lea rsi, [rip+ck_age]
    lea rdi, [r13+PK_CKAGE]
    mov ecx, N_CK
    rep movsq
    lea rdi, [r13+PK_STATE]
    call state_save
    xor r12d, r12d                  # the checkpoints in use
5:  lea rax, [rip+ck_pos]
    cmp qword ptr [rax+r12*8], -1
    je 6f
    mov rcx, [rip+state_size]
    mov rsi, rcx
    imul rsi, r12
    mov rdi, rsi
    add rsi, [rip+ck_mem]
    add rdi, r13
    add rdi, [rip+pk_ck]
    call par_copy
6:  inc r12
    cmp r12, N_CK
    jb 5b
    mov rdi, r13
    add rdi, [rip+pk_ctx]
    mov rdx, [rip+seq_n]
    call ctx_save
    mov rax, [rip+seq_n]
    lea rcx, [rip+park_n]
    mov [rcx+rbx*8], rax
    mov rax, [rip+ck_clock]
    inc rax
    mov [rip+ck_clock], rax
    lea rcx, [rip+park_age]
    mov [rcx+rbx*8], rax
    pop r13
    pop r12
    pop rbx
    ret

# A copy of the current sequence in place rdi, whatever was there.
# Clobbers all caller-saved registers.
park_fill:
    push rbx
    push r12
    push r13
    mov rbx, rdi
    jmp .Lpark_fill

# The kept sequence in place rdi becomes the current one; its place is free afterwards.
# The logits of its end come back when they were kept with it (parked_pos).
# Clobbers all caller-saved registers.
park_load:
    push rbx
    push r12
    push r13
    push r14
    mov rbx, rdi
    lea rax, [rip+park_mem]
    mov r13, [rax+rbx*8]
    lea rax, [rip+park_n]
    mov r12, [rax+rbx*8]
    lea rsi, [r13+PK_IDS]
    lea rdi, [rip+seq]
    mov rcx, r12
    rep movsd
    lea rsi, [r13+PK_CKPOS]
    lea rdi, [rip+ck_pos]
    mov ecx, N_CK
    rep movsq
    lea rsi, [r13+PK_CKAGE]
    lea rdi, [rip+ck_age]
    mov ecx, N_CK
    rep movsq
    lea rsi, [r13+PK_STATE]
    call state_restore
    xor r14d, r14d
1:  lea rax, [rip+ck_pos]
    cmp qword ptr [rax+r14*8], -1
    je 2f
    mov rcx, [rip+state_size]
    mov rdi, rcx
    imul rdi, r14
    mov rsi, rdi
    add rdi, [rip+ck_mem]
    add rsi, r13
    add rsi, [rip+pk_ck]
    call par_copy
2:  inc r14
    cmp r14, N_CK
    jb 1b
    mov rsi, r13
    add rsi, [rip+pk_ctx]
    mov rdx, r12
    call ctx_load
    mov [rip+seq_n], r12
    mov [rip+n_past], r12
    mov [rip+park_resumed], r12
    lea rcx, [rip+parked_pos]
    mov rax, [rcx+rbx*8]
    mov [rip+pe_pos], rax
    test rax, rax
    jz .Lskip_pe_load
    mov rcx, [rip+n_vocab]
    mov rdi, [rip+pe_logits]
    imul rsi, rbx, 4
    imul rsi, rcx
    add rsi, [rip+parked_logits]
    rep movsd
.Lskip_pe_load:
    mov qword ptr [rip+cur_logits], 0
    mov qword ptr [rip+ng_done], 0  # see ng_sync
    lea rax, [rip+park_n]
    mov qword ptr [rax+rbx*8], 0
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

# ---- the kept sequences in a file ----
# With -k <file> the server writes its sequences (the current one and the kept ones) to
# that file when it is told to end, and reads them at the next start, so that a restart
# does not make every conversation process its prompt again.  The file starts with what
# the copies depend on (KEEP_VER, the sizes of the layout, an id of the model files);
# when one of them differs the file is not used.  Then per sequence: its length, its ids,
# the checkpoint tables and the committed state, the checkpoints in use, the caches of
# its positions, each as it lies in memory (see PK_IDS).
.equ KEEP_VER, 1                    # to be raised when a state means something else than before
.equ KEEP_CTX, 98304                # header fields 16 and 40: the context limit and the bytes of the
.equ KEEP_CTXB, 11*(2*KEEP_CTX*1024 + (KEEP_CTX/4)*512) # caches at that limit when the format was made
.section .rodata
keep_magic: .ascii "q4kept01"
keep_sfx:   .asciz ".tmp"
keep_m1:    .asciz "q4asm: kept "
keep_m2:    .asciz " conversations for the next start\n"
keep_m3:    .asciz "q4asm: read "
keep_m4:    .asciz " kept conversations\n"
keep_m5:    .asciz "q4asm: the file of kept conversations does not fit this model or build and is not used\n"
keep_m6:    .asciz "q4asm: the kept conversations could not be written\n"
.text

# Read (r10 = 0) or write (r10 = 1) all rdx bytes at rsi through keep_fd.
# -> rax = 0, or -1 when that failed.  Clobbers rcx, rdx, rsi, rdi, r11.
keep_io:
1:  test rdx, rdx
    jz 3f
    mov ecx, 0x40000000             # at most 1 GiB per call
    cmp qword ptr [rip+keep_idle], 0
    je 11f
    push rdx                        # an idle server writes 64 MiB at a time and stops when
    push rsi                        # a connection waits
    call [rip+keep_poll]
    pop rsi
    pop rdx
    test rax, rax
    jz 10f
    mov qword ptr [rip+keep_abort], 1
    jmp 2f
10: mov ecx, 0x4000000
11: push rdx
    mov rax, r10
    mov rdi, [rip+keep_fd]
    cmp rdx, rcx
    cmova rdx, rcx
    syscall
    pop rdx
    cmp rax, -4                     # EINTR
    je 1b
    test rax, rax
    jle 2f
    add rsi, rax
    sub rdx, rax
    jmp 1b
2:  mov rax, -1
    ret
3:  xor eax, eax
    ret

# The 64 bytes at rdi: what a file must say to be read by this program on this model.
keep_head:
    mov rax, [rip+keep_magic]
    mov [rdi], rax
    mov qword ptr [rdi+8], KEEP_VER
    mov qword ptr [rdi+16], KEEP_CTX    # the file depends on no context limit: the two numbers
    mov qword ptr [rdi+24], N_CK        # files have carried stay, so that every build reads
    mov rax, [rip+state_size]           # every build's file (D82)
    mov [rdi+32], rax
    mov eax, KEEP_CTXB
    .byte 0x66, 0x90                    # as long as the load it replaces
    mov [rdi+40], rax
    mov rax, [rip+gguf_id]
    mov [rdi+48], rax
    mov qword ptr [rdi+56], 0       # number of sequences
    ret

# The pieces of a kept sequence (r13 = its memory, r12 = its length) through
# keep_io with r10.  -> rax = 0 or -1.  Clobbers rcx, rdx, rsi, rdi, r11, r14.
keep_seq:
    lea rsi, [r13+PK_IDS]
    lea rdx, [r12*4+7]
    and rdx, -8
    call keep_io
    test rax, rax
    jnz 9f
    lea rsi, [r13+PK_CKPOS]
    mov rdx, [rip+state_size]
    add rdx, 2*N_CK*8
    call keep_io
    test rax, rax
    jnz 9f
    xor r14d, r14d
1:  cmp qword ptr [r13+PK_CKPOS+r14*8], -1
    je 2f
    mov rdx, [rip+state_size]
    mov rsi, rdx
    imul rsi, r14
    add rsi, r13
    add rsi, [rip+pk_ck]
    call keep_io
    test rax, rax
    jnz 9f
2:  inc r14
    cmp r14, N_CK
    jb 1b
    mov rsi, r13
    add rsi, [rip+pk_ctx]
    lea rdx, [r12+3]                # bytes of the caches of r12 positions, as ctx_save packs them
    shr rdx, 2
    shl rdx, 9
    mov rax, r12
    shl rax, 11
    add rdx, rax
    imul rdx, rdx, 11
    call keep_io
9:  ret

# Write the sequences to the file of -k (to <file>.tmp, which then takes its name).
# Nothing without -k.  The kept sequences stay as they are: the current one is copied to
# the place after them and written as the newest.  keep_ok says whether the file was
# written.  Clobbers all caller-saved registers.
keep_write:
    mov qword ptr [rip+keep_ok], 0
    mov qword ptr [rip+keep_abort], 0
    cmp qword ptr [rip+keep_path], 0
    je 9f
    push rbx
    push r12
    push r13
    push r14
    push r15
    sub rsp, 64
    lea rax, [rip+park_n+8]
    mov qword ptr [rax+N_PARK*8-8], 0   # (with +8 above, as long as it was)
    cmp qword ptr [rip+seq_n], PARK_MIN
    jb 1f
    mov edi, N_PARK                 # the current sequence is one of them
    call park_fill
1:  mov rsi, [rip+keep_path]        # <file>.tmp
    lea rdi, [rip+keep_tmp]
    xor ecx, ecx
2:  mov al, [rsi+rcx]
    test al, al
    jz 3f
    mov [rdi+rcx], al
    inc rcx
    cmp rcx, 1000
    jb 2b
    jmp 8f
3:  mov eax, [rip+keep_sfx]
    mov [rdi+rcx], eax
    mov byte ptr [rdi+rcx+4], 0
    mov eax, 2                      # open(O_WRONLY | O_CREAT | O_TRUNC, 0600)
    mov esi, 0x241
    mov edx, 0600
    syscall
    test rax, rax
    js 8f
    mov [rip+keep_fd], rax
    mov rdi, rsp
    call keep_head
    xor r15d, r15d                  # sequences, the oldest first
    xor ecx, ecx
4:  lea rax, [rip+park_n]
    cmp qword ptr [rax+rcx*8], 0
    je 5f
    inc r15
5:  inc ecx
    cmp ecx, N_PARK+1
    jb 4b
    mov [rsp+56], r15
    mov rsi, rsp
    mov edx, 64
    mov r10d, 1
    call keep_io
    test rax, rax
    jnz 7f
    mov [rsp], r15                  # left to write
    mov qword ptr [rsp+8], 0        # age of the one written last
41: cmp qword ptr [rsp], 0
    je 6f
    mov rbx, -1                     # the oldest of those not written yet
    mov r8, -1
    xor ecx, ecx
42: lea rax, [rip+park_n]
    cmp qword ptr [rax+rcx*8], 0
    je 43f
    lea rax, [rip+park_age]
    mov rdx, [rax+rcx*8]
    cmp rdx, [rsp+8]
    jbe 43f
    cmp rdx, r8
    jae 43f
    mov r8, rdx
    mov rbx, rcx
43: inc rcx
    cmp rcx, N_PARK+1
    jb 42b
    mov [rsp+8], r8
    lea rax, [rip+park_mem]
    mov r13, [rax+rbx*8]
    lea rax, [rip+park_n]
    mov r12, [rax+rbx*8]
    mov [rsp+16], r12
    lea rsi, [rsp+16]
    mov edx, 8
    mov r10d, 1
    call keep_io
    test rax, rax
    jnz 7f
    mov r10d, 1
    call keep_seq
    test rax, rax
    jnz 7f
    dec qword ptr [rsp]
    jmp 41b
6:  call ng_save
    test rax,rax
    jnz 7f
    mov eax, 3                      # close, then the file takes its name
    mov rdi, [rip+keep_fd]
    syscall
    mov eax, 82                     # rename
    lea rdi, [rip+keep_tmp]
    mov rsi, [rip+keep_path]
    syscall
    test rax, rax
    js 8f
    lea rsi,[rip+ng_saved]
    call ng_print
    mov qword ptr [rip+keep_ok], 1
    lea rsi, [rip+keep_m1]
    call out_cstr
    mov rax, r15
    call out_u64
    lea rsi, [rip+keep_m2]
    call out_cstr
    call out_flush
    jmp 81f
7:  mov eax, 3
    mov rdi, [rip+keep_fd]
    syscall
    mov eax, 87                     # unlink: the part written is of no use
    lea rdi, [rip+keep_tmp]
    syscall
    cmp qword ptr [rip+keep_abort], 0
    jne 81f
8:  lea rsi, [rip+keep_m6]
    call out_cstr
    call out_flush
81: add rsp, 64
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
9:  ret

# Read the file of -k, if there is one, into the places of the kept sequences.  A file that
# does not fit, or ends early, leaves none.  The file has the oldest sequence first; of one
# with more sequences than -c allows places, park_head (zpark.s) passes over the oldest.
# Call after gen_init.
# Clobbers all caller-saved registers.
keep_read:
    cmp qword ptr [rip+keep_path], 0
    je 9f
    push rbx
    push r12
    push r13
    push r14
    push r15
    sub rsp, 144
    mov eax, 2                      # open(O_RDONLY)
    mov rdi, [rip+keep_path]
    xor esi, esi
    xor edx, edx
    syscall
    test rax, rax
    js 8f                           # no file: nothing to read
    mov [rip+keep_fd], rax
    mov rsi, rsp
    mov edx, 64
    xor r10d, r10d
    call keep_io
    test rax, rax
    jnz 6f
    lea rdi, [rsp+64]
    call park_head                  # keep_head; afterwards the file goes on with n_park sequences at most
    xor ecx, ecx
1:  mov rax, [rsp+rcx*8]
    cmp rax, [rsp+64+rcx*8]
    jne 6f
    inc ecx
    cmp ecx, 7
    jb 1b
    mov r15, [rsp+56]
    cmp r15, N_PARK+1
    ja 6f
    xor ebx, ebx
2:  cmp rbx, r15
    jae 5f
    lea rsi, [rsp+128]
    mov edx, 8
    xor r10d, r10d
    call keep_io
    test rax, rax
    jnz 6f
    mov r12, [rsp+128]
    test r12, r12
    jz 6f
    cmp r12, MAX_CTX
    ja 6f
    mov rcx, rbx
    cmp rcx, N_PARK
    jb 21f
    sub rcx, N_PARK
21: lea rax, [rip+park_mem]
    mov r13, [rax+rcx*8]
    lea rax, [rip+park_n]           # not valid while it is read
    mov qword ptr [rax+rcx*8], 0
    xor r10d, r10d
    call keep_seq
    test rax, rax
    jnz 6f
    mov r14, rbx
    cmp r14, N_PARK
    jb 22f
    sub r14, N_PARK
22: lea rax, [rip+park_n]
    mov [rax+r14*8], r12
    xor ecx, ecx                    # the clock of this program goes on after the ages read
3:  cmp qword ptr [r13+PK_CKPOS+rcx*8], -1
    je 4f
    mov rax, [r13+PK_CKAGE+rcx*8]
    btr rax, CK_PIN
    btr rax, CK_END
    cmp rax, [rip+ck_clock]
    jbe 4f
    mov [rip+ck_clock], rax
4:  inc ecx
    cmp ecx, N_CK
    jb 3b
    mov rax, [rip+ck_clock]         # the file has the oldest sequence first
    inc rax
    mov [rip+ck_clock], rax
    lea rdx, [rip+park_age]
    mov [rdx+r14*8], rax
    inc rbx
    jmp 2b
5:  call ng_read
    cmp r15, N_PARK
    jbe 52f
    mov r15d, N_PARK
52: lea rsi, [rip+keep_m3]
    call out_cstr
    mov rax, r15
    call out_u64
    lea rsi, [rip+keep_m4]
    call out_cstr
    call out_flush
    jmp 7f
6:  lea rdi, [rip+park_n]           # not usable: no kept sequences
    xor eax, eax
    mov ecx, N_PARK
    rep stosq
    lea rsi, [rip+keep_m5]
    call out_cstr
    call out_flush
7:  mov eax, 3
    mov rdi, [rip+keep_fd]
    syscall
8:  add rsp, 144
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
9:  ret

# Append tokens to the sequence and run them through the model.
# rsi = ids (u32), rdx = count -> rax = 0, or -1 when the context cannot hold them (then
# nothing is done), or 1 when feed_hook stopped it: that routine, when set, is called
# before every batch and a result other than 0 ends the feeding there; the sequence then
# holds the batches done so far.  Clobbers all caller-saved registers.
gen_feed:
    push rbx
    push r12
    push r13
    mov r12, rsi
    mov r13, rdx
    mov rax, [rip+seq_n]
    add rax, rdx
    cmp rax, MAX_CTX
    ja 9f
1:  test r13, r13
    jz 8f
    mov rax, [rip+feed_hook]
    test rax, rax
    jz 11f
    call rax
    test rax, rax
    jnz 7f
11: mov rbx, r13
    call fb_feed_max                # 128 tokens a batch, 32 while another request runs
    cmp rbx, rax
    jbe 2f
    mov rbx, rax
2:  mov rax, [rip+seq_n]            # do not run past the next checkpoint position
    and eax, CK_STEP-1
    neg rax
    add rax, CK_STEP
    cmp rbx, rax
    cmova rbx, rax
    mov rax, [rip+seq_n]
    lea rdi, [rip+seq]
    lea rdi, [rdi+rax*4]
    push rdi
    mov rsi, r12
    mov rcx, rbx
    rep movsd
    pop rdi
    mov rsi, rbx
    mov eax, 1                      # final chunk needs its last logit vector
    cmp r13, rbx
    je .Lfeed_head
    inc eax                         # intermediate chunk only commits hidden state and KV
.Lfeed_head:
    mov [rip+head_last], rax
    call fwd_run
    mov qword ptr [rip+head_last], 0
    call mtp_fill
    mov rdi, rbx
    call fwd_commit
    mov rdi, rbx
    call mtp_commit
    add [rip+seq_n], rbx
    test qword ptr [rip+seq_n], CK_STEP-1
    jnz 3f
    cmp r13, rbx                    # only while more of the prompt follows
    je 3f
    call ck_take
3:  xor eax, eax                    # no stale logits on a disconnect between chunks
    cmp r13, rbx
    jne .Lfeed_store
    lea rax, [rbx-1]
    imul rax, [rip+ws_size]
    add rax, [rip+ws_base]
    add rax, [rip+o_logits]
.Lfeed_store:
    mov [rip+cur_logits], rax
    lea r12, [r12+rbx*4]
    sub r13, rbx
    jmp 1b
8:  xor eax, eax
    pop r13
    pop r12
    pop rbx
    ret
7:  mov eax, 1
    pop r13
    pop r12
    pop rbx
    ret
9:  mov rax, -1
    pop r13
    pop r12
    pop rbx
    ret

# Slot of ng_tab for the four tokens that end at index rcx of the sequence -> rax.
# rsi = seq.  Clobbers nothing else.
ng_slot:
    mov eax, [rsi+rcx*4-12]
    imul eax, eax, 0x9e3779b1
    xor eax, [rsi+rcx*4-8]
    imul eax, eax, 0x85ebca6b
    xor eax, [rsi+rcx*4-4]
    imul eax, eax, 0xc2b2ae35
    xor eax, [rsi+rcx*4]
    imul eax, eax, 0x27d4eb2f
    shr eax, 32-NG_BITS
    ret

# Enter the committed tokens that are not in ng_tab yet.  After the sequence was cut back
# (gen_rewind, gen_reset set ng_done to 0) all of it is entered again: entries of the part
# that is gone stay (ng_find checks what it reads) and would hide earlier places of the
# same tokens.  Clobbers rax, rcx, rdx, rsi, rdi, r8.
ng_sync:
    mov rcx, [rip+ng_done]
    mov rdx, [rip+seq_n]
    cmp rcx, rdx
    jbe 0f
    xor ecx, ecx
0:  cmp rcx, 3
    jae 1f
    mov ecx, 3
1:  lea rsi, [rip+seq]
    lea rdi, [rip+ng_tab]
2:  cmp rcx, rdx
    jae 3f
    call ng_slot
    lea r8d, [rcx+1]
    mov [rdi+rax*4], r8d
    inc rcx
    jmp 2b
3:  mov [rip+ng_done], rdx
    ret

# Where did the last three committed tokens and the token at seq[seq_n] occur before?
# -> rax = index of the token that followed them, or 0.  Clobbers rcx, rdx, rsi, rdi.
ng_find:
    mov rcx, [rip+seq_n]
    xor eax, eax
    cmp rcx, 3
    jb 9f
    lea rsi, [rip+seq]
    call ng_slot
    lea rdi, [rip+ng_tab]
    mov eax, [rdi+rax*4]
    cmp rax, 4
    jb 8f
    cmp rax, rcx
    jae 8f
    mov edx, [rsi+rax*4-16]         # the entry may be of another text: compare
    cmp edx, [rsi+rcx*4-12]
    jne 8f
    mov edx, [rsi+rax*4-12]
    cmp edx, [rsi+rcx*4-8]
    jne 8f
    mov edx, [rsi+rax*4-8]
    cmp edx, [rsi+rcx*4-4]
    jne 8f
    mov edx, [rsi+rax*4-4]
    cmp edx, [rsi+rcx*4]
    je 9f
8:  xor eax, eax
9:  ret

# ---- the corpus ----
# A conversation often produces what another one produced: an agent that runs the same
# task again in a new session, an answer that is asked for again.  The copy drafts above
# find text of the sequence only, so every generated token also goes to one long list, and
# when the sequence has no place to copy from, the list is asked.  As with every draft, a
# wrong one costs time and never changes the text.

# Slot of corp_tab for the four tokens that end at index rcx of the tokens at rsi -> rax.
corp_slot:
    mov eax, [rsi+rcx*4-12]
    imul eax, eax, 0x9e3779b1
    xor eax, [rsi+rcx*4-8]
    imul eax, eax, 0x85ebca6b
    xor eax, [rsi+rcx*4-4]
    imul eax, eax, 0xc2b2ae35
    xor eax, [rsi+rcx*4]
    imul eax, eax, 0x27d4eb2f
    shr eax, 32-CORP_BITS
    ret

# Append the rcx tokens at rsi.  A full list starts again; entries of corp_tab for what is
# overwritten stay (corp_find checks what it reads).
# Clobbers rax, rcx, rdx, rsi, rdi, r8, r9.
corp_add:
    mov rdi, [rip+corp]
    mov rdx, [rip+corp_n]
    lea rax, [rdx+rcx]
    cmp rax, 1 << CORP_BITS
    jbe 1f
    xor edx, edx
1:  test rcx, rcx
    jz 4f
2:  mov eax, [rsi]
    mov [rdi+rdx*4], eax
    cmp rdx, 3
    jb 3f
    mov r8, rsi
    mov r9, rcx
    mov rsi, rdi
    mov rcx, rdx
    call corp_slot
    mov rsi, [rip+corp_tab]
    lea ecx, [rdx+1]
    mov [rsi+rax*4], ecx
    mov rsi, r8
    mov rcx, r9
3:  inc rdx
    add rsi, 4
    dec rcx
    jnz 2b
4:  mov [rip+corp_n], rdx
    ret

# Where in the corpus did the last three committed tokens and the token at seq[seq_n]
# occur?  -> rax = index there of the token that followed them, or 0.
# Clobbers rcx, rdx, rsi, rdi.
corp_find:
    mov rcx, [rip+seq_n]
    xor eax, eax
    cmp rcx, 3
    jb 9f
    lea rsi, [rip+seq]
    call corp_slot
    mov rdi, [rip+corp_tab]
    mov eax, [rdi+rax*4]
    cmp rax, 4
    jb 8f
    cmp rax, [rip+corp_n]
    jae 8f
    mov rdi, [rip+corp]
    mov edx, [rdi+rax*4-16]
    cmp edx, [rsi+rcx*4-12]
    jne 8f
    mov edx, [rdi+rax*4-12]
    cmp edx, [rsi+rcx*4-8]
    jne 8f
    mov edx, [rdi+rax*4-8]
    cmp edx, [rsi+rcx*4-4]
    jne 8f
    mov edx, [rdi+rax*4-4]
    cmp edx, [rsi+rcx*4]
    je 9f
8:  xor eax, eax
9:  ret

# Copy up to rcx tokens of the sequence (of the corpus when cp_corp is set) from index rdi
# on as drafts behind the token at rbp; stops at the end of the sequence (the corpus) and
# in front of an end token (r14, r15).  -> rax = drafts written.  Clobbers rdx, rsi, r8.
cp_fill:
    lea rsi, [rip+seq]
    mov rdx, [rip+seq_n]
    cmp qword ptr [rip+cp_corp], 0
    je 0f
    mov rsi, [rip+corp]
    mov rdx, [rip+corp_n]
0:  xor eax, eax
1:  cmp rax, rcx
    jae 2f
    lea r8, [rdi+rax]
    cmp r8, rdx
    jae 2f
    mov r8d, [rsi+r8*4]
    cmp r8, r14
    je 2f
    cmp r8, r15
    je 2f
    mov [rbp+rax*4+4], r8d
    inc rax
    jmp 1b
2:  ret

# Start of a generation: nothing sampled ahead.  With -s auto the running acceptance
# starts again, so that a request does not inherit the profile of the one before; with
# -s gain no copy is counted on from the request before (the doubt gn_d stays).
# Opt-in only. Other sampling modes keep the original gain thresholds.
.pushsection .bss
.globl gn_code
.balign 4
gn_code: .zero 4
.popsection
.pushsection fbss,"aw",@nobits
.balign 4
code_active: .zero 4
.popsection
.pushsection .rodata
.balign 4
code_accept: .float 1.15
code_continue: .float 0.78
.popsection
gen_begin:
    lea rsi,[rip+ct_prior]
    lea rdi,[rip+ct_verify]
    mov ecx,11
    rep movsd
    mov dword ptr [rip+code_active], 0
    cmp dword ptr [rip+gn_code], 0
    je .Lprofile_ready
    cmp qword ptr [rip+lora_count], 0
    je .Lprofile_ready
    cmp dword ptr [rip+smp_temp], 0
    jne .Lprofile_ready
    mov dword ptr [rip+code_active], 1
.Lprofile_ready:
    cmp dword ptr [rip+sp_mode], 0
    je 1f
    mov dword ptr [rip+sp_ema], 0x3f4ccccd  # 0.8
    mov qword ptr [rip+sp_ok], 0
    mov qword ptr [rip+sp_cool], 0
    mov qword ptr [rip+gn_at], -1
    mov qword ptr [rip+gn_run], 0
1:  mov qword ptr [rip+cp_src], -1
    mov qword ptr [rip+pend_x], -1
    mov qword ptr [rip+oq_n], 0
    mov qword ptr [rip+oq_i], 0
    ret
# In place of the call of ng_find at 50 of gen_next (ebx = the round's token, r13d = the first
# draft).  -s gain: ng_tab has the latest place of four tokens, and where a text has the same
# four at several places a new lookup would leave the copy a checked round has just followed.
# So when the round starts where a checked round that held ended (gn_at), and the copy went on
# through the round's token and goes on with the first draft, the round follows from that
# round's place (gn_pl): on to 504.  Otherwise, and with the other options, ng_find.
# (It stands in the pad of D81, so that nothing else moves.)
gn_find:
    cmp dword ptr [rip+sp_mode], 2
    jne 9f
    mov rax, [rip+seq_n]
    cmp rax, [rip+gn_at]
    jne 9f
    mov rax, [rip+gn_pl]            # a place of the sequence: gn_80 notes no other
    cmp rax, [rip+seq_n]
    jae 9f
    lea rcx, [rip+seq]
    cmp [rcx+rax*4-4], ebx
    jne 9f
    cmp [rcx+rax*4], r13d
    jne 9f
    add rsp, 8                      # not back to 50 (cp_corp is 0 from there)
    jmp .Lgn_504
9:  jmp ng_find
.skip 119, 0xcc                     # (D81) keeps gen_next a multiple of 256 bytes from where it was measured

# The next token of the sequence -> rax; -1 when the context is full.  rdi = first end
# token id, rsi = second end token id: an end token is returned without being processed.
# With spec_on, drafts are verified together with the token.  Drafts of the MTP block: up
# to sp_depth of them, a further one only when the draft before it is at least sp_chain
# probable and it is itself at least sp_min2 probable; when the last round did not accept
# all its drafts, the draft before it must also be at least sp_retry probable (by default
# that is never).  With sp_mode these values are taken from policy_auto before every
# round, by the running share of rounds whose first draft was right, and the tokens that
# are committed go to mtp_follow, as a prompt's do.
# With sp_mode 2 (-s gain) the rule behind policy_auto decides the drafts instead: gn_504
# (for a place of the sequence; for one of the corpus it returns) and gn_hook, called at
# 504 and 501, and gn_find, called at 50, when it has the copy's own place, drop their
# return address and go on at the .Lgn_ labels below; gn_cpr and gn_80 return.
# Expected tokens: when the caller has put tokens it expects into ext_ids and the token is
# the first of them, the others (up to 15) are the drafts of the round.
# Copy drafts: when the last four tokens occurred before in the sequence (or, if not there,
# in the corpus of what was generated before) and the MTP
# block's draft is the token that followed them there, the sp_copy (4) tokens that
# followed are the drafts; while every draft of a round is accepted the copy goes on with
# twice as many and one, at most 15 a round.
# Each draft the target's own sample agrees with is a token that cost no pass of its own;
# the tokens are those of plain sampling, because a batch computes each position exactly
# as a single pass does.  Clobbers all caller-saved registers.
gen_next:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    mov r14, rdi
    mov r15, rsi
    mov rax, [rip+oq_i]
    cmp rax, [rip+oq_n]
    jae 1f
    lea rcx, [rip+oq]
    mov eax, [rcx+rax*4]
    inc qword ptr [rip+oq_i]
    jmp 9f
1:  mov rbx, [rip+pend_x]
    mov qword ptr [rip+pend_x], -1
    cmp rbx, -1
    jne 2f
    call sample
    mov ebx, eax
2:  mov rax, rbx
    cmp rbx, r14
    je 9f
    cmp rbx, r15
    je 9f
    mov rax, [rip+seq_n]
    add rax, 17
    cmp rax, MAX_CTX
    ja 3f
    cmp qword ptr [rip+spec_on], 0
    je 3f
    mov qword ptr [rip+ct_count], 0
    mov qword ptr [rip+ct_draft], 0
    mov qword ptr [rip+cp_round], 0
    mov qword ptr [rip+ext_round], 0
    call ng_sync
    mov rcx, [rip+ext_n]            # the caller expects certain tokens and the token is the
    mov qword ptr [rip+ext_n], 0    # first of them: the others are the drafts
    cmp rcx, 2
    jb 22f
    lea rsi, [rip+ext_ids]
    cmp [rsi], ebx
    jne 22f
    mov qword ptr [rip+cp_src], -1
    mov rax, [rip+seq_n]
    lea rbp, [rip+seq]
    lea rbp, [rbp+rax*4]
    mov [rbp], ebx
    dec rcx
    cmp rcx, 15
    jbe 23f
    mov ecx, 15
23: mov r12, rcx
    xor eax, eax
24: mov edx, [rsi+rax*4+4]
    mov [rbp+rax*4+4], edx
    inc rax
    cmp rax, r12
    jb 24b
    add [rip+sp_drafts], r12
    mov qword ptr [rip+ext_round], 1
    jmp 60f
22: mov rax, [rip+cp_src]           # a copy is running and the token continues it?
    cmp rax, -1
    je 21f
    mov qword ptr [rip+cp_src], -1
    lea rcx, [rip+seq]
    cmp qword ptr [rip+cp_corp], 0
    je 220f
    mov rcx, [rip+corp]
220:cmp [rcx+rax*4], ebx
    jne 21f
    mov rcx, [rip+seq_n]            # the batch is built in place
    lea rbp, [rip+seq]
    lea rbp, [rbp+rcx*4]
    mov [rbp], ebx
    lea rdi, [rax+1]
    mov [rip+cp_base], rdi
    mov rcx, [rip+cp_len]
    lea rcx, [rcx*2+1]
    cmp rcx, 15
    jbe 20f
    mov ecx, 15
20: call cp_fill
    test rax, rax
    jz 21f
    mov r12, rax
    add [rip+sp_drafts], rax
    mov qword ptr [rip+cp_round], 1
    jmp 60f
21: cmp qword ptr [rip+sp_cool], 0  # drafts kept failing: a pause without them
    je 4f
    dec qword ptr [rip+sp_cool]
.Lgn_plain:                         # (gn_hook: no draft is worth its position)
3:  sub rsp, 16                     # plain: process the token.  Not through feed_hook:
    mov [rsp], ebx                  # a token that is handed out must be in the sequence,
    mov rax, [rip+feed_hook]        # and the draft above may have used the workspace the
    mov [rsp+8], rax                # logits of the last position were in.
    mov qword ptr [rip+feed_hook], 0
    mov rsi, rsp
    mov edx, 1
    call ct_now
    mov [rip+ct_start], rax
    call gen_feed
    push rax
    call ct_now
    sub rax, [rip+ct_start]
    mov [rip+ct_time], rax
    mov qword ptr [rip+ct_n], 0
    mov qword ptr [rip+ct_k], 0
    call ct_record
    pop rax
    mov rcx, [rsp+8]
    mov [rip+feed_hook], rcx
    add rsp, 16
    cmp rax, -1
    je 9f
    mov rcx, [rip+seq_n]
    lea rsi, [rip+seq]
    lea rsi, [rsi+rcx*4-4]
    mov ecx, 1
    call corp_add
    cmp dword ptr [rip+sp_mode], 0
    je 31f
    mov rax, [rip+seq_n]            # the draft head follows the answer too
    lea rdi, [rip+seq]
    lea rdi, [rdi+rax*4-4]
    mov esi, 1
    call mtp_follow
31: mov rax, rbx
    jmp 9f
4:  mov rax, [rip+seq_n]            # the batch is built in place: token, then drafts
    lea rbp, [rip+seq]
    lea rbp, [rbp+rax*4]
    mov [rbp], ebx
    xor r12d, r12d                  # drafts made
    cmp dword ptr [rip+sp_mode], 0
    je 41f
    lea rsi, [rip+policy_auto+8]    # the profile of this round, by the running acceptance
    vmovss xmm0, [rip+sp_ema]
    vucomiss xmm0, [rip+policy_auto]
    jb 40f
    add rsi, POL_SIZE
    vucomiss xmm0, [rip+policy_auto+4]
    jb 40f
    add rsi, POL_SIZE
40: mov eax, [rsi]
    mov [rip+sp_min], eax
    mov eax, [rsi+4]
    mov [rip+sp_min2], eax
    mov eax, [rsi+8]
    mov [rip+sp_chain], eax
    mov eax, [rsi+12]
    mov [rip+sp_hi], eax
    mov eax, [rsi+16]
    mov [rip+sp_retry], eax
    mov eax, [rsi+20]
    mov [rip+sp_depth], rax
41: mov edi, ebx
    mov rax, [rip+rng]              # the drafts are drawn with the random numbers the
    mov [rip+sp_rng], rax           # target will use at their positions: close
.Lgn_step:                          # (gn_hook: a further draft step, edi = the draft before it)
5:  mov rsi, r12                    # distributions then give the same token
    call ct_now
    mov [rip+ct_start], rax
    call mtp_draft
    push rax
    call ct_now
    sub rax, [rip+ct_start]
    add [rip+ct_draft], rax
    inc qword ptr [rip+ct_count]
    pop rax
    vmovss [rip+sp_p], xmm0
    vxorps xmm1, xmm1, xmm1
    vucomiss xmm1, [rip+smp_temp]
    jae 50f                         # greedy: the most likely token
    mov rsi, [rip+ws_base]
    add rsi, [rip+o_logits]
    mov rcx, [rip+mtp_rows]
    lea rdx, [rip+sp_rng]
    call sample_from
    mov eax, eax                    # row of the draft head -> token id
    mov rcx, [rip+mtp_ids]
    mov eax, [rcx+rax*4]
50: test r12, r12
    jnz 501f
    mov r13d, eax                   # the first draft: does a copy start with it?
    mov qword ptr [rip+cp_corp], 0
    call gn_find                    # ng_find; -s gain may go on to 504 from there
    test rax, rax
    jz 503f
    lea rcx, [rip+seq]
    cmp [rcx+rax*4], r13d
    je 504f
503:call corp_find                  # not in this sequence: in what was generated before?
    test rax, rax
    jz 500f
    mov rcx, [rip+corp]
    cmp [rcx+rax*4], r13d
    jne 500f
    mov qword ptr [rip+cp_corp], 1
.Lgn_504:                           # (gn_find: the round follows the copy of the round before)
504:call gn_504                     # mov [rip+cp_base], rax; -s gain: on to 500 from there (sequence places)
    .byte 0x66, 0x90
    mov rdi, rax
    mov ecx, [rip+sp_copy]
    call cp_fill
    test rax, rax
    jz 500f
    mov r12, rax
    add [rip+sp_drafts], rax
    mov qword ptr [rip+cp_round], 1
    jmp 60f
.Lgn_500:                           # (gn_504: the head drafts the round of a copy)
500:mov eax, r13d
501:call gn_hook                    # vmovss xmm0, [rip+sp_p]; -s gain goes its own way from there
    .byte 0x0f, 0x1f, 0x00
    test r12, r12
    jnz 502f
    vucomiss xmm0, [rip+sp_min]     # a flat first draft is not worth a wider pass
    jb 3b
    jmp 51f
502:vucomiss xmm0, [rip+sp_min2]    # nor is a flat further one: the round goes on with
    jae 51f                         # the drafts before it
.Lgn_excl:                          # (gn_hook: the pass without the draft computed last)
    lea rdi, [r12+1]
    call mtp_draft_end
    jmp 60f
51: mov [rbp+r12*4+4], eax
    inc r12
    inc qword ptr [rip+sp_drafts]
    cmp r12, [rip+sp_depth]
    jae 6f
    cmp r12, 2                      # a third and later draft only while first drafts are
    jb 52f                          # mostly right
    vmovss xmm1, [rip+sp_ema]
    vucomiss xmm1, [rip+sp_hi]
    jb 6f
52: cmp qword ptr [rip+sp_ok], 0    # after a round that was not all accepted: only after a
    jne 53f                         # draft at least sp_retry probable
    vucomiss xmm0, [rip+sp_retry]
    jb 6f
53: vucomiss xmm0, [rip+sp_chain]
    jb 6f
    mov edi, eax
    jmp 5b
.Lgn_pass:                          # (gn_hook: the pass with the drafts so far)
6:  mov rdi, r12
    call mtp_draft_end
60: call ct_now
    mov [rip+ct_start], rax
    mov rdi, rbp
    lea rsi, [r12+1]
    call fwd_run
    call mtp_fill
    mov qword ptr [rip+oq_n], 0
    mov qword ptr [rip+oq_i], 0
    xor r13d, r13d                  # drafts accepted
7:  mov rax, r13
    imul rax, [rip+ws_size]
    add rax, [rip+ws_base]
    add rax, [rip+o_logits]
    mov [rip+cur_logits], rax       # logits after token r13 of the batch
    cmp r13, r12
    jae 8f                          # every draft was right: these logits are the next ones
    call sample
    cmp eax, [rbp+r13*4+4]
    jne 71f
    cmp rax, r14
    je 71f
    cmp rax, r15
    je 71f
    lea rcx, [rip+oq]
    mov [rcx+r13*4], eax
    inc r13
    mov [rip+oq_n], r13
    inc qword ptr [rip+sp_accepts]
    jmp 7b
71: mov [rip+pend_x], rax           # sampled already: the token of the next round
    mov qword ptr [rip+cur_logits], 0
8:  call ct_now
    sub rax, [rip+ct_start]
    mov [rip+ct_time], rax
    mov [rip+ct_n], r12
    mov [rip+ct_k], r13
    call ct_record
    cmp qword ptr [rip+ext_round], 0
    jne 82f
    call gn_cpr                     # cmp qword ptr [rip+cp_round], 0; and for -s gain
    .byte 0x0f, 0x1f, 0x00
    je 80f
    cmp r13, r12                    # a copy goes on while all of its drafts are accepted
    jne 82f
    mov rax, [rip+cp_base]
    add rax, r12
    mov [rip+cp_src], rax
    mov [rip+cp_len], r12
    jmp 82f
80: call gn_80                      # the four instructions that set sp_ok, and what -s gain notes
    .byte 0x66, 0x2e, 0x0f, 0x1f, 0x84, 0x00, 0x00, 0x00, 0x00, 0x00   # (fills their place)
    vmovss xmm0, [rip+sp_ema]       # running share of rounds whose first draft was right
    vmulss xmm0, xmm0, [rip+g_09]
    test r13, r13
    jz 81f
    vaddss xmm0, xmm0, [rip+g_01]
81: vmovss [rip+sp_ema], xmm0
    vucomiss xmm0, [rip+sp_low]
    jae 82f
    mov qword ptr [rip+sp_cool], 24
    vmovss xmm0, [rip+g_06]
    vmovss [rip+sp_ema], xmm0
82: mov rsi, rbp                    # what is committed goes to the corpus
    lea rcx, [r13+1]
    call corp_add
    lea rdi, [r13+1]
    call fwd_commit
    lea rdi, [r13+1]
    call mtp_commit
    lea rax, [r13+1]
    add [rip+seq_n], rax
    cmp dword ptr [rip+sp_mode], 0
    je 83f
    mov rdi, rbp                    # the draft head follows what was accepted, not what
    mov rsi, rax                    # was only drafted
    call mtp_follow
83: mov rax, rbx
9:  pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret
.skip 77, 0xcc                      # (D81) keeps the code after gen_next a multiple of 256 bytes from where it was measured

# Next token from cur_logits: top-k, top-p, min-p, temperature, then a random draw (the
# order of llama.cpp); the largest logit when the temperature is not positive.
# Returns eax.  Clobbers all caller-saved registers.
sample:
    mov rsi, [rip+cur_logits]
    mov rcx, [rip+n_vocab]
    lea rdx, [rip+rng]
    mov rax, [rip+ban_id]           # a token the caller does not want (chat.s: tool_choice
    cmp rax, rcx                    # "none" and the token that opens a tool call)
    jae 0f
    mov dword ptr [rsi+rax*4], 0xff800000   # -inf
0:  mov rax, [rip+jc_on]
    or rax, [rip+tg_on]
    jz sample_from
    sub rsp, 8                      # a JSON object is asked for: only tokens that continue
    cmp qword ptr [rip+tg_on], 0    # it, and the reader takes the one that is chosen
    je 1f
    cmp qword ptr [rip+tg_st+TS_ST], 0      # TG_CONTENT: free text
    je 1f
    cmp qword ptr [rip+smp_plain], 0
    jne 1f
    push rsi                        # inside a tool call: the first bytes the reader takes
    push rcx
    push rdx
    call tg_first
    pop rdx
    pop rcx
    pop rsi
    mov qword ptr [rip+tg_fs_on], 1
1:  mov qword ptr [rip+jc_chk], 1
    call sample_from
    mov qword ptr [rip+jc_chk], 0
    mov qword ptr [rip+tg_fs_on], 0
    mov [rsp], rax
    mov edi, eax
    call jc_take
    mov rax, [rsp]
    add rsp, 8
    ret

# ---- a JSON object as the answer ----
# With response_format the answer must be one JSON object.  Every token sample gives is the
# next token of the answer, in order (also the ones that verify drafts), so a reader of
# JSON follows them: jc_st is its state after the tokens so far.  A token is allowed when
# the reader accepts all its bytes from that state; the tokens that end an answer are
# allowed when the object is complete, and then only they.  The sampler asks about a token
# only when it would take it (jc_ok), so few tokens are tried per choice.
#
# The state (r8): +0 mode, +8 count (hex digits or bytes of a character still to come),
# +16 depth, +24 the open containers (bit 0 = the innermost, 1 = object), +32 the string
# is a key, +40 rest of a literal, +48 white-space bytes in a row.
.equ JM_TOP, 0                      # before the object: '{'
.equ JM_VALUE, 1                    # a value must come
.equ JM_ARR0, 2                     # after '[': a value or ']'
.equ JM_OBJ0, 3                     # after '{': a key or '}'
.equ JM_KEY, 4                      # after ',' in an object: a key
.equ JM_COLON, 5                    # after a key: ':'
.equ JM_AFTER, 6                    # after a value: ',' or the end of the container
.equ JM_STR, 7
.equ JM_ESC, 8
.equ JM_HEX, 9
.equ JM_UTF, 10
.equ JM_MINUS, 11
.equ JM_ZERO, 12
.equ JM_INT, 13
.equ JM_DOT, 14
.equ JM_FRAC, 15
.equ JM_E, 16
.equ JM_ESIGN, 17
.equ JM_EXP, 18
.equ JM_LIT, 19
.equ JM_DONE, 20
.equ JC_DEPTH, 32
.equ JC_WS, 32                      # at most so many white-space bytes in a row between the parts
.section .rodata
.balign 4
jc_tab:
    .long .Lj_top - jc_tab, .Lj_value - jc_tab, .Lj_arr0 - jc_tab, .Lj_obj0 - jc_tab
    .long .Lj_key - jc_tab, .Lj_colon - jc_tab, .Lj_after - jc_tab, .Lj_str - jc_tab
    .long .Lj_esc - jc_tab, .Lj_hex - jc_tab, .Lj_utf - jc_tab, .Lj_minus - jc_tab
    .long .Lj_zero - jc_tab, .Lj_int - jc_tab, .Lj_dot - jc_tab, .Lj_frac - jc_tab
    .long .Lj_e - jc_tab, .Lj_esign - jc_tab, .Lj_exp - jc_tab, .Lj_lit - jc_tab
    .long .Lj_bad - jc_tab
jc_true:    .asciz "rue"
jc_false:   .asciz "alse"
jc_null:    .asciz "ull"
.text

# The reader at r8 takes the byte al.  -> carry set when the byte cannot come here.
# Clobbers rcx, rdx.
jc_step:
    mov rcx, [r8]
    lea rdx, [rip+jc_tab]
    movsxd rcx, dword ptr [rdx+rcx*4]
    add rcx, rdx
    jmp rcx
.Lj_ws:                             # white space between the parts: ZF set, counted
    cmp al, ' '
    je 1f
    cmp al, 10
    je 1f
    cmp al, 9
    je 1f
    cmp al, 13
    je 1f
    mov qword ptr [r8+48], 0
    or ecx, 1                       # ZF clear
    ret
1:  inc qword ptr [r8+48]
    cmp qword ptr [r8+48], JC_WS
    ja 2f
    cmp al, al                      # ZF set
    ret
2:  add rsp, 8                      # too much of it: the byte is refused
.Lj_bad:
    stc
    ret
.Lj_good:
    clc
    ret
.Lj_top:                            # the answer begins with the object
    cmp al, '{'
    jne .Lj_bad
    jmp .Lj_open_obj
.Lj_arr0:
    call .Lj_ws
    je .Lj_good
    cmp al, ']'
    je .Lj_close_arr
    jmp .Lj_val
.Lj_value:
    call .Lj_ws
    je .Lj_good
.Lj_val:
    cmp al, '{'
    je .Lj_open_obj
    cmp al, '['
    je .Lj_open_arr
    cmp al, '"'
    jne 1f
    mov qword ptr [r8+32], 0
    mov qword ptr [r8], JM_STR
    jmp .Lj_good
1:  cmp al, '-'
    jne 2f
    mov qword ptr [r8], JM_MINUS
    jmp .Lj_good
2:  cmp al, '0'
    jne 3f
    mov qword ptr [r8], JM_ZERO
    jmp .Lj_good
3:  lea ecx, [rax-'1']
    cmp cl, 8
    ja 4f
    mov qword ptr [r8], JM_INT
    jmp .Lj_good
4:  lea rcx, [rip+jc_true]
    cmp al, 't'
    je 5f
    lea rcx, [rip+jc_false]
    cmp al, 'f'
    je 5f
    lea rcx, [rip+jc_null]
    cmp al, 'n'
    jne .Lj_bad
5:  mov [r8+40], rcx
    mov qword ptr [r8], JM_LIT
    jmp .Lj_good
.Lj_open_obj:
    mov ecx, 1
    mov qword ptr [r8], JM_OBJ0
    jmp 1f
.Lj_open_arr:
    xor ecx, ecx
    mov qword ptr [r8], JM_ARR0
1:  cmp qword ptr [r8+16], JC_DEPTH
    jae .Lj_bad
    inc qword ptr [r8+16]
    mov rdx, [r8+24]
    add rdx, rdx
    or rdx, rcx
    mov [r8+24], rdx
    jmp .Lj_good
.Lj_close_obj:
    mov ecx, 1
    jmp 1f
.Lj_close_arr:
    xor ecx, ecx
1:  cmp qword ptr [r8+16], 0
    je .Lj_bad
    mov rdx, [r8+24]
    and edx, 1
    cmp edx, ecx
    jne .Lj_bad
    shr qword ptr [r8+24], 1
    mov qword ptr [r8], JM_AFTER
    dec qword ptr [r8+16]
    jnz .Lj_good
    mov qword ptr [r8], JM_DONE
    jmp .Lj_good
.Lj_obj0:
    call .Lj_ws
    je .Lj_good
    cmp al, '}'
    je .Lj_close_obj
    jmp 1f
.Lj_key:
    call .Lj_ws
    je .Lj_good
1:  cmp al, '"'
    jne .Lj_bad
    mov qword ptr [r8+32], 1
    mov qword ptr [r8], JM_STR
    jmp .Lj_good
.Lj_colon:
    call .Lj_ws
    je .Lj_good
    cmp al, ':'
    jne .Lj_bad
    mov qword ptr [r8], JM_VALUE
    jmp .Lj_good
.Lj_after:
    call .Lj_ws
    je .Lj_good
.Lj_aft:
    cmp al, '}'
    je .Lj_close_obj
    cmp al, ']'
    je .Lj_close_arr
    cmp al, ','
    jne .Lj_bad
    mov qword ptr [r8], JM_VALUE
    test qword ptr [r8+24], 1
    jz .Lj_good
    mov qword ptr [r8], JM_KEY
    jmp .Lj_good
.Lj_str:
    cmp al, '"'
    jne 1f
    mov qword ptr [r8], JM_AFTER
    cmp qword ptr [r8+32], 0
    je .Lj_good
    mov qword ptr [r8], JM_COLON
    jmp .Lj_good
1:  cmp al, 0x5c
    jne 2f
    mov qword ptr [r8], JM_ESC
    jmp .Lj_good
2:  cmp al, 0x20
    jb .Lj_bad
    cmp al, 0x80
    jb .Lj_good
    mov ecx, 1                      # a character of several bytes
    cmp al, 0xc2
    jb .Lj_bad
    cmp al, 0xe0
    jb 3f
    mov ecx, 2
    cmp al, 0xf0
    jb 3f
    mov ecx, 3
    cmp al, 0xf4
    ja .Lj_bad
3:  mov [r8+8], rcx
    mov qword ptr [r8], JM_UTF
    jmp .Lj_good
.Lj_utf:
    mov cl, al
    and cl, 0xc0
    cmp cl, 0x80
    jne .Lj_bad
    dec qword ptr [r8+8]
    jnz .Lj_good
    mov qword ptr [r8], JM_STR
    jmp .Lj_good
.Lj_esc:
    mov qword ptr [r8], JM_STR
    cmp al, '"'
    je .Lj_good
    cmp al, 0x5c
    je .Lj_good
    cmp al, '/'
    je .Lj_good
    cmp al, 'b'
    je .Lj_good
    cmp al, 'f'
    je .Lj_good
    cmp al, 'n'
    je .Lj_good
    cmp al, 'r'
    je .Lj_good
    cmp al, 't'
    je .Lj_good
    cmp al, 'u'
    jne .Lj_bad
    mov qword ptr [r8+8], 4
    mov qword ptr [r8], JM_HEX
    jmp .Lj_good
.Lj_hex:
    lea ecx, [rax-'0']
    cmp cl, 9
    jbe 1f
    mov cl, al
    or cl, 0x20
    sub cl, 'a'
    cmp cl, 5
    ja .Lj_bad
1:  dec qword ptr [r8+8]
    jnz .Lj_good
    mov qword ptr [r8], JM_STR
    jmp .Lj_good
.Lj_minus:
    cmp al, '0'
    jne 1f
    mov qword ptr [r8], JM_ZERO
    jmp .Lj_good
1:  lea ecx, [rax-'1']
    cmp cl, 8
    ja .Lj_bad
    mov qword ptr [r8], JM_INT
    jmp .Lj_good
.Lj_int:
    lea ecx, [rax-'0']
    cmp cl, 9
    jbe .Lj_good
.Lj_zero:
    cmp al, '.'
    jne .Lj_frac_e
    mov qword ptr [r8], JM_DOT
    jmp .Lj_good
.Lj_dot:
    lea ecx, [rax-'0']
    cmp cl, 9
    ja .Lj_bad
    mov qword ptr [r8], JM_FRAC
    jmp .Lj_good
.Lj_frac:
    lea ecx, [rax-'0']
    cmp cl, 9
    jbe .Lj_good
.Lj_frac_e:
    mov cl, al
    or cl, 0x20
    cmp cl, 'e'
    jne .Lj_num_end
    mov qword ptr [r8], JM_E
    jmp .Lj_good
.Lj_e:
    cmp al, '+'
    je 1f
    cmp al, '-'
    jne .Lj_esign
1:  mov qword ptr [r8], JM_ESIGN
    jmp .Lj_good
.Lj_esign:
    lea ecx, [rax-'0']
    cmp cl, 9
    ja .Lj_bad
    mov qword ptr [r8], JM_EXP
    jmp .Lj_good
.Lj_exp:
    lea ecx, [rax-'0']
    cmp cl, 9
    jbe .Lj_good
.Lj_num_end:                        # the number is over: the byte is what comes after a value
    mov qword ptr [r8], JM_AFTER
    mov qword ptr [r8+48], 0
    jmp .Lj_after
.Lj_lit:
    mov rcx, [r8+40]
    cmp al, [rcx]
    jne .Lj_bad
    inc rcx
    mov [r8+40], rcx
    cmp byte ptr [rcx], 0
    jne .Lj_good
    mov qword ptr [r8], JM_AFTER
    jmp .Lj_good

# The reader before the first token of an answer.
jc_reset:
    lea rdi, [rip+jc_st]
    xor eax, eax
    mov ecx, 7
    rep stosq
    ret

# May token edi come next?  -> eax = 1 yes, 0 no.  Clobbers rcx, rdx, rsi, rdi, r8, r9.
jc_tok:
    mov eax, edi
    cmp rax, [rip+jc_end1]
    je 1f
    cmp rax, [rip+jc_end2]
    jne 2f
1:  xor eax, eax                    # the end of the answer: when the object is complete
    cmp qword ptr [rip+jc_st], JM_DONE
    sete al
    ret
2:  cmp rax, [rip+jc_spec]
    jae 8f
    cmp qword ptr [rip+jc_st], JM_DONE
    je 8f
    lea rsi, [rip+jc_st]
    lea rdi, [rip+jc_tmp]
    mov ecx, 7
    rep movsq
    mov edi, eax
    call tok_piece
    test rdx, rdx
    jz 8f
    mov rsi, rax
    lea r9, [rax+rdx]
    lea r8, [rip+jc_tmp]
3:  mov al, [rsi]
    call jc_step
    jc 8f
    inc rsi
    cmp rsi, r9
    jb 3b
    mov eax, 1
    ret
8:  xor eax, eax
    ret

# The same question for the sampler: token eax -> ZF set when it may not come.
# Changes no register.
jc_ok:
    push rax
    push rcx
    push rdx
    push rsi
    push rdi
    push r8
    push r9
    push r10
    push r11
    mov edi, eax
    cmp qword ptr [rip+tg_on], 0
    jne 1f
    call jc_tok
    jmp 2f
1:  call tg_tok
2:  test eax, eax
    pop r11
    pop r10
    pop r9
    pop r8
    pop rdi
    pop rsi
    pop rdx
    pop rcx
    pop rax
    ret

# Token edi was chosen: the reader takes its bytes.  Clobbers rax, rcx, rdx, rsi, rdi, r8, r9.
jc_take:
    cmp qword ptr [rip+tg_on], 0
    jne tg_take
    mov eax, edi
    cmp rax, [rip+jc_spec]
    jae 9f
    call tok_piece
    test rdx, rdx
    jz 9f
    mov rsi, rax
    lea r9, [rax+rdx]
    lea r8, [rip+jc_st]
1:  mov al, [rsi]
    call jc_step
    jc 9f
    inc rsi
    cmp rsi, r9
    jb 1b
9:  ret

# ---- tool calls under the grammar of llama.cpp ----
# With tools in the request and tool_choice not "none", llama.cpp's server samples under a
# grammar built from the tool list (common/parsers/qwen3-coder.cpp): a call is
#   <tool_call> "\n<function=" NAME ">\n" ARG* "</function>\n" </tool_call>
#   ARG = "<parameter=" PARAM ">\n" VALUE "\n</parameter>\n"
# with NAME one of the tools, the required parameters of the tool first, each once and in
# any order, then any of the optional ones; VALUE is any text when the parameter's schema
# allows a string, else one JSON value of a type the schema allows.  Before the first call
# the answer is free text; after a call only white space and (when further calls may
# follow) another call; with tool_choice "required" or a named function the answer cannot
# end without a call.  The same here: tg_feed is that grammar as a reader of the tokens,
# and the sampler asks it, as it asks the reader of JSON (jc_ok, jc_take).  Where
# llama.cpp checks a JSON value against the whole schema, this checks its type only.
.equ TG_CONTENT, 0                  # states of the reader
.equ TG_LIT, 1                      # a fixed text, then the state TS_LN
.equ TG_FNAME, 2                    # the name of the tool
.equ TG_ARGS, 3                     # '<' of a parameter or of the end of the function
.equ TG_ARGS2, 4                    # 'p' or '/' after it
.equ TG_PNAME, 5                    # the name of a parameter
.equ TG_VSTR, 6                     # a value that is text, to "\n</parameter>\n"
.equ TG_VJSON, 7                    # a value that is JSON
.equ TG_VTAIL, 8                    # white space after it, then "</parameter>\n"
.equ TG_ETC, 9                      # the token </tool_call>
.equ TG_AFTER, 10                   # after a call
.section .rodata
.balign 4
tg_jt:
    .long .Lg_good - tg_jt, .Lg_lit - tg_jt, .Lg_fname - tg_jt, .Lg_args - tg_jt
    .long .Lg_args2 - tg_jt, .Lg_pname - tg_jt, .Lg_vstr - tg_jt, .Lg_vjson - tg_jt
    .long .Lg_vtail - tg_jt, .Lg_bad - tg_jt, .Lg_after - tg_jt
tg_l_fn:    .asciz "\n<function="
tg_l_nl:    .asciz "\n"
tg_l_par:   .asciz "arameter="
tg_l_efn:   .asciz "function>\n"
tg_l_epar:  .asciz "/parameter>\n"
tg_vend:    .asciz "\n</parameter>\n"
.text

# The reader before the first token of an answer.  Clobbers rax, rcx, rdi.
tg_reset:
    lea rdi, [rip+tg_st]
    xor eax, eax
    mov ecx, TS_SIZE/8
    rep stosq
    mov qword ptr [rip+tg_st+TS_TOOL], -1
    ret

# tool_choice "required" or a function's name: the prompt already opens the call (chat.s,
# force_tool), with "<tool_call>" (edi = 1) or with the line that names the function as
# well (edi = 2; the table then holds that tool only).  Clobbers rax.
tg_forced:
    cmp qword ptr [rip+tg_on], 0
    je 9f
    cmp edi, 2
    je 2f
    lea rax, [rip+tg_l_fn]
    mov [rip+tg_st+TS_LP], rax
    mov qword ptr [rip+tg_st+TS_LN], TG_FNAME
    mov qword ptr [rip+tg_st+TS_ST], TG_LIT
    mov qword ptr [rip+tg_st+TS_NLEN], 0
    ret
2:  mov qword ptr [rip+tg_st+TS_TOOL], 0
    mov qword ptr [rip+tg_st+TS_SEEN], 0
    mov qword ptr [rip+tg_st+TS_ST], TG_ARGS
9:  ret

# The bytes the reader takes next, as a set of 256 bits (tg_fs): a token whose first byte
# is not among them cannot come.  Built for the state the reader is in, before a token is
# sampled inside a tool call; the first time also tok_fb, the first byte of every token
# (0 for a token without bytes, which the reader refuses anyway).
# Clobbers all caller-saved registers.
tg_first:
    push rbx
    push r12
    cmp qword ptr [rip+tok_fb], 0
    jne 2f
    mov rdi, [rip+n_vocab]
    call alloc
    mov [rip+tok_fb], rax
    mov r12, rax
    xor ebx, ebx
1:  mov rdi, rbx
    call tok_piece
    xor ecx, ecx
    test rdx, rdx
    jz 11f
    movzx ecx, byte ptr [rax]
11: mov [r12+rbx], cl
    inc rbx
    cmp rbx, [rip+n_vocab]
    jb 1b
2:  vxorps xmm0, xmm0, xmm0
    vmovups [rip+tg_fs], xmm0
    vmovups [rip+tg_fs+16], xmm0
    xor ebx, ebx
3:  lea rsi, [rip+tg_st]
    lea rdi, [rip+tg_tmp]
    mov ecx, TS_SIZE/8
    rep movsq
    lea r8, [rip+tg_tmp]
    mov al, bl
    call tg_byte
    jc 4f
    bts dword ptr [rip+tg_fs], ebx
4:  inc ebx
    cmp ebx, 256
    jb 3b
    pop r12
    pop rbx
    ret

# May token edi come next?  -> eax = 1 yes, 0 no.  Clobbers rcx, rdx, rsi, rdi, r8, r9,
# r10, r11.
tg_tok:
    cmp qword ptr [rip+tg_st+TS_ST], TG_CONTENT
    jne 1f
    mov eax, edi                    # free text: only the tokens that change something
    cmp rax, [rip+jc_end1]
    je 1f
    cmp rax, [rip+jc_end2]
    je 1f
    cmp edi, [rip+id_tc]
    je 1f
    cmp edi, [rip+id_etc]
    je 1f
    mov eax, 1
    ret
1:  push rdi
    lea rsi, [rip+tg_st]
    lea rdi, [rip+tg_tmp]
    mov ecx, TS_SIZE/8
    rep movsq
    pop rdi
    lea r8, [rip+tg_tmp]
    call tg_feed
    setnc al
    movzx eax, al
    ret

# Token edi was chosen: the reader takes it.  Clobbers rax, rcx, rdx, rsi, rdi, r8 - r11.
tg_take:
    lea r8, [rip+tg_st]
    jmp tg_feed

# The reader at r8 takes token edi -> carry set when the token cannot come here (the
# reader is then in no defined state).  Clobbers rax, rcx, rdx, rsi, rdi, r9, r10, r11.
tg_feed:
    push rbx
    push r12
    mov ebx, edi
    mov rax, rbx
    cmp rax, [rip+jc_end1]
    je 50f
    cmp rax, [rip+jc_end2]
    je 50f
    cmp ebx, [rip+id_tc]
    je 60f
    cmp ebx, [rip+id_etc]
    je 70f
    cmp qword ptr [r8+TS_ST], TG_CONTENT
    je 90f                          # free text: any other token
    cmp rbx, [rip+jc_spec]
    jae 91f                         # in a call: no other special token
    mov edi, ebx
    call tok_piece
    test rdx, rdx
    jz 91f
    mov r12, rax
    lea r9, [rax+rdx]
1:  mov al, [r12]
    call tg_byte
    jc 91f
    inc r12
    cmp r12, r9
    jb 1b
    jmp 90f
50: mov rax, [r8+TS_ST]             # the end of the answer: after a call, or in free text
    cmp rax, TG_AFTER               # when no call is required
    je 90f
    cmp rax, TG_CONTENT
    jne 91f
    cmp qword ptr [rip+tg_min], 0
    je 90f
    jmp 91f
60: mov rax, [r8+TS_ST]             # <tool_call>: in free text, or after a call when
    cmp rax, TG_CONTENT             # further calls may follow
    je 61f
    cmp rax, TG_AFTER
    jne 91f
    cmp qword ptr [rip+tg_par], 0
    je 91f
61: lea rax, [rip+tg_l_fn]
    mov [r8+TS_LP], rax
    mov qword ptr [r8+TS_LN], TG_FNAME
    mov qword ptr [r8+TS_ST], TG_LIT
    mov qword ptr [r8+TS_NLEN], 0
    jmp 90f
70: cmp qword ptr [r8+TS_ST], TG_ETC   # </tool_call>: where the function ended
    jne 91f
    inc qword ptr [r8+TS_CALLS]
    mov qword ptr [r8+TS_ST], TG_AFTER
    mov qword ptr [r8+TS_WS], 0
90: clc
    pop r12
    pop rbx
    ret
91: stc
    pop r12
    pop rbx
    ret

# The reader at r8 takes the byte al -> carry set when it cannot come here.  Keeps r8, r9,
# r12, rbx.  Clobbers rax, rcx, rdx, rsi, rdi, r10, r11.
tg_byte:
    movzx r11d, al
    mov rcx, [r8+TS_ST]
    lea rdx, [rip+tg_jt]
    movsxd rcx, dword ptr [rdx+rcx*4]
    add rcx, rdx
    jmp rcx
.Lg_good:
    clc
    ret
.Lg_bad:
    stc
    ret
.Lg_lit:
    mov rcx, [r8+TS_LP]
    cmp r11b, [rcx]
    jne .Lg_bad
    inc rcx
    mov [r8+TS_LP], rcx
    cmp byte ptr [rcx], 0
    jne .Lg_good
    mov rcx, [r8+TS_LN]
    mov [r8+TS_ST], rcx
    jmp .Lg_good
.Lg_fname:
    cmp r11b, '>'
    jne 1f
    push r11
    mov r11, -1
    call tg_tool_scan               # a tool of exactly this name?
    pop r11
    test rax, rax
    jns 5f
1:  call tg_tool_scan               # a tool whose name goes on with this byte?
    test rax, rax
    js .Lg_bad
    jmp .Lg_append
5:  mov [r8+TS_TOOL], rax
    mov qword ptr [r8+TS_SEEN], 0
    lea rcx, [rip+tg_l_nl]
    mov [r8+TS_LP], rcx
    mov qword ptr [r8+TS_LN], TG_ARGS
    mov qword ptr [r8+TS_ST], TG_LIT
    jmp .Lg_good
.Lg_append:                         # the byte to the name so far
    mov rcx, [r8+TS_NLEN]
    cmp rcx, 255
    jae .Lg_bad
    mov [r8+TS_NBUF+rcx], r11b
    inc qword ptr [r8+TS_NLEN]
    jmp .Lg_good
.Lg_args:
    cmp r11b, '<'
    jne .Lg_bad
    mov qword ptr [r8+TS_ST], TG_ARGS2
    jmp .Lg_good
.Lg_args2:
    cmp r11b, 'p'
    jne 1f
    lea rcx, [rip+tg_l_par]
    mov [r8+TS_LP], rcx
    mov qword ptr [r8+TS_LN], TG_PNAME
    mov qword ptr [r8+TS_ST], TG_LIT
    mov qword ptr [r8+TS_NLEN], 0
    jmp .Lg_good
1:  cmp r11b, '/'                   # the end of the function: when every required
    jne .Lg_bad                     # parameter is there
    call tg_tool_ent
    mov rcx, [rax+16]
    cmp rcx, [r8+TS_SEEN]
    jne .Lg_bad
    lea rcx, [rip+tg_l_efn]
    mov [r8+TS_LP], rcx
    mov qword ptr [r8+TS_LN], TG_ETC
    mov qword ptr [r8+TS_ST], TG_LIT
    jmp .Lg_good
.Lg_pname:
    cmp r11b, '>'
    jne 1f
    push r11
    mov r11, -1
    call tg_par_scan
    pop r11
    test rax, rax
    jns 5f
1:  call tg_par_scan
    test rax, rax
    js .Lg_bad
    jmp .Lg_append
5:  mov r10, [rip+tg_tab]           # parameter rax: its types, and whether it is one of
    mov rcx, rax                    # the required ones
    shl rcx, 4
    add rcx, r10
    mov edx, [rcx+TG_POFF+8]
    mov [r8+TS_MASK], rdx
    cmp dword ptr [rcx+TG_POFF+12], 0
    je 6f
    push rax
    call tg_tool_ent
    pop rcx
    mov edx, [rax+8]
    sub rcx, rdx                    # its place among the tool's parameters
    mov edx, 1
    shl rdx, cl
    or [r8+TS_SEEN], rdx
6:  mov qword ptr [r8+TS_VPOS], 0
    xor eax, eax
    mov [r8+TS_JS], rax
    mov [r8+TS_JS+8], rax
    mov [r8+TS_JS+16], rax
    mov [r8+TS_JS+24], rax
    mov [r8+TS_JS+32], rax
    mov [r8+TS_JS+40], rax
    mov [r8+TS_JS+48], rax
    mov qword ptr [r8+TS_JS], JM_VALUE
    lea rcx, [rip+tg_l_nl]
    mov [r8+TS_LP], rcx
    mov qword ptr [r8+TS_ST], TG_LIT
    mov qword ptr [r8+TS_LN], TG_VSTR
    test qword ptr [r8+TS_MASK], 64
    jnz .Lg_good
    mov qword ptr [r8+TS_LN], TG_VJSON
    jmp .Lg_good
.Lg_vstr:                           # any byte; "\n</parameter>\n" ends the value
    mov rcx, [r8+TS_VPOS]
    lea rdx, [rip+tg_vend]
    cmp r11b, [rdx+rcx]
    jne 1f
    inc rcx
    mov [r8+TS_VPOS], rcx
    cmp byte ptr [rdx+rcx], 0
    jne .Lg_good
    mov qword ptr [r8+TS_ST], TG_ARGS
    jmp .Lg_good
1:  xor ecx, ecx                    # ("\n" occurs in it only at the start and the end)
    cmp r11b, 10
    jne 2f
    mov ecx, 1
2:  mov [r8+TS_VPOS], rcx
    jmp .Lg_good
.Lg_vjson:
    cmp qword ptr [r8+TS_JS+16], 0
    jne 5f                          # inside an object or array: the reader of JSON
    mov rax, [r8+TS_JS]
    cmp rax, JM_VALUE
    jne 2f
    cmp r11b, ' '                   # before the value: white space (the reader counts it),
    je 5f                           # then the first byte must be of an allowed type
    cmp r11b, 10
    je 5f
    cmp r11b, 9
    je 5f
    cmp r11b, 13
    je 5f
    xor edx, edx
    mov ecx, 2
    cmp r11b, '{'
    cmove edx, ecx
    mov ecx, 4
    cmp r11b, '['
    cmove edx, ecx
    mov ecx, 8
    cmp r11b, '-'
    cmove edx, ecx
    lea eax, [r11-'0']
    cmp eax, 9
    cmovbe edx, ecx
    mov ecx, 16
    cmp r11b, 't'
    cmove edx, ecx
    cmp r11b, 'f'
    cmove edx, ecx
    mov ecx, 32
    cmp r11b, 'n'
    cmove edx, ecx
    test rdx, [r8+TS_MASK]
    jz .Lg_bad
    jmp 5f
2:  cmp rax, JM_ZERO                # a number of the top level that may end here:
    je 3f                           # does this byte go on with it?
    cmp rax, JM_INT
    je 3f
    cmp rax, JM_FRAC
    je 3f
    cmp rax, JM_EXP
    jne 5f
3:  lea ecx, [r11-'0']
    cmp ecx, 9
    ja 31f
    cmp rax, JM_ZERO
    jne 5f
    jmp 4f
31: cmp r11b, '.'
    jne 32f
    cmp rax, JM_FRAC
    jae 4f
    jmp 5f
32: mov cl, r11b
    or cl, 0x20
    cmp cl, 'e'
    jne 4f
    cmp rax, JM_EXP
    jne 5f
4:  mov qword ptr [r8+TS_ST], TG_VTAIL  # the number ended before this byte
    mov qword ptr [r8+TS_WS], 0
    mov qword ptr [r8+TS_NL], 0
    jmp .Lg_vtail
5:  push r8
    lea r8, [r8+TS_JS]
    mov al, r11b
    call jc_step
    pop r8
    jc .Lg_bad
    cmp qword ptr [r8+TS_JS+16], 0
    jne .Lg_good
    mov rax, [r8+TS_JS]             # a complete value at the top level
    cmp rax, JM_AFTER
    je 6f
    cmp rax, JM_DONE
    jne .Lg_good
6:  mov qword ptr [r8+TS_ST], TG_VTAIL
    mov qword ptr [r8+TS_WS], 0
    mov qword ptr [r8+TS_NL], 0
    jmp .Lg_good
.Lg_vtail:
    cmp r11b, '<'
    jne 1f
    cmp qword ptr [r8+TS_NL], 0     # "</parameter>\n" after a "\n"
    je .Lg_bad
    lea rcx, [rip+tg_l_epar]
    mov [r8+TS_LP], rcx
    mov qword ptr [r8+TS_LN], TG_ARGS
    mov qword ptr [r8+TS_ST], TG_LIT
    jmp .Lg_good
1:  xor ecx, ecx
    cmp r11b, 10
    jne 2f
    mov ecx, 1
    jmp 3f
2:  cmp r11b, ' '
    je 3f
    cmp r11b, 9
    je 3f
    cmp r11b, 13
    jne .Lg_bad
3:  mov [r8+TS_NL], rcx
.Lg_ws:
    inc qword ptr [r8+TS_WS]
    cmp qword ptr [r8+TS_WS], JC_WS
    ja .Lg_bad
    jmp .Lg_good
.Lg_after:                          # after a call: white space
    cmp r11b, ' '
    je .Lg_ws
    cmp r11b, 10
    je .Lg_ws
    cmp r11b, 9
    je .Lg_ws
    cmp r11b, 13
    je .Lg_ws
    jmp .Lg_bad

# The entry of the tool of the call -> rax.  Clobbers rdx.
tg_tool_ent:
    mov rax, [r8+TS_TOOL]
    shl rax, 5
    add rax, [rip+tg_tab]
    ret

# The first tool whose name matches the name so far (TS_NBUF) -> rax, or -1: r11 = -1,
# a name equal to it; else a name that goes on with the byte r11.
# Clobbers rcx, rdx, rsi, rdi, r10.
tg_tool_scan:
    push rbx
    mov r10, [rip+tg_tab]
    xor ebx, ebx
1:  cmp rbx, [rip+tg_nt]
    jae 8f
    mov rax, rbx
    shl rax, 5
    mov edx, [r10+rax+4]
    mov esi, [r10+rax]
    lea rsi, [r10+rsi+TG_NOFF]
    call tg_cmp
    je 9f
    inc rbx
    jmp 1b
8:  mov rbx, -1
9:  mov rax, rbx
    pop rbx
    ret

# The same for the parameters of the tool of the call that may come now: the required
# ones not given yet, or, once all are there, the optional ones.
tg_par_scan:
    push rbx
    push r12
    push r13
    call tg_tool_ent
    mov r12, rax
    mov ebx, [r12+8]                # first parameter
    mov r13d, [r12+12]
    add r13, rbx                    # end
    mov r10, [rip+tg_tab]
1:  cmp rbx, r13
    jae 8f
    mov rax, rbx
    shl rax, 4
    add rax, r10
    mov rcx, [r12+16]
    cmp rcx, [r8+TS_SEEN]
    je 2f
    cmp dword ptr [rax+TG_POFF+12], 0   # required ones are missing: only those, once each
    je 7f
    mov ecx, ebx
    sub ecx, [r12+8]
    mov rdx, [r8+TS_SEEN]
    shr rdx, cl
    test edx, 1
    jnz 7f
    jmp 3f
2:  cmp dword ptr [rax+TG_POFF+12], 0   # all there: the optional ones
    jne 7f
3:  mov edx, [rax+TG_POFF+4]
    mov esi, [rax+TG_POFF]
    lea rsi, [r10+rsi+TG_NOFF]
    call tg_cmp
    je 9f
7:  inc rbx
    jmp 1b
8:  mov rbx, -1
9:  mov rax, rbx
    pop r13
    pop r12
    pop rbx
    ret

# rsi = a name, rdx = its length -> ZF set when it matches the name so far (see
# tg_tool_scan).  Clobbers rax, rcx, rdi.
tg_cmp:
    mov rcx, [r8+TS_NLEN]
    cmp r11, -1
    jne 1f
    cmp rdx, rcx
    jne 9f
    jmp 2f
1:  cmp rdx, rcx
    jbe 8f
    cmp r11b, [rsi+rcx]
    jne 9f
2:  lea rdi, [r8+TS_NBUF]
3:  test rcx, rcx
    jz 7f
    dec rcx
    mov al, [rdi+rcx]
    cmp al, [rsi+rcx]
    jne 9f
    jmp 3b
7:  cmp al, al
    ret
8:  test rsp, rsp                   # ZF clear
9:  ret

# The same choice from any logits: rsi = logits, rcx = their number, rdx = address of the
# random state to use and advance (one step per call; untouched when greedy).
sample_from:
    push rbx
    push r12
    push r13
    mov r13, rdx
    vxorps xmm0, xmm0, xmm0
    vucomiss xmm0, [rip+smp_temp]
    jb 3f
    vmovss xmm0, [rsi]              # greedy
    xor edx, edx
    mov eax, 1
    cmp qword ptr [rip+jc_chk], 0
    je 1f
    mov eax, 0xff800000             # with a constraint: the largest logit among the tokens
    vmovd xmm0, eax                 # that are allowed
    xor eax, eax
1:  cmp qword ptr [rip+smp_plain], 0 # eight at a time while none is larger (the scan
    jne 22f                         # of 248,320 logits one by one was a million cycles a
    lea r8, [rax+8]                 # token); the one that is larger goes the old way,
                                    # which asks a constraint only then
    cmp r8, rcx
    ja 22f
    vshufps xmm2, xmm0, xmm0, 0
    vinsertf128 ymm2, ymm2, xmm2, 1
21: vmovups ymm1, [rsi+rax*4]
    vcmpps ymm1, ymm1, ymm2, 0x1e
    vmovmskps r9d, ymm1
    test r9d, r9d
    jnz 22f
    mov rax, r8
    add r8, 8
    cmp r8, rcx
    jbe 21b
    cmp rax, rcx
    jae 23f
22: vmovss xmm1, [rsi+rax*4]
    vucomiss xmm1, xmm0
    jbe 2f
    cmp qword ptr [rip+jc_chk], 0
    je 20f
    cmp qword ptr [rip+tg_fs_on], 0 # inside a tool call: the first byte first (see below)
    je 24f
    cmp rax, [rip+jc_spec]
    jae 24f
    mov r8, [rip+tok_fb]
    movzx r8d, byte ptr [r8+rax]
    bt dword ptr [rip+tg_fs], r8d
    jnc 2f
24: call jc_ok
    jz 2f
20: vmovaps xmm0, xmm1
    mov edx, eax
2:  inc rax
    cmp rax, rcx
    jb 1b
23: vzeroupper
    mov eax, edx
    jmp 19f
3:  mov r8d, [rip+smp_top_k]        # the k largest logits, sorted downwards
    lea eax, [r8-1]
    cmp eax, TOPK_MAX
    jb 4f
    mov r8d, TOPK_MAX
4:  lea r9, [rip+cand_l]
    lea r10, [rip+cand_i]
    xor r11d, r11d                  # candidates so far
    xor eax, eax
5:  cmp r11d, r8d                    # with k candidates: eight at a time while none is
    jb 56f                          # above the smallest of them (a constraint is asked
    cmp qword ptr [rip+smp_plain], 0 # only about a token that is)
    jne 52f
    lea rdx, [rax+8]
    cmp rdx, rcx
    ja 52f
    vbroadcastss ymm1, dword ptr [r9+r8*4-4]
53: vmovups ymm0, [rsi+rax*4]
    vcmpps ymm0, ymm0, ymm1, 0x1e
    vmovmskps ebx, ymm0
    test ebx, ebx
    jnz 52f
    mov rax, rdx
    add rdx, 8
    cmp rdx, rcx
    jbe 53b
    cmp rax, rcx
    jae 54f
    jmp 52f
56: cmp qword ptr [rip+tg_fs_on], 0 # fewer than k so far, inside a tool call: sixteen
    je 52f                          # tokens at a time while the first byte of none is in
    lea rdx, [rax+16]               # the set (where fewer than k tokens may come at all,
    cmp rdx, [rip+jc_spec]          # the whole vocabulary is gone through like this)
    ja 52f
    cmp rdx, rcx
    ja 52f
    mov rbx, [rip+tok_fb]
    vmovdqu xmm0, [rbx+rax]
    vpsrlw xmm1, xmm0, 3            # byte b: bit b & 7 of byte b >> 3 of the set
    vpand xmm1, xmm1, [rip+fb_0f]
    vmovdqu xmm2, [rip+tg_fs]
    vpshufb xmm2, xmm2, xmm1
    vmovdqu xmm3, [rip+tg_fs+16]
    vpshufb xmm3, xmm3, xmm1
    vpblendvb xmm2, xmm2, xmm3, xmm0
    vpand xmm1, xmm0, [rip+fb_07]
    vmovdqu xmm3, [rip+fb_bit]
    vpshufb xmm3, xmm3, xmm1
    vptest xmm2, xmm3
    jnz 52f
    mov rax, rdx
    cmp rax, rcx
    jb 56b
    jmp 54f
52: vmovss xmm0, [rsi+rax*4]
    cmp r11d, r8d
    jb 50f
    vucomiss xmm0, [r9+r8*4-4]
    jbe 9f
50: cmp qword ptr [rip+jc_chk], 0
    je 51f
    cmp qword ptr [rip+tg_fs_on], 0 # inside a tool call few tokens may come, the list of
    je 55f                          # candidates never fills, and every token of the
    cmp rax, [rip+jc_spec]          # vocabulary was put to the reader (20 million cycles a
    jae 55f                         # token): first its first byte against the set of tg_first
    mov rdx, [rip+tok_fb]
    movzx edx, byte ptr [rdx+rax]
    bt dword ptr [rip+tg_fs], edx
    jnc 9f
55: call jc_ok                      # a constraint: only tokens that are allowed become candidates
    jz 9f
51: cmp r11d, r8d
    jb 6f
    lea edx, [r8-1]
    jmp 7f
6:  mov edx, r11d
    inc r11d
7:  test edx, edx                   # insertion from the end
    jz 8f
    vmovss xmm1, [r9+rdx*4-4]
    vucomiss xmm1, xmm0
    jae 8f
    vmovss [r9+rdx*4], xmm1
    mov ebx, [r10+rdx*4-4]
    mov [r10+rdx*4], ebx
    dec edx
    jmp 7b
8:  vmovss [r9+rdx*4], xmm0
    mov [r10+rdx*4], eax
9:  inc rax
    cmp rax, rcx
    jb 5b
54: vzeroupper
    mov r12d, r11d                  # r12 = candidates kept
    lea rbx, [rip+cand_p]           # probabilities at temperature 1
    vxorps xmm5, xmm5, xmm5
    xor ecx, ecx
10: vmovss xmm0, [r9+rcx*4]
    vsubss xmm0, xmm0, [r9]
    call expf
    vmovss [rbx+rcx*4], xmm0
    vaddss xmm5, xmm5, xmm0
    inc ecx
    cmp ecx, r12d
    jb 10b
    vxorps xmm4, xmm4, xmm4         # top-p: shortest prefix with enough mass
    vmulss xmm6, xmm5, [rip+smp_top_p]
    xor ecx, ecx
11: vaddss xmm4, xmm4, [rbx+rcx*4]
    inc ecx
    vucomiss xmm4, xmm6
    jae 12f
    cmp ecx, r12d
    jb 11b
12: mov r12d, ecx
    vmovss xmm6, [rbx]              # min-p: relative to the most likely token
    vmulss xmm6, xmm6, [rip+smp_min_p]
    mov ecx, 1
13: cmp ecx, r12d
    jae 14f
    vmovss xmm0, [rbx+rcx*4]
    vucomiss xmm0, xmm6
    jb 14f
    inc ecx
    jmp 13b
14: mov r12d, ecx
    vxorps xmm5, xmm5, xmm5         # weights at the temperature
    xor ecx, ecx
15: vmovss xmm0, [r9+rcx*4]
    vsubss xmm0, xmm0, [r9]
    vdivss xmm0, xmm0, [rip+smp_temp]
    call expf
    vmovss [rbx+rcx*4], xmm0
    vaddss xmm5, xmm5, xmm0
    inc ecx
    cmp ecx, r12d
    jb 15b
    mov rax, [r13]                  # xorshift64*
    mov rdx, rax
    shr rdx, 12
    xor rax, rdx
    mov rdx, rax
    shl rdx, 25
    xor rax, rdx
    mov rdx, rax
    shr rdx, 27
    xor rax, rdx
    mov [r13], rax
    mov rdx, 0x2545f4914f6cdd1d
    imul rax, rdx
    shr rax, 40
    vcvtsi2ss xmm0, xmm0, rax
    vmulss xmm0, xmm0, [rip+g_2m24] # uniform in [0, 1)
    vmulss xmm0, xmm0, xmm5
    xor ecx, ecx
16: vsubss xmm0, xmm0, [rbx+rcx*4]
    vxorps xmm1, xmm1, xmm1
    vucomiss xmm0, xmm1
    jb 17f
    inc ecx
    cmp ecx, r12d
    jb 16b
    dec ecx
17: mov eax, [r10+rcx*4]
19: pop r13
    pop r12
    pop rbx
    ret
.text
fb_0f:  .fill 16, 1, 0x0f           # for the scan by first bytes in sample_from; here, not in
fb_07:  .fill 16, 1, 0x07           # .rodata, so that nothing there moves
fb_bit: .byte 1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128

# -s 4: up to four drafts a round, a further one after a round that was not all accepted
# when the draft before it is at least 0.95 probable, a new copy with two drafts (D81).
# Call once, before the fibers are made.  Keeps all registers.
.globl sp_four
sp_four:
    mov qword ptr [rip+sp_depth], 4
    mov dword ptr [rip+sp_min], 0x3f3851ec      # 0.72
    mov dword ptr [rip+sp_min2], 0x3f2e147b     # 0.68
    mov dword ptr [rip+sp_chain], 0x3f666666    # 0.90
    mov dword ptr [rip+sp_hi], 0x3f266666       # 0.65
    mov dword ptr [rip+sp_retry], 0x3f733333    # 0.95
    mov dword ptr [rip+sp_copy], 2
    ret

# -s auto (D81): the two shares of rounds with a right first draft at which the profile
# changes, then the three profiles from the lowest share up.  A profile: sp_min, sp_min2,
# sp_chain, sp_hi, sp_retry, sp_depth.  The values were measured on the server the engine
# was written for, with the draft block and the head list it runs with there.  Here, not
# in .rodata, so that nothing there moves.
policy_auto:
    .float 0.70, 0.84
    .float 0.65, 0.58, 0.90, 0.62, 0.95
    .long 4
    .float 0.50, 0.50, 0.78, 0.55, 0.82
    .long 8
    .float 0.54, 0.50, 0.72, 0.55, 0.74
    .long 8
# -s gain (D84).  A draft joins the round while the share of chains like the one up to it
# that are right, times what a token costs on average, is at least what its position adds
# to the pass; a further step is computed while that can still be expected.  The draft
# head's own probability is too sure of itself (of drafts it gives 0.90 to 0.95, 76% are
# right as first drafts and 65% as second), so the share comes from a table by the depth
# and the probability, counted on 32 prompts with eight drafts at every position, at
# temperature 0 and with the default sampling (16,552 positions).  The costs are those
# measured on the server: a pass with 0 .. 8 drafts 124, 150.5, 177, 216, 256, 288, 332,
# 369, 414 million cycles, a draft step 6.2, a token worth 80, and three of four further
# drafts right.
# A copy of a place in the sequence (found at 50) is not taken as it stands (one of what
# was written before, the corpus, found at 503, is: asked again, a request is a copy from
# its fourth token on, and there the draft head leaves it about three rounds in four,
# D84): the head drafts the round, a draft that
# is the earlier place's token counts as right with at least gn_same, and while the two
# agree the round goes on to 15 drafts.  Once the copy has held for GN_TOK tokens over
# such rounds, the next round copies without draft steps as the other options do, as long
# as gn_d says that such rounds paid lately: a whole one halves it, one the copy ended in
# moves it a quarter of the way to 256.  A round behind a checked round that held follows
# from that round's place while the round's token and the first draft are what stands
# there (gn_find, behind gen_begin), not from the latest place of its last four tokens.
# The state (gn_at .. gn_d) is the fiber's: two requests at once have one each.  (gn_ is
# this rule here; model.s has a gn_tab and gn_dims of its own.)
# gn_hook: in place of the load of sp_p at 501 of gen_next: eax = the draft, r12 = drafts
# so far.
.equ GN_MAGIC, 0x43504721           # gn_cp: the round follows an earlier place (+1: it did until the
                                    # chain left it); no probability in sp_chain has these bits
.equ GN_DOUBT, 77                   # of 256: copies go on without draft steps while gn_d is at most this
.equ GN_TOK, 16                     # tokens a copy has to hold for before it goes on without draft steps
gn_hook:
    vmovss xmm0, [rip+sp_p]
    cmp dword ptr [rip+sp_mode], 2
    je 1f
    ret
1:  add rsp, 8                      # not back to 501
    lea rdx, [rip+gn_edge]
    xor ecx, ecx
2:  vucomiss xmm0, [rdx+rcx*4]
    jb 3f
    inc ecx
    cmp ecx, 12
    jb 2b
3:  mov rdx, r12                    # the table's row: depth 1, 2, 3, 4 and more
    cmp rdx, 3
    jbe 4f
    mov edx, 3
4:  imul edx, edx, 13
    add edx, ecx
    mov rcx, [rip+gn_calp]
    cmp dword ptr [rip+code_active], 0
    je .Lprior_cal
    lea rcx, [rip+code_cal]
.Lprior_cal:
    vmovss xmm1, [rcx+rdx*4]        # the share of such drafts that are right
    cmp dword ptr [rip+gn_cp], GN_MAGIC
    jne 45f
    mov rdx, [rip+cp_base]          # an earlier place is followed: has it the same token here?
    add rdx, r12
    lea rcx, [rip+seq]
    cmp rdx, [rip+seq_n]
    jae 44f
    cmp [rcx+rdx*4], eax
    jne 44f
    vmaxss xmm1, xmm1, [rip+gn_same]
    jmp 45f
44: mov dword ptr [rip+gn_cp], GN_MAGIC+1   # no: the chain goes on by itself;
    mov [rip+gn_k], r12             # the place was followed for r12 drafts
45: test r12, r12
    jz 5f
    vmulss xmm1, xmm1, [rip+gn_q]   # and of the chain up to it
5:  lea rcx, [rip+gn_tau]
    vmovss xmm2, [rcx+r12*4]
    cmp dword ptr [rip+code_active], 0
    je .Laccept_test
    vmulss xmm2, xmm2, [rip+code_accept]
.Laccept_test:
    vucomiss xmm1, xmm2
    jae 6f
    test r12, r12                   # not worth its position
    jz .Lgn_plain
    jmp .Lgn_excl
6:  vmovss [rip+gn_q], xmm1
    mov [rbp+r12*4+4], eax
    inc r12
    inc qword ptr [rip+sp_drafts]
    cmp r12, 15
    jae .Lgn_pass
    cmp dword ptr [rip+gn_cp], GN_MAGIC
    je 7f                           # while the earlier place agrees, the next step is worth it
    cmp r12, 8                      # (to 15 drafts, as a copy has; by itself a chain has 8)
    jae .Lgn_pass
    lea rcx, [rip+gn_sig]
    vmovss xmm2, [rcx+r12*4-4]
    cmp dword ptr [rip+code_active], 0
    je .Lcontinue_test
    vmulss xmm2, xmm2, [rip+code_continue]
    cmp dword ptr [rip+gn_code],2
    jne .Lcontinue_test
    lea rcx,[rip+ct_verify]
    vmovss xmm3,[rcx+r12*4+4]
    vsubss xmm3,xmm3,[rcx+r12*4]
    vaddss xmm3,xmm3,[rip+ct_step]
    vdivss xmm3,xmm3,[rip+ct_unit]
    vmaxss xmm3,xmm3,[rip+ct_lo]
    vminss xmm3,xmm3,[rip+ct_hi]
    vsubss xmm3,xmm3,xmm2
    vmulss xmm3,xmm3,[rip+ct_blend]
    vaddss xmm2,xmm2,xmm3
.Lcontinue_test:
    vucomiss xmm1, xmm2
    jb .Lgn_pass
7:  mov edi, eax
    jmp .Lgn_step
gn_504:                             # in place of the store at 504: rax = the earlier place
    mov [rip+cp_base], rax
    cmp dword ptr [rip+sp_mode], 2
    je 1f
0:  ret
1:  cmp qword ptr [rip+cp_corp], 0  # what was written before is copied as the other options copy
    jne 0b
    mov dword ptr [rip+gn_cp], GN_MAGIC
    mov rcx, [rip+seq_n]
    mov [rip+gn_from], rcx
    cmp rcx, [rip+gn_at]
    jne 3f
    cmp rax, [rip+gn_pl]            # right behind a checked round that held: from the next place?
    je 2f
3:  call gn_end                     # no: the count starts anew
2:  add rsp, 8
    jmp .Lgn_500
gn_80:                              # in place of the four instructions at 80
    xor eax, eax
    cmp r13, r12
    sete al
    mov [rip+sp_ok], rax
    cmp dword ptr [rip+sp_mode], 2
    jne 9f
    mov rcx, r12                    # the drafts that followed the earlier place: all of them,
    mov eax, [rip+gn_cp]
    cmp eax, GN_MAGIC
    je 1f
    cmp eax, GN_MAGIC+1             # or those before the head's chain left it
    jne 8f
    mov rcx, [rip+gn_k]
1:  mov dword ptr [rip+gn_cp], 0
    cmp r13, rcx                    # exactly these were accepted: the copy holds (one more: the
    jne 8f                          # chain's own draft was right, and the copy is over)
    mov rax, [rip+gn_from]
    lea rax, [rax+rcx+1]
    mov [rip+gn_at], rax            # the next round starts there,
    mov rax, [rip+cp_base]
    lea rax, [rax+rcx+1]
    mov [rip+gn_pl], rax            # with a first draft from this place if the copy goes on
    mov rax, [rip+gn_run]
    lea rax, [rax+rcx+1]            # tokens it has held for
    cmp rax, GN_TOK+15              # long enough, and 15 more: it has lasted through what would
    jb 2f                           # have been a round without draft steps (the next 15 count anew)
    sub rax, 15
    shr qword ptr [rip+gn_d], 1
2:  mov [rip+gn_run], rax
    cmp rax, GN_TOK
    jb 9f
    cmp qword ptr [rip+gn_d], GN_DOUBT
    ja 9f                           # long enough, but such rounds did not pay lately
    mov [rip+cp_len], rax           # the next round copies from the place without draft steps
    add rcx, [rip+cp_base]
    mov [rip+cp_src], rcx
    mov qword ptr [rip+gn_run], 0   # (counted by its own rounds from here)
9:  ret
8:  call gn_end
    mov qword ptr [rip+gn_at], -1
    ret
gn_end:                             # a copy is over (or there was none): one long enough for a
    mov rax, [rip+gn_run]           # round without draft steps ended inside what would have been one
    mov qword ptr [rip+gn_run], 0
    cmp rax, GN_TOK
    jb 9f
gn_bad:                             # a quarter of the way to 256
    mov rax, [rip+gn_d]
    mov ecx, 256
    sub rcx, rax
    shr rcx, 2
    add rax, rcx
    mov [rip+gn_d], rax
9:  ret
gn_cpr:                             # in place of the test of cp_round before 80: of a copy round
    cmp dword ptr [rip+sp_mode], 2  # without draft steps -s gain notes whether it was accepted whole
    jne 1f
    cmp qword ptr [rip+cp_round], 0
    je 1f
    cmp qword ptr [rip+cp_corp], 0  # (not of what was written before)
    jne 1f
    cmp r13, r12
    jne 2f
    shr qword ptr [rip+gn_d], 1
    jmp 1f
2:  call gn_bad
1:  cmp qword ptr [rip+cp_round], 0
    ret
gn_same: .float 0.97
.set gn_cp, sp_chain                # set at 504 for one round (sp_chain is loaded anew for each)
gn_edge: .float 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.98, 0.995
.pushsection calvars,"aw",@nobits   # after tabvars: nothing there moves
.globl gn_calp, gn_cal
gn_calp: .space 8                   # -> the table: gn_cal (load_files), or the one a draft block file brings (mtp_merge)
.popsection
gn_cal:  .float 0.006, 0.085, 0.151, 0.186, 0.290, 0.388, 0.441, 0.515, 0.631, 0.751, 0.827, 0.893, 0.985
         .float 0.032, 0.046, 0.095, 0.193, 0.243, 0.357, 0.390, 0.496, 0.555, 0.672, 0.750, 0.839, 0.976
         .float 0.052, 0.052, 0.093, 0.142, 0.245, 0.302, 0.421, 0.455, 0.521, 0.640, 0.738, 0.830, 0.968
         .float 0.004, 0.073, 0.103, 0.146, 0.218, 0.309, 0.346, 0.424, 0.528, 0.620, 0.704, 0.776, 0.954
gn_tau:  .float 0.420, 0.405, 0.488, 0.500, 0.400, 0.550, 0.463, 0.563    # position n + 1: what it adds / 80
         .float 0.500, 0.315, 0.315, 0.315, 0.315, 0.315, 0.315           # 9 .. 15: checked rounds only
                                                                           # (from the passes of 9 and 15: 455, 605)
gn_sig:  .float 0.610, 0.753, 0.770, 0.637, 0.837, 0.720, 0.853           # after n drafts: (the next
                                                                           # position + a step) / 60
.set gn_q, sp_retry                 # the chain's share: sp_retry is free in this mode
.skip 124, 0xcc                     # keeps the code of the files after this one a multiple of 256 bytes from where it was measured

.pushsection .rodata
.balign 16
code_cal:
    .float 0.09600000, 0.15300000, 0.26199999, 0.33300000, 0.46426176, 0.57464828, 0.62261494, 0.69926702, 0.76956475, 0.86478053, 0.92170351, 0.95920630, 0.99503850
    .float 0.09200000, 0.18099999, 0.24300000, 0.33600000, 0.46681337, 0.54026619, 0.60962463, 0.68367454, 0.78073599, 0.86000810, 0.91735877, 0.96178414, 0.99503850
    .float 0.09400000, 0.16500001, 0.27300000, 0.35900000, 0.48373153, 0.53779785, 0.59906441, 0.70173646, 0.79638468, 0.86382294, 0.92389796, 0.96706902, 0.99503850
    .float 0.08200000, 0.15800001, 0.26199999, 0.35900000, 0.50467479, 0.55831267, 0.62667416, 0.70420815, 0.80960961, 0.87444756, 0.93057707, 0.97256061, 0.99503850
.popsection

.pushsection fbss,"aw",@nobits
.balign 8
ct_start: .zero 8
ct_n: .zero 8
ct_k: .zero 8
ct_time: .zero 8
ct_draft: .zero 8
ct_count: .zero 8
.popsection
.text
ct_now:
    push rdx
    lfence
    rdtsc
    shl rdx,32
    or rax,rdx
    pop rdx
    ret
# Per-request TSC moving means. V[n] verifies the anchor plus n drafts.
# Compare marginal cost (V[n+1]-V[n]+draft) to time per committed token.
.pushsection fbss,"aw",@nobits
.balign 8
ct_verify: .zero 36
ct_step: .zero 4
ct_unit: .zero 4
.popsection
.pushsection .rodata
.balign 4
ct_prior: .float 124200000,145800000,164700000,199800000,234900000,261900000,299700000,324000000,364500000
          .float 4455000,55350000
ct_rate: .float 0.125
ct_lo: .float 0.36
ct_hi: .float 0.85
ct_blend: .float 0.50
.popsection
.text
ct_record:
    cmp dword ptr [rip+code_active],0
    je .Lct_ret
    mov rax,[rip+ct_n]
    cmp rax,8
    ja .Lct_ret
    lea rdx,[rip+ct_verify]
    vxorps xmm0,xmm0,xmm0
    vcvtsi2ss xmm1,xmm0,qword ptr [rip+ct_time]
    vmovss xmm2,[rdx+rax*4]
    vaddss xmm3,xmm2,xmm2
    vucomiss xmm1,xmm3
    ja .Lct_ret
    vsubss xmm3,xmm1,xmm2
    vmulss xmm3,xmm3,[rip+ct_rate]
    vaddss xmm3,xmm3,xmm2
    vmovss [rdx+rax*4],xmm3
    mov rax,[rip+ct_count]
    test rax,rax
    jz .Lct_ret
    vcvtsi2ss xmm2,xmm0,qword ptr [rip+ct_draft]
    vcvtsi2ss xmm3,xmm0,rax
    vdivss xmm3,xmm2,xmm3
    vmovss xmm4,[rip+ct_step]
    vsubss xmm3,xmm3,xmm4
    vmulss xmm3,xmm3,[rip+ct_rate]
    vaddss xmm3,xmm3,xmm4
    vmovss [rip+ct_step],xmm3
    mov rax,[rip+ct_k]
    inc rax
    vcvtsi2ss xmm3,xmm0,rax
    vaddss xmm1,xmm1,xmm2
    vdivss xmm1,xmm1,xmm3
    vmovss xmm2,[rip+ct_unit]
    vsubss xmm1,xmm1,xmm2
    vmulss xmm1,xmm1,[rip+ct_rate]
    vaddss xmm1,xmm1,xmm2
    vmovss [rip+ct_unit],xmm1
.Lct_ret:
    ret

# Optional trailer of the existing private -k snapshot. Persist committed
# token ids only. Rebuild the four-token index instead of trusting offsets.
.pushsection .rodata
ng_tag: .ascii "q4ng0001"
ng_saved: .asciz "q4asm: saved n-gram tokens: "
ng_loaded: .asciz "q4asm: loaded n-gram tokens: "
ng_bad: .asciz "q4asm: ignored invalid n-gram trailer\n"
ng_lf: .asciz "\n"
.popsection
.text
# rsi = ids, rcx = count. Return a rolling checksum, CF on invalid id.
ng_sum:
    mov eax, 2166136261
1:  test rcx, rcx
    jz 2f
    mov edx, [rsi]
    cmp rdx, [rip+n_vocab]
    jae 3f
    xor eax, edx
    imul eax, eax, 16777619
    add rsi, 4
    dec rcx
    jmp 1b
2:  clc
    ret
3:  stc
    ret
ng_save:
    sub rsp,24
    mov rax,[rip+ng_tag]
    mov [rsp],rax
    mov rcx,[rip+corp_n]
    mov [rsp+8],rcx
    mov rsi,[rip+corp]
    call ng_sum
    jc 1f
    mov [rsp+16],rax
    mov rsi,rsp
    mov edx,24
    mov r10d,1
    call keep_io
    test rax,rax
    jnz 1f
    mov rsi,[rip+corp]
    mov rdx,[rsp+8]
    shl rdx,2
    mov r10d,1
    call keep_io
    add rsp,24
    ret
1:  mov rax,-1
    add rsp,24
    ret
ng_read:
    sub rsp,24
    mov rsi,rsp
    mov edx,8
    xor r10d,r10d
    call keep_io
    test rax,rax
    jnz 9f                        # legacy file ends after the last sequence
    mov rax,[rip+ng_tag]
    cmp [rsp],rax
    jne 8f
    lea rsi,[rsp+8]
    mov edx,16
    xor r10d,r10d
    call keep_io
    test rax,rax
    jnz 8f
    mov rdx,[rsp+8]
    cmp rdx,1<<CORP_BITS
    ja 8f
    shl rdx,2
    mov rsi,[rip+corp]
    xor r10d,r10d
    call keep_io
    test rax,rax
    jnz 8f
    mov rsi,[rip+corp]
    mov rcx,[rsp+8]
    call ng_sum
    jc 8f
    cmp rax,[rsp+16]
    jne 8f
    mov rsi,[rip+corp]
    mov rcx,[rsp+8]
    call corp_add
    lea rsi,[rip+ng_loaded]
    call ng_print
    jmp 9f
8:  lea rsi,[rip+ng_bad]
    call out_cstr
    call out_flush
9:  add rsp,24
    ret
ng_print:
    call out_cstr
    mov rax,[rip+corp_n]
    call out_u64
    lea rsi,[rip+ng_lf]
    call out_cstr
    jmp out_flush
