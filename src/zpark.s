# The kept conversations: which one gives way, how many there are, and what else about them
# came after the code of gen.s had its place.
#
#   park_alloc   memory for the places that the option -c allows
#   park_keep    the place for the current sequence, by the rule below
#   park_leave   the same when a kept sequence is about to come back
#   park_head    of a file with more sequences than places the oldest are passed over
#   keep_stop    at the end of the server: the file is written only when it is not current
#   lossy_id     -q in the id that the file of kept sequences carries
#   set_copy     the large part of state_save and state_restore, on all threads
#
# The copying itself (park_fill, park_load) and the file (keep_write, keep_read) are in
# gen.s, which reaches this file through instructions that take the place of others of the
# same length (docs/agent-engineering.md, Code placement).  The variables are in zvars, as
# those of the other z*.s files.
#
# Which sequence gives way.  Many requests are short (a title, a summary, a check) and come
# once, between the turns of conversations of 60,000 tokens.  With "the oldest gives way"
# they push out the long ones, whose reading costs minutes, while a short one is read again
# in less than a minute.  So the oldest one below KEEP_SHORT tokens goes first, and the
# oldest of all only when there is none.  In a simulation over the prompts a server got in
# six days a rule by length read a tenth fewer tokens than the oldest of all giving way, with
# a limit of 4,096 as with 8,192 tokens; with 24,576 it gained less.  (tools/keep_sim.py plays
# saved requests so; its rule "drop" is the one of that simulation, "short" the one here.)
.include "defs.inc"

.equ KEEP_SHORT, 4096               # tokens: a kept sequence below this gives way first
.equ KEEP_N, 4                      # the places without -c

.section zvars,"aw",@nobits
.balign 8
.globl n_park, park_n, park_age, park_mem, parked_pos
n_park:     .skip 8                 # -c: the places in use, 1 .. N_PARK; 0 = not given, until
                                    # gen_init makes it KEEP_N
# Of every place, 0 .. n_park-1, and of place N_PARK, which holds a sequence only inside
# keep_write (the copy of the current one) and between park_leave and park_load.  (Its
# length stays after keep_write; only keep_write looks at it, and sets it anew first.)
park_n:     .skip N_PARK*8+8        # length of the sequence, 0 = none (always 0 from n_park to N_PARK-1)
park_age:   .skip N_PARK*8+8        # ck_clock when it was kept
park_mem:   .skip N_PARK*8+8        # its memory, see PK_IDS in gen.s
parked_pos: .skip N_PARK*8+8        # the prompt end its logits belong to, 0 = none

.text
s_current:  .asciz "q4asm: no chat request since the start or the last writing: the file of kept conversations is not written\n"

.balign 16
.globl park_alloc, park_keep, park_leave, park_head, keep_stop, lossy_id, set_copy

# From gen_init, in the place of its call of alloc: the memory of place rbx (0 .. N_PARK),
# rdi bytes -> rax, or 0 for a place that -c leaves out.  It is address space until a
# sequence is kept there.  The first call settles n_park.  Clobbers as alloc.
park_alloc:
    cmp qword ptr [rip+n_park], 0
    jne 1f
    mov qword ptr [rip+n_park], KEEP_N
1:  cmp rbx, [rip+n_park]
    jb alloc
    cmp rbx, N_PARK
    je alloc
    xor eax, eax
    ret

# From park_switch, before the kept sequence in place rbx comes back (rbx = -1: none does,
# a new one begins).  Keeps the current sequence.  When every place is taken, the one
# coming back moves to place N_PARK first (rbx says so afterwards), which leaves its own
# to the current one: the two change places, and no third one gives way.  Clobbers all
# caller-saved registers.
park_leave:
    cmp rbx, -1
    je park_keep
    lea rdx, [rip+park_n]
    xor ecx, ecx
1:  cmp qword ptr [rdx+rcx*8], 0
    je park_keep                    # a place is free
    inc ecx
    cmp rcx, [rip+n_park]
    jb 1b
    mov rax, [rdx+rbx*8]
    mov [rdx+N_PARK*8], rax
    mov qword ptr [rdx+rbx*8], 0
    lea rdx, [rip+park_mem]         # the two places exchange their memory
    mov rax, [rdx+rbx*8]
    mov rcx, [rdx+N_PARK*8]
    mov [rdx+N_PARK*8], rax
    mov [rdx+rbx*8], rcx
    lea rdx, [rip+parked_pos]       # (its age is of no use any more)
    mov rax, [rdx+rbx*8]
    mov [rdx+N_PARK*8], rax
    test rax, rax
    jz 2f
    mov rcx, [rip+n_vocab]          # the logits of its prompt end lie by place
    lea rax, [rcx*4]
    mov rsi, rax
    imul rsi, rbx
    mov rdi, rax
    shl rdi, 4                      # * N_PARK
.if N_PARK != 16
.error "park_leave multiplies with N_PARK by a shift"
.endif
    add rsi, [rip+parked_logits]
    add rdi, [rip+parked_logits]
    rep movsd
2:  mov ebx, N_PARK
    # fall through
# Keep the current sequence: in a free place, else in that of the oldest kept one below
# KEEP_SHORT tokens, else in that of the oldest.  Clobbers all caller-saved registers.
park_keep:
    lea rsi, [rip+park_n]
    lea r8, [rip+park_age]
    mov rdx, -1                     # the smallest rank so far, and its place
    xor edi, edi
    xor ecx, ecx
1:  mov rax, [rsi+rcx*8]
    test rax, rax
    jz 4f
    cmp rax, KEEP_SHORT
    mov rax, [r8+rcx*8]             # its rank: the age, behind all short ones when it is long
    jb 2f
    bts rax, 63
2:  cmp rax, rdx
    jae 3f
    mov rdx, rax
    mov rdi, rcx
3:  inc ecx
    cmp rcx, [rip+n_park]
    jb 1b
    jmp park_fill
4:  mov rdi, rcx
    jmp park_fill

# From keep_read (gen.s), in the place of its call of keep_head, when the 64 bytes in front
# of rdi are the header of the file: keep_head, and then, when the header is right and the
# file has more sequences than there are places, reads the oldest ones past, into the
# memory of place N_PARK, and lowers the number in the header, so that keep_read finds as
# many as there are places, the newest ones.  A file that ends inside them, or states a
# length that no sequence has, gets a header that keep_read refuses, as it refuses more
# than N_PARK + 1 sequences.  Clobbers all caller-saved registers.
park_head:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov rbx, rdi
    call keep_head
    lea rsi, [rbx-64]
    mov rdi, rbx
    mov ecx, 7
    repe cmpsq
    jne 9f
    mov r15, [rbx-8]                # the number of sequences
    cmp r15, N_PARK+1
    ja 9f
    sub r15, [rip+n_park]
    jbe 9f
    lea rax, [rip+park_mem]
    mov r13, [rax+N_PARK*8]
1:  lea rsi, [rbx+56]               # (the last field of keep_head: not looked at any more)
    mov edx, 8
    xor r10d, r10d
    call keep_io
    test rax, rax
    jnz 8f
    mov r12, [rbx+56]
    lea rax, [r12-1]
    cmp rax, MAX_CTX
    jae 8f
    xor r10d, r10d
    call keep_seq
    test rax, rax
    jnz 8f
    dec qword ptr [rbx-8]
    dec r15
    jnz 1b
    jmp 9f
8:  not qword ptr [rbx-64]
9:  pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

# From http.s when the server ends: keep_write, but not when no chat request ran since the
# start or, by -K, since the file was written (keep_dirty = 0): the server then has nothing
# that the file lacks, and a stop need not wait for some gigabytes.  A file that keep_read
# refused (another model, another -q) stays too, and where there is none none is made.
# Clobbers all caller-saved registers.
keep_stop:
    cmp qword ptr [rip+keep_dirty], 0
    jne keep_write
    cmp qword ptr [rip+keep_path], 0
    je 1f
    lea rsi, [rip+s_current]
    call out_cstr
    jmp out_flush
1:  ret

# From hp_check (zhparam.s), behind the loading of every file: the states that a model with
# coarser weights (-q) computed are not those of the model in its file, so the id that the
# file of kept sequences carries depends on -q.  Without -q it stays as it was.
# Clobbers rax, rcx.
lossy_id:
    mov rax, [rip+lossy_bits]
    test rax, rax
    jz 1f
    imul rcx, [rip+gguf_id], 1000003
    xor rcx, rax
    mov [rip+gguf_id], rcx
1:  ret

# From state_save and state_restore (model.s), in the place of a rep movsq: SET_SIZE bytes
# from rsi to rdi by par_copy.  -> rsi, rdi behind them.  Clobbers all other caller-saved
# registers; what calls the two (ck_take, park_fill, park_load, gen_rewind, the command
# gen2, and through ck_take gen_feed, ck_end and chat.s) keeps its values in rbx, r12 - r15
# and on the stack.
set_copy:
    push rsi
    push rdi
    mov ecx, offset SET_SIZE
    call par_copy
    pop rdi
    pop rsi
    add rdi, offset SET_SIZE
    add rsi, offset SET_SIZE
    ret
