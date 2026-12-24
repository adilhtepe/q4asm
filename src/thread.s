# Worker threads: raw clone, pinned to the cores of this laptop, spin-then-sleep dispatch.
# Topology is fixed for the target machine (Core Ultra 5 225H): cpus 0-3 are P-cores, 4-11
# E-cores, 12-13 low-power E-cores, all on one memory node.  Thread i runs on cpu i.  The
# pool still keeps two groups of threads ("nodes", the first and the second half) because
# every matrix is split in two parts of rows; here both parts are in the same memory.
.include "defs.inc"

.equ SYS_clone, 56
.equ SYS_futex, 202
.equ SYS_setaffinity, 203
.equ STACK_SIZE, 1 << 20
.equ PAD_GD, 197
.equ SPIN, 200000                   # pause iterations before a worker sleeps
.equ MAX_THREADS, 48
.equ SHARE_SHIFT, 3                  # fixed shares come in 1 << SHARE_SHIFT parts
.equ SHARE_SUB, 1 << SHARE_SHIFT
.equ STEAL_SPIN, 3000               # pauses of the main thread before it takes fixed shares over
.equ WARM_MAX, 1 << 20               # bytes an idle thread fetches of the next product
.equ AUX_HELPERS, 2                  # helpers of pool_pair
.equ WARM_N, 16                      # regions in a target
.ifndef PIN_E_FIRST
.equ PIN_E_FIRST, 0
.endif

.bss
.balign 128
.globl pool_n, pool_half
pool_n:     .skip 8                 # number of threads, the caller included
pool_half:  .skip 8                 # threads on node 0: thread indices below this
job_fn:     .skip 8
job_kind:   .skip 8                 # 0: every thread runs fn once; 1: row job
dyn_fn:     .skip 8                 # row job: fn(rdi = node, rsi = first row, rdx = end row)
dyn_rows:   .skip 16                # rows of node 0, of node 1
dyn_chunk:  .skip 8
dyn_total:  .skip 8
.balign 128
job_seq:    .skip 8                 # futex word and sequence lock: odd while a job is set up
job_done:   .skip 8                 # threads that finished the current fn-once job
n_sleep:    .skip 8                 # workers inside futex wait
.globl warm_seq, warm_cnt, warm_list
warm_seq:   .skip 8                 # counts the targets of the idle threads (see the worker)
warm_cnt:   .skip 8                 # 0: entry 0 of warm_list is one tensor, taken by chunks;
                                    # n: warm_list holds n regions, taken whole
.balign 128
warm_list:  .skip WARM_N*32         # per region: start on node 0, on node 1, bytes on node
                                    # 0, on node 1
.balign 128
claim0:     .skip 8                 # row job, node 0: sequence << 32 | next unclaimed row
.balign 128
claim1:     .skip 8
.balign 128
rows_done:  .skip 8
.balign 128
share_w:    .skip MAX_THREADS*128   # per thread: the sequence of the last job in which its
                                    # fixed share was taken (a pair of lines each)
.balign 128
aux_seq:    .skip 8                 # pool_pair: counts the hand-outs (the helpers watch it)
aux_fn:     .skip 8                 # fn(rdi = index)
aux_n:      .skip 8                 # indices 0 .. n - 1
.balign 128
aux_claim:  .skip 8                 # sequence << 32 | next index nobody has taken
aux_fin:    .skip 8                 # calls finished
.balign 128
aux_seen:   .skip (AUX_HELPERS+1)*128   # per helper: the last hand-out it has looked at
.balign 128
.globl prof_sec, prof_sj
prof_sec:   .skip 8                 # 0 .. 5 = P_HC .. P_PLE, 6 = the rest
prof_sj:    .skip 7*8               # cycles inside jobs, per section
job_t0:     .skip 8
.globl mw_ptr, mw_len, mw2_ptr, mw2_len
mw2_ptr:    .skip 8                 # and a second such region (the norm weights of the next
mw2_len:    .skip 8                 # mixer), outside the workspaces
mw_ptr:     .skip 8                 # memory the main thread fetches after its part of the
mw_len:     .skip 8                 # next row job (bytes, 0 = none); set by the caller
.globl side_fn
side_fn:    .skip 8                 # work the main thread does once it has handed out the next
                                    # row job, before its own part (0 = none; fn(), keeps
                                    # rbx, rbp, r12 .. r15); set by the caller
.balign 128

.section .rodata
# The cpu of every thread index, laptop (Core Ultra 5 225H: cpus 0-3 P-cores, 4-11 E-cores,
# 12-13 low-power E-cores).  Under a long load of all cores this machine holds its P-cores
# at 1.4 to 1.8 GHz while the E-cores stay at 4.3 GHz (measured 2026-12-11, profile
# "balanced").  Assembled with PIN_E_FIRST the main thread (index 0) and the first threads
# run on E-cores, to measure what that is worth; as it is, thread i runs on cpu i.
.if PIN_E_FIRST
pin_cpu:    .byte 4, 5, 6, 7, 8, 9, 10, 11, 0, 1, 2, 3, 12, 13
.else
pin_cpu:    .byte 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13
.endif
.equ PIN_N, . - pin_cpu             # the cores of the machine: the most threads (-t)
e_clone:    .asciz "q4asm: cannot start a worker thread\n"
e_nthr:     .asciz "q4asm: thread count must be 1 to 14\n"

.text
.globl pool_init, pool_run, pool_rows, part_range, pool_pair

# A helper that fetches ahead must still see a hand-out of pool_pair at once.  Clobbers rdx.
.macro AUX_CHECK
    cmp rbx, AUX_HELPERS
    ja 98f
    push rax
    mov rdx, rbx
    shl rdx, 7
    lea rax, [rip+aux_seen]
    mov rdx, [rax+rdx]
    cmp rdx, [rip+aux_seq]
    pop rax
    jne 1b
98:
.endm

# Pin the calling thread to the cpu of thread index rdi.  Clobbers rax, rcx, rdx, rsi, rdi, r11.
pin_self:
    lea rax, [rip+pin_cpu]
    movzx ecx, byte ptr [rax+rdi]
    mov eax, 1
    shl rax, cl
    push rax
    mov eax, SYS_setaffinity
    xor edi, edi
    mov esi, 8
    mov rdx, rsp
    syscall
    pop rax
    ret

# Start the pool.  rdi = number of threads (1 .. 14, one per core of the laptop).  Call once.
# Clobbers all caller-saved registers.
pool_init:
    push rbx
    test rdi, rdi
    jz 9f
    cmp rdi, PIN_N
    ja 9f
    mov [rip+pool_n], rdi
    inc rdi
    shr rdi, 1
    mov [rip+pool_half], rdi
    xor edi, edi
    call pin_self
    mov ebx, 1
1:  cmp rbx, [rip+pool_n]
    jae 3f
    mov edi, STACK_SIZE
    call alloc
    lea rsi, [rax+STACK_SIZE-16]
    mov [rsi], rbx                  # the worker finds its index on its stack
    mov eax, SYS_clone
    mov edi, 0x50f00                # VM | FS | FILES | SIGHAND | THREAD | SYSVSEM
    xor edx, edx
    xor r10d, r10d
    xor r8d, r8d
    syscall
    test rax, rax
    jz worker
    js 8f
    inc rbx
    jmp 1b
3:  pop rbx
    ret
8:  lea rsi, [rip+e_clone]
    jmp die
9:  lea rsi, [rip+e_nthr]
    jmp die

# Worker: waits for a new even job_seq, takes a consistent snapshot of the job, runs it.
worker:
    mov rbx, [rsp]
    mov rdi, rbx
    call pin_self
    xor r12d, r12d                  # sequence of the last job seen
    xor r15d, r15d                  # warm_seq of the last target fetched
1:  mov ecx, SPIN
2:  mov eax, [rip+job_seq]
    test al, 1
    jnz 3f
    cmp eax, r12d
    jne 4f
    cmp rbx, AUX_HELPERS            # the first threads are the helpers of pool_pair
    ja 5f
    mov rdx, rbx
    shl rdx, 7
    lea rax, [rip+aux_seen]
    mov rdx, [rax+rdx]
    mov rax, [rip+aux_seq]
    cmp rax, rdx
    jne 50f
5:  mov rax, [rip+warm_seq]
    cmp rax, r15
    jne 20f
    mov eax, r12d
3:  pause
    dec ecx
    jnz 2b
    cmp eax, r12d
    jne 1b
    lock inc dword ptr [rip+n_sleep]
    mov eax, SYS_futex
    lea rdi, [rip+job_seq]
    xor esi, esi                    # FUTEX_WAIT
    mov edx, r12d
    xor r10d, r10d
    syscall
    lock dec dword ptr [rip+n_sleep]
    jmp 1b
4:  mov r13, [rip+job_fn]
    mov r14, [rip+job_kind]
    cmp eax, [rip+job_seq]
    jne 1b                          # the job changed while it was read
    mov r12d, eax
    mov rdi, rbx
    mov esi, r12d
    call r13
    test r14, r14
    jnz 1b
    lock inc dword ptr [rip+job_done]
    jmp 1b

# A helper and a hand-out of pool_pair: take indices until none is left.  An index is
# taken with a compare-and-swap that also checks the sequence, so a hand-out that the main
# thread has finished alone in the meantime is left alone.
50: mov r13, rax
    mov rdx, rbx
    shl rdx, 7
    lea rcx, [rip+aux_seen]
    mov [rcx+rdx], rax
51: mov rax, [rip+aux_claim]
    mov rcx, rax
    shr rcx, 32
    cmp ecx, r13d
    jne 1b
    mov edx, eax
    cmp rdx, [rip+aux_n]
    jae 1b
    lea rcx, [rax+1]
    lock cmpxchg [rip+aux_claim], rcx
    jne 51b
    push rbx
    push r12
    push r13
    push r15
    mov rdi, rdx
    call [rip+aux_fn]
    pop r15
    pop r13
    pop r12
    pop rbx
    lock inc qword ptr [rip+aux_fin]
    jmp 51b

# Nothing to do, and a new target: the weights the next product will read.  While the main
# thread works alone between two products, and while the last chunks of a product end,
# the memory bus is idle; a thread without work asks for up to WARM_MAX bytes of the node's
# part of that tensor, from the chunk it is likely to take first, so that the product
# finds them in the cache of the processor.  Only prefetches: no result depends on it.  It looks at
# job_seq every 512 bytes.
20: mov r15, rax
    mov rdx, [rip+pool_half]
    xor esi, esi                    # node of this thread, rdi = its index there,
    mov rdi, rbx                    # r10 = threads there
    mov r10, rdx
    cmp rbx, rdx
    jb 21f
    mov esi, 1
    sub rdi, rdx
    mov r10, [rip+pool_n]
    sub r10, rdx
21: mov r14, [rip+warm_cnt]
    test r14, 256
    jnz 40f
    test r14, r14
    jnz 30f
    lea r8, [rip+warm_list]
    mov r9, [r8+rsi*8]
    mov rax, [r8+rsi*8+16]
    mov r11, rax                    # bytes of the node's part
    shl r10, 2                      # a product hands out four chunks a thread: thread k
    jz 1b                           # starts where chunk k starts, which is likely the
    xor edx, edx                    # first one it, or a thread next to it, will take
    div r10
    imul rdi, rax
    add r9, rdi
    sub r11, rdi
    mov edx, WARM_MAX
    cmp r11, rdx
    cmova r11, rdx
    and r11, -512
    jle 1b
22: prefetcht1 [r9]
    prefetcht1 [r9+64]
    prefetcht1 [r9+128]
    prefetcht1 [r9+192]
    prefetcht1 [r9+256]
    prefetcht1 [r9+320]
    prefetcht1 [r9+384]
    prefetcht1 [r9+448]
    add r9, 512
    mov eax, [rip+job_seq]
    cmp eax, r12d
    jne 1b
    AUX_CHECK
    sub r11, 512
    ja 22b
    jmp 1b
30: mov r13, rdi                    # a list of regions: thread k of the node takes regions
31: cmp r13, r14                    # k, k + threads, .. whole
    jae 1b
    mov rax, r13
    shl rax, 5
    lea r8, [rip+warm_list]
    add r8, rax
    mov r9, [r8+rsi*8]
    mov r11, [r8+rsi*8+16]
    and r11, -512
    jle 33f
32: prefetcht1 [r9]
    prefetcht1 [r9+64]
    prefetcht1 [r9+128]
    prefetcht1 [r9+192]
    prefetcht1 [r9+256]
    prefetcht1 [r9+320]
    prefetcht1 [r9+384]
    prefetcht1 [r9+448]
    add r9, 512
    mov eax, [rip+job_seq]
    cmp eax, r12d
    jne 1b
    AUX_CHECK
    sub r11, 512
    ja 32b
33: add r13, r10
    jmp 31b
40: xor ebp, ebp                    # the next product gives fixed shares (pool_rows, chunk
47: mov r14, [rip+warm_cnt]         # 0): the share of this thread, over the regions in
    test r14, 256                   # their order; then, on node 0, a piece of the share of
    jz 1b                           # the main thread, which has no time to fetch its own
    and r14, 255
    jz 1b
    cmp r14, WARM_N
    ja 1b
    lea r8, [rip+warm_list]
    lea r8, [r8+rsi*8]
    xor eax, eax
    mov rcx, r14
    mov r9, r8
41: add rax, [r9+16]
    add r9, 32
    dec rcx
    jnz 41b
    mov r11, rax                    # bytes of the node's part of all regions
    test ebp, ebp
    jnz 48f
    mul rdi
    div r10
    mov r13, rax                    # the share: bytes r13 .. r11 of them
    lea rax, [rdi+1]
    mul r11
    div r10
    mov r11, rax
    jmp 49f
48: xor edx, edx                    # piece k - 1 of t - 1 of the first share
    div r10
    mov r11, rax
    lea rcx, [r10-1]
    lea rax, [rdi-1]
    mul r11
    div rcx
    mov r13, rax
    mov rax, rdi
    mul r11
    div rcx
    mov r11, rax
49: mov rax, r11
    sub rax, r13
    cmp rax, WARM_MAX
    jbe 42f
    lea r11, [r13+WARM_MAX]
42: mov rcx, [r8+16]
    cmp r13, rcx
    jae 45f                         # the share begins after this region
    mov r9, [r8]
    add r9, r13
    mov rax, r11
    cmp rax, rcx
    cmova rax, rcx
    sub rax, r13
    add rax, 511
    and rax, -512
    jz 44f
43: prefetcht1 [r9]
    prefetcht1 [r9+64]
    prefetcht1 [r9+128]
    prefetcht1 [r9+192]
    prefetcht1 [r9+256]
    prefetcht1 [r9+320]
    prefetcht1 [r9+384]
    prefetcht1 [r9+448]
    add r9, 512
    mov edx, [rip+job_seq]
    cmp edx, r12d
    jne 1b
    AUX_CHECK
    sub rax, 512
    ja 43b
44: xor r13d, r13d
    jmp 46f
45: sub r13, rcx
46: cmp r11, rcx
    jbe 50f                         # and ends in it
    sub r11, rcx
    add r8, 32
    dec r14
    jnz 42b
50: test ebp, ebp
    jnz 1b
    test rsi, rsi
    jnz 1b
    cmp r10, 2
    jb 1b
    test rdi, rdi
    jz 1b
    mov ebp, 1
    jmp 47b

# Wake sleeping workers after job_seq changed.  Clobbers rax, rcx, rdx, rsi, rdi, r11.
wake:
    cmp dword ptr [rip+n_sleep], 0
    je 1f
    mov eax, SYS_futex
    lea rdi, [rip+job_seq]
    mov esi, 1                      # FUTEX_WAKE
    mov edx, MAX_THREADS
    syscall
1:  ret

# Run fn(rdi = i) for i = 0 .. n - 1 on the calling thread and on its helpers (threads 1 ..
# AUX_HELPERS, the next cores of the same processor), each taking the next index; returns
# when all calls are done.  For a handful of short calls between two products: only these
# cores touch the mailbox, where a row job wakes all threads and reads a word of each.  If
# the helpers are asleep or busy, the caller does all calls itself.
# fn may clobber every register.  rdi = fn, rsi = n.  Clobbers all caller-saved registers.
pool_pair:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    mov [rip+aux_fn], rdi
    mov [rip+aux_n], rsi
    mov qword ptr [rip+aux_fin], 0
    mov rax, [rip+aux_seq]
    inc rax
    mov rcx, rax
    shl rcx, 32
    mov [rip+aux_claim], rcx
    mov [rip+aux_seq], rax
1:  mov rax, [rip+aux_claim]
    mov edx, eax
    cmp rdx, [rip+aux_n]
    jae 2f
    lea rcx, [rax+1]
    lock cmpxchg [rip+aux_claim], rcx
    jne 1b
    mov rdi, rdx
    call [rip+aux_fn]
    lock inc qword ptr [rip+aux_fin]
    jmp 1b
2:  mov rax, [rip+aux_n]
3:  cmp [rip+aux_fin], rax
    je 4f
    pause
    jmp 3b
4:  pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

# Run fn(rdi = thread index) once on every thread and wait for all of them.
# fn follows the usual convention (rbx, rbp, r12-r15 preserved).
# rdi = fn.  Clobbers all caller-saved registers.
pool_run:
    lock inc dword ptr [rip+job_seq]
    mov [rip+job_fn], rdi
    mov qword ptr [rip+job_kind], 0
    mov dword ptr [rip+job_done], 0
    lock inc dword ptr [rip+job_seq]
    call wake
    xor edi, edi
    call [rip+job_fn]
    mov rax, [rip+pool_n]
    dec eax
2:  cmp [rip+job_done], eax
    je 3f
    pause
    jmp 2b
3:  ret

# Row job: fn(rdi = node, rsi = first, rdx = end) is called for chunks of the rows of each
# node until all are done.  Threads take chunks of their own node first, then of the other
# node, so a thread that the system holds back does not hold the job back.
# rdi = fn, rsi = rows of node 0, rdx = rows of node 1, rcx = chunk (> 0).
# Returns when every row is done.  Clobbers all caller-saved registers.
pool_rows:
    push rdx
    PROF_ON P_JOBS
    rdtsc
    shl rdx, 32
    or rax, rdx
    mov [rip+job_t0], rax
    pop rdx
    lock inc dword ptr [rip+job_seq]
    mov eax, [rip+job_seq]
    inc eax                         # the sequence this job will have
    shl rax, 32
    mov [rip+claim0], rax
    mov [rip+claim1], rax
    mov [rip+dyn_fn], rdi
    mov [rip+dyn_rows], rsi
    mov [rip+dyn_rows+8], rdx
    mov [rip+dyn_chunk], rcx
    add rsi, rdx
    mov [rip+dyn_total], rsi
    mov qword ptr [rip+rows_done], 0
    lea rax, [rip+dyn_worker]
    mov [rip+job_fn], rax
    mov qword ptr [rip+job_kind], 1
    lock inc dword ptr [rip+job_seq]
    call wake
    mov rax, [rip+side_fn]          # work of the caller that the job does not wait for
    test rax, rax                   # (the other threads take over the main thread's share
    jz 73f                          # if it is late)
    mov qword ptr [rip+side_fn], 0
    call rax
73: xor edi, edi
    mov esi, [rip+job_seq]
    call dyn_worker
    mov rcx, [rip+mw_len]           # what the caller will read once the job is done: its
    test rcx, rcx                   # own rows have pushed it out of the caches
    jz 7f
    mov rax, [rip+mw_ptr]
    mov qword ptr [rip+mw_len], 0
8:  prefetcht0 [rax]
    prefetcht0 [rax+64]
    add rax, 128
    sub rcx, 128
    ja 8b
7:  mov rcx, [rip+mw2_len]
    test rcx, rcx
    jz 71f
    mov rax, [rip+mw2_ptr]
    mov qword ptr [rip+mw2_len], 0
72: prefetcht0 [rax]
    prefetcht0 [rax+64]
    add rax, 128
    sub rcx, 128
    ja 72b
71: PROF_ON P_WAIT
    cmp qword ptr [rip+dyn_chunk], 0
    je 6f
1:  mov rax, [rip+dyn_total]
    cmp [rip+rows_done], rax
    je 2f
    pause
    jmp 1b
6:  push rbx                        # fixed shares: wait for the word of every share to
    push r12                        # say that its parts are done
    push r13
    mov r12d, [rip+job_seq]
    shl r12, 32
    or r12, SHARE_SUB
    xor ebx, ebx
0:  mov ecx, STEAL_SPIN
1:  mov rax, rbx
    shl rax, 7
    lea rdx, [rip+share_w]
    cmp [rdx+rax+8], r12
    je 5f
    pause
    dec ecx
    jnz 1b
    xor r13d, r13d                  # not done after a while: a thread is held back; take
3:  cmp r13, [rip+pool_n]           # the parts nobody has taken
    jae 0b
    mov rdi, r13
    mov esi, [rip+job_seq]
    call share_take
    inc r13
    jmp 3b
5:  inc rbx
    cmp rbx, [rip+pool_n]
    jb 0b
    pop r13
    pop r12
    pop rbx
2:  PROF_OFF P_WAIT
    PROF_OFF P_JOBS
    rdtsc                           # the time of this job, booked to the current section
    shl rdx, 32
    or rax, rdx
    sub rax, [rip+job_t0]
    mov rcx, [rip+prof_sec]
    lea rdx, [rip+prof_sj]
    add [rdx+rcx*8], rax
    ret

# The fixed share of a thread in a row job (chunk 0 in pool_rows): rows k n / t ..
# (k + 1) n / t of its node, for the k-th of the t threads there, in SHARE_SUB parts.  A
# word of the thread holds the sequence of the job and the parts taken so far; a part is
# taken with one compare-and-swap on it.  The owner takes its parts in order; nobody else
# touches the word unless a thread of the node that is done with its own share, or the
# main thread after a wait, takes parts of it.  (One count of unclaimed rows for all
# threads made up nearly half the time of a 1 MB product; a share in one piece left every
# product waiting for its slowest thread.)
#
# share_sub: take and do one part of the share of thread rdi in the job of sequence esi.
# Returns rax = rows done, 0 when no part is left or the caller is behind (its sequence is
# older than the word's).  Clobbers all caller-saved registers.
share_sub:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    mov r12d, esi
    mov rbx, rdi
    shl rdi, 7
    lea r13, [rip+share_w]
    add r13, rdi
1:  mov rax, [r13]
    mov rcx, rax
    shr rcx, 32
    mov edx, eax                    # parts taken
    cmp ecx, r12d
    je 2f
    sub ecx, r12d
    jns 9f                          # a later job: the caller is behind
    xor edx, edx
2:  cmp edx, SHARE_SUB
    jae 9f
    mov rcx, r12
    shl rcx, 32
    lea r14d, [rdx+1]
    or rcx, r14
    lock cmpxchg [r13], rcx
    jne 1b
    cmp r12d, [rip+job_seq]         # a thread that comes late for its job must not do a
    jne 9f                          # part of the job that runs now (it will take it again
    dec r14                         # under that job's sequence, and then do it)
    xor ebp, ebp                    # node of the thread, rsi = its index there, rcx = threads
    mov rcx, [rip+pool_half]
    mov rsi, rbx
    cmp rbx, rcx
    jb 3f
    mov ebp, 1
    sub rsi, rcx
    neg rcx
    add rcx, [rip+pool_n]
3:  lea rax, [rip+dyn_rows]
    mov rdi, [rax+rbp*8]
    call part_range
    sub rdx, rax                    # rows of the share; part r14 of it
    mov rsi, rdx
    imul rsi, r14
    shr rsi, SHARE_SHIFT
    inc r14
    imul rdx, r14
    shr rdx, SHARE_SHIFT
    xor r14d, r14d
    cmp rsi, rdx
    jae 4f                          # (an empty part)
    add rsi, rax
    add rdx, rax
    mov r14, rdx
    sub r14, rsi
    mov rdi, rbp
    call [rip+dyn_fn]
4:  mov rax, [r13+8]                # one more part of this share is done
    mov rcx, rax
    shr rcx, 32
    lea rdx, [rax+1]
    cmp ecx, r12d
    je 5f
    mov rdx, r12
    shl rdx, 32
    inc rdx
5:  lock cmpxchg [r13+8], rdx
    jne 4b
    test r14, r14
    jz 1b                           # (after an empty part: the next one)
    mov rax, r14
    jmp 10f
9:  xor eax, eax
10: pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

# All parts left of the share of thread rdi (job of sequence esi).  Returns rax = rows done.
# Clobbers all caller-saved registers.
share_take:
    push rbx
    push r12
    push r13
    mov r12, rdi
    mov r13d, esi
    xor ebx, ebx
1:  mov rdi, r12
    mov esi, r13d
    call share_sub
    add rbx, rax
    test rax, rax
    jnz 1b
    mov rax, rbx
    pop r13
    pop r12
    pop rbx
    ret

# A thread in a job of fixed shares: its own share, then what is left of the shares of the
# other threads of its node.  rdi = thread index, esi = sequence of the job.
# Clobbers all caller-saved registers.
share_run:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    mov r12d, esi
    mov r13, rdi
    call share_take
    mov r14, rax
    xor ebp, ebp                    # the threads of the node: rbp .. r15 - 1
    mov r15, [rip+pool_half]
    cmp r13, r15
    jb 1f
    mov rbp, r15
    mov r15, [rip+pool_n]
1:  mov rbx, r13
2:  inc rbx
    cmp rbx, r15
    jb 3f
    mov rbx, rbp
3:  cmp rbx, r13
    je 4f
    mov rdi, rbx
    mov esi, r12d
    call share_take
    add r14, rax
    jmp 2b
4:  pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

# rdi = thread index, esi = sequence of the job.
dyn_worker:
    cmp qword ptr [rip+dyn_chunk], 0
    je share_run
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    mov r12d, esi
    xor ebp, ebp
    cmp rdi, [rip+pool_half]
    setae bpl                       # node of this thread
    mov r13d, 2
1:  lea r14, [rip+claim0]
    lea rax, [rip+claim1]
    test ebp, ebp
    cmovnz r14, rax
2:  mov rax, [r14]
    mov rcx, rax
    shr rcx, 32
    cmp ecx, r12d
    jne 9f                          # a later job: nothing left of this one
    mov ebx, eax                    # first unclaimed row
    lea rdx, [rip+dyn_rows]
    mov rdx, [rdx+rbp*8]
    cmp rbx, rdx
    jae 3f
    mov r15d, [rip+dyn_chunk]
    cmp byte ptr [rip+dyn_chunk+4], 0
    je 21f
    mov r8, rdx                     # guided: a part of what is left on the node, not less
    sub r8, rbx                     # than a quarter of the chunk, so that the threads end
    shr r8, 5                       # closer together (the work of these jobs is
    mov r9, r15                     # arithmetic: a thread that waits is lost)
    shr r9, 2
    cmp r8, r9
    cmovb r8, r9
    cmp r8, 1
    adc r8, 0
    cmp r8, r15
    cmovb r15, r8
21: add r15, rbx
    cmp r15, rdx
    cmova r15, rdx                  # end of the chunk
    shl rcx, 32
    or rcx, r15
    lock cmpxchg [r14], rcx
    jne 2b
    mov rdi, rbp
    mov rsi, rbx
    mov rdx, r15
    call [rip+dyn_fn]
    sub r15, rbx
    lock add [rip+rows_done], r15
    jmp 2b
3:  xor ebp, 1
    dec r13d
    jnz 1b
9:  pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret
.skip PAD_GD, 0xcc                  # keeps the code after it a multiple of 256 bytes from where it was measured

# Share of thread rsi in n items among rcx threads: rax = first, rdx = one past the last.
# rdi = n, rsi = index, rcx = threads (> 0).  Clobbers r8.
part_range:
    mov rax, rdi
    imul rax, rsi
    xor edx, edx
    div rcx
    mov r8, rax
    lea rax, [rsi+1]
    imul rax, rdi
    xor edx, edx
    div rcx
    mov rdx, rax
    mov rax, r8
    ret
